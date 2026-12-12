#!/usr/bin/env python3
"""
fallingnotes_gpu.py -- a falling-notes video drawn on the GPU (PyTorch, CUDA), in the style of the
piano-tutorial videos: note bars shaded as tinted glass (highlights along rounded bevels, Fresnel
reflections of the sparks, keys and line around them, refraction of what is behind, and a pool-like
caustic light moving inside), one colour per part (the highest layer in front), keys lit in the colour
of the part that plays them and glossy enough to mirror what is just above them, a bright line along
the keyboard, and sparks carried by a 2-D fluid so that they rise and curl like smoke.

The fluid is "stable fluids" on a quarter-resolution grid: every strike blows a jet of warm, coloured
air up from its key; the air rises (buoyancy), keeps its swirl (vorticity confinement), is advected
semi-Lagrangianly and made divergence-free by an exact FFT pressure solve.  The sparks are particles
launched from the key, dragged into that flow, drawn with sub-frame motion blur and bilinear
splatting, with the faint coloured smoke under them; then bloom.  The simulation runs forward in
time, so a clip starts a few seconds early to warm it up.  Nothing waits for the GPU but the finished
frame (fixed-size note windows and spark blocks), so it keeps its speed on a GPU shared with others.

    python fallingnotes_gpu.py NOTES.json OUT.mp4 [--audio WAV] [--start S] [--dur D] [--still T ...]

NOTES.json: {"parts": [{"name", "color": [r, g, b], "layer", "alpha", "sparks",
             "notes": [[start s, end s, pitch, velocity], ...]}, ...], "fade": [t0, t1], "length": s}
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

W, H, FPS = 1920, 1080, 60
KT = 842                          # the keyboard's top edge; notes fall above it
WH = H - KT                       # white keys reach the bottom of the picture
BH = int(WH * 0.62)
SPEED = 480.0                     # px a second: a note is in sight 1.75 s before it is played
CELL = 4                          # fluid grid: 1/4 resolution
LO, HI = 21, 108
BLACK_PC = {1, 3, 6, 8, 10}
BLACK_OFF = {1: -0.10, 3: 0.10, 6: -0.12, 8: 0.0, 10: 0.12}
RADIUS = 7.0
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def layout():
    ww = W / 52
    keys, wi = {}, 0
    for p in range(LO, HI + 1):
        if p % 12 in BLACK_PC:
            c, bw = (wi + BLACK_OFF[p % 12]) * ww, 0.58 * ww
            keys[p] = (c - bw / 2, c + bw / 2, True)
        else:
            keys[p] = (wi * ww, (wi + 1) * ww, False)
            wi += 1
    return keys, ww


KEYS, WW = layout()
CX = torch.tensor([(KEYS[p][0] + KEYS[p][1]) / 2 for p in range(LO, HI + 1)], device=DEV)
IS_BLACK = torch.tensor([KEYS[p][2] for p in range(LO, HI + 1)], device=DEV)
HALF_W = torch.where(IS_BLACK, torch.tensor(0.26 * WW, device=DEV), torch.tensor(0.40 * WW, device=DEV))
LINE_RGB = torch.tensor([0.95, 0.88, 1.0], device=DEV)[:, None] * 0.55          # the line along the keys
LINE_ROWS = torch.tensor([0.5, 1.0, 1.0, 0.8, 0.4], device=DEV)[None, :, None]  # its profile, KT-3 .. KT+1


def gauss_kernel(sigma: float) -> torch.Tensor:
    r = max(1, int(3 * sigma))
    x = torch.arange(-r, r + 1, device=DEV, dtype=torch.float32)
    k = torch.exp(-x * x / (2 * sigma * sigma))
    return k / k.sum()


def blur(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """separable gaussian blur of (C, h, w)"""
    k = gauss_kernel(sigma)
    c, r = x.shape[0], (len(k) - 1) // 2
    y = F.conv2d(F.pad(x[None], (r, r, 0, 0), mode="replicate"), k.view(1, 1, 1, -1).repeat(c, 1, 1, 1), groups=c)
    y = F.conv2d(F.pad(y, (0, 0, r, r), mode="replicate"), k.view(1, 1, -1, 1).repeat(c, 1, 1, 1), groups=c)
    return y[0]


def sample_px(f: torch.Tensor, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """bilinear values of a field f (C, h, w) that covers the whole picture, at pixel coordinates x, y (h', w')"""
    g = torch.stack([(x + 0.5) / W * 2 - 1, (y + 0.5) / H * 2 - 1], -1)[None]
    return F.grid_sample(f[None], g, mode="bilinear", padding_mode="zeros", align_corners=False)[0]


def water_caustic(u: torch.Tensor, v: torch.Tensor, time: float, iters: int = 5) -> torch.Tensor:
    """the network of light on the bottom of a pool, tileable with period 1 in u and v (after a well-known
    iterated-trigonometry shader); bright threads near 1 on a dark ground"""
    tau = 2 * math.pi
    px = torch.remainder(u * tau, tau) - 250.0
    py = torch.remainder(v * tau, tau) - 250.0
    ix, iy = px, py
    c = torch.ones_like(px)
    inten = 0.005
    for n in range(iters):
        tt = time * (1 - 3.5 / (n + 1))
        ix, iy = px + torch.cos(tt - ix) + torch.sin(tt + iy), py + torch.sin(tt - iy) + torch.cos(tt + ix)
        c = c + 1.0 / torch.sqrt((px / ((torch.sin(ix + tt) + 1e-6) / inten)) ** 2 +
                                 (py / ((torch.cos(iy + tt) + 1e-6) / inten)) ** 2 + 1e-12)
    c = 1.17 - (c / iters) ** 1.4
    return (c.abs() ** 8).clamp(max=1.6)


# ------------------------------------------------------------------------------------------------
class Fluid:
    """velocity (cells/s), heat and coloured smoke on an (h, w) grid; y grows downwards"""

    def __init__(self):
        self.h, self.w = H // CELL, W // CELL
        self.v = torch.zeros(2, self.h, self.w, device=DEV)
        self.heat = torch.zeros(1, self.h, self.w, device=DEV)
        self.smoke = torch.zeros(3, self.h, self.w, device=DEV)
        ys, xs = torch.meshgrid(torch.arange(self.h, device=DEV, dtype=torch.float32),
                                torch.arange(self.w, device=DEV, dtype=torch.float32), indexing="ij")
        self.xs, self.ys = xs, ys
        self.kt = KT / CELL
        # walls: no flow in the keyboard; a sponge at the top and the sides
        top = torch.clamp(ys / 10, 0, 1)
        side = torch.clamp(torch.minimum(xs, self.w - 1 - xs) / 8, 0, 1)
        self.mask = (ys < self.kt).float() * (0.85 + 0.15 * top) * (0.9 + 0.1 * side)
        ky = torch.fft.fftfreq(self.h, device=DEV)[:, None]
        kx = torch.fft.rfftfreq(self.w, device=DEV)[None, :]
        lap = -(torch.sin(2 * math.pi * kx) ** 2 + torch.sin(2 * math.pi * ky) ** 2)
        self.inv_lap = torch.where(lap.abs() > 1e-6, 1.0 / lap, torch.zeros_like(lap))

    def sample(self, f: torch.Tensor, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """bilinear values of field f (C, h, w) at cell coordinates x, y (any shape) -> (C, *shape)"""
        g = torch.stack([x / (self.w - 1) * 2 - 1, y / (self.h - 1) * 2 - 1], -1).reshape(1, 1, -1, 2)
        out = F.grid_sample(f[None], g, mode="bilinear", padding_mode="border", align_corners=True)
        return out[0, :, 0].reshape(f.shape[0], *x.shape)

    def advect(self, f: torch.Tensor, dt: float) -> torch.Tensor:
        return self.sample(f, self.xs - dt * self.v[0], self.ys - dt * self.v[1])

    def d(self, f, axis):
        return (torch.roll(f, -1, axis) - torch.roll(f, 1, axis)) / 2

    def step(self, jets, dt: float, t: float, buoyancy=90.0, vort=10.0, swirl=8.0):
        """jets: (x px, strength 0..1, r, g, b) rows: an upward jet over each struck key"""
        if len(jets):
            jx = jets[:, 0] / CELL
            r0 = int(self.kt) - 7
            rows = torch.arange(r0, int(self.kt) + 1, device=DEV, dtype=torch.float32)
            g = torch.exp(-((self.xs[0][None, None, :] - jx[:, None, None]) ** 2) / (2 * 1.6 ** 2)
                          - ((rows[None, :, None] - (self.kt - 2.5)) ** 2) / (2 * 2.0 ** 2))   # (n, R, w)
            s = jets[:, 1][:, None, None]
            up = (g * s * 140.0).amax(0)
            sl = slice(r0, int(self.kt) + 1)
            self.v[1, sl] = torch.minimum(self.v[1, sl], -up)
            self.heat[0, sl] += (g * s).sum(0) * 0.8
            self.smoke[:, sl] += torch.einsum("nrw,nc->crw", g * s, jets[:, 2:5]) * 0.5
        # buoyancy, a slow turbulent stir (curl of a moving stream function), vorticity confinement
        self.v[1] -= dt * buoyancy * self.heat[0]
        ph = t * 0.7
        psi = torch.sin(self.xs / 23 + ph) * torch.sin(self.ys / 19 - 0.8 * ph) + \
            0.5 * torch.sin(self.xs / 11 - 1.3 * ph) * torch.sin(self.ys / 13 + ph)
        self.v[0] += dt * swirl * self.d(psi, 0) * 10
        self.v[1] -= dt * swirl * self.d(psi, 1) * 10
        w = self.d(self.v[1], 1) - self.d(self.v[0], 0)
        aw = w.abs()
        nx, ny = self.d(aw, 1), self.d(aw, 0)
        n = torch.sqrt(nx * nx + ny * ny) + 1e-5
        self.v[0] += dt * vort * (ny / n) * w
        self.v[1] -= dt * vort * (nx / n) * w
        self.v = self.advect(self.v, dt) * self.mask
        self.project()
        self.heat = self.advect(self.heat, dt) * 0.985
        self.smoke = self.advect(self.smoke, dt) * 0.982

    def project(self):
        div = self.d(self.v[0], 1) + self.d(self.v[1], 0)
        p = torch.fft.irfft2(torch.fft.rfft2(div) * self.inv_lap, s=div.shape)
        self.v[0] -= self.d(p, 1)
        self.v[1] -= self.d(p, 0)


class Sparks:
    """particles in a ring buffer: position and velocity (px, px/s), birth, life, colour, brightness.  Each frame
    writes a fixed block of PER_FRAME slots (those it does not need are stillborn), and every slot is moved and
    drawn every frame: nothing has to wait for the GPU to say how many sparks there are, which matters on a
    GPU that is shared with other people's work."""

    PER_FRAME = 3072                  # the most a frame of Native Faith needs is about 2300

    def __init__(self, blocks: int = 171, seed: int = 7):
        self.cap = cap = self.PER_FRAME * blocks           # 2.85 s of frames: a spark lives 2.6 s at most
        self.gen = torch.Generator(device=DEV)
        self.gen.manual_seed(seed)
        self.pos = self.scatter(cap)                        # the dead are spread out, so that they do not all
        self.vel = torch.zeros(cap, 2, device=DEV)          # add their nothing to one pixel
        self.born = torch.full((cap,), -1e9, device=DEV)
        self.life = torch.ones(cap, device=DEV)
        self.col = torch.zeros(cap, 3, device=DEV)
        self.bright = torch.zeros(cap, device=DEV)
        self.phase = torch.zeros(cap, device=DEV)
        self.ptr = 0
        self.j = torch.arange(self.PER_FRAME, device=DEV)

    def rand(self, n, lo=0.0, hi=1.0):
        return lo + (hi - lo) * torch.rand(n, device=DEV, generator=self.gen)

    def scatter(self, n):
        return torch.stack([self.rand(n, 0, W - 2), self.rand(n, 0, KT - 2)], 1)

    def emit(self, x, hw, n_each, col, bright, t, dt):
        """n_each[i] sparks from bar i (centre x, half width hw), born during this frame"""
        n = self.PER_FRAME
        cum = torch.cumsum(n_each.long(), 0)
        src = torch.searchsorted(cum, self.j, right=True).clamp(max=len(n_each) - 1)
        ok = self.j < cum[-1]
        i = slice(self.ptr, self.ptr + n)
        self.ptr = (self.ptr + n) % self.cap
        u = self.rand(n, -1, 1)
        pos = torch.stack([x[src] + u * hw[src] * 0.45, KT - self.rand(n, 0, 4)], 1)
        self.pos[i] = torch.where(ok[:, None], pos, self.scatter(n))
        ang = self.rand(n, -0.07, 0.07) + u * 0.05
        speed = self.rand(n, 230, 330)
        self.vel[i] = torch.stack([torch.sin(ang) * speed, -torch.cos(ang) * speed], 1)
        self.born[i] = torch.where(ok, t - self.rand(n, 0, dt), torch.full((n,), -1e9, device=DEV))
        self.life[i] = self.rand(n, 1.1, 2.6)
        self.col[i] = col[src]
        g = self.rand(n)
        self.bright[i] = bright[src] * torch.where(g > 0.93, 4.0 * g, 0.55 + 0.6 * g)   # a few glints
        self.phase[i] = self.rand(n, 0, 2 * math.pi)

    def count(self, t) -> int:
        return int(((t - self.born) < self.life).sum())

    def update(self, fluid: Fluid, t, dt, tau=0.35, lift=40.0):
        alive = ((t - self.born) < self.life)[:, None]
        fv = fluid.sample(fluid.v, self.pos[:, 0] / CELL, self.pos[:, 1] / CELL).T * CELL     # (n, 2) px/s
        v = self.vel + (fv - self.vel) * (1 - math.exp(-dt / tau))
        v[:, 1] -= lift * dt
        p = self.pos + v * dt
        self.vel = torch.where(alive, v, self.vel)
        self.pos = torch.where(alive, p, self.pos)
        gone = alive[:, 0] & ((p[:, 1] > KT + 2) | (p[:, 1] < -20) | (p[:, 0] < -20) | (p[:, 0] > W + 20))
        self.born = torch.where(gone, torch.full_like(self.born, -1e9), self.born)

    def splat(self, img: torch.Tensor, t, dt, sub: int = 5):
        """add the live sparks to img (3, H, W), each smeared over its path in this frame"""
        age = t - self.born
        f = (age / self.life).clamp(0, 1)
        twinkle = 0.55 + 0.45 * torch.sin(self.phase + age * (14 + 10 * torch.sin(self.phase * 3)))
        b = self.bright * (1 - f) ** 1.4 * (age / 0.04).clamp(0, 1) * twinkle * (age < self.life)
        c = self.col
        col = ((c * (0.55 + 0.45 * f[:, None]) + (1 - f[:, None]) * 0.55) * b[:, None] / sub).T.contiguous()  # hot, then its colour
        flat = img.view(3, -1)
        for k in range(sub):
            q = self.pos - self.vel * dt * (k / sub)
            x0, y0 = q[:, 0].floor(), q[:, 1].floor()
            fx, fy = q[:, 0] - x0, q[:, 1] - y0
            for dx, dy, wgt in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)), (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
                xs, ys = x0 + dx, y0 + dy
                inside = (xs >= 0) & (xs < W) & (ys >= 0) & (ys < H)
                at = ys.clamp(0, H - 1).long() * W + xs.clamp(0, W - 1).long()
                flat.index_add_(1, at, col * (wgt * inside)[None])


class Guard:
    """NaN and inf in the frame and in the state carried to the next one, counted on the GPU: read only with the
    progress print and at the end, so it adds no waits.  (One NaN carried in self.prev blacks out every frame after.)"""

    NAMES = ("notes", "notes' light (carried to the next frame)", "sparks, smoke and line", "the frame",
             "fluid velocity", "fluid heat", "fluid smoke", "spark positions", "spark velocities")

    def __init__(self):
        self.frames = torch.zeros(len(self.NAMES), dtype=torch.long, device=DEV)    # frames with any, per tensor
        self.first = torch.full((len(self.NAMES),), -1, dtype=torch.long, device=DEV)

    def check(self, f, *xs):
        bad = torch.stack([~torch.isfinite(x).all() for x in xs])
        self.frames += bad.long()
        self.first = torch.where(bad & (self.first < 0), f, self.first)

    def report(self):
        """None if all was finite, else what went wrong, and from when"""
        bad = [f"{nm}: {k} frames, the first {f0} ({f0 / FPS:.2f} s)"
               for nm, k, f0 in zip(self.NAMES, self.frames.tolist(), self.first.tolist()) if k]
        return "non-finite values (NaN/inf) in " + "; ".join(bad) if bad else None


# ------------------------------------------------------------------------------------------------
class Scene:
    def __init__(self, spec):
        self.parts = sorted([p for p in spec["parts"] if p["notes"]], key=lambda p: p["layer"])   # back to front
        self.fade = spec.get("fade")
        self.T = torch.arange(int((spec["length"] + 30) * FPS), device=DEV, dtype=torch.float64) / FPS
        self.ar = torch.arange(1024, device=DEV)
        for p in self.parts:
            a = np.array(p["notes"], dtype=np.float64).reshape(-1, 4)
            a = a[(a[:, 2] >= LO) & (a[:, 2] <= HI)]
            a = a[np.argsort(a[:, 0], kind="stable")]
            st, md = a[:, 0], float((a[:, 1] - a[:, 0]).max())
            p["n"] = len(a)
            p["s"] = torch.tensor(a[:, 0], device=DEV, dtype=torch.float64)
            p["e"] = torch.tensor(a[:, 1], device=DEV, dtype=torch.float64)
            p["k"] = torch.tensor(a[:, 2] - LO, device=DEV, dtype=torch.long)
            p["v"] = torch.tensor(a[:, 3] / 127, device=DEV, dtype=torch.float32)
            p["rgb"] = torch.tensor(p["color"], device=DEV, dtype=torch.float32)
            # the notes in sight start in [t + lo, t + hi); the sparks come from notes started in [t - 1, t)
            p["win"] = {}
            for name, lo, hi in (("vis", -(md + 0.01), KT / SPEED + 0.05), ("hit", -1.0, 0.0)):
                size = int((np.searchsorted(st, st + (hi - lo)) - np.arange(len(st))).max()) + 2
                p["win"][name] = (torch.tensor([lo, hi], device=DEV, dtype=torch.float64), size)
        self.fluid = Fluid()
        self.sparks = Sparks()
        self.guard = Guard()
        self.statics()

    def statics(self):
        xs = torch.arange(W, device=DEV, dtype=torch.float32)
        # the keyboard: which key each pixel is, and its shading
        kid = torch.zeros(WH, W, dtype=torch.long, device=DEV)
        yy = torch.linspace(0, 1, WH, device=DEV)[:, None]
        shade = (0.60 + 0.30 * (yy / 0.9).clamp(0, 1) - 0.25 * ((yy - 0.95) / 0.05).clamp(0, 1)).expand(WH, W).clone()
        for p in range(LO, HI + 1):
            x0, x1, black = KEYS[p]
            if not black:
                a, b = int(round(x0)), int(round(x1))
                kid[:, a:b] = p - LO
                shade[:, a] = 0.18
        yb = torch.linspace(0, 1, BH, device=DEV)[:, None]
        bshade = 0.08 + 0.10 * ((yb - 0.82) / 0.15).clamp(0, 1) * (yb < 0.96)
        for p in range(LO, HI + 1):
            x0, x1, black = KEYS[p]
            if black:
                a, b = int(round(x0)), int(round(x1))
                kid[:BH, a:b] = p - LO
                shade[:BH, a:b] = bshade.expand(BH, b - a)
        self.kid, self.kshade = kid, shade
        # lanes in the notes area: the white key under each x, and the black key, if any
        lw = torch.zeros(W, dtype=torch.long, device=DEV)
        lb = torch.full((W,), -1, dtype=torch.long, device=DEV)
        for p in range(LO, HI + 1):
            x0, x1, black = KEYS[p]
            a, b = int(round(x0)), int(round(x1))
            (lb if black else lw)[a:b] = p - LO
        self.lanes = [(lw, xs - CX[lw], HALF_W[lw]), (lb, xs - CX[lb.clamp(min=0)], HALF_W[lb.clamp(min=0)])]
        self.rows = torch.arange(KT, device=DEV, dtype=torch.float32)[:, None]
        self.xs = xs
        self.prev = torch.zeros(3, KT, W, device=DEV)
        self.rb = 120
        yk = torch.arange(self.rb, device=DEV, dtype=torch.float32)[:, None]
        self.gloss = torch.exp(-yk / 40) * torch.where(IS_BLACK[kid[:self.rb]], 0.34, 0.10)
        self.glow88 = torch.exp(-((xs[None, :] - CX[:, None]) / 40) ** 2)            # (88, W): the line's light per key

    # --------------------------------------------------------------------------------------------
    def window(self, p, f, name):
        """a fixed number of note indices from the first that starts at or after t + lo, and which of them are
        really in the window: no waiting for the GPU"""
        q, size = p["win"][name]
        i = torch.searchsorted(p["s"], self.T[f] + q)
        idx = i[0] + self.ar[:size]
        return idx.clamp(max=p["n"] - 1), idx < i[1]

    def notes(self, t, f, envs, envh, line):
        """(rgb, emission) of the notes area, (KT, W).  Each bar is a slab of tinted glass with rounded edges:
        key lights make highlights along its bevels, the glowing line below lights its lower edges, it
        reflects what is around it (the sparks, the line, the keys, the other bars: envs) by Fresnel, shows what
        is behind it bent by its edges (envh), and a pool-like caustic light moves inside it."""
        rgb = torch.zeros(3, KT, W, device=DEV)
        emit = torch.zeros(3, KT, W, device=DEV)
        X, Y = self.xs[None, :].expand(KT, W), self.rows.expand(KT, W)
        caustic = water_caustic(X / 170, (Y - t * SPEED) / 170, 23 + 0.5 * t)
        up = (KT - self.rows).clamp(min=0)
        line_near = line[:, None, :] * torch.exp(-up / 150)[None]                    # (3, KT, W)
        for p in self.parts:
            idx, ok = self.window(p, f, "vis")
            s, e, k, vel = p["s"][idx], p["e"][idx], p["k"][idx], p["v"][idx]
            ok = ok & (e > t)
            ytop = (KT - (e - t) * SPEED).float() + 1.5
            ybot = (KT - (s - t) * SPEED).float()
            ytop = torch.minimum(ytop, ybot - 10)
            # every pixel shades a bar, those with none in their lane entry 0 (masked out below).  An entry out of
            # sight can be far below the picture (after a part's last note the window repeats that note, whose top
            # then sinks 480 px a second), and exp() of that overflowed into NaN.  Park such entries above the top.
            ytop, ybot = torch.where(ok, ytop, -64.0), torch.where(ok, ybot, -32.0)
            playing = (s <= t).float()
            n = len(idx)
            # each bar's top in its key's row (row 88: notes not in sight), as n - i for entry i.  Where two tops fall
            # on one pixel -- above the picture all are clamped to row 0, so a bar coming in at the top meets the next
            # note on its key, still out of sight -- the first, the lower bar, wins.  (A plain assignment let either
            # win, and the bar in sight vanished for a few frames.)
            occ = torch.zeros(89 * KT, dtype=torch.long, device=DEV)
            occ.scatter_reduce_(0, torch.where(ok, k, 88) * KT + ytop.floor().clamp(0, KT - 1).long(),
                                torch.arange(n, 0, -1, device=DEV), "amax")
            occ = occ.view(89, KT)
            pos = torch.where(occ > 0, torch.arange(KT, device=DEV)[None, :], torch.zeros_like(occ))
            last = pos.cummax(1).values
            top = occ.gather(1, last)
            idmap = torch.where(top > 0, n - top, -1)                         # (89, KT): the bar each pixel shades
            c = p["rgb"][:, None, None]
            for lane, dx, hw in self.lanes:
                ok_lane = lane >= 0
                ids = idmap[lane.clamp(min=0)].T                               # (KT, W)
                valid = (ids >= 0) & ok_lane[None, :]
                ids = ids.clamp(min=0)
                yt, yb = ytop[ids], ybot[ids]
                cy, hh = (yt + yb) / 2, (yb - yt) / 2
                hwp = hw[None, :]
                bev = torch.minimum(torch.minimum(0.62 * hwp, 0.9 * hh), torch.full_like(hh, 9.0)).clamp(min=2.0)
                ry_ = self.rows - cy
                qx = dx.abs()[None, :] - (hwp - bev)
                qy = ry_.abs() - (hh - bev)
                ox, oy = qx.clamp(min=0), qy.clamp(min=0)
                rr = torch.sqrt(ox * ox + oy * oy)
                d = rr + torch.maximum(qx, qy).clamp(max=0) - bev               # the outline, corners of radius bev
                a = (0.5 - d).clamp(0, 1) * valid
                # the normal of a quarter-round bevel
                sb = (rr / bev).clamp(max=0.995)
                inv = sb / (rr + 1e-6)
                nx, ny = torch.sign(dx)[None, :] * ox * inv, torch.sign(ry_) * oy * inv
                nz = torch.sqrt(1 - sb * sb)
                pl, vv = playing[ids], vel[ids]
                # a key light from the upper left, and a fainter one from the upper right
                k1 = (nx * -0.268 + ny * -0.351 + nz * 0.897).clamp(min=0)
                spec = k1 ** 90 * 1.2 + k1 ** 12 * 0.10 + (nx * 0.300 + ny * -0.200 + nz * 0.933).clamp(min=0) ** 60 * 0.35
                # long soft-box lights to the left, above and to the right: thin streaks along the bevels,
                # brightest near the top of the bar
                nxz, nyz = torch.sqrt(nx * nx + nz * nz) + 1e-6, torch.sqrt(ny * ny + nz * nz) + 1e-6
                fall = 0.45 + 0.55 * torch.exp(-(self.rows - yt).clamp(min=-16) / 80)   # > -3 inside a bar
                spec = spec + (((nx * -0.38 + nz * 0.925) / nxz).clamp(min=0) ** 140 * 0.45
                               + ((nx * 0.30 + nz * 0.954) / nxz).clamp(min=0) ** 140 * 0.10) * fall \
                    + ((ny * -0.45 + nz * 0.893) / nyz).clamp(min=0) ** 140 * 0.45
                # the line along the keyboard lights the lower and side bevels of the bars near it
                h2 = (ny * 0.447 + nz * 0.894).clamp(min=0)
                below = line_near * ((ny * 0.8 + nz * 0.6).clamp(min=0) * 0.25 + h2 ** 24 * 1.1)[None]
                # Fresnel: the edges mirror their surroundings, the middle shows the glass and what is behind it
                fr = 0.05 + 0.95 * (1 - nz) ** 4
                rx, ry = 2 * nz * nx, 2 * nz * ny
                refl = sample_px(envs, X + rx * 90, Y + ry * 90)
                refr = sample_px(envh, X - nx * 22, Y - ny * 22)
                sky = 0.10 + 0.22 * (-ry).clamp(min=0)
                bright = (0.80 + 0.30 * vv) * (1 + 0.30 * pl)
                body = c * (bright * (0.20 + 0.22 * nz + 1.0 * caustic))[None] + (0.35 * bright * caustic ** 2)[None]
                body = body + c * refr * 0.9
                glow = pl * torch.exp(-(yb - self.rows).clamp(min=0) / 70)        # lit from the key it is played on
                body = body + c * (0.9 * glow)[None] + (0.25 * glow)[None]
                col = body * (1 - fr)[None] + (refl * 1.1 + sky[None] * (0.6 * c + 0.4)) * fr[None] \
                    + spec[None] + below * (0.5 + 0.5 * c) + c * (torch.exp(-(d + 0.8).abs() / 0.9) * 0.35)[None]
                al = (a * p["alpha"] * (0.80 + 0.20 * (1 - nz)))[None]
                on = al > 0                                                 # not "* 0": that lets a NaN through
                rgb = torch.where(on, rgb * (1 - al) + col * al, rgb)
                emit = torch.where(on, emit * (1 - al) + (col * (0.42 + 0.30 * pl[None]) + spec[None] * 0.6) * al, emit)
        return rgb, emit

    def keys(self, t, f):
        """the keyboard (3, WH, W), its emission, and the line's light per x (3, W)"""
        kcol = torch.zeros(88, 3, device=DEV)
        ka = torch.zeros(88, device=DEV)
        for p in reversed(self.parts):                                       # front first
            idx, ok = self.window(p, f, "vis")
            on = ok & (p["e"][idx] > t) & (p["s"][idx] <= t)
            amp = (0.72 + 0.28 * p["v"][idx]) * (0.75 if p["layer"] <= 1 else 1.0) * on
            pk = torch.zeros(89, device=DEV).scatter_reduce(0, torch.where(on, p["k"][idx], 88), amp, "amax")[:88]
            take = (ka == 0) & (pk > 0)
            kcol = torch.where(take[:, None], p["rgb"][None, :], kcol)
            ka = torch.where(take, pk, ka)
        a = ka[self.kid]
        base = self.kshade[None].expand(3, WH, W)
        lit = kcol[self.kid].permute(2, 0, 1) * (0.55 + 0.6 * self.kshade[None])
        kb = base * (1 - a[None]) + lit * a[None]
        emit = kcol[self.kid].permute(2, 0, 1) * a[None] * 0.45
        # the line along the top of the keyboard
        g = self.glow88 * ka[:, None]
        line = LINE_RGB + 1.3 * (kcol.T @ g) + 0.6 * g.sum(0)[None]
        return kb, emit, line

    def strikes(self, t, f, dt):
        """the sparks and jets for this frame: strikes (notes starting) and notes still held"""
        xs, hws, ns, cols, brs, jets = [], [], [], [], [], []
        for p in self.parts:
            idx, ok = self.window(p, f, "hit")
            s, e = p["s"][idx], p["e"][idx]
            age = (t - s).float()
            new = age < dt
            stream = age < 0.25
            held = (~stream) & (e > t)
            k, vel = p["k"][idx], p["v"][idx]
            amt = p["sparks"]
            total = amt * (110 + 480 * vel ** 2)
            rate = 0.65 * total * dt / 0.25 * stream + amt * 120 * dt * torch.exp(-(age - 0.25).clamp(min=0) / 0.6) * held
            n = ((0.35 * total).round() * new + torch.floor(rate + torch.rand(len(idx), device=DEV))) * ok
            xs.append(CX[k]); hws.append(HALF_W[k]); ns.append(n)
            cols.append(p["rgb"].expand(len(idx), 3)); brs.append(vel * 0.6 + 0.4)
            jm = ((age < 0.3) | held) & ok
            strength = vel * torch.where(age < 0.3, 1 - age / 0.3 * 0.6, torch.full_like(age, 0.25)) \
                * min(1.0, amt * 1.6 + 0.2) * jm
            jets.append(torch.cat([CX[k][:, None], strength[:, None], p["rgb"].expand(len(idx), 3)], 1))
        return (torch.cat(xs), torch.cat(hws), torch.cat(ns), torch.cat(cols), torch.cat(brs)), torch.cat(jets)

    # --------------------------------------------------------------------------------------------
    def advance(self, f, dt):
        t = f / FPS
        em, jets = self.strikes(t, f, dt)
        self.fluid.step(jets, dt, t)
        self.sparks.emit(*em, t, dt)
        self.sparks.update(self.fluid, t, dt)

    def frame(self, f, dt) -> torch.Tensor:
        t = f / FPS
        kb, kemit, line = self.keys(t, f)
        light = torch.zeros(3, H, W, device=DEV)
        self.sparks.splat(light, t, dt)
        light = blur(light, 0.6) * 1.6
        smoke = F.interpolate(self.fluid.smoke[None], size=(H, W), mode="bilinear", align_corners=False)[0]
        light += smoke.clamp(max=1.5) * 0.16
        light[:, KT - 3:KT + 2] += line[:, None, :] * LINE_ROWS
        # what the glass mirrors and shows through: the light, the keys, and the bars as they were a frame ago
        src = light.clone()
        src[:, :KT] += self.prev
        src[:, KT:] += kb * 0.25 + kemit
        e2 = F.avg_pool2d(src[None], 2)[0]
        envh = blur(e2, 1.5)
        envs = blur(F.avg_pool2d(e2[None], 2)[0], 4.0)
        nrgb, nemit = self.notes(t, f, envs, envh, line)
        self.prev = nemit
        img = torch.zeros(3, H, W, device=DEV)
        img[:, :KT] = nrgb
        img[:, KT:] = kb
        img += 2 * light                                    # the sparks, the smoke, the line
        # the keys are glossy: the bars and sparks just above them show in their tops, fading fast
        yk = torch.arange(self.rb, device=DEV)
        mirror = blur(img[:, (KT - 4 - yk * 1.3).long()], 1.2)
        img[:, KT:KT + self.rb] += mirror * self.gloss[None]
        emit = light.clone()
        emit[:, :KT] += nemit
        emit[:, KT:] += kemit
        # bloom: three widths
        e2 = F.avg_pool2d(emit[None], 2)[0]
        b1 = blur(e2, 3.0)
        e4 = F.avg_pool2d(e2[None], 2)[0]
        b2 = blur(e4, 4.0)
        e8 = F.avg_pool2d(e4[None], 2)[0]
        b3 = blur(e8, 6.0)
        up = lambda b: F.interpolate(b[None], size=(H, W), mode="bilinear", align_corners=False)[0]
        img += 0.55 * up(b1) + 0.45 * up(b2) + 0.40 * up(b3)
        self.guard.check(f, nrgb, nemit, light, img, self.fluid.v, self.fluid.heat, self.fluid.smoke,
                         self.sparks.pos, self.sparks.vel)
        # a soft shoulder instead of clipping, then the fades
        k = 0.82
        img = torch.where(img < k, img, k + (1 - k) * torch.tanh((img - k) / (1 - k)))
        g = 1.0
        if t < 0.5:
            g = t / 0.5
        if self.fade and t > self.fade[0]:
            g = max(0.0, 1 - (t - self.fade[0]) / (self.fade[1] - self.fade[0])) ** 1.5
        return (img.clamp(0, 1) * g * 255 + 0.5).to(torch.uint8).permute(1, 2, 0).contiguous()


def ffmpeg_exe() -> str:
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        return "ffmpeg"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("notes")
    ap.add_argument("out")
    ap.add_argument("--audio")
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--dur", type=float)
    ap.add_argument("--still", type=float, nargs="*")
    ap.add_argument("--crf", type=int, default=16)
    ap.add_argument("--warm", type=float, default=4.0)
    a = ap.parse_args()
    spec = json.loads(open(a.notes).read())
    sc = Scene(spec)
    dt = 1.0 / FPS
    if a.still:
        from PIL import Image
        todo = sorted(a.still)
        f = int(round(max(0.0, todo[0] - a.warm) * FPS))
        while todo:
            t = f / FPS
            sc.advance(f, dt)
            if t >= todo[0] - 1e-9:
                out = f"{a.out.rsplit('.', 1)[0]}_{todo[0]:g}s.png"
                Image.fromarray(sc.frame(f, dt).cpu().numpy()).save(out)
                print("wrote", out, "sparks", sc.sparks.count(t), flush=True)
                todo.pop(0)
            f += 1
        bad = sc.guard.report()
        if bad:
            sys.exit(bad)
        return
    length = spec["length"] if a.dur is None else min(spec["length"], a.start + a.dur)
    f0, f1 = int(round(a.start * FPS)), int(math.ceil(length * FPS))
    cmd = [ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
           "-r", str(FPS), "-i", "-"]
    if a.audio:
        cmd += ["-ss", f"{a.start:.4f}", "-t", f"{(f1 - f0) / FPS:.4f}", "-i", a.audio, "-c:a", "aac", "-b:a", "320k",
                "-map", "0:v", "-map", "1:a"]
    cmd += ["-c:v", "libx264", "-preset", "slow", "-crf", str(a.crf), "-pix_fmt", "yuv420p", "-threads", "48",
            "-movflags", "+faststart", a.out]
    ff = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    # two pinned buffers: a frame is copied off the GPU while the next one is being drawn
    bufs = [torch.empty((H, W, 3), dtype=torch.uint8, pin_memory=DEV.type == "cuda") for _ in range(2)]
    pending = None
    f = int(round(max(0.0, a.start - a.warm) * FPS))
    t0 = time.time()
    while f < f1:
        sc.advance(f, dt)
        if f >= f0:
            buf = bufs[f % 2]
            buf.copy_(sc.frame(f, dt), non_blocking=True)
            ev = torch.cuda.Event() if DEV.type == "cuda" else None
            if ev:
                ev.record()
            if pending:
                if pending[1]:
                    pending[1].synchronize()
                ff.stdin.write(pending[0].numpy().tobytes())
            pending = (buf, ev)
            if (f - f0) % (FPS * 10) == 0:
                el = time.time() - t0
                print(f"  {f / FPS:7.2f} s  {sc.sparks.count(f / FPS):7d} sparks  "
                      f"{el / max(1, f - f0 + 1) * 1000:5.1f} ms/frame", flush=True)
                bad = sc.guard.report()
                if bad:                                   # stop, and leave the video unfinished
                    ff.kill()
                    ff.wait()
                    try:
                        ff.stdin.close()
                    except BrokenPipeError:
                        pass
                    sys.exit(f"stopped at {f / FPS:.2f} s, {a.out} unfinished: {bad}")
        f += 1
    if pending:
        if pending[1]:
            pending[1].synchronize()
        ff.stdin.write(pending[0].numpy().tobytes())
    ff.stdin.close()
    ff.wait()
    print("wrote", a.out, f"in {time.time() - t0:.0f} s")
    bad = sc.guard.report()
    if bad:
        sys.exit(f"{a.out} is wrong: {bad}")


if __name__ == "__main__":
    main()
