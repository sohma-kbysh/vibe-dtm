#!/usr/bin/env python3
"""
fallingnotes_fluid.py -- a falling-notes video with calm, softly lit bars and coloured smoke that rises from
the struck keys of a ray-traced keyboard (keyboard3d.py), drawn on a CUDA GPU.

  notes     straight bars with rounded corners, like frosted glass lit from inside: a soft fall of light
            towards the edges and the tail, a fine grain, no gloss.  A sounding bar warms up from its foot.
  smoke     "stable fluids" at half resolution, free-slip walls (the field is mirrored, so that the FFT makes it
            exactly divergence-free and nothing flows through the keyboard); the dye is carried at full
            resolution with bicubic sampling, so that it draws out into threads and veils.  It is what makes the
            air rise.  Part of it passes in front of the bars.
  light     linear, with bloom, a film-like curve and gamma at the very end.

    python fallingnotes_fluid.py NOTES.json OUT.mp4 [--audio WAV] [--start S] [--dur D] [--still T ...]

NOTES.json is that of fallingnotes_gpu.py; also "captions": [{"t0", "t1", "fade", "color", "x", "y", "w", "h",
"mask": base64 of the zlib-compressed w x h opacity bytes}]; with "zoom": z the mask has w z x h z.  Stills are written as one .npz (keys: seconds).

ZOOM=2 in the environment draws 3840 x 2160 (for the look of fallingnotes_bright.py): all lengths stay in units of the
1920 x 1080 picture, and each unit gets ZOOM x ZOOM pixels; the flow is computed as before, the smoke it carries is finer.
"""
from __future__ import annotations

import argparse
import base64
import json
import math
import os
import sys
import time
import zlib

import numpy as np
import torch
import torch.nn.functional as F

import fallingnotes_gpu as base
from fallingnotes_gpu import DEV, FPS, H, HI, HALF_W, CX, IS_BLACK, KT, LO, SPEED, W, WW, blur

TOP = 960 - KT                                    # the air reaches this far above the picture
AH = KT + TOP                                     # height of the air, px
CELL = 2
SH, SW = AH // CELL, W // CELL
Z = int(os.environ.get("ZOOM", 1))                # pixels a unit
RADIUS = 6.5                                      # of the bars' corners, px


def lin(c):
    return [v ** 2.2 for v in c]


class Noise:
    """a tileable field of soft noise, 4 channels, mean 0 and deviation 1"""

    def __init__(self, n=512, power=1.7, top=60.0, seed=3):
        g = torch.Generator(device="cpu").manual_seed(seed)
        k = torch.sqrt(torch.fft.fftfreq(n)[:, None] ** 2 + torch.fft.rfftfreq(n)[None] ** 2) * n
        amp = torch.where(k > 0.5, 1 / k.clamp(min=1) ** power, torch.zeros_like(k)) * torch.exp(-(k / top) ** 2)
        x = torch.fft.irfft2(torch.fft.rfft2(torch.randn(4, n, n, generator=g)) * amp, s=(n, n))
        x = x / x.std(dim=(1, 2), keepdim=True)
        self.n = n
        self.x = F.pad(x[None], (0, 1, 0, 1), mode="circular").to(DEV)

    def __call__(self, u, v):
        """at u, v (tiles); -> (4, *shape)"""
        u, v = torch.broadcast_tensors(u, v)
        g = torch.stack([torch.remainder(u, 1.0), torch.remainder(v, 1.0)], -1) * 2 - 1
        return F.grid_sample(self.x, g[None], mode="bilinear", padding_mode="border", align_corners=True)[0]


class Air:
    """velocity (px/s, y down) at half resolution and dye (linear rgb) at full resolution, from TOP px above the picture
    down to the keyboard"""

    def __init__(self):
        self.v = torch.zeros(2, SH, SW, device=DEV)
        self.dye = torch.zeros(3, AH * Z, W * Z, device=DEV)
        self.gx, self.gy = self.grid(SH, SW)
        self.fx, self.fy = self.grid(AH * Z, W * Z)
        kx = 2 * math.pi * torch.fft.rfftfreq(SW, device=DEV)[None, :]
        ky = 2 * math.pi * torch.fft.fftfreq(2 * SH, device=DEV)[:, None]
        self.kx, self.ky = kx, ky
        k2 = kx * kx + ky * ky
        self.ik2 = torch.where(k2 > 0, 1 / k2.clamp(min=1e-12), torch.zeros_like(k2))
        self.keep = torch.exp(-22.0 * k2 / FPS)                               # a little thick: silk, not froth
        x = torch.arange(SW, device=DEV) * CELL + 0.5 * CELL
        y = torch.arange(SH, device=DEV) * CELL + 0.5 * CELL
        self.px, self.py = x, y
        self.sponge = (y / 90).clamp(0, 1)[:, None] * 0.04 + 0.96
        self.jet = torch.exp(-((x[None] - CX[:, None]) / (0.62 * WW)) ** 2)    # (88, SW)
        self.rise = torch.exp(-((AH - y) / 46) ** 2)[:, None]
        fx = (torch.arange(W * Z, device=DEV) + 0.5) / Z
        fy = (torch.arange(AH * Z, device=DEV) + 0.5) / Z
        self.src = torch.exp(-((fx[None] - CX[:, None]) / (0.46 * WW)) ** 2)   # (88, W)
        self.low = torch.exp(-((AH - 12 - fy) / 11) ** 2)[None, :, None]

    @staticmethod
    def grid(h, w):
        y, x = torch.meshgrid((torch.arange(h, device=DEV) + 0.5) / h * 2 - 1, (torch.arange(w, device=DEV) + 0.5) / w * 2 - 1,
                              indexing="ij")
        return x, y

    @staticmethod
    def at(f, x, y, mode="bilinear"):
        return F.grid_sample(f[None], torch.stack([x, y], -1)[None], mode=mode, padding_mode="border", align_corners=False)[0]

    def back(self, x, y, dt):
        """where the air at x, y was dt ago (midpoint rule)"""
        sx, sy = 2 / W, 2 / AH
        a = self.at(self.v, x, y)
        b = self.at(self.v, x - 0.5 * dt * a[0] * sx, y - 0.5 * dt * a[1] * sy)
        return x - dt * b[0] * sx, y - dt * b[1] * sy

    def project(self):
        """the part of the flow without divergence; mirrored at the keyboard and at the top"""
        u = torch.cat([self.v[0], self.v[0].flip(0)])
        w = torch.cat([self.v[1], -self.v[1].flip(0)])
        a, b = torch.fft.rfft2(u), torch.fft.rfft2(w)
        d = (self.kx * a + self.ky * b) * self.ik2
        out = torch.fft.irfft2(torch.stack([(a - self.kx * d) * self.keep, (b - self.ky * d) * self.keep]), s=u.shape)
        self.v = out[:, :SH].contiguous()

    def step(self, tt, dt, push, tint, body, wave):
        """push (88,): how hard each key blows; tint (88, 3): its colour; body (SH, SW): where the notes are"""
        t = tt.float()
        sway = 0.35 * torch.sin(t * 5.1 + torch.arange(88, device=DEV) * 2.3) + 0.2 * torch.sin(t * 11.7 + torch.arange(88, device=DEV) * 1.1)
        up = (push @ self.jet)[None] * self.rise
        self.v[1] -= up * 5000 * dt
        self.v[0] += ((push * sway) @ self.jet)[None] * self.rise * 5000 * dt
        small = F.avg_pool2d(self.dye.mean(0)[None, None], CELL * Z)[0, 0]
        self.v[1] -= 1050 * dt * small.clamp(max=1.0)
        # a slow stir
        n = wave(self.px[None].expand(SH, SW) / 1500 + 0.02 * t, (self.py[:, None].expand(SH, SW) + 60 * t) / 1500)
        self.v[0] += dt * 95 * n[0]
        self.v[1] += dt * 60 * n[1]
        # the falling notes take a little air with them
        self.v[1] += (1 - math.exp(-dt * 0.35)) * body * (0.5 * SPEED - self.v[1])
        self.v[0] *= 1 - (1 - math.exp(-dt * 0.35)) * body
        # keep the curls
        dx = lambda f: (torch.roll(f, -1, 1) - torch.roll(f, 1, 1)) / (2 * CELL)
        dy = lambda f: (torch.cat([f[1:], f[-1:]]) - torch.cat([f[:1], f[:-1]])) / (2 * CELL)
        curl = dx(self.v[1]) - dy(self.v[0])
        a = curl.abs()
        nx, ny = dx(a), dy(a)
        m = torch.sqrt(nx * nx + ny * ny) + 1e-4
        self.v[0] += dt * 2 * CELL * (ny / m) * curl
        self.v[1] -= dt * 2 * CELL * (nx / m) * curl
        bx, by = self.back(self.gx, self.gy, dt)
        self.v = self.at(self.v, bx, by, "bicubic") * self.sponge * math.exp(-dt * 0.25)
        self.project()
        bx, by = self.back(self.fx, self.fy, dt)
        # bicubic alone sharpens a little every frame and draws rings; a third of bilinear holds it
        self.dye = (0.64 * self.at(self.dye, bx, by, "bicubic") + 0.36 * self.at(self.dye, bx, by)).clamp(min=0) * math.exp(-dt / 2.8)
        grain = 0.75 + 0.25 * torch.sin(self.fx[0] * 960 / 5.3 + 9 * t) * torch.sin(self.fx[0] * 960 / 3.1 - 13 * t)
        self.dye += torch.einsum("k,kc,kx->cx", push, tint, self.src)[:, None, :] * grain[None, None] * self.low * dt * 40


class Flow:
    """the air as fallingnotes_gpu's sparks want it: cells of four pixels, from the top of the picture"""

    def __init__(self, air):
        self.air, self.v = air, None

    def sample(self, _, x, y):
        c = base.CELL
        return Air.at(self.air.v, (x * c / W * 2 - 1)[None], ((y * c + TOP) / AH * 2 - 1)[None])[:, 0] / c


class FlatKeys:
    """a plain keyboard, for when keyboard3d.py is not there"""

    def __init__(self):
        sc = base.Scene.__new__(base.Scene)
        sc.statics()
        self.kid, self.shade = sc.kid, sc.kshade

    def render(self, press, glow, screen):
        b = (self.shade ** 2.2)[None] * 0.5
        return b * (1 - 0.7 * press[self.kid][None]) + glow[self.kid].permute(2, 0, 1) * 0.5


class Scene:
    def __init__(self, spec):
        torch.manual_seed(11)                                        # the same sparks every time
        self.fade = spec.get("fade")
        rows = []
        for p in spec["parts"]:
            c = lin(p["color"])
            rows += [(s, e, k - LO, v / 127, *c, p.get("sparks", 0.5)) for s, e, k, v in p["notes"] if LO <= k <= HI]
        a = np.array(sorted(rows), dtype=np.float64)
        st, longest = a[:, 0], float((a[:, 1] - a[:, 0]).max())
        self.lo, self.hi = -(longest + 0.5), KT / SPEED + 0.05
        self.size = int((np.searchsorted(st, st + self.hi - self.lo) - np.arange(len(st))).max()) + 2
        self.n = len(a)
        self.s, self.e = [torch.tensor(a[:, i], device=DEV) for i in (0, 1)]
        self.k = torch.tensor(a[:, 2], device=DEV, dtype=torch.long)
        self.vel, self.lively = [torch.tensor(a[:, i], device=DEV, dtype=torch.float32) for i in (3, 7)]
        self.rgb = torch.tensor(a[:, 4:7], device=DEV, dtype=torch.float32)
        self.captions = []
        for c in spec.get("captions", []):
            z = c.get("zoom", 1)
            m = np.frombuffer(zlib.decompress(base64.b64decode(c["mask"])), np.uint8).reshape(1, c["h"] * z, c["w"] * z)
            m = torch.tensor(m / 255, device=DEV, dtype=torch.float32)
            if z != Z:
                m = F.interpolate(m[None], size=(c["h"] * Z, c["w"] * Z), mode="area" if z > Z else "bilinear")[0]
            self.captions.append((c, m,
                                  torch.tensor(c["color"], device=DEV, dtype=torch.float32)[:, None, None]))
        self.noise, self.air = Noise(512, 1.2, 90.0), Air()
        self.flow, self.sparks = Flow(self.air), base.Sparks()
        base.FAST = base.triton is not None and DEV.type == "cuda"
        self.wave = Noise(256, 1.0, 5.0, seed=9)
        try:
            from keyboard3d import Keyboard
            self.board = Keyboard(DEV, zoom=Z)
        except ImportError:
            self.board = FlatKeys()
        self.press = torch.zeros(88, device=DEV)
        self.glow = torch.zeros(88, 3, device=DEV)
        x = (torch.arange(W * Z, device=DEV) + 0.5) / Z
        dist = (x[None] - CX[:, None]).abs()
        self.lanes = []
        for black in (False, True):                                  # the white and the black key nearest to each column
            lane = torch.where((IS_BLACK == black)[:, None], dist, torch.full_like(dist, 1e6)).argmin(0)
            self.lanes.append((lane, dist.gather(0, lane[None])[0]))
        self.x, self.y = x, (torch.arange(KT * Z, device=DEV) + 0.5) / Z
        self.X, self.Y = x[None].expand(KT * Z, W * Z), self.y[:, None].expand(KT * Z, W * Z)
        self.body = torch.zeros(SH, SW, device=DEV)
        self.shine = torch.zeros(3, W * Z, device=DEV)                 # the light along the back of the keys
        self.near = torch.exp(-((x[None] - CX[:, None]) / (0.8 * WW)) ** 2)
        vign = 1 - 0.55 * ((x[None] - W / 2) / (W / 2)) ** 2 * 0.8
        self.back = torch.tensor([0.0016, 0.0024, 0.0052], device=DEV)[:, None, None] * vign[None] * \
            (0.35 + 0.95 * (self.y / KT)[None, :, None] ** 2)
        g = torch.Generator(device="cpu").manual_seed(5)
        self.dither = ((torch.rand(H * Z, W * Z, generator=g) + torch.rand(H * Z, W * Z, generator=g) - 1) * 1.0).to(DEV)
        self.guard = base.Guard()
        self.guard.NAMES = ("the frame", "velocity", "dye")
        self.guard.frames = torch.zeros(3, dtype=torch.long, device=DEV)
        self.guard.first = torch.full((3,), -1.0, dtype=torch.float64, device=DEV)

    # --------------------------------------------------------------------------------------------
    def window(self, tt):
        i = torch.searchsorted(self.s, tt + self.lo) + torch.arange(self.size, device=DEV)
        ok = i < self.n
        i = i.clamp(max=self.n - 1)
        return i, ok & (self.s[i] < tt + self.hi) & (self.e[i] > tt - 0.4)

    def advance(self, f, dt):
        """the state of the air, the sparks and the keys at frame f"""
        tt = torch.tensor(f / FPS, dtype=torch.float64, device=DEV)
        i, ok = self.window(tt)
        age, left = (tt - self.s[i]).float(), (self.e[i] - tt).float()
        on = ok & (age >= 0) & (left > 0)
        k, vel, lively = self.k[i], self.vel[i], self.lively[i]
        z = torch.zeros(88, device=DEV)
        loud = 0.25 + 0.75 * vel ** 1.5

        def per_key(x):
            return z.scatter_reduce(0, k, x, "amax")

        hold = per_key(loud * on * (0.35 + 0.65 * torch.exp(-age.clamp(0, 9) / 0.6)))
        push = per_key(loud * (0.55 + 0.6 * lively) * on * (1.0 * torch.exp(-age.clamp(0, 9) / 0.16) + 0.30 * torch.exp(-age.clamp(0, 9) / 1.6)))
        w = (on * (1 + vel)).float()
        tint = torch.zeros(88, 3, device=DEV).index_add(0, k, self.rgb[i] * w[:, None]) / z.index_add(0, k, w).clamp(min=1e-6)[:, None]
        # a key goes down within about 40 ms, from just before the sound, and up within 80
        want = per_key((ok & (age > -0.02) & (left > 0.02)).float())
        self.press = self.press + (want - self.press) * torch.where(want > self.press, 0.42, 0.24)
        self.glow = torch.maximum(tint * hold[:, None], self.glow * math.exp(-dt / 0.09))
        # fine sparks: a puff at the strike, a trickle while the note is held
        many = lively * (90 + 420 * vel ** 2)
        rate = many * (0.30 * (age < dt) + 0.70 * dt / 0.25 * (age < 0.25)) + 70 * lively * dt * torch.exp(-(age - 0.25).clamp(min=0) / 0.8) * (age >= 0.25)
        self.sparks.emit(CX[k], HALF_W[k], torch.floor((rate + torch.rand(self.size, device=DEV)) * on), self.rgb[i] ** 1.7, 0.4 + 0.6 * vel, f / FPS, dt)
        self.sparks.update(self.flow, tt, dt)
        self.air.step(tt, dt, push, tint, self.body, self.wave)
        self.shine = blur(self.shine[:, None], 3.0 * Z)[:, 0] * math.exp(-dt / 0.25) + torch.einsum("k,kc,kx->cx", hold, tint, self.near) * dt * 7

    def bars(self, tt):
        """over the notes area: cover, distance inside the edge (px), distance below the tail (px), light, colour"""
        i, ok = self.window(tt)
        s, e = (self.s[i] - tt).float(), (self.e[i] - tt).float()
        ybot, ytop = KT - s * SPEED, KT - e * SPEED + 1.5
        ytop = torch.minimum(ytop, ybot - 12)
        y, k, vel = self.y[None], self.k[i], self.vel[i]
        below, above = ybot[:, None] - y, y - ytop[:, None]
        inside = torch.where(ok[:, None], torch.minimum(below, above), torch.full_like(below, -99.0))
        # per key and row, the bar that is there: the one the row is deepest in
        edge = torch.full((88, KT), -99.0, device=DEV).scatter_reduce(0, k[:, None].expand_as(inside), inside, "amax")
        mine = ((inside >= edge[k] - 1e-3) & (inside > -2)).float()
        tot = torch.zeros(88, KT, device=DEV).index_add(0, k, mine).clamp(min=1)[..., None]
        sounding = ((s <= 0) & (e > 0)).float()[:, None]
        light = (0.62 + 0.38 * vel)[:, None] * (1 + sounding * (0.35 + 1.25 * torch.exp(-(KT - y) / 170)))
        what = torch.stack([above, light, *(self.rgb[i][:, c, None].expand(-1, KT) for c in range(3))], -1) * mine[..., None]
        what = torch.zeros(88, KT, 5, device=DEV).index_add(0, k, what) / tot
        out = torch.zeros(7, KT, W, device=DEV)
        for lane, d in self.lanes:                                   # white keys, then the black ones over them
            ex, ey = (HALF_W[lane] - d)[None], edge[lane].T
            cx, cy = (RADIUS - ex).clamp(min=0), (RADIUS - ey).clamp(min=0)
            dist = torch.where((ex < RADIUS) & (ey < RADIUS), RADIUS - torch.sqrt(cx * cx + cy * cy), torch.minimum(ex.expand_as(ey), ey))
            a = (dist + 0.5).clamp(0, 1)[None]
            out = out * (1 - a) + a * torch.cat([torch.ones_like(a), dist[None].clamp(min=0), what[lane].permute(2, 1, 0)])
        return out

    def frame(self, f, dt):
        tt = torch.tensor(f / FPS, dtype=torch.float64, device=DEV)
        t = tt.float()
        X, Y = self.X, self.Y
        s = Y - SPEED * t
        b = self.bars(tt)
        alpha, inv = b[0], 1 / b[0].clamp(min=1e-3)
        dist, above, light, col = b[1] * inv, b[2] * inv, b[3] * inv, b[4:7] * inv[None]
        self.body = F.avg_pool2d(F.pad(alpha[None, None], (0, 0, TOP, 0)), CELL)[0, 0]
        shade = F.interpolate(alpha[None, None], size=(KT // 4, W // 4), mode="area")[0]
        shade = F.interpolate(blur(shade, 4.0)[None], size=(KT, W), mode="bilinear", align_corners=False)[0]
        veil = self.smoke()
        behind = self.back + veil * (1 - 0.45 * shade.clamp(0, 1))
        # frosted glass, lit from inside: the light gathers in the middle and thins out towards the edges and the tail
        grain = self.noise(X / 330 + 0.5, s / 330)
        broad = self.wave(X / 2400, s / 1900)
        round_ = 1 - torch.exp(-dist / 4.5)
        body = (0.55 + 0.45 * round_) * (0.60 + 0.40 * (above / 300).clamp(0, 1) ** 0.7) * (1 + 0.035 * grain[0] + 0.07 * broad[0])
        lip = torch.exp(-((dist - 1.2) / 1.6) ** 2) * (0.4 + 0.6 * (above / 200).clamp(0, 1))
        top = col.amax(0, keepdim=True)
        inner = ((0.86 * col + 0.05 * top) * body + (0.07 * col + 0.03 * top) * lip) * light * 0.92
        glass = 0.93 * alpha
        img = behind * (1 - glass) + inner * alpha
        front = 0.55 * torch.exp(-(KT - Y) / 210)                                      # some of the smoke is on this side
        img = img * (1 - front * veil.amax(0).clamp(0, 0.6)) + veil * alpha * front
        glints = torch.zeros(3, H, W, device=DEV)
        self.sparks.splat(glints, f / FPS, dt)
        glints = 0.35 * glints[:, :KT] + 0.9 * blur(glints[:, :KT], 1.2)                    # soft embers, not dust
        img = img + 0.6 * glints
        # the light along the back of the keys
        gap = KT - Y
        img = img + self.shine[:, None] * (0.85 * torch.exp(-gap / 3.0) + 0.16 * torch.exp(-gap / 26))[None] \
            + torch.tensor([0.050, 0.056, 0.070], device=DEV)[:, None, None] * torch.exp(-gap / 2.2)[None]
        glow_src = alpha * inner * 0.7 + veil * 0.5 + glints * 0.6
        # the keys
        screen = img
        kb = self.board.render(self.press, self.glow, screen)
        full = torch.cat([img, kb], 1)
        emit = torch.cat([glow_src, 0.25 * (kb - 0.5).clamp(min=0)], 1)
        e2 = F.avg_pool2d(emit[None], 2)[0]
        b1 = blur(e2, 3.0)
        e4 = F.avg_pool2d(e2[None], 2)[0]
        b2 = blur(e4, 5.0)
        e8 = F.avg_pool2d(e4[None], 2)[0]
        b3 = blur(e8, 10.0)
        up = lambda b: F.interpolate(b[None], size=(H, W), mode="bilinear", align_corners=False)[0]
        full = full + 0.16 * up(b1) + 0.13 * up(b2) + 0.16 * up(b3)
        ok = torch.isfinite(full).all()
        full = full * 1.15
        full = (full * (2.51 * full + 0.03)) / (full * (2.43 * full + 0.59) + 0.14)
        full = full.clamp(0, 1) ** (1 / 2.2)
        sec = f / FPS
        for cap, mask, rgb in self.captions:
            g = min(1.0, (sec - cap["t0"]) / cap["fade"], (cap["t1"] - sec) / cap["fade"])
            if g > 0:
                ys, xs = slice(cap["y"], cap["y"] + cap["h"]), slice(cap["x"], cap["x"] + cap["w"])
                full[:, ys, xs] += (rgb - full[:, ys, xs]) * mask * (g * g * (3 - 2 * g))
        gain = min(1.0, sec / 0.8)
        if self.fade and sec > self.fade[0]:
            gain = max(0.0, 1 - (sec - self.fade[0]) / (self.fade[1] - self.fade[0])) ** 1.5
        self.guard.check(tt, ok, self.air.v, self.air.dye)
        return (full * gain * 255 + 0.5 + self.dither[None] * (gain > 0)).clamp(0, 255).to(torch.uint8).permute(1, 2, 0).contiguous()

    def embers(self, sec, dt):
        """the light of the sparks: (3, H Z, W Z)"""
        out, sp = torch.zeros(3, H * Z, W * Z, device=DEV), self.sparks
        if Z == 1:
            sp.splat(out, sec, dt)
        elif base.FAST:                                              # as many times more steps, and the same light on an area
            base._splat_kernel[(base.triton.cdiv(sp.cap, 256),)](
                out, (sp.pos + 0.5) * Z - 0.5, sp.vel * Z, sp.born, sp.life, sp.bright, sp.phase, sp.col, float(np.float32(sec)),
                float(np.float32(dt)), sp.cap, H=H * Z, W=W * Z, SUB=5 * Z, BLOCK=256)
            out *= Z * Z
        else:
            small = torch.zeros(3, H, W, device=DEV)
            sp.splat(small, sec, dt)
            out = F.interpolate(small[None], scale_factor=Z, mode="bilinear", align_corners=False)[0]
        return out

    def smoke(self):
        """the dye as lit, folded veils"""
        d = self.air.dye[:, TOP * Z:]
        rho = d.sum(0)
        a = 1 - torch.exp(-1.6 * rho)
        soft = blur(a[None], 2.4 * Z)[0]
        gx = (torch.roll(soft, -1, 1) - torch.roll(soft, 1, 1)) * 6 * Z
        gy = (torch.cat([soft[1:], soft[-1:]]) - torch.cat([soft[:1], soft[:-1]])) * 6 * Z
        inv = 1 / torch.sqrt(1 + gx * gx + gy * gy)
        lit = ((0.5 * gx + 0.45 * gy + 0.74) * inv).clamp(min=0)
        sheen = ((0.27 * gx + 0.24 * gy + 0.93) * inv).clamp(0, 1) ** 24 * a
        hue = d / rho.clamp(min=1e-4)
        haze = blur(F.interpolate((hue * a)[None], size=(KT // 4, W // 4), mode="area")[0], 5.0)     # thin smoke around the thick
        haze = F.interpolate(haze[None], size=(KT * Z, W * Z), mode="bicubic", align_corners=False)[0].clamp(min=0)
        near = (0.42 + 0.58 * torch.exp(-(KT - self.Y) / 260))[None]                     # brightest where it rises
        return near * (0.20 * haze + hue * (a * (0.07 + 0.52 * lit ** 2))[None] + (0.5 * hue + 0.10) * (sheen * a * 0.14)[None])


def main(scene=Scene):
    ap = argparse.ArgumentParser()
    ap.add_argument("notes")
    ap.add_argument("out")
    ap.add_argument("--audio")
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--dur", type=float)
    ap.add_argument("--still", type=float, nargs="*")
    ap.add_argument("--crf", type=int, default=16)
    ap.add_argument("--warm", type=float, default=4.0)
    ap.add_argument("--encoders", type=int, default=1)
    ap.add_argument("--chunk", type=float, default=5.0)
    a = ap.parse_args()
    if Z != 1 and scene is Scene:
        sys.exit("ZOOM is for fallingnotes_bright.py")
    torch.set_grad_enabled(False)
    spec = json.load(open(a.notes))
    dt = 1 / FPS
    if a.still:
        out = {}
        for T in a.still:
            sc, f1, t0 = scene(spec), int(round(T * FPS)), time.time()
            f0 = max(0, f1 - int(a.warm * FPS))
            for f in range(f0, f1 + 1):
                sc.advance(f, dt)
                if f % 6 == 0 or f > f1 - 2:                 # (the notes' place, for the air)
                    im = sc.frame(f, dt)
            out[f"{T:g}"] = im.cpu().numpy()
            print(f"{T:g} s: {(time.time() - t0) / (f1 - f0 + 1) * 1000:.1f} ms a step; {sc.guard.report() or 'finite'}", flush=True)
        np.savez_compressed(a.out, **out)
        return
    sc = scene(spec)
    length = spec["length"] if a.dur is None else min(spec["length"], a.start + a.dur)
    f0, f1 = int(round(a.start * FPS)), int(math.ceil(length * FPS))
    base.W, base.H = W * Z, H * Z                                    # the size the encoder is told
    enc = base.Encoder(a.out, n=a.encoders, chunk=int(round(a.chunk * FPS)), crf=a.crf, audio=a.audio, start=a.start,
                       dur=(f1 - f0) / FPS, threads=max(4, (os.cpu_count() or 8) - 4))
    base.W, base.H = W, H
    bufs = [torch.empty((H * Z, W * Z, 3), dtype=torch.uint8, pin_memory=DEV.type == "cuda") for _ in range(2)]
    pending, t0 = None, time.time()
    for f in range(max(0, f0 - int(a.warm * FPS)), f1):
        sc.advance(f, dt)
        im = sc.frame(f, dt)
        if f < f0:
            continue
        buf = bufs[f % 2]
        buf.copy_(im, non_blocking=True)
        ev = torch.cuda.Event()
        ev.record()
        if pending:
            pending[1].synchronize()
            enc.write(pending[0].numpy().tobytes())
        pending = (buf, ev)
        if (f - f0) % (FPS * 10) == 0:
            print(f"  {f / FPS:7.2f} s  {(time.time() - t0) / (f - f0 + 1) * 1000:5.1f} ms/frame", flush=True)
            if bad := sc.guard.report():
                enc.abort()
                sys.exit(f"stopped at {f / FPS:.2f} s, no {a.out} written: {bad}")
    pending[1].synchronize()
    enc.write(pending[0].numpy().tobytes())
    enc.close()
    print("wrote", a.out, f"in {time.time() - t0:.0f} s")
    if bad := sc.guard.report():
        sys.exit(f"{a.out} is wrong: {bad}")


if __name__ == "__main__":
    main()
