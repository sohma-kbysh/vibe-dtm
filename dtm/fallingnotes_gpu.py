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
A guard counts NaN and inf in the frame and in the state carried to the next one, and stops the render
if there is any (one NaN in the bars' light once blacked out every frame after it).

On CUDA the glass shading and the sparks' splatting are hand-written Triton kernels and the rest is
fused by torch.compile: about 220 kernels and 2-3 ms of GPU time a frame, against 5,800 and 70 ms for
the plain PyTorch code (--no-compile), which draws the same picture.  The smoke and sparks are not the
same frame for frame: the fluid is chaotic and grows the last bit of rounding into a different swirl.

    python fallingnotes_gpu.py NOTES.json OUT.mp4 [--audio WAV] [--start S] [--dur D] [--still T ...]

NOTES.json: {"parts": [{"name", "color": [r, g, b], "layer", "alpha", "sparks",
             "notes": [[start s, end s, pitch, velocity], ...]}, ...], "fade": [t0, t1], "length": s}
"""
from __future__ import annotations

import argparse
import json
import math
import os
import queue
import shutil
import subprocess
import sys
import threading
import time

import numpy as np
import torch
import torch.nn.functional as F
import torch._inductor.config as inductor_config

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


def gauss_weights(sigma: float) -> list[float]:
    r = max(1, int(3 * sigma))
    k = [math.exp(-x * x / (2 * sigma * sigma)) for x in range(-r, r + 1)]
    return [v / sum(k) for v in k]


def blur(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """separable gaussian blur of (C, h, w), edges repeated: written as sums of shifted copies, which
    torch.compile fuses into one kernel a direction"""
    k = gauss_weights(sigma)
    r = (len(k) - 1) // 2
    h, w = x.shape[-2:]
    xp = F.pad(x[None], (r, r, 0, 0), mode="replicate")[0]
    y = k[0] * xp[..., 0:w]
    for i in range(1, len(k)):
        y = y + k[i] * xp[..., i:i + w]
    yp = F.pad(y[None], (0, 0, r, r), mode="replicate")[0]
    z = k[0] * yp[..., 0:h, :]
    for i in range(1, len(k)):
        z = z + k[i] * yp[..., i:i + h, :]
    return z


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
# Hand-written GPU kernels (Triton) for the two heaviest passes.  They compute exactly what notes_pass()
# and Sparks.splat() compute, but each pixel (or spark) does all its work once, in registers: the plain
# PyTorch code reads and writes a whole frame for every one of its ~5,000 small steps.
try:
    import triton
    import triton.language as tl
except ImportError:                                   # no Triton: the PyTorch code is used
    triton = None

if triton is not None:
    @triton.jit
    def _pw(x, n):
        """x ** n for x >= 0"""
        return tl.where(x > 0, tl.exp2(n * tl.log2(tl.maximum(x, 1e-30))), 0.0)

    @triton.jit
    def _sgn(x):
        return tl.where(x > 0, 1.0, tl.where(x < 0, -1.0, 0.0))

    assert (W, H) == (1920, 1080), "_bilinear below assumes a 1920 x 1080 picture"

    @triton.jit
    def _bilinear(ptr, HS: tl.constexpr, WS: tl.constexpr, x, y, m):
        """F.grid_sample (bilinear, zero padding, align_corners=False) of a (3, HS, WS) field that covers the
        whole picture, at pixel coordinates x, y of the picture"""
        gx = (x + 0.5) / 1920.0 * 2 - 1
        gy = (y + 0.5) / 1080.0 * 2 - 1
        ix = ((gx + 1) * WS - 1) / 2
        iy = ((gy + 1) * HS - 1) / 2
        x0f = tl.floor(ix)
        y0f = tl.floor(iy)
        ax = ix - x0f
        ay = iy - y0f
        x0 = x0f.to(tl.int32)
        y0 = y0f.to(tl.int32)
        x1 = x0 + 1
        y1 = y0 + 1
        vx0 = (x0 >= 0) & (x0 < WS)
        vx1 = (x1 >= 0) & (x1 < WS)
        vy0 = (y0 >= 0) & (y0 < HS)
        vy1 = (y1 >= 0) & (y1 < HS)
        w00 = (1 - ax) * (1 - ay)
        w10 = ax * (1 - ay)
        w01 = (1 - ax) * ay
        w11 = ax * ay
        m00, m10, m01, m11 = m & vx0 & vy0, m & vx1 & vy0, m & vx0 & vy1, m & vx1 & vy1
        o00, o10, o01, o11 = y0 * WS + x0, y0 * WS + x1, y1 * WS + x0, y1 * WS + x1
        CS: tl.constexpr = HS * WS
        r = (w00 * tl.load(ptr + o00, mask=m00, other=0.0) + w10 * tl.load(ptr + o10, mask=m10, other=0.0)
             + w01 * tl.load(ptr + o01, mask=m01, other=0.0) + w11 * tl.load(ptr + o11, mask=m11, other=0.0))
        g = (w00 * tl.load(ptr + CS + o00, mask=m00, other=0.0) + w10 * tl.load(ptr + CS + o10, mask=m10, other=0.0)
             + w01 * tl.load(ptr + CS + o01, mask=m01, other=0.0) + w11 * tl.load(ptr + CS + o11, mask=m11, other=0.0))
        b = (w00 * tl.load(ptr + 2 * CS + o00, mask=m00, other=0.0) + w10 * tl.load(ptr + 2 * CS + o10, mask=m10, other=0.0)
             + w01 * tl.load(ptr + 2 * CS + o01, mask=m01, other=0.0) + w11 * tl.load(ptr + 2 * CS + o11, mask=m11, other=0.0))
        return r, g, b

    @triton.jit
    def _channel(acc, em, on, al, pl, c, base, white, refr, glow, fr, refl, sky, spec, below, edge):
        body = c * base + white + c * refr * 0.9 + c * (0.9 * glow) + 0.25 * glow
        col = body * (1 - fr) + (refl * 1.1 + sky * (0.6 * c + 0.4)) * fr + spec + below * (0.5 + 0.5 * c) + c * edge
        acc = tl.where(on, acc * (1 - al) + col * al, acc)
        em = tl.where(on, em * (1 - al) + (col * (0.42 + 0.30 * pl) + spec * 0.6) * al, em)
        return acc, em

    @triton.jit
    def _notes_kernel(rgb_ptr, emit_ptr, idmap_ptr, ytop_ptr, ybot_ptr, play_ptr, vel_ptr, prgb_ptr, palpha_ptr,
                      lw_ptr, dxw_ptr, hww_ptr, lb_ptr, dxb_ptr, hwb_ptr, line_ptr, envs_ptr, envh_ptr,
                      t_speed, ctime,
                      P: tl.constexpr, S: tl.constexpr, KT: tl.constexpr, W: tl.constexpr,
                      BY: tl.constexpr, BX: tl.constexpr):
        y = tl.program_id(1) * BY + tl.arange(0, BY)[:, None]               # a tile of BY rows and BX columns
        x = tl.program_id(0) * BX + tl.arange(0, BX)[None, :]
        mx = x < W
        m = (y < KT) & mx
        offs = y * W + x
        yf = y.to(tl.float32)
        xf = x.to(tl.float32)
        # the caustic (water_caustic), in the bars' own frame
        TAU: tl.constexpr = 6.283185307179586
        px = (xf / 170.0) * TAU
        py = ((yf - t_speed) / 170.0) * TAU
        px = px - TAU * tl.floor(px / TAU) - 250.0
        py = py - TAU * tl.floor(py / TAU) - 250.0
        ix = px
        iy = py
        c = tl.full([BY, BX], 1.0, tl.float32)
        for n in tl.static_range(5):
            tt = ctime * (1 - 3.5 / (n + 1))
            nix = px + tl.cos(tt - ix) + tl.sin(tt + iy)
            niy = py + tl.sin(tt - iy) + tl.cos(tt + ix)
            ix = nix
            iy = niy
            a1 = px / ((tl.sin(ix + tt) + 1e-6) / 0.005)
            a2 = py / ((tl.cos(iy + tt) + 1e-6) / 0.005)
            c = c + 1.0 / tl.sqrt(a1 * a1 + a2 * a2 + 1e-12)
        c = 1.17 - _pw(c / 5, 1.4)
        caus = tl.minimum(_pw(tl.abs(c), 8.0), 1.6)
        # the keyboard's line, near it
        lnear = tl.exp(-(KT - yf) / 150)
        lr = tl.load(line_ptr + x, mask=mx, other=0.0) * lnear
        lg = tl.load(line_ptr + W + x, mask=mx, other=0.0) * lnear
        lbl = tl.load(line_ptr + 2 * W + x, mask=mx, other=0.0) * lnear
        ar = tl.zeros([BY, BX], tl.float32)
        ag = tl.zeros([BY, BX], tl.float32)
        ab = tl.zeros([BY, BX], tl.float32)
        er = tl.zeros([BY, BX], tl.float32)
        eg = tl.zeros([BY, BX], tl.float32)
        eb = tl.zeros([BY, BX], tl.float32)
        for p in range(P):
            cr = tl.load(prgb_ptr + p * 3)
            cg = tl.load(prgb_ptr + p * 3 + 1)
            cb = tl.load(prgb_ptr + p * 3 + 2)
            alpha = tl.load(palpha_ptr + p)
            for lane in tl.static_range(2):
                if lane == 0:
                    key = tl.load(lw_ptr + x, mask=mx, other=-1)
                    dx = tl.load(dxw_ptr + x, mask=mx, other=0.0)
                    hw = tl.load(hww_ptr + x, mask=mx, other=1.0)
                else:
                    key = tl.load(lb_ptr + x, mask=mx, other=-1)
                    dx = tl.load(dxb_ptr + x, mask=mx, other=0.0)
                    hw = tl.load(hwb_ptr + x, mask=mx, other=1.0)
                idv = tl.load(idmap_ptr + (p * 89 + tl.maximum(key, 0)) * KT + y, mask=m & (key >= 0), other=-1)
                valid = m & (key >= 0) & (idv >= 0)
                if tl.max(tl.max(valid.to(tl.int32), 1), 0) > 0:   # some bar of this layer is in the tile
                    idc = tl.maximum(idv, 0)
                    # where there is no bar, shade one far above the picture instead, so that nothing overflows
                    yt = tl.load(ytop_ptr + p * S + idc, mask=valid, other=-100.0)
                    yb = tl.load(ybot_ptr + p * S + idc, mask=valid, other=-50.0)
                    pl = tl.load(play_ptr + p * S + idc, mask=valid, other=0.0)
                    vv = tl.load(vel_ptr + p * S + idc, mask=valid, other=0.0)
                    cy = (yt + yb) / 2
                    hh = (yb - yt) / 2
                    bev = tl.maximum(tl.minimum(tl.minimum(0.62 * hw, 0.9 * hh), 9.0), 2.0)
                    ry_ = yf - cy
                    qx = tl.abs(dx) - (hw - bev)
                    qy = tl.abs(ry_) - (hh - bev)
                    ox = tl.maximum(qx, 0.0)
                    oy = tl.maximum(qy, 0.0)
                    rr = tl.sqrt(ox * ox + oy * oy)
                    d = rr + tl.minimum(tl.maximum(qx, qy), 0.0) - bev
                    a = tl.minimum(tl.maximum(0.5 - d, 0.0), 1.0) * valid.to(tl.float32)
                    sb = tl.minimum(rr / bev, 0.995)
                    inv = sb / (rr + 1e-6)
                    nx = _sgn(dx) * ox * inv
                    ny = _sgn(ry_) * oy * inv
                    nz = tl.sqrt(1 - sb * sb)
                    k1 = tl.maximum(nx * -0.268 + ny * -0.351 + nz * 0.897, 0.0)
                    spec = _pw(k1, 90.0) * 1.2 + _pw(k1, 12.0) * 0.10 \
                        + _pw(tl.maximum(nx * 0.300 + ny * -0.200 + nz * 0.933, 0.0), 60.0) * 0.35
                    nxz = tl.sqrt(nx * nx + nz * nz) + 1e-6
                    nyz = tl.sqrt(ny * ny + nz * nz) + 1e-6
                    fall = 0.45 + 0.55 * tl.exp(-tl.maximum(yf - yt, -16.0) / 80)   # > -3 inside a bar
                    spec = spec + (_pw(tl.maximum((nx * -0.38 + nz * 0.925) / nxz, 0.0), 140.0) * 0.45
                                   + _pw(tl.maximum((nx * 0.30 + nz * 0.954) / nxz, 0.0), 140.0) * 0.10) * fall \
                        + _pw(tl.maximum((ny * -0.45 + nz * 0.893) / nyz, 0.0), 140.0) * 0.45
                    h2 = tl.maximum(ny * 0.447 + nz * 0.894, 0.0)
                    bw = tl.maximum(ny * 0.8 + nz * 0.6, 0.0) * 0.25 + _pw(h2, 24.0) * 1.1
                    fr = 0.05 + 0.95 * _pw(1 - nz, 4.0)
                    rx = 2 * nz * nx
                    ry = 2 * nz * ny
                    al = a * alpha * (0.80 + 0.20 * (1 - nz))
                    on = al > 0
                    fl_r, fl_g, fl_b = _bilinear(envs_ptr, 270, 480, xf + rx * 90, yf + ry * 90, on)
                    fh_r, fh_g, fh_b = _bilinear(envh_ptr, 540, 960, xf - nx * 22, yf - ny * 22, on)
                    sky = 0.10 + 0.22 * tl.maximum(-ry, 0.0)
                    bright = (0.80 + 0.30 * vv) * (1 + 0.30 * pl)
                    base = bright * (0.20 + 0.22 * nz + 1.0 * caus)
                    white = 0.35 * bright * caus * caus
                    glow = pl * tl.exp(-tl.maximum(yb - yf, 0.0) / 70)
                    edge = tl.exp(-tl.abs(d + 0.8) / 0.9) * 0.35
                    ar, er = _channel(ar, er, on, al, pl, cr, base, white, fh_r, glow, fr, fl_r, sky, spec, lr * bw, edge)
                    ag, eg = _channel(ag, eg, on, al, pl, cg, base, white, fh_g, glow, fr, fl_g, sky, spec, lg * bw, edge)
                    ab, eb = _channel(ab, eb, on, al, pl, cb, base, white, fh_b, glow, fr, fl_b, sky, spec, lbl * bw, edge)
        tl.store(rgb_ptr + offs, ar, mask=m)
        tl.store(rgb_ptr + KT * W + offs, ag, mask=m)
        tl.store(rgb_ptr + 2 * KT * W + offs, ab, mask=m)
        tl.store(emit_ptr + offs, er, mask=m)
        tl.store(emit_ptr + KT * W + offs, eg, mask=m)
        tl.store(emit_ptr + 2 * KT * W + offs, eb, mask=m)

    @triton.jit
    def _splat_kernel(img_ptr, pos_ptr, vel_ptr, born_ptr, life_ptr, bright_ptr, phase_ptr, col_ptr, t, dt, N,
                      H: tl.constexpr, W: tl.constexpr, SUB: tl.constexpr, BLOCK: tl.constexpr):
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = i < N
        born = tl.load(born_ptr + i, mask=m, other=-1e9)
        life = tl.load(life_ptr + i, mask=m, other=1.0)
        age = t - born
        alive = m & (age < life)
        f = tl.minimum(tl.maximum(age / life, 0.0), 1.0)
        ph = tl.load(phase_ptr + i, mask=alive, other=0.0)
        tw = 0.55 + 0.45 * tl.sin(ph + age * (14 + 10 * tl.sin(ph * 3)))
        b = tl.load(bright_ptr + i, mask=alive, other=0.0) * _pw(1 - f, 1.4) \
            * tl.minimum(tl.maximum(age / 0.04, 0.0), 1.0) * tw
        kr = (tl.load(col_ptr + 3 * i, mask=alive, other=0.0) * (0.55 + 0.45 * f) + (1 - f) * 0.55) * b / SUB
        kg = (tl.load(col_ptr + 3 * i + 1, mask=alive, other=0.0) * (0.55 + 0.45 * f) + (1 - f) * 0.55) * b / SUB
        kb = (tl.load(col_ptr + 3 * i + 2, mask=alive, other=0.0) * (0.55 + 0.45 * f) + (1 - f) * 0.55) * b / SUB
        px = tl.load(pos_ptr + 2 * i, mask=alive, other=0.0)
        py = tl.load(pos_ptr + 2 * i + 1, mask=alive, other=0.0)
        vx = tl.load(vel_ptr + 2 * i, mask=alive, other=0.0)
        vy = tl.load(vel_ptr + 2 * i + 1, mask=alive, other=0.0)
        for k in tl.static_range(SUB):
            qx = px - vx * dt * (k / SUB)
            qy = py - vy * dt * (k / SUB)
            x0 = tl.floor(qx)
            y0 = tl.floor(qy)
            fx = qx - x0
            fy = qy - y0
            for corner in tl.static_range(4):
                cx = corner % 2
                cy = corner // 2
                wx = cx * fx + (1 - cx) * (1 - fx)
                wy = cy * fy + (1 - cy) * (1 - fy)
                wgt = wx * wy
                xs = x0 + cx
                ys = y0 + cy
                ins = alive & (xs >= 0) & (xs < W) & (ys >= 0) & (ys < H)
                at = ys.to(tl.int32) * W + xs.to(tl.int32)
                tl.atomic_add(img_ptr + at, kr * wgt, mask=ins)
                tl.atomic_add(img_ptr + H * W + at, kg * wgt, mask=ins)
                tl.atomic_add(img_ptr + 2 * H * W + at, kb * wgt, mask=ins)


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
        if FAST:
            block = 256
            _splat_kernel[(triton.cdiv(self.cap, block),)](img, self.pos, self.vel, self.born, self.life, self.bright,
                                                           self.phase, self.col, float(np.float32(t)), float(np.float32(dt)),
                                                           self.cap, H=H, W=W, SUB=sub, BLOCK=block)
            return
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
        self.first = torch.full((len(self.NAMES),), -1.0, dtype=torch.float64, device=DEV)   # the time of the first

    def check(self, tt, *xs):
        """tt: the frame's time, a 0-d tensor (a tensor so that the compiled check is not compiled anew each frame).
        xs: tensors, or a 0-d bool tensor saying a tensor already checked was all finite"""
        bad = torch.stack([~(x if x.dtype == torch.bool else torch.isfinite(x).all()) for x in xs])
        self.frames += bad.long()
        self.first = torch.where(bad & (self.first < 0), tt, self.first)

    def report(self):
        """None if all was finite, else what went wrong, and from when"""
        bad = [f"{nm}: {k} frames, the first {round(t0 * FPS)} ({t0:.2f} s)"
               for nm, k, t0 in zip(self.NAMES, self.frames.tolist(), self.first.tolist()) if k]
        return "non-finite values (NaN/inf) in " + "; ".join(bad) if bad else None


# ------------------------------------------------------------------------------------------------
def notes_pass(tt, parts, lanes, rows, xs, envs, envh, line):
    """(rgb, emission) of the notes area, (KT, W), at time tt (a 0-d float64 tensor).  Each bar is a slab of
    tinted glass with rounded edges: key lights make highlights along its bevels, the glowing line below
    lights its lower edges, it reflects what is around it (the sparks, the line, the keys, the other bars:
    envs) by Fresnel, shows what is behind it bent by its edges (envh), and a pool-like caustic light moves
    inside it.  parts: (start, end, key, velocity, rgb, alpha, window, window size, notes) per part, back to
    front.  Written as one function of tensors so that torch.compile can fuse it: the shading of all the
    parts and lanes becomes a few GPU kernels instead of thousands."""
    kt, w = rows.shape[0], xs.shape[0]
    X, Y = xs[None, :].expand(kt, w), rows.expand(kt, w)
    t32 = tt.float()
    caustic = water_caustic(X / 170, (Y - t32 * SPEED) / 170, 23 + 0.5 * t32)
    up = (kt - rows).clamp(min=0)
    line_near = line[:, None, :] * torch.exp(-up / 150)[None]                    # (3, KT, W)
    rgb = torch.zeros(3, kt, w, device=rows.device)
    emit = torch.zeros(3, kt, w, device=rows.device)
    rr_ = torch.arange(kt, device=rows.device)
    for s_all, e_all, k_all, v_all, rgb_c, alpha, q, size, n in parts:
        i = torch.searchsorted(s_all, tt + q)
        idx = i[0] + torch.arange(size, device=rows.device)
        ok = idx < i[1]
        idx = idx.clamp(max=n - 1)
        s, e, k, vel = s_all[idx], e_all[idx], k_all[idx], v_all[idx]
        ok = ok & (e > tt)
        ytop = (kt - (e - tt) * SPEED).float() + 1.5
        ybot = (kt - (s - tt) * SPEED).float()
        ytop = torch.minimum(ytop, ybot - 10)
        # an entry out of sight can be far below the picture (after a part's last note the window repeats that
        # note, whose top then sinks 480 px a second), and exp() of that overflowed into NaN.  No pixel shades such
        # an entry now, but park them above the top all the same.
        ytop, ybot = torch.where(ok, ytop, -64.0), torch.where(ok, ybot, -32.0)
        playing = (s <= tt).float()
        # each bar's top in its key's row (row 88: bars not in sight), as size - i for entry i.  Where two tops fall
        # on one pixel -- above the picture all are clamped to row 0, so a bar coming in at the top meets the next
        # note on its key, still out of sight -- the first, the lower bar, wins.  (A plain assignment let either win,
        # and the bar in sight vanished for a few frames.)
        occ = torch.zeros(89 * kt, dtype=torch.long, device=rows.device)
        occ.scatter_reduce_(0, torch.where(ok, k, 88) * kt + ytop.floor().clamp(0, kt - 1).long(),
                            torch.arange(size, 0, -1, device=rows.device), "amax")
        occ = occ.view(89, kt)
        pos = torch.where(occ > 0, rr_[None, :], torch.zeros_like(occ))
        top = occ.gather(1, pos.cummax(1).values)
        idmap = torch.where(top > 0, size - top, -1)                                 # (89, KT): the bar each pixel shades
        c = rgb_c[:, None, None]
        for lane, dx, hw in lanes:
            ids = idmap[lane.clamp(min=0)].T                                    # (KT, W)
            valid = (ids >= 0) & (lane >= 0)[None, :]
            ids = ids.clamp(min=0)
            # where there is no bar, shade one far above the picture instead, so that nothing overflows
            yt = torch.where(valid, ytop[ids], torch.full_like(rows.expand(kt, w), -100.0))
            yb = torch.where(valid, ybot[ids], torch.full_like(rows.expand(kt, w), -50.0))
            cy, hh = (yt + yb) / 2, (yb - yt) / 2
            hwp = hw[None, :]
            bev = torch.minimum(torch.minimum(0.62 * hwp, 0.9 * hh), torch.full_like(hh, 9.0)).clamp(min=2.0)
            ry_ = rows - cy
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
            fall = 0.45 + 0.55 * torch.exp(-(rows - yt).clamp(min=-16) / 80)    # > -3 inside a bar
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
            glow = pl * torch.exp(-(yb - rows).clamp(min=0) / 70)              # lit from the key it is played on
            body = body + c * (0.9 * glow)[None] + (0.25 * glow)[None]
            col = body * (1 - fr)[None] + (refl * 1.1 + sky[None] * (0.6 * c + 0.4)) * fr[None] \
                + spec[None] + below * (0.5 + 0.5 * c) + c * (torch.exp(-(d + 0.8).abs() / 0.9) * 0.35)[None]
            al = (a * alpha * (0.80 + 0.20 * (1 - nz)))[None]
            on = al > 0                                       # composite only where there is a bar
            rgb = torch.where(on, rgb * (1 - al) + col * al, rgb)
            emit = torch.where(on, emit * (1 - al) + (col * (0.42 + 0.30 * pl[None]) + spec[None] * 0.6) * al, emit)
    return rgb, emit


def light_pass(light, smoke, line, prev, kb, kemit):
    """the sparks (as splatted), the smoke and the line along the keys; and what the glass mirrors and shows
    through: the light, the keys, and the bars as they were a frame ago, at half and a quarter resolution"""
    light = blur(light, 0.6) * 1.6
    light = light + F.interpolate(smoke[None], size=(H, W), mode="bilinear", align_corners=False)[0].clamp(max=1.5) * 0.16
    light[:, KT - 3:KT + 2] += line[:, None, :] * LINE_ROWS
    src = light.clone()
    src[:, :KT] += prev
    src[:, KT:] += kb * 0.25 + kemit
    e2 = F.avg_pool2d(src[None], 2)[0]
    envh = blur(e2, 1.5)
    envs = blur(F.avg_pool2d(e2[None], 2)[0], 4.0)
    return light, envs, envh


def compose(light, kb, kemit, nrgb, nemit, gain, gloss):
    """the picture: the notes and the keys, the light twice, the glossy keys mirroring what is just above them,
    bloom at three widths, a soft shoulder instead of clipping, and the fade (gain): uint8 (H, W, 3); and whether
    it was all finite before the shoulder"""
    img = torch.cat([nrgb, kb], 1) + 2 * light
    rb = gloss.shape[0]
    yk = torch.arange(rb, device=img.device)
    mirror = blur(img[:, (KT - 4 - yk * 1.3).long()], 1.2)
    img[:, KT:KT + rb] += mirror * gloss[None]
    emit = light + torch.cat([nemit, kemit], 1)
    e2 = F.avg_pool2d(emit[None], 2)[0]
    b1 = blur(e2, 3.0)
    e4 = F.avg_pool2d(e2[None], 2)[0]
    b2 = blur(e4, 4.0)
    e8 = F.avg_pool2d(e4[None], 2)[0]
    b3 = blur(e8, 6.0)
    up = lambda b: F.interpolate(b[None], size=(H, W), mode="bilinear", align_corners=False)[0]
    img = img + (0.55 * up(b1) + 0.45 * up(b2) + 0.40 * up(b3))
    finite = torch.isfinite(img).all()                       # for the guard: a NaN would be black in the uint8 frame
    k = 0.82
    img = torch.where(img < k, img, k + (1 - k) * torch.tanh((img - k) / (1 - k)))
    return (img.clamp(0, 1) * gain * 255 + 0.5).to(torch.uint8).permute(1, 2, 0).contiguous(), finite


def notes_prep(tt, parts, S: int):
    """for the notes kernel: per part, the bars in sight (top, bottom, playing, velocity; padded to S) and, per key
    and row, which of them is the lowest bar starting at or above that row (-1: none)"""
    kt = KT
    dev = tt.device
    rr_ = torch.arange(kt, device=dev)
    maps, tops, bots, plays, vels = [], [], [], [], []
    for s_all, e_all, k_all, v_all, rgb_c, alpha, q, size, n in parts:
        i = torch.searchsorted(s_all, tt + q)
        idx = i[0] + torch.arange(size, device=dev)
        ok = idx < i[1]
        idx = idx.clamp(max=n - 1)
        s, e, k, vel = s_all[idx], e_all[idx], k_all[idx], v_all[idx]
        ok = ok & (e > tt)
        ytop = (kt - (e - tt) * SPEED).float() + 1.5
        ybot = (kt - (s - tt) * SPEED).float()
        ytop = torch.minimum(ytop, ybot - 10)
        ytop, ybot = torch.where(ok, ytop, -64.0), torch.where(ok, ybot, -32.0)       # out of sight: parked above
        # each bar's top in its key's row (row 88: bars not in sight), as size - i for entry i.  Where two tops fall
        # on one pixel -- above the picture all are clamped to row 0, so a bar coming in at the top meets the next
        # note on its key, still out of sight -- the first, the lower bar, wins.  (A plain assignment let either win,
        # and the bar in sight vanished for a few frames.)
        occ = torch.zeros(89 * kt, dtype=torch.long, device=dev)
        occ.scatter_reduce_(0, torch.where(ok, k, 88) * kt + ytop.floor().clamp(0, kt - 1).long(),
                            torch.arange(size, 0, -1, device=dev), "amax")
        occ = occ.view(89, kt)
        pos = torch.where(occ > 0, rr_[None, :], torch.zeros_like(occ))
        top = occ.gather(1, pos.cummax(1).values)
        maps.append(torch.where(top > 0, size - top, -1).int())
        pad = (0, S - size)
        tops.append(F.pad(ytop, pad)); bots.append(F.pad(ybot, pad))
        plays.append(F.pad((s <= tt).float(), pad)); vels.append(F.pad(vel, pad))
    return torch.stack(maps), torch.stack(tops), torch.stack(bots), torch.stack(plays), torch.stack(vels)


NOTES_PASS = notes_pass          # use_compile() swaps in the compiled version
NOTES_PREP = notes_prep
LIGHT_PASS = light_pass
COMPOSE = compose
FAST = False                     # use_compile() turns on the Triton kernels


# ------------------------------------------------------------------------------------------------
class Scene:
    def __init__(self, spec):
        self.parts = sorted([p for p in spec["parts"] if p["notes"]], key=lambda p: p["layer"])   # back to front
        self.fade = spec.get("fade")
        self.T = torch.arange(int((spec["length"] + 30) * FPS), device=DEV, dtype=torch.float64) / FPS
        gain = []
        for f in range(len(self.T)):
            t, g = f / FPS, 1.0
            if t < 0.5:
                g = t / 0.5
            if self.fade and t > self.fade[0]:
                g = max(0.0, 1 - (t - self.fade[0]) / (self.fade[1] - self.fade[0])) ** 1.5
            gain.append(g)
        self.gain = torch.tensor(gain, device=DEV, dtype=torch.float32)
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
            p["pack"] = (p["s"], p["e"], p["k"], p["v"], p["rgb"], torch.tensor(float(p["alpha"]), device=DEV),
                         p["win"]["vis"][0], p["win"]["vis"][1], p["n"])
        self.S = max(p["win"]["vis"][1] for p in self.parts)
        self.prgb = torch.stack([p["rgb"] for p in self.parts]).contiguous()
        self.palpha = torch.tensor([float(p["alpha"]) for p in self.parts], device=DEV)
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
        self.lane_args = [x.contiguous() for x in (lw.int(), xs - CX[lw], HALF_W[lw],
                                                   lb.int(), xs - CX[lb.clamp(min=0)], HALF_W[lb.clamp(min=0)])]
        self.rows = torch.arange(KT, device=DEV, dtype=torch.float32)[:, None]
        self.xs = xs
        self.prev = torch.zeros(3, KT, W, device=DEV)
        self.rb = 120
        yk = torch.arange(self.rb, device=DEV, dtype=torch.float32)[:, None]
        self.gloss = torch.exp(-yk / 40) * torch.where(IS_BLACK[kid[:self.rb]], 0.34, 0.10)
        self.glow88 = torch.exp(-((xs[None, :] - CX[:, None]) / 40) ** 2)            # (88, W): the line's light per key

    # --------------------------------------------------------------------------------------------
    def window(self, p, tt, name):
        """a fixed number of note indices from the first that starts at or after t + lo, and which of them are
        really in the window: no waiting for the GPU"""
        q, size = p["win"][name]
        i = torch.searchsorted(p["s"], tt + q)
        idx = i[0] + self.ar[:size]
        return idx.clamp(max=p["n"] - 1), idx < i[1]

    def notes(self, t, f, envs, envh, line):
        packs = [p["pack"] for p in self.parts]
        if not FAST:
            return NOTES_PASS(self.T[f], packs, self.lanes, self.rows, self.xs, envs, envh, line)
        idmap, ytop, ybot, play, vel = NOTES_PREP(self.T[f], packs, self.S)
        rgb = torch.empty(3, KT, W, device=DEV)
        emit = torch.empty(3, KT, W, device=DEV)
        t32 = np.float32(f / FPS)                          # what self.T[f].float() holds, known here without asking the GPU
        by, bx = 8, 32
        _notes_kernel[(triton.cdiv(W, bx), triton.cdiv(KT, by))](
            rgb, emit, idmap.contiguous(), ytop.contiguous(), ybot.contiguous(), play.contiguous(), vel.contiguous(),
            self.prgb, self.palpha, *self.lane_args, line.contiguous(), envs.contiguous(), envh.contiguous(),
            float(t32 * np.float32(SPEED)), float(np.float32(23) + np.float32(0.5) * t32),
            P=len(self.parts), S=self.S, KT=KT, W=W, BY=by, BX=bx)
        return rgb, emit

    def keys(self, tt):
        """the keyboard (3, WH, W), its emission, and the line's light per x (3, W)"""
        kcol = torch.zeros(88, 3, device=DEV)
        ka = torch.zeros(88, device=DEV)
        for p in reversed(self.parts):                                       # front first
            idx, ok = self.window(p, tt, "vis")
            on = ok & (p["e"][idx] > tt) & (p["s"][idx] <= tt)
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

    def strikes(self, tt, dt):
        """the sparks and jets for this frame: strikes (notes starting) and notes still held"""
        xs, hws, ns, cols, brs, jets = [], [], [], [], [], []
        for p in self.parts:
            idx, ok = self.window(p, tt, "hit")
            s, e = p["s"][idx], p["e"][idx]
            age = (tt - s).float()
            new = age < dt
            stream = age < 0.25
            held = (~stream) & (e > tt)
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
        t, tt = f / FPS, self.T[f]
        em, jets = self.strikes(tt, dt)
        self.fluid.step(jets, dt, tt)
        self.sparks.emit(*em, t, dt)
        self.sparks.update(self.fluid, tt, dt)

    def frame(self, f, dt) -> torch.Tensor:
        t = f / FPS
        kb, kemit, line = self.keys(self.T[f])
        light = torch.zeros(3, H, W, device=DEV)
        self.sparks.splat(light, t, dt)
        light, envs, envh = LIGHT_PASS(light, self.fluid.smoke, line, self.prev, kb, kemit)
        nrgb, nemit = self.notes(t, f, envs, envh, line)
        self.prev = nemit
        img, finite = COMPOSE(light, kb, kemit, nrgb, nemit, self.gain[f], self.gloss)
        self.guard.check(self.T[f], nrgb, nemit, light, finite, self.fluid.v, self.fluid.heat, self.fluid.smoke,
                         self.sparks.pos, self.sparks.vel)
        return img


class Encoder:
    """frames (H, W, 3 uint8) into an mp4 with x264.  With n = 1, one x264 process takes them as they come.  With
    n > 1 the video is cut into chunks of `chunk` frames, up to n x264 processes encode chunks side by side, and the
    chunks are joined without re-encoding: one x264 process cannot use more than a few dozen cores.  A chunk's
    frames wait in memory for its encoder, so this holds up to n * chunk frames (6.2 MB each)."""

    def __init__(self, out, n=1, chunk=300, crf=16, threads=48, audio=None, start=0.0, dur=None):
        self.out, self.n, self.chunk, self.audio, self.start, self.dur = out, n, chunk, audio, start, dur
        self.x264 = ["-c:v", "libx264", "-preset", "slow", "-crf", str(crf), "-pix_fmt", "yuv420p"]
        self.raw = [ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                    "-r", str(FPS), "-i", "-"]
        if n == 1:
            cmd = list(self.raw)
            if audio:
                cmd += ["-ss", f"{start:.4f}", "-t", f"{dur:.4f}", "-i", audio, "-c:a", "aac", "-b:a", "320k",
                        "-map", "0:v", "-map", "1:a"]
            cmd += self.x264 + ["-threads", str(threads), "-movflags", "+faststart", out]
            self.ff = subprocess.Popen(cmd, stdin=subprocess.PIPE)
            return
        self.threads = max(2, threads // n)
        self.dir = out + ".chunks"
        shutil.rmtree(self.dir, ignore_errors=True)
        os.makedirs(self.dir)
        self.slots = threading.Semaphore(n)
        self.workers, self.parts, self.errors, self.procs = [], [], [], []
        self.q, self.filled = None, 0

    def _encode(self, q, path):
        try:
            ff = subprocess.Popen(self.raw + self.x264 + ["-threads", str(self.threads), path], stdin=subprocess.PIPE)
            self.procs.append(ff)
            while (b := q.get()) is not None:
                ff.stdin.write(b)
            ff.stdin.close()
            if ff.wait() != 0:
                self.errors.append(f"x264 failed on {path}")
        except Exception as e:                                  # noqa: BLE001 -- reported by close()
            self.errors.append(f"{path}: {e!r}")
        finally:
            self.slots.release()

    def write(self, frame: bytes):
        if self.n == 1:
            self.ff.stdin.write(frame)
            return
        if self.q is None or self.filled == self.chunk:
            self._finish_chunk()
            self.slots.acquire()                                # wait for a free encoder
            self.q, self.filled = queue.Queue(), 0
            path = os.path.join(self.dir, f"{len(self.parts):05d}.mp4")
            self.parts.append(path)
            th = threading.Thread(target=self._encode, args=(self.q, path), daemon=True)
            th.start()
            self.workers.append(th)
        self.q.put(frame)
        self.filled += 1

    def _finish_chunk(self):
        if self.q is not None:
            self.q.put(None)
            self.q = None

    def close(self):
        if self.n == 1:
            self.ff.stdin.close()
            if self.ff.wait() != 0:
                raise RuntimeError("ffmpeg failed")
            return
        self._finish_chunk()
        for th in self.workers:
            th.join()
        if self.errors:
            raise RuntimeError("; ".join(self.errors))
        listing = os.path.join(self.dir, "chunks.txt")
        with open(listing, "w") as fh:
            fh.writelines(f"file '{os.path.abspath(p)}'\n" for p in self.parts)
        cmd = [ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", listing]
        if self.audio:
            cmd += ["-ss", f"{self.start:.4f}", "-t", f"{self.dur:.4f}", "-i", self.audio, "-map", "0:v", "-map", "1:a",
                    "-c:a", "aac", "-b:a", "320k"]
        subprocess.run(cmd + ["-c:v", "copy", "-movflags", "+faststart", self.out], check=True)
        shutil.rmtree(self.dir)

    def abort(self):
        """stop encoding and leave no video behind"""
        procs = [self.ff] if self.n == 1 else self.procs
        if self.n > 1:
            self._finish_chunk()
        for ff in procs:
            ff.kill()
        for ff in procs:
            ff.wait()
            try:
                ff.stdin.close()
            except (BrokenPipeError, ValueError):
                pass
        if self.n > 1:
            for th in self.workers:
                th.join()
            shutil.rmtree(self.dir, ignore_errors=True)
        if os.path.exists(self.out):
            os.remove(self.out)


def ffmpeg_exe() -> str:
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        return "ffmpeg"


_PLAIN = {}


def use_compile(on: bool = True) -> None:
    """use the hand-written Triton kernels for the notes' glass and the sparks, and torch.compile for the rest
    (the fluid, the strikes, the keys, the light, the bloom): the first run on a machine compiles for about two
    minutes, after which a frame takes a tenth of the time or less.  Off: the plain PyTorch code.  Both draw the
    same picture, but for the shapes of the smoke's and sparks' swirls (the fluid is chaotic)"""
    global NOTES_PASS, NOTES_PREP, LIGHT_PASS, COMPOSE, FAST
    on = on and DEV.type == "cuda"
    NOTES_PASS = torch.compile(notes_pass, dynamic=False) if on else notes_pass
    NOTES_PREP = torch.compile(notes_prep, dynamic=False) if on else notes_prep
    LIGHT_PASS = torch.compile(light_pass, dynamic=False) if on else light_pass
    COMPOSE = torch.compile(compose, dynamic=False) if on else compose
    if on:
        inductor_config.fallback_random = True             # the same random numbers as the plain code
    for cls, name in ((Fluid, "step"), (Sparks, "update"), (Scene, "keys"), (Scene, "strikes"), (Guard, "check")):
        plain = _PLAIN.setdefault((cls, name), getattr(cls, name))
        setattr(cls, name, torch.compile(plain, dynamic=False) if on else plain)
    FAST = on and triton is not None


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
    ap.add_argument("--no-compile", action="store_true", help="run the plain PyTorch code (slower)")
    ap.add_argument("--encoders", type=int, default=1,
                    help="x264 processes encoding chunks side by side (8 on a machine with many cores)")
    ap.add_argument("--chunk", type=float, default=5.0, help="seconds a chunk, with --encoders above 1")
    a = ap.parse_args()
    use_compile(not a.no_compile)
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
    enc = Encoder(a.out, n=a.encoders, chunk=int(round(a.chunk * FPS)), crf=a.crf, audio=a.audio, start=a.start,
                  dur=(f1 - f0) / FPS)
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
                enc.write(pending[0].numpy().tobytes())
            pending = (buf, ev)
            if (f - f0) % (FPS * 10) == 0:
                el = time.time() - t0
                print(f"  {f / FPS:7.2f} s  {sc.sparks.count(f / FPS):7d} sparks  "
                      f"{el / max(1, f - f0 + 1) * 1000:5.1f} ms/frame", flush=True)
                bad = sc.guard.report()
                if bad:                                   # stop, and write no video
                    enc.abort()
                    sys.exit(f"stopped at {f / FPS:.2f} s, no {a.out} written: {bad}")
        f += 1
    if pending:
        if pending[1]:
            pending[1].synchronize()
        enc.write(pending[0].numpy().tobytes())
    enc.close()
    print("wrote", a.out, f"in {time.time() - t0:.0f} s")
    bad = sc.guard.report()
    if bad:
        sys.exit(f"{a.out} is wrong: {bad}")


if __name__ == "__main__":
    main()
