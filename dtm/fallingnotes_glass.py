#!/usr/bin/env python3
"""
fallingnotes_glass.py -- the picture of fallingnotes_gpu.py (glass bars, sparks, the line along the keys, bloom, each part
in its own colour) with a ray-traced keyboard (keyboard3d.py), smoke that draws out into threads, and in 4K.

    ZOOM=2 python fallingnotes_glass.py NOTES.json OUT.mp4 [--audio WAV] [--start S] [--dur D] [--still T ...]

What stays as it is: the glass (the same formulas, here in _glass_kernel for ZOOM x ZOOM pixels a unit), the colours, the
flow and the sparks it carries, the line, the bloom and its shoulder.  All lengths are in units of the 1920 x 1080 picture.

What is new:
  smoke     the flow that carries the sparks now also carries a dye at the picture's full resolution, sampled bicubically,
            so that it folds into threads and veils; it is lit from the upper left, and lies behind the bars
  keys      keyboard3d.py's concert grand: the keys go down when they are played, mirror the bars and the light above them,
            and take the colour of the part in front, as before

NOTES.json is that of fallingnotes_gpu.py.  It needs CUDA and Triton.  Stills are written as one .npz (keys: seconds).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
import triton
import triton.language as tl

import fallingnotes_gpu as base
from fallingnotes_gpu import (CELL, CX, DEV, FPS, H, HALF_W, HI, IS_BLACK, KEYS, KT, LINE_RGB, LINE_ROWS, LO, SPEED, W, WW,
                              _bilinear, _channel, _pw, _sgn, blur)
from keyboard3d import Keyboard

Z = int(os.environ.get("ZOOM", 1))
SMOKE = float(os.environ.get("SMOKE", 1.0))           # how much smoke a strike gives
AIR = float(os.environ.get("AIR", 3.0))               # all strikes together give no more than this many loud ones
STAY = float(os.environ.get("STAY", 1.3))             # the smoke fades with this time constant, s
SOFT = float(os.environ.get("SOFT", 0.40))            # and melts: it is blurred by this much a frame, units
VEIL = float(os.environ.get("VEIL", 0.55))            # how bright it is in the picture
ROOM = float(os.environ.get("ROOM", 0.45))            # the light on the keys


@triton.jit
def _glass_kernel(rgb_ptr, emit_ptr, clear_ptr, idmap_ptr, ytop_ptr, ybot_ptr, play_ptr, vel_ptr, prgb_ptr, palpha_ptr,
                  lw_ptr, dxw_ptr, hww_ptr, lb_ptr, dxb_ptr, hwb_ptr, line_ptr, envs_ptr, envh_ptr, t_speed, ctime,
                  P: tl.constexpr, S: tl.constexpr, KT: tl.constexpr, HZ: tl.constexpr, WZ: tl.constexpr, Z: tl.constexpr,
                  BY: tl.constexpr, BX: tl.constexpr):
    """fallingnotes_gpu._notes_kernel for Z x Z pixels a unit; also how much of what is behind the bars is seen (clear)"""
    y = tl.program_id(1) * BY + tl.arange(0, BY)[:, None]
    x = tl.program_id(0) * BX + tl.arange(0, BX)[None, :]
    mx = x < WZ
    m = (y < HZ) & mx
    offs = y * WZ + x
    yf = (y.to(tl.float32) + 0.5) / Z - 0.5
    xf = (x.to(tl.float32) + 0.5) / Z - 0.5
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
    lnear = tl.exp(-(KT - yf) / 150)
    lr = tl.load(line_ptr + x, mask=mx, other=0.0) * lnear
    lg = tl.load(line_ptr + WZ + x, mask=mx, other=0.0) * lnear
    lbl = tl.load(line_ptr + 2 * WZ + x, mask=mx, other=0.0) * lnear
    ar = tl.zeros([BY, BX], tl.float32)
    ag = tl.zeros([BY, BX], tl.float32)
    ab = tl.zeros([BY, BX], tl.float32)
    er = tl.zeros([BY, BX], tl.float32)
    eg = tl.zeros([BY, BX], tl.float32)
    eb = tl.zeros([BY, BX], tl.float32)
    clear = tl.full([BY, BX], 1.0, tl.float32)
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
            idv = tl.load(idmap_ptr + (p * 89 + tl.maximum(key, 0)) * HZ + y, mask=m & (key >= 0), other=-1)
            valid = m & (key >= 0) & (idv >= 0)
            if tl.max(tl.max(valid.to(tl.int32), 1), 0) > 0:
                idc = tl.maximum(idv, 0)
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
                a = tl.minimum(tl.maximum(0.5 - d * Z, 0.0), 1.0) * valid.to(tl.float32)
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
                fall = 0.45 + 0.55 * tl.exp(-tl.maximum(yf - yt, -16.0) / 80)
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
                base_ = bright * (0.20 + 0.22 * nz + 1.0 * caus)
                white = 0.35 * bright * caus * caus
                glow = pl * tl.exp(-tl.maximum(yb - yf, 0.0) / 70)
                edge = tl.exp(-tl.abs(d + 0.8) / 0.9) * 0.35
                ar, er = _channel(ar, er, on, al, pl, cr, base_, white, fh_r, glow, fr, fl_r, sky, spec, lr * bw, edge)
                ag, eg = _channel(ag, eg, on, al, pl, cg, base_, white, fh_g, glow, fr, fl_g, sky, spec, lg * bw, edge)
                ab, eb = _channel(ab, eb, on, al, pl, cb, base_, white, fh_b, glow, fr, fl_b, sky, spec, lbl * bw, edge)
                clear = tl.where(on, clear * (1 - al), clear)
    AREA: tl.constexpr = HZ * WZ
    tl.store(rgb_ptr + offs, ar, mask=m)
    tl.store(rgb_ptr + AREA + offs, ag, mask=m)
    tl.store(rgb_ptr + 2 * AREA + offs, ab, mask=m)
    tl.store(emit_ptr + offs, er, mask=m)
    tl.store(emit_ptr + AREA + offs, eg, mask=m)
    tl.store(emit_ptr + 2 * AREA + offs, eb, mask=m)
    tl.store(clear_ptr + offs, clear, mask=m)


def prep(tt, parts, S):
    """fallingnotes_gpu.notes_prep for Z rows a unit: the bars in sight and, per key and row, which one is there"""
    rows, n_ = torch.arange(KT * Z, device=DEV), KT * Z
    maps, tops, bots, plays, vels = [], [], [], [], []
    for s_all, e_all, k_all, v_all, _, _, q, size, n in parts:
        i = torch.searchsorted(s_all, tt + q)
        idx = i[0] + torch.arange(size, device=DEV)
        ok = idx < i[1]
        idx = idx.clamp(max=n - 1)
        s, e, k, vel = s_all[idx], e_all[idx], k_all[idx], v_all[idx]
        ok = ok & (e > tt)
        ytop = (KT - (e - tt) * SPEED).float() + 1.5
        ybot = (KT - (s - tt) * SPEED).float()
        ytop = torch.minimum(ytop, ybot - 10)
        ytop, ybot = torch.where(ok, ytop, -64.0), torch.where(ok, ybot, -32.0)            # out of sight: parked above
        occ = torch.zeros(89 * n_, dtype=torch.long, device=DEV)
        at = ((ytop + 0.5) * Z - 0.5).floor().clamp(0, n_ - 1).long()
        occ.scatter_reduce_(0, torch.where(ok, k, 88) * n_ + at, torch.arange(size, 0, -1, device=DEV), "amax")
        occ = occ.view(89, n_)
        top = occ.gather(1, torch.where(occ > 0, rows[None, :], torch.zeros_like(occ)).cummax(1).values)
        maps.append(torch.where(top > 0, size - top, -1).int())
        pad = (0, S - size)
        tops.append(F.pad(ytop, pad)); bots.append(F.pad(ybot, pad))
        plays.append(F.pad((s <= tt).float(), pad)); vels.append(F.pad(vel, pad))
    return [torch.stack(x).contiguous() for x in (maps, tops, bots, plays, vels)]


class Smoke:
    """a dye (linear rgb) over the notes area at full resolution, carried by the flow that carries the sparks"""

    def __init__(self, fluid):
        self.fluid = fluid
        self.dye = torch.zeros(3, KT * Z, W * Z, device=DEV)
        self.x = (torch.arange(W * Z, device=DEV) + 0.5) / Z - 0.5
        self.y = (torch.arange(KT * Z, device=DEV) + 0.5) / Z - 0.5
        self.X, self.Y = self.x[None].expand(KT * Z, W * Z), self.y[:, None].expand(KT * Z, W * Z)
        self.low = torch.exp(-((KT - 9 - self.y) / 9) ** 2)[None, :, None]

    def flow(self, x, y):
        """units a second"""
        f = self.fluid
        g = torch.stack([x / CELL / (f.w - 1) * 2 - 1, y / CELL / (f.h - 1) * 2 - 1], -1)[None]
        return F.grid_sample(f.v[None], g, mode="bicubic", padding_mode="border", align_corners=True)[0] * CELL

    def carry(self, x, y, mode):
        g = torch.stack([(x + 0.5) / W * 2 - 1, (y + 0.5) / KT * 2 - 1], -1)[None]
        return F.grid_sample(self.dye[None], g, mode=mode, padding_mode="border", align_corners=False)[0]

    def step(self, jets, t, dt):
        a = self.flow(self.X, self.Y)
        b = self.flow(self.X - 0.5 * dt * a[0], self.Y - 0.5 * dt * a[1])
        x, y = self.X - dt * b[0], self.Y - dt * b[1]
        # it melts as it grows old: folded on and on without that, it would end as marbled paper
        self.dye = blur(self.carry(x, y, "bicubic").clamp(min=0), SOFT * Z) * math.exp(-dt / STAY)
        s = jets[:, 1] * (AIR / jets[:, 1].sum().clamp(min=1e-6)).clamp(max=1.0) ** 0.7
        src = torch.exp(-((self.x[None] - jets[:, :1]) / (0.34 * WW)) ** 2)
        grain = 0.7 + 0.3 * torch.sin(self.x / 5.3 + 9 * t) * torch.sin(self.x / 3.1 - 13 * t)
        self.dye += torch.einsum("n,nc,nx->cx", s, jets[:, 2:5] ** 2.2, src * grain[None])[:, None, :] * self.low * (dt * 26 * SMOKE)

    def light(self):
        """the dye as lit, folded veils, in the picture's own (display) values"""
        d = self.dye
        rho = d.sum(0)
        a = 1 - torch.exp(-1.6 * rho)
        soft = blur(a[None], 2.0 * Z)[0]
        gx = (torch.roll(soft, -1, 1) - torch.roll(soft, 1, 1)) * 6 * Z
        gy = (torch.cat([soft[1:], soft[-1:]]) - torch.cat([soft[:1], soft[:-1]])) * 6 * Z
        inv = 1 / torch.sqrt(1 + gx * gx + gy * gy)
        lit = ((0.5 * gx + 0.45 * gy + 0.74) * inv).clamp(min=0)
        sheen = ((0.27 * gx + 0.24 * gy + 0.93) * inv).clamp(0, 1) ** 24 * a
        hue = d / rho.clamp(min=1e-4)
        haze = blur(F.interpolate((hue * a)[None], size=(KT // 4, W // 4), mode="area")[0], 5.0)
        haze = F.interpolate(haze[None], size=(KT * Z, W * Z), mode="bicubic", align_corners=False)[0].clamp(min=0)
        near = (0.45 + 0.55 * torch.exp(-(KT - self.Y) / 260))[None]
        out = near * (0.12 * haze + hue * (a * (0.05 + 0.52 * lit ** 2))[None] + (0.5 * hue + 0.10) * (sheen * a * 0.14)[None])
        return VEIL * ((out + 1e-3) ** (1 / 2.2) - 1e-3 ** (1 / 2.2))                         # thin smoke goes to black


class Scene(base.Scene):
    def __init__(self, spec):
        torch.manual_seed(11)
        super().__init__(spec)
        base.FAST = True
        x = (torch.arange(W * Z, device=DEV) + 0.5) / Z - 0.5
        lw = torch.zeros(W * Z, dtype=torch.long, device=DEV)
        lb = torch.full((W * Z,), -1, dtype=torch.long, device=DEV)
        for p in range(LO, HI + 1):
            x0, x1, black = KEYS[p]
            (lb if black else lw)[int(round(x0 * Z)):int(round(x1 * Z))] = p - LO
        far = lb.clamp(min=0)
        self.lane_args = [v.contiguous() for v in (lw.int(), x - CX[lw], HALF_W[lw], lb.int(), x - CX[far], HALF_W[far])]
        self.glow88 = torch.exp(-((x[None, :] - CX[:, None]) / 40) ** 2)
        r = F.interpolate(LINE_ROWS.reshape(1, 1, 5), size=5 * Z, mode="linear", align_corners=False) if Z > 1 else LINE_ROWS
        self.line_rows = r.reshape(1, 5 * Z, 1)
        self.prev = torch.zeros(3, KT * Z, W * Z, device=DEV)
        self.smoke = Smoke(self.fluid)
        self.board = Keyboard(DEV, zoom=Z)
        self.press = torch.zeros(88, device=DEV)
        self.seen = torch.zeros(3, KT, W, device=DEV)
        self.masks(x)
        self.guard.NAMES = ("notes", "notes' light (carried to the next frame)", "sparks and line", "the frame", "fluid velocity",
                            "fluid heat", "smoke", "spark positions", "spark velocities")

    def masks(self, x):
        """where the picture of the keys shows each white key's white, and each black key: (88, (H - KT) Z, W Z)"""
        none, zero = torch.zeros(88, 3, device=DEV), torch.zeros(3, KT, W, device=DEV)
        rest = self.board.render(none[:, 0], none, zero).sum(0)
        keep = self.board.w0.clone()
        self.board.w0[:, 10] = 0                                                            # white keys without their white
        white = (1 - self.board.render(none[:, 0], none, zero).sum(0) / rest.clamp(min=1e-5)).clamp(0, 1)
        self.board.w0 = keep
        white = ((white - 0.25) / 0.5).clamp(0, 1)
        d = (x[None] - CX[:, None]).abs()
        lane_w = ((WW / 2 - 0.4 - d) * Z + 0.5).clamp(0, 1) * ~IS_BLACK[:, None]
        lane_b = ((0.30 * WW - d) * Z + 0.5).clamp(0, 1) * IS_BLACK[:, None]
        y = (torch.arange((H - KT) * Z, device=DEV)[:, None] + 0.5) / Z
        self.on_white = lane_w[:, None, :] * (white * (y > 4))[None]
        self.on_black = lane_b[:, None, :] * ((1 - white) * (y > 4) * (y < 152))[None]
        self.fall = 0.80 + 0.20 * (y / 150).clamp(0, 1)                                      # darker towards the back
        self.even = 1 / (1 - 0.36 * ((x - W / 2) / (W / 2)) ** 2)                            # the same light all along

    def advance(self, f, dt):
        t, tt = f / FPS, self.T[f]
        em, jets = self.strikes(tt, dt)
        self.fluid.step(jets, dt, tt)
        self.sparks.emit(*em, t, dt)
        self.sparks.update(self.fluid, tt, dt)
        self.smoke.step(jets, t, dt)
        want = torch.zeros(89, device=DEV)
        for p in self.parts:                                         # down within 40 ms, up within 80
            idx, ok = self.window(p, tt, "vis")
            on = ok & (p["s"][idx] < tt + 0.02) & (p["e"][idx] > tt + 0.02)
            want = want.scatter_reduce(0, torch.where(on, p["k"][idx], 88), on.float(), "amax")
        want = want[:88]
        self.press = self.press + (want - self.press) * torch.where(want > self.press, 0.42, 0.24)

    def keys(self, tt):
        """the keyboard (3, WH Z, W Z), its emission, and the line's light per x (3, W Z)"""
        kcol, ka = torch.zeros(88, 3, device=DEV), torch.zeros(88, device=DEV)
        for p in reversed(self.parts):                               # front first, as in fallingnotes_gpu.py
            idx, ok = self.window(p, tt, "vis")
            on = ok & (p["e"][idx] > tt) & (p["s"][idx] <= tt)
            amp = (0.72 + 0.28 * p["v"][idx]) * (0.75 if p["layer"] <= 1 else 1.0) * on
            pk = torch.zeros(89, device=DEV).scatter_reduce(0, torch.where(on, p["k"][idx], 88), amp, "amax")[:88]
            take = (ka == 0) & (pk > 0)
            kcol = torch.where(take[:, None], p["rgb"][None, :], kcol)
            ka = torch.where(take, pk, ka)
        kb = self.board.render(self.press, 0.35 * kcol ** 2.2 * ka[:, None], self.seen)
        kb = (kb * self.even * torch.tensor([0.97, 1.0, 1.06], device=DEV)[:, None, None]).clamp(min=0)
        most = kb.amax(0, keepdim=True)
        kb = 36 * ROOM * kb ** 1.55 * most / (most + 0.045)
        kb = ((kb * (2.51 * kb + 0.03)) / (kb * (2.43 * kb + 0.59) + 0.14)).clamp(0, 1) ** (1 / 2.2)
        kb = kb * self.fall
        kb[:, :10 * Z] = kb[:, :10 * Z].mean(0, keepdim=True) * 0.22                         # the felt behind the keys: dark, no colour
        shade = kb.mean(0, keepdim=True)
        w = torch.einsum("k,kyx->yx", ka, self.on_white)[None]
        b = torch.einsum("k,kyx->yx", ka, self.on_black)[None]
        cw, cb = torch.einsum("k,kc,kyx->cyx", ka, kcol, self.on_white), torch.einsum("k,kc,kyx->cyx", ka, kcol, self.on_black)
        kb = kb * (1 - w) + cw * (0.45 + 0.65 * shade)                                       # lit from inside, still a key
        kb = kb * (1 - 0.6 * b) + cb * (0.52 + 0.8 * shade)
        g = self.glow88 * ka[:, None]
        return kb, (cw + cb) * 0.45, LINE_RGB + 1.3 * (kcol.T @ g) + 0.6 * g.sum(0)[None]

    def frame(self, f, dt):
        t, tt = f / FPS, self.T[f]
        kb, kemit, line = self.keys(tt)
        # the sparks and the line; what the glass mirrors and shows through: as in fallingnotes_gpu.light_pass
        light, sp = torch.zeros(3, H * Z, W * Z, device=DEV), self.sparks
        base._splat_kernel[(triton.cdiv(sp.cap, 256),)](
            light, (sp.pos + 0.5) * Z - 0.5, sp.vel * Z, sp.born, sp.life, sp.bright, sp.phase, sp.col, float(np.float32(t)),
            float(np.float32(dt)), sp.cap, H=H * Z, W=W * Z, SUB=5 * Z, BLOCK=256)
        light = blur(light, 0.6 * Z) * (1.6 * Z * Z)
        glow = F.interpolate(self.fluid.smoke[None], size=(H * Z, W * Z), mode="bicubic", align_corners=False)[0]
        light = light + glow.clamp(0, 1.5) * 0.16                                            # the soft glow over the struck keys
        light[:, (KT - 3) * Z:(KT + 2) * Z] += line[:, None, :] * self.line_rows
        veil = self.smoke.light()
        src = light.clone()
        src[:, :KT * Z] += self.prev + 0.5 * veil
        src[:, KT * Z:] += kb * 0.25 + kemit
        e2 = F.avg_pool2d(src[None], 2 * Z)[0]
        envh, envs = blur(e2, 1.5), blur(F.avg_pool2d(e2[None], 2)[0], 4.0)
        # the glass
        idmap, ytop, ybot, play, vel = prep(tt, [p["pack"] for p in self.parts], self.S)
        nrgb, nemit = (torch.empty(3, KT * Z, W * Z, device=DEV) for _ in range(2))
        clear = torch.empty(KT * Z, W * Z, device=DEV)
        t32, by, bx = np.float32(t), 8, 32
        _glass_kernel[(triton.cdiv(W * Z, bx), triton.cdiv(KT * Z, by))](
            nrgb, nemit, clear, idmap, ytop, ybot, play, vel, self.prgb, self.palpha, *self.lane_args, line.contiguous(),
            envs.contiguous(), envh.contiguous(), float(t32 * np.float32(SPEED)), float(np.float32(23) + np.float32(0.5) * t32),
            P=len(self.parts), S=self.S, KT=KT, HZ=KT * Z, WZ=W * Z, Z=Z, BY=by, BX=bx)
        self.prev = nemit
        over = nrgb + veil * (0.15 + 0.85 * clear)[None]
        self.seen = F.avg_pool2d((over + light[:, :KT * Z])[None], Z)[0].clamp(0, 1.4) ** 2.2 * 0.5         # for the keys to mirror
        # the picture: as in fallingnotes_gpu.compose, but the keys mirror by themselves
        img = torch.cat([over, kb], 1) + 2 * light
        emit = light + torch.cat([nemit + 0.12 * veil, kemit], 1)
        e2 = F.avg_pool2d(emit[None], 2 * Z)[0]
        b1 = blur(e2, 3.0)
        e4 = F.avg_pool2d(e2[None], 2)[0]
        b2 = blur(e4, 4.0)
        b3 = blur(F.avg_pool2d(e4[None], 2)[0], 6.0)
        up = lambda b: F.interpolate(b[None], size=(H * Z, W * Z), mode="bilinear", align_corners=False)[0]
        img = img + (0.55 * up(b1) + 0.45 * up(b2) + 0.40 * up(b3))
        ok = torch.isfinite(img).all()
        k = 0.82
        img = torch.where(img < k, img, k + (1 - k) * torch.tanh((img - k) / (1 - k)))
        self.guard.check(tt, nrgb, nemit, light, ok, self.fluid.v, self.fluid.heat, self.smoke.dye, sp.pos, sp.vel)
        return (img.clamp(0, 1) * self.gain[f] * 255 + 0.5).to(torch.uint8).permute(1, 2, 0).contiguous()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("notes")
    ap.add_argument("out")
    ap.add_argument("--audio")
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--dur", type=float)
    ap.add_argument("--still", type=float, nargs="*")
    ap.add_argument("--crf", type=int, default=17)
    ap.add_argument("--warm", type=float, default=4.0)
    ap.add_argument("--encoders", type=int, default=1)
    ap.add_argument("--chunk", type=float, default=5.0)
    a = ap.parse_args()
    if DEV.type != "cuda":
        sys.exit("fallingnotes_glass.py needs a CUDA GPU")
    torch.set_grad_enabled(False)
    spec, dt = json.load(open(a.notes)), 1 / FPS
    if a.still:
        out = {}
        for T in a.still:
            sc, f1, t0 = Scene(spec), int(round(T * FPS)), time.time()
            f0 = max(0, f1 - int(a.warm * FPS))
            for f in range(f0, f1 + 1):
                sc.advance(f, dt)
                if f > f1 - 12:                                       # (the bars' light goes from frame to frame)
                    im = sc.frame(f, dt)
            out[f"{T:g}"] = im.cpu().numpy()
            print(f"{T:g} s: {(time.time() - t0) / (f1 - f0 + 1) * 1000:.1f} ms a step; {sc.guard.report() or 'finite'}", flush=True)
        np.savez_compressed(a.out, **out)
        return
    sc = Scene(spec)
    length = spec["length"] if a.dur is None else min(spec["length"], a.start + a.dur)
    f0, f1 = int(round(a.start * FPS)), int(math.ceil(length * FPS))
    base.W, base.H = W * Z, H * Z                                    # the size the encoder is told
    enc = base.Encoder(a.out, n=a.encoders, chunk=int(round(a.chunk * FPS)), crf=a.crf, audio=a.audio, start=a.start,
                       dur=(f1 - f0) / FPS, threads=max(4, (os.cpu_count() or 8) - 4))
    base.W, base.H = W, H
    bufs = [torch.empty((H * Z, W * Z, 3), dtype=torch.uint8, pin_memory=True) for _ in range(2)]
    pending, t0 = None, time.time()
    for f in range(max(0, f0 - int(a.warm * FPS)), f1):
        sc.advance(f, dt)
        if f < f0 - 12:
            continue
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
