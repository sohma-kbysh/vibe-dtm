#!/usr/bin/env python3
"""
fallingnotes_bright.py -- the falling notes on black, all in the colours of the hands: glossy bars, a flash where a note
meets its key, bright keys that take the note's colour, thin lines for the octaves and the bars of the score.

    python fallingnotes_bright.py notes.json OUT.mp4 [the options of fallingnotes_fluid.py]        (ZOOM=2: 3840 x 2160)

Notes, air, sparks and the ray-traced keys are those of fallingnotes_fluid.py; this file paints them another way.  The
line over the keys, the lines behind the notes and the flash take their tint from the parts' colours.  notes.json may
have "bars": the seconds at which the bars of the score begin.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

import fallingnotes_fluid as fluid
from fallingnotes_fluid import CELL, CX, DEV, FPS, H, IS_BLACK, KT, LO, RADIUS, SPEED, TOP, W, WW, Z, blur

fluid.HALF_W = torch.where(IS_BLACK, 0.32 * WW, 0.465 * WW)                 # as wide as the keys, almost
UP, DOWN = 170, 26                                                         # the flash reaches this far from the keys' edge


def bursts(n=6, seed=2):
    """white-hot flashes with uneven tongues: (n, (UP + DOWN) Z, 360 Z)"""
    g = torch.Generator(device="cpu").manual_seed(seed)
    y = ((torch.arange((UP + DOWN) * Z) + 0.5) / Z - UP)[:, None]
    x = ((torch.arange(360 * Z) + 0.5) / Z - 180)[None]
    r, th = torch.sqrt(x * x + y * y), torch.atan2(-y, x)
    out = []
    for _ in range(n):
        ray = torch.zeros_like(r)
        for _ in range(17):                                                                 # tongues, wide at the root
            at, wide, ln = torch.rand(3, generator=g).tolist()
            at, wide, ln = math.pi * (0.06 + 0.88 * at), 3.0 + 3.5 * wide, 24 + 44 * ln ** 1.5
            along, side = r * torch.cos(th - at), r * torch.sin(th - at)
            t = (along / ln).clamp(0, 1)
            ray = torch.maximum(ray, torch.exp(-(side / (wide * (1 - t) + 0.6)) ** 2) * (1 - t) ** 0.8 * (along > 0))
        flat = torch.sqrt((x / 1.35) ** 2 + y * y)
        core = 1.6 * torch.exp(-(flat / 17) ** 2) + 0.60 * torch.exp(-(flat / 32) ** 2) + 0.17 * torch.exp(-(flat / 66) ** 2)
        out.append((core + 0.85 * ray) * torch.exp(-(y.clamp(min=0) / 11) ** 2))
    return torch.stack(out).to(DEV)


class Scene(fluid.Scene):
    def __init__(self, spec):
        super().__init__(spec)
        self.masks()
        c = torch.tensor([fluid.lin(p["color"]) for p in spec["parts"]], device=DEV)
        c = (c / c.amax(1, keepdim=True)).mean(0)
        self.tone = (c / c.max())[:, None, None]                                          # what the hands' colours share
        x = self.x
        edge = [k for k in range(88) if (k + LO) % 12 in (0, 5)]                          # left of every C and F
        self.lines = sum(torch.exp(-((x - (CX[k] - WW / 2)) / 0.85) ** 2) for k in edge)[None]
        self.bars_at = torch.tensor(spec.get("bars", []) or [-99.0], device=DEV, dtype=torch.float64)
        b = bursts()
        i = ((x[None] - CX[:, None] + 180) * Z).long()
        on = (i >= 0) & (i < 360 * Z)
        self.burst = b[:, :, i.clamp(0, 360 * Z - 1)] * on                                         # (n, rows, 88, W)
        self.flash = torch.zeros(88, device=DEV)
        self.hue = torch.zeros(88, 3, device=DEV)
        far = ((x - W / 2) / (W / 2)) ** 2
        self.even = 1 / (1 - 0.36 * far)                                                   # the room's light, the same all along
        self.shadows = []
        for c, mask, _ in self.captions:
            m = torch.zeros(1, H * Z, W * Z, device=DEV)
            m[:, c["y"] * Z:(c["y"] + c["h"]) * Z, c["x"] * Z:(c["x"] + c["w"]) * Z] = mask
            self.shadows.append((1.6 * blur(m, 5.0 * Z) + 1.3 * blur(m, 22.0 * Z)).clamp(0, 1))

    def masks(self):
        """where the picture of the keys shows each white key's white, and each black key: (88, (H - KT) Z, W Z)"""
        none, z = torch.zeros(88, 3, device=DEV), torch.zeros(3, KT, W, device=DEV)
        plain = self.board.render(none[:, 0], none, z).sum(0)
        keep = self.board.w0.clone()
        self.board.w0[:, 10] = 0                                                            # white keys without their white
        white = (1 - self.board.render(none[:, 0], none, z).sum(0) / plain.clamp(min=1e-5)).clamp(0, 1)
        self.board.w0 = keep
        white = ((white - 0.25) / 0.5).clamp(0, 1)
        d = (self.x[None] - CX[:, None]).abs()
        lane_w = ((WW / 2 - 0.4 - d) * Z + 0.5).clamp(0, 1) * ~IS_BLACK[:, None]
        lane_b = ((0.30 * WW - d) * Z + 0.5).clamp(0, 1) * IS_BLACK[:, None]
        y = (torch.arange((H - KT) * Z, device=DEV)[:, None] + 0.5) / Z
        fall = 1 - 0.22 * (y / (H - KT)) ** 1.5
        self.on_white = lane_w[:, None, :] * (white * fall * (y > 7))[None]
        self.on_black = lane_b[:, None, :] * ((1 - white) * (y > 8) * (y < 150) * (1 - 0.45 * y / 150))[None]

    def advance(self, f, dt):
        super().advance(f, dt)
        tt = torch.tensor(f / FPS, dtype=torch.float64, device=DEV)
        i, ok = self.window(tt)
        age, left = (tt - self.s[i]).float(), (self.e[i] - tt).float()
        on = (ok & (age >= 0) & (left > 0)).float()
        a = on * (0.45 + 0.55 * self.vel[i]) * (0.24 + 0.95 * torch.exp(-age.clamp(0, 9) / 0.11))
        now = torch.zeros(88, device=DEV).scatter_reduce(0, self.k[i], a, "amax")
        self.flash = torch.maximum(now, self.flash * math.exp(-dt / 0.05))
        w = on * (1 + self.vel[i])
        tot = torch.zeros(88, device=DEV).index_add(0, self.k[i], w)
        c = torch.zeros(88, 3, device=DEV).index_add(0, self.k[i], self.rgb[i] * w[:, None]) / tot.clamp(min=1e-6)[:, None]
        self.hue = torch.where(tot[:, None] > 0, c, self.hue)

    def notes(self, tt):
        """over the notes area: cover, distance inside the edge, below the tail and above the head (px), across, light, colour"""
        i, ok = self.window(tt)
        s, e = (self.s[i] - tt).float(), (self.e[i] - tt).float()
        ybot, ytop = KT - s * SPEED, KT - e * SPEED + 2.5
        ytop = torch.minimum(ytop, ybot - 13)
        y, k, vel = self.y[None], self.k[i], self.vel[i]
        below, above = ybot[:, None] - y, y - ytop[:, None]
        inside = torch.where(ok[:, None], torch.minimum(below, above), torch.full_like(below, -99.0))
        edge = torch.full((88, KT * Z), -99.0, device=DEV).scatter_reduce(0, k[:, None].expand_as(inside), inside, "amax")
        mine = ((inside >= edge[k] - 1e-3) & (inside > -2)).float()
        tot = torch.zeros(88, KT * Z, device=DEV).index_add(0, k, mine).clamp(min=1)[..., None]
        sounding = ((s <= 0) & (e > 0)).float()[:, None]
        light = (0.80 + 0.20 * vel)[:, None] * (1 + sounding * (0.10 + 0.55 * torch.exp(-(KT - y) / 120)))
        down = above / (ybot - ytop).clamp(min=1)[:, None]                                  # 0 at the tail, 1 at the head
        what = torch.stack([above, down.clamp(0, 1), light, *(self.rgb[i][:, c, None].expand(-1, KT * Z) for c in range(3))], -1) * mine[..., None]
        what = torch.zeros(88, KT * Z, 6, device=DEV).index_add(0, k, what) / tot
        out = torch.zeros(9, KT * Z, W * Z, device=DEV)
        for lane, d in self.lanes:
            half = fluid.HALF_W[lane]
            ex, ey = (half - d)[None], edge[lane].T
            cx, cy = (RADIUS - ex).clamp(min=0), (RADIUS - ey).clamp(min=0)
            dist = torch.where((ex < RADIUS) & (ey < RADIUS), RADIUS - torch.sqrt(cx * cx + cy * cy), torch.minimum(ex.expand_as(ey), ey))
            a = (dist * Z + 0.5).clamp(0, 1)[None]
            across = ((self.x - CX[lane]) / half)[None, None].expand(1, KT * Z, W * Z)
            out = out * (1 - a) + a * torch.cat([torch.ones_like(a), dist[None].clamp(min=0), across, what[lane].permute(2, 1, 0)])
        return out

    def frame(self, f, dt):
        tt = torch.tensor(f / FPS, dtype=torch.float64, device=DEV)
        sec, Y = f / FPS, self.Y
        b = self.notes(tt)
        alpha, inv = b[0], 1 / b[0].clamp(min=1e-3)
        dist, across, above, down, light, col = b[1] * inv, b[2] * inv, b[3] * inv, b[4] * inv, b[5] * inv, b[6:9] * inv[None]
        self.body = F.avg_pool2d(F.pad(alpha[None, None], (0, 0, TOP * Z, 0)), CELL * Z)[0, 0]
        veil = self.smoke()
        # behind the notes: black, the lines, the smoke, the notes' shadows
        d = (self.bars_at - tt).float()
        d = d[(d > -0.02) & (d < KT / SPEED + 0.05)]
        line = 0.030 * self.lines.expand(KT * Z, W * Z)
        for v in d.tolist():
            line = line + 0.045 * torch.exp(-((Y - (KT - v * SPEED)) / 0.9) ** 2)
        img = line[None] * (0.45 + 0.55 * self.tone) + veil
        cast = F.interpolate(alpha[None, None], size=(KT // 2, W // 2), mode="area")[0]
        cast = F.interpolate(blur(cast, 3.6)[None], size=(KT * Z, W * Z), mode="bilinear", align_corners=False)[0]
        cast = torch.roll(cast, (5 * Z, 2 * Z), (1, 2))
        img = img * (1 - 0.62 * cast.clamp(0, 1))
        # glossy, light: white from the tail and the upper left, the hand's colour towards the head and the edge
        top = col.amax(0, keepdim=True)
        pure = (col / top.clamp(min=1e-4)) ** 1.45
        gloss = 0.60 * torch.exp(-above / 24) + 0.30 * (1 - down) ** 1.6 + 0.16 * (-across).clamp(0, 1)
        gloss = (0.05 + gloss).clamp(0, 0.86) * (1 - torch.exp(-dist / 2.2))
        rim = torch.exp(-((dist - 1.3) / 1.0) ** 2)
        skin = pure * (1 - gloss) + gloss
        skin = skin * (0.93 + 0.12 * torch.exp(-((across + 0.25) / 0.5) ** 2)) + rim * (0.20 + 0.25 * pure)
        skin = skin * light * 1.30
        img = img * (1 - 0.95 * alpha) + skin * alpha
        glints = self.embers(sec, dt)[:, :KT * Z]
        glints = 0.12 * glints + 1.2 * blur(glints, 1.7 * Z)
        img = img + 1.1 * (0.8 * glints + 0.2 * glints.amax(0, keepdim=True))
        # the line where the notes meet the keys
        gap = KT - Y
        rail = torch.exp(-((gap - 2.0) / 1.9) ** 2)
        img = img * (1 - 0.7 * rail) + rail * (0.15 + 0.85 * self.tone) * 0.9 \
            + 0.05 * torch.exp(-gap / 14) * self.tone
        img = img + self.shine[:, None] * (0.50 * torch.exp(-gap / 5.0) + 0.10 * torch.exp(-gap / 30))[None]
        # the keys: ray traced, then bright and clear
        seen = 0.10 * img + 0.55 * skin * alpha
        seen = seen if Z == 1 else F.avg_pool2d(seen[None], Z)[0]
        kb = self.board.render(self.press, self.glow, seen)
        kb = (kb * self.even * torch.tensor([0.955, 1.0, 1.10], device=DEV)[:, None, None]).clamp(min=0)
        most = kb.amax(0, keepdim=True)
        kb = 36 * kb ** 1.55 * most / (most + 0.045)
        pure_k = (self.hue / self.hue.amax(1, keepdim=True).clamp(min=1e-4)) ** 1.8           # deeper than the bars, on the white
        held = self.press.clamp(0, 1)
        white, black = torch.einsum("k,kyx->yx", 0.96 * held, self.on_white), torch.einsum("k,kc,kyx->cyx", held, pure_k, self.on_black)
        dye = torch.einsum("k,kc,kyx->cyx", 0.96 * held, 0.05 + 0.62 * pure_k, self.on_white)
        kb = kb * (1 - white + dye) + 0.42 * black
        kb[:, :10 * Z] = kb[:, :10 * Z].mean(0, keepdim=True) * self.tone * 0.5                    # the felt, in the same tone
        full = torch.cat([img, kb], 1)
        # the flash
        m = int(f / 3)
        amp = self.flash * (1 + 0.10 * torch.sin(sec * 47 + torch.arange(88, device=DEV) * 1.7))
        which = (m + torch.arange(88, device=DEV) * 5) % len(self.burst)
        tint = 0.72 + 0.28 * self.hue / self.hue.amax(1, keepdim=True).clamp(min=1e-4)
        shape = self.burst[which, :, torch.arange(88, device=DEV)]                         # (88, rows, W)
        hot = torch.einsum("k,kc,kyx->cyx", amp, tint, shape) * 2.6
        full[:, (KT - UP) * Z:(KT + DOWN) * Z] += hot
        emit = torch.cat([alpha * skin * 0.30 + 0.35 * veil + 0.6 * glints, torch.zeros_like(kb)], 1)
        emit[:, (KT - UP) * Z:(KT + DOWN) * Z] += 0.5 * hot
        e2 = F.avg_pool2d(emit[None], 2 * Z)[0]
        b1 = blur(e2, 3.0)
        e4 = F.avg_pool2d(e2[None], 2)[0]
        b2 = blur(e4, 5.0)
        e8 = F.avg_pool2d(e4[None], 2)[0]
        b3 = blur(e8, 10.0)
        up = lambda b: F.interpolate(b[None], size=(H * Z, W * Z), mode="bilinear", align_corners=False)[0]
        full = full + 0.16 * up(b1) + 0.16 * up(b2) + 0.16 * up(b3)
        ok = torch.isfinite(full).all()
        full = (full * (2.51 * full + 0.03)) / (full * (2.43 * full + 0.59) + 0.14)
        full = full.clamp(0, 1) ** (1 / 2.2)
        for (cap, mask, rgb), dark in zip(self.captions, self.shadows):
            g = min(1.0, (sec - cap["t0"]) / cap["fade"], (cap["t1"] - sec) / cap["fade"])
            if g > 0:
                g = g * g * (3 - 2 * g)
                full = full * (1 - 0.62 * g * dark)
                ys, xs = slice(cap["y"] * Z, (cap["y"] + cap["h"]) * Z), slice(cap["x"] * Z, (cap["x"] + cap["w"]) * Z)
                full[:, ys, xs] += (rgb - full[:, ys, xs]) * mask * g
        gain = min(1.0, sec / 0.8)
        if self.fade and sec > self.fade[0]:
            gain = max(0.0, 1 - (sec - self.fade[0]) / (self.fade[1] - self.fade[0])) ** 1.5
        self.guard.check(tt, ok, self.air.v, self.air.dye)
        return (full * gain * 255 + 0.5 + self.dither[None] * (gain > 0)).clamp(0, 255).to(torch.uint8).permute(1, 2, 0).contiguous()


if __name__ == "__main__":
    fluid.main(Scene)
