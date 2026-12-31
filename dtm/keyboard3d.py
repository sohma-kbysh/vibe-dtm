#!/usr/bin/env python3
"""
keyboard3d.py -- the keys of a concert grand, ray traced on the GPU, for the falling-notes videos.

    kb = Keyboard(dev)                          # W=1920, H=1080, KT=842
    img = kb.render(press, glow, screen)        # (3, H-KT, W), linear light, before tone mapping

press (88,)       0 = up, 1 = fully down (10 mm at the front edge)
glow (88, 3)      linear RGB of the light of the note sounding on each key, 0 = none
screen (3, KT, W) linear light of the picture above the keys: it is mirrored in the keys and lights them

The scene is measured in millimetres (a white key is 23.5 mm wide): x to the right, y up from the top of
the white keys, z from the fallboard towards the player.  The picture is orthographic along the keys and
tilted by 30 degrees, so each key keeps its lane; across x the rays lean a little outwards, as from a
camera 3 m above the middle, which shows the inner side walls of the black keys.  The tops of the black
keys are centred on their lanes.

Each of the 8 rays of a pixel is intersected exactly with the few keys it can meet: white keys with
notches, rounded edges, an overhanging lip and wooden sides; black keys as tapered, crowned bodies with
a sloping front (Newton steps on a convex function).  Then it is lit by a soft lamp on the upper left
(shadow rays), by a dim room (form factors of the walls around the point), and by the picture above the
keys: a matrix made once says how much each patch of it lights each spot of the keys past the black ones,
so the notes throw smooth coloured light and shadows.  The keys mirror that picture, the lamp and the
keys nearby.  All patterns are fixed: the same keys and picture give the same frame to the last bit.

Levels: white keys at rest are about 0.2-0.25 in the middle and two thirds of that at both ends; glow is meant to
be 0..1 (it is raised to the power 0.6, so that a soft note still shows); screen may hold any values >= 0.

The shader below is written once.  With CUDA and Triton it runs as one GPU kernel; without, the same
functions run on PyTorch tensors (see _TorchTL), slower but with the same picture.

    python keyboard3d.py OUT.npz [--plain]      # self test: a few cases, and the time a frame
"""
from __future__ import annotations

import argparse
import math
import time
import types

import numpy as np
import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
    jit = triton.jit
except ImportError:                                   # no Triton: the shader runs on PyTorch tensors
    triton = tl = None

    def jit(f):
        return f

LO, HI = 21, 108
BLACK_PC = {1, 3, 6, 8, 10}
BLACK_OFF = {1: -0.10, 3: 0.10, 6: -0.12, 8: 0.0, 10: 0.12}
PITCH = 23.5                      # mm, a white key with its gap
NW, NB = 52, 36
S = 8                             # rays a pixel
KL = 5                            # shadow rays to the soft box, per ray
EZ, EX = 32, 960                  # the map of the light that the picture above throws on the keys
WC, BC = 20, 8                    # numbers kept per white and per black key
LEV = 6                           # blurred copies of the picture above the keys


# ------------------------------------------------------------------------------------------------
# The shader.  Literals are in mm; the ones shared with Keyboard.__init__ are marked (*).

@jit
def _sat(x):
    return tl.minimum(tl.maximum(x, 0.0), 1.0)


@jit
def _smooth(a, b, x):
    t = _sat((x - a) / (b - a))
    return t * t * (3.0 - 2.0 * t)


@jit
def _atan(x):
    a = tl.abs(x)
    big = a > 1.0
    z = tl.where(big, 1.0 / tl.maximum(a, 1e-6), a)
    q = z * z
    r = z * (0.99997726 + q * (-0.33262347 + q * (0.19354346 + q * (-0.11643287 + q * (0.05265332 - q * 0.01191911)))))
    r = tl.where(big, 1.57079633 - r, r)
    return tl.where(x < 0, -r, r)


@jit
def _wall(h, c, b1, b2):
    """the share of the sky that an upright wall takes from a level spot: height h, distance c, from b1 to b2 along it"""
    ok = (c > 0) & (h > 0)
    c = tl.maximum(c, 0.05)
    hp = tl.sqrt(h * h + c * c)
    f = 0.1591549 * (_atan(b2 / c) - _atan(b1 / c) - c / hp * (_atan(b2 / hp) - _atan(b1 / hp)))
    return tl.where(ok, tl.maximum(f, 0.0), 0.0)


@jit
def _clip(a, b, t0, t1):
    """cut the ray's stretch t0..t1 to the half space a + t b <= 0"""
    b = tl.where(tl.abs(b) < 1e-5, 1e-5, b)
    t = -a / b
    return tl.where(b < 0, tl.maximum(t0, t), t0), tl.where(b > 0, tl.minimum(t1, t), t1)


@jit
def _black_shadow_soft(x, y, z, dx, dy, dz, cb, kd, soft):
    """how much a black key (base centre cb, dip kd a mm) is in the way of a ray going up"""
    yy = y + kd * (z + 95.0)
    ddy = dy + kd * dz
    rx = x - cb
    t1 = (11.7 - yy) / tl.maximum(ddy, 1e-4)
    t0 = 0.0 * x
    t0, t1 = _clip(rx + 0.16 * yy - 6.55, dx + 0.16 * ddy, t0, t1)
    t0, t1 = _clip(-rx + 0.16 * yy - 6.55, -dx + 0.16 * ddy, t0, t1)
    t0, t1 = _clip(z + 0.5 * yy - 94.4, dz + 0.5 * ddy, t0, t1)
    return _sat((t1 - t0 - 0.2) / soft)


@jit
def _black_shadow(x, y, z, dx, dy, dz, cb, kd):
    return _black_shadow_soft(x, y, z, dx, dy, dz, cb, kd, 1.2)


@jit
def _pit_shadow(x, y, z, dx, dy, dz, xl, xr, yl, yr, kl, kr, bl, br):
    """the same for the white key next door, when this one is down between its neighbours"""
    left = dx < 0
    adx = tl.maximum(tl.abs(dx), 1e-4)
    t = tl.maximum(tl.where(left, x - xl, xr - x), 0.0) / adx
    zz = z + t * dz
    top = tl.where(left, yl - kl * (zz + 95.0), yr - kr * (zz + 95.0))
    free = tl.where(left, bl, br) * tl.where(zz < 96.0, 1.0, 0.0)            # a black key stands there instead
    s = _sat((top - (y + t * dy)) / 1.6) * (1.0 - free) * tl.where(zz < 146.0, 1.0, 0.0)
    return s


@jit
def _tap(tex, lev, r, c, fr, fc, W4: tl.constexpr, H4: tl.constexpr):
    r1 = tl.minimum(r + 1, H4 - 1)
    c1 = tl.minimum(c + 1, W4 - 1)
    b = lev * (H4 * W4)
    o00 = (b + r * W4 + c) * 3
    o01 = (b + r * W4 + c1) * 3
    o10 = (b + r1 * W4 + c) * 3
    o11 = (b + r1 * W4 + c1) * 3
    w00 = (1 - fr) * (1 - fc)
    w01 = (1 - fr) * fc
    w10 = fr * (1 - fc)
    w11 = fr * fc
    R = w00 * tl.load(tex + o00) + w01 * tl.load(tex + o01) + w10 * tl.load(tex + o10) + w11 * tl.load(tex + o11)
    G = w00 * tl.load(tex + (o00 + 1)) + w01 * tl.load(tex + (o01 + 1)) + w10 * tl.load(tex + (o10 + 1)) + w11 * tl.load(tex + (o11 + 1))
    B = w00 * tl.load(tex + (o00 + 2)) + w01 * tl.load(tex + (o01 + 2)) + w10 * tl.load(tex + (o10 + 2)) + w11 * tl.load(tex + (o11 + 2))
    return R, G, B


@jit
def _where_on_screen(x, y, MM: tl.constexpr, W4: tl.constexpr, H4: tl.constexpr):
    c = tl.minimum(tl.maximum(x / (4 * MM) - 0.5, 0.0), W4 - 1.001)
    rr = H4 - 0.5 - y / (4 * MM)
    fade = _smooth(-9.0, 11.0, y) * _sat((rr + 4.0) / 4.0)       # its lower edge is soft in the mirror
    r = tl.minimum(tl.maximum(rr, 0.0), H4 - 1.001)
    c0 = tl.floor(c)
    r0 = tl.floor(r)
    return r0.to(tl.int32), c0.to(tl.int32), r - r0, c - c0, fade


@jit
def _screen(tex, x, y, lod, MM: tl.constexpr, W4: tl.constexpr, H4: tl.constexpr, LEV: tl.constexpr):
    """the picture above the keys at x, height y (mm), between two of its blurred copies"""
    r, c, fr, fc, fade = _where_on_screen(x, y, MM, W4, H4)
    lod = tl.minimum(tl.maximum(lod, 0.0), LEV - 1.001)
    l0 = tl.floor(lod)
    a = lod - l0
    li = l0.to(tl.int32)
    r0, g0, b0 = _tap(tex, li, r, c, fr, fc, W4, H4)
    r1, g1, b1 = _tap(tex, li + 1, r, c, fr, fc, W4, H4)
    return (r0 + a * (r1 - r0)) * fade, (g0 + a * (g1 - g0)) * fade, (b0 + a * (b1 - b0)) * fade


@jit
def _screen1(tex, x, y, lod, MM: tl.constexpr, W4: tl.constexpr, H4: tl.constexpr, LEV: tl.constexpr):
    """the same from the nearest copy"""
    r, c, fr, fc, fade = _where_on_screen(x, y, MM, W4, H4)
    li = tl.floor(tl.minimum(tl.maximum(lod + 0.5, 0.0), LEV - 0.5)).to(tl.int32)
    r0, g0, b0 = _tap(tex, li, r, c, fr, fc, W4, H4)
    return r0 * fade, g0 * fade, b0 * fade


@jit
def _black_f(x, y, z):
    """a black key around its own axis: < 0 inside.  Also its gradient.  Crowned top, tapered sides, sloping
    front, edges rounded; convex, so that Newton's steps from outside never jump over the surface."""
    r = 1.7
    ax = tl.abs(x)
    d1 = y - 12.0 + x * x * 0.0125 + (z - 60.0) * (z - 60.0) * 0.00004
    d2 = (ax - 6.815 + 0.16 * y) * 0.98744
    d3 = (z - 95.0 + 0.42 * y) * 0.92199
    u1 = tl.maximum(d1 + r, 0.0)
    u2 = tl.maximum(d2 + r, 0.0)
    u3 = tl.maximum(d3 + r, 0.0)
    q = tl.sqrt(u1 * u1 + u2 * u2 + u3 * u3 + 1e-9)
    m = tl.maximum(tl.maximum(d1, d2), d3) + r
    f = tl.where(m > 0, q, m) - r
    q = tl.maximum(q, 1e-4)
    g1 = u1 / q
    g2 = u2 / q * 0.98744
    g3 = u3 / q * 0.92199
    sx = tl.where(x < 0, -1.0, 1.0)
    gx = g1 * x * 0.025 + g2 * sx
    gy = g1 + g2 * 0.16 + g3 * 0.42
    gz = g1 * (z - 60.0) * 0.00008 + g3
    return f, gx, gy, gz


@jit
def _plate(x, z, xl, xr, tl_, tr_):
    """the outline of a white key seen from above: how far inside its edge a spot is (mm, < 0 outside), and the
    direction to the nearest edge"""
    r = 1.0
    cx = 0.5 * (xl + xr)
    hx = 0.5 * (xr - xl)
    # the head: full width, from z = 96.6 to the front edge at 146 (*)
    qx = tl.abs(x - cx) - hx + r
    qz = tl.abs(z - 121.3) - 24.7 + r
    # the tail between the black keys
    ct = 0.5 * (tl_ + tr_)
    ht = 0.5 * (tr_ - tl_)
    px = tl.abs(x - ct) - ht + r
    pz = z - 146.0 + r
    ux = tl.maximum(qx, 0.0)
    uz = tl.maximum(qz, 0.0)
    vx = tl.maximum(px, 0.0)
    vz = tl.maximum(pz, 0.0)
    lq = tl.sqrt(ux * ux + uz * uz + 1e-9)
    lp = tl.sqrt(vx * vx + vz * vz + 1e-9)
    sh = lq + tl.minimum(tl.maximum(qx, qz), 0.0) - r
    st = lp + tl.minimum(tl.maximum(px, pz), 0.0) - r
    head = sh < st
    # directions
    hc = (qx > 0) & (qz > 0)
    hgx = tl.where(hc, ux / lq, tl.where(qx > qz, 1.0, 0.0)) * tl.where(x < cx, -1.0, 1.0)
    hgz = tl.where(hc, uz / lq, tl.where(qx > qz, 0.0, 1.0)) * tl.where(z < 121.3, -1.0, 1.0)
    tc = (px > 0) & (pz > 0)
    tgx = tl.where(tc, vx / lp, tl.where(px > pz, 1.0, 0.0)) * tl.where(x < ct, -1.0, 1.0)
    tgz = tl.where(tc, vz / lp, tl.where(px > pz, 0.0, 1.0))
    return -tl.minimum(sh, st), tl.where(head, hgx, tgx), tl.where(head, hgz, tgz)


@jit
def _white_hit(wdat, i, X, z0, s, WC: tl.constexpr):
    """a ray and white key i (0 = the first): the height where it meets the top, whether it does, how far from the
    edge; the height where it meets the side wall that faces the middle of the keyboard, and the front"""
    o = (i + 1) * WC
    xl = tl.load(wdat + o)
    xr = tl.load(wdat + (o + 1))
    tl_ = tl.load(wdat + (o + 2))
    tr_ = tl.load(wdat + (o + 3))
    h0 = tl.load(wdat + (o + 4))
    k = tl.load(wdat + (o + 5))
    y = (h0 - k * (z0 + 95.0)) / (1.0 + 0.57735 * k)
    x = X - s * y
    z = z0 + 0.57735 * y
    e, gx, gz = _plate(x, z, xl, xr, tl_, tr_)
    top = tl.where(e > 0, y, -99.0)
    # side wall: at x = xl if the rays lean to the right, else at xr
    right = s > 0
    xe = tl.where(right, xl, xr)
    notch = tl.where(right, tl_ - xl, xr - tr_) > 0.01
    ss = tl.where(tl.abs(s) < 1e-4, tl.where(right, 1e-4, -1e-4), s)
    yw = (X - xe) / ss
    zw = z0 + 0.57735 * yw
    okw = (yw < h0 - k * (zw + 95.0)) & (yw > -24.0) & (zw < 145.5) & ((zw > 97.0) | (~notch))
    wall = tl.where(okw, yw, -99.0)
    # front
    yf = (146.0 - z0) / 0.57735
    xf = X - s * yf
    yt = h0 - k * 241.0
    okf = (yf <= yt) & (yf > yt - 21.0) & (xf > xl + 0.1) & (xf < xr - 0.1)
    front = tl.where(okf, yf, -99.0)
    return top, e, gx, gz, wall, front


@jit
def _shade(X, V, si, wdat, bdat, jtab, lights, emap, tex, XC: tl.constexpr, MM: tl.constexpr, W4: tl.constexpr,
           H4: tl.constexpr, LEV: tl.constexpr, KL: tl.constexpr, EZ: tl.constexpr, EX: tl.constexpr, SPP: tl.constexpr,
           WC: tl.constexpr, BC: tl.constexpr):
    """the light that comes along the ray through the picture at X, V (mm); si is the number of the ray in its pixel"""
    s = (X - XC) / 3000.0                                       # (*) how much the ray leans outwards
    z0 = (V - 11.5) / 0.8660254                                 # (*) where it meets the plane of the white keys
    T = 0.57735

    # ---- what the ray meets ----
    # the black key: Newton's steps down along the ray
    jl = tl.load(jtab + tl.minimum(tl.maximum((X * (8.0 / 23.5)).to(tl.int32), 0), 415))
    ol = jl * BC
    orr = ol + BC
    cbl = tl.load(bdat + ol)
    cbr = tl.load(bdat + orr)
    kdl = tl.load(bdat + (ol + 1))
    kdr = tl.load(bdat + (orr + 1))
    near_l = (X - cbl) < (cbr - X)
    ob = tl.where(near_l, ol, orr)
    cb = tl.where(near_l, cbl, cbr)
    kb = tl.where(near_l, kdl, kdr)
    y = 0.0 * X + 13.4
    f = y
    nx = y
    ny = y
    nz = y
    for it in range(8):
        z = z0 + T * y
        f, nx, ny, nz = _black_f(X - s * y - cb, y + kb * (z + 95.0), z)
        ny2 = ny
        nz = nz + kb * ny2
        df = nx * s - ny - nz * T                               # change of f along the ray, going down
        y = y - tl.where(f > 0.002, f / tl.maximum(-df, 0.02), 0.0)
        y = tl.maximum(y, -14.0)
    is_b = (f < 0.03) & (y > -13.0)
    yb = tl.where(is_b, y, -98.0)
    bnx = nx
    bny = ny
    bnz = nz

    # the white keys: the one under the ray and the next one outwards
    i0 = tl.minimum(tl.maximum((X / 23.5).to(tl.int32), 0), 51)
    i1 = i0 + tl.where(s > 0, 1, -1)
    ta, ea, gxa, gza, wa, fa = _white_hit(wdat, i0, X, z0, s, WC)
    tb, eb, gxb, gzb, wb, fb = _white_hit(wdat, i1, X, z0, s, WC)
    ya = tl.maximum(tl.maximum(ta, wa), fa)
    yy = tl.maximum(tl.maximum(tb, wb), fb)
    first = ya >= yy
    yw = tl.maximum(ya, yy)
    iw = tl.where(first, i0, i1)
    e = tl.where(first, ea, eb)
    gx = tl.where(first, gxa, gxb)
    gz = tl.where(first, gza, gzb)
    top = tl.where(first, ta, tb)
    wall = tl.where(first, wa, wb)
    front = tl.where(first, fa, fb)
    slip = z0 - T * 17.5 > 148.6                                # the black rail in front of the keys
    y_slip = tl.where(slip, -17.5, -97.0)
    is_slip = (y_slip > yw) & (~is_b)
    is_w = (yw > -90.0) & (yw > yb) & (~is_slip)
    is_b = is_b & (~is_w)
    is_top = is_w & (top >= yw)
    is_front = is_w & (~is_top) & (front >= yw)
    is_side = is_w & (~is_top) & (~is_front)
    nothing = (~is_w) & (~is_b) & (~is_slip)
    gap = tl.where(is_b, _smooth(-3.5, 0.8, yb), 1.0)            # a black key's foot is dark, down between the white ones

    y = tl.where(is_b, yb, tl.where(is_w, yw, tl.where(is_slip, -17.5, -20.0)))
    x = X - s * y
    z = z0 + T * y

    # the white key it is, and its neighbours
    o = (iw + 1) * WC
    xl = tl.load(wdat + o)
    xr = tl.load(wdat + (o + 1))
    bl = tl.load(wdat + (o + 6))                                # 1: a black key on the left
    br = tl.load(wdat + (o + 7))
    h0 = tl.load(wdat + (o + 4))
    k0 = tl.load(wdat + (o + 5))
    yl = tl.load(wdat + (o - WC + 4))
    klw = tl.load(wdat + (o - WC + 5))
    yr = tl.load(wdat + (o + WC + 4))
    krw = tl.load(wdat + (o + WC + 5))
    ytop = h0 - k0 * (z + 95.0)
    below = ytop - y                                            # depth on the front and the sides

    # ---- surface ----
    # white tops: edges rounded by 1 mm, the front edge by 2 mm
    rb = 0.9 + 1.1 * tl.maximum(gz, 0.0)
    sn = _sat(1.0 - e / rb)
    sn = sn * 0.985
    cs = tl.sqrt(1.0 - sn * sn)
    tx = tl.load(wdat + (o + 8))                                # each key sits a hair differently
    tz = tl.load(wdat + (o + 9))
    wnx = gx * sn + tx * cs
    wnz = gz * sn + (tz + k0) * cs
    nx = tl.where(is_b, bnx, tl.where(is_top, wnx, tl.where(is_side, tl.where(s > 0, -1.0, 1.0), 0.0)))
    ny = tl.where(is_b, bny, tl.where(is_top, cs, tl.where(is_front, 0.06, tl.where(is_side, 0.0, 1.0))))
    nz = tl.where(is_b, bnz, tl.where(is_top, wnz, tl.where(is_front, 1.0, 0.0)))
    inv = 1.0 / tl.sqrt(nx * nx + ny * ny + nz * nz + 1e-9)
    nx = nx * inv
    ny = ny * inv
    nz = nz * inv
    # albedo: off-white; wood under the 2.6 mm of white on the sides; black
    wood = tl.where(is_side, _smooth(2.4, 2.9, below), 0.0)
    var = tl.load(wdat + (o + 10))
    hue = tl.load(wdat + (o + 11))
    a_r = tl.where(is_w, (0.86 * (1 - wood) + 0.40 * wood) * var, 0.016)
    a_g = tl.where(is_w, (0.825 * (1 - wood) + 0.26 * wood) * var * (1 - 0.3 * hue), 0.015)
    a_b = tl.where(is_w, (0.745 * (1 - wood) + 0.14 * wood) * var * (1 - hue), 0.0145)

    # ---- the room: dim, a little from everywhere, less where walls stand around the spot ----
    hl = 12.0 - kdl * (z + 95.0) - y
    hr = 12.0 - kdr * (z + 95.0) - y
    dl = x - cbl
    dr = cbr - x
    wl = 6.6 - 0.08 * tl.maximum(hl, 0.0)
    wr = 6.6 - 0.08 * tl.maximum(hr, 0.0)
    occ = _wall(hl, dl - wl, -z, 93.0 - z) + _wall(hr, dr - wr, -z, 93.0 - z)
    occ = occ + _wall(hl, z - 93.0, -dl - wl, -dl + wl) + _wall(hr, z - 93.0, dr - wr, dr + wr)
    # a key that is down lies in a pit between its neighbours
    pl = tl.maximum(yl - klw * (z + 95.0) - y, 0.0) * (1.0 - bl * tl.where(z < 96.0, 1.0, 0.0))
    pr = tl.maximum(yr - krw * (z + 95.0) - y, 0.0) * (1.0 - br * tl.where(z < 96.0, 1.0, 0.0))
    el = tl.maximum(x - xl, 0.0) + 1.0
    er = tl.maximum(xr - x, 0.0) + 1.0
    occ = occ + 0.5 * (1.0 - el / tl.sqrt(el * el + pl * pl)) + 0.5 * (1.0 - er / tl.sqrt(er * er + pr * pr))
    # the fallboard behind
    zb = tl.maximum(z, 0.0)
    hb = tl.maximum(13.5 - y, 0.5)
    back = tl.where(z > 0, 0.5 * (1.0 - zb / tl.sqrt(zb * zb + 2500.0)), 0.5 + 0.5 * tl.minimum(-z / tl.sqrt(z * z + hb * hb), 1.0))
    ao_top = tl.maximum(1.0 - occ - back, 0.0)
    # sides of the white keys: a slit as wide as the gap, open above the neighbour's top
    nb_top = tl.where(s > 0, yl - klw * (z + 95.0), yr - krw * (z + 95.0))
    deep = tl.maximum(nb_top - y, 0.0)
    ao_side = 0.5 * (1.0 - deep / tl.sqrt(deep * deep + 1.0))
    # front: under the lip, and down behind the rail
    ao_front = (0.42 + 0.40 * _smooth(2.4, 10.0, below)) * _smooth(-21.0, -13.0, y)
    ao_front = tl.where(below < 2.5, 0.8 + 0.2 * _smooth(2.5, 1.5, below), ao_front) * 2.2
    ao_b = (0.5 + 0.5 * ny) * (1.0 - back) * (0.75 + 0.25 * _sat(y / 10.0))
    ao = tl.where(is_top, ao_top * (0.5 + 0.5 * ny), tl.where(is_front, ao_front, tl.where(is_side, ao_side, tl.where(is_b, ao_b, 0.12))))
    ao = tl.where(nothing, 0.0, ao)

    # ---- the soft box, upper left and a little behind; shadow rays ----
    key = 0.0 * X
    for q in range(KL):
        p = lights + (si + q * SPP) * 3
        lx = tl.load(p)
        ly = tl.load(p + 1)
        lz = tl.load(p + 2)
        c = tl.maximum(nx * lx + ny * ly + nz * lz, 0.0)
        sh = 1.0 - _black_shadow_soft(x, y, z, lx, ly, lz, cbl, kdl, 2.8)
        sh = sh * (1.0 - _black_shadow_soft(x, y, z, lx, ly, lz, cbr, kdr, 2.8))
        sh = sh * (1.0 - tl.where(is_w, _pit_shadow(x, y, z, lx, ly, lz, xl - 1.0, xr + 1.0, yl, yr, klw, krw, bl, br), 0.0))
        key = key + c * sh
    key = key / KL * _smooth(-13.0, 26.0, z)                    # the soft edge of the fallboard's shadow
    key = tl.where(nothing | is_slip, 0.0, key)

    # ---- the light of the picture above the keys, from the map made in Keyboard.light(): smooth, with the shadows
    # of the black keys in it.  For a black key's side, that on the white key beside it ----
    ec = (x + tl.where(is_b, 8.0 * nx, 0.0)) * (EX / 1222.0) - 0.5
    ec = tl.minimum(tl.maximum(ec, 0.0), EX - 1.001)
    ez = tl.minimum(tl.sqrt(zb / 150.0) * (EZ - 1), EZ - 1.001)
    ec0 = tl.floor(ec)
    ez0 = tl.floor(ez)
    er_, eg_, eb_ = _tap(emap, 0, ez0.to(tl.int32), ec0.to(tl.int32), ez - ez0, ec - ec0, EX, EZ)
    w = tl.where(is_top, 0.35 + 0.65 * ny, tl.where(is_front, 0.35 * ao_front, tl.where(is_side, ao_side, tl.where(is_b, 0.6, 0.0))))
    er_ = er_ * w
    eg_ = eg_ * w
    eb_ = eb_ * w

    # ---- mirror ----
    vn = 1.0 / tl.sqrt(1.0 + s * s + T * T)
    vx = -s * vn
    vy = vn
    vz = T * vn
    nv = tl.maximum(nx * vx + ny * vy + nz * vz, 0.02)
    rx = 2 * nv * nx - vx
    ry = 2 * nv * ny - vy
    rz = 2 * nv * nz - vz
    rough = tl.where(is_b, 0.13, 0.045)
    fc = 1.0 - nv
    fc = fc * fc * fc * fc * fc
    fr = 0.045 + (0.75 - 3.0 * rough) * fc
    tt = tl.maximum(z, 0.5) / tl.maximum(-rz, 0.05)
    lod = 1.4427 * tl.log(rough * tt / (4 * MM) + 0.02) + 1.0
    m_r, m_g, m_b = _screen(tex, x + tt * rx, y + tt * ry - 17.0, lod, MM, W4, H4, LEV)
    up = tl.where(ry > 0, 1.0, 0.0) * tl.where(rz < -0.03, 1.0, 0.0)
    hid = tl.where(is_w, (1.0 - _black_shadow(x, y, z, rx, tl.maximum(ry, 0.01), rz, cbl, kdl)) *
                   (1.0 - _black_shadow(x, y, z, rx, tl.maximum(ry, 0.01), rz, cbr, kdr)), 1.0)
    m_r = m_r * up
    m_g = m_g * up
    m_b = m_b * up
    # the soft box and the room in the mirror
    rl = rx * -0.5300 + ry * 0.8160 + rz * -0.2300              # (*) the middle of the soft box
    box = tl.where(is_b, 0.9 * _smooth(0.80, 1.0, rl) + 0.10 * _smooth(0.2, 1.0, rl), _smooth(0.93, 0.975, rl))
    env = 0.030 + 0.05 * _sat(ry)
    dim = (X - XC) / XC                                         # the room's light falls off to both ends
    dim = 0.76 * (1.0 - 0.36 * dim * dim)
    m_r = (m_r + (3.2 * box + env * 0.9) * dim) * hid
    m_g = (m_g + (2.85 * box + env * 0.95) * dim) * hid
    m_b = (m_b + (2.35 * box + env * 1.10) * dim) * hid
    # rays that go down from a black key's side see the white key beside it
    down = _sat(-ry * 4.0) * tl.where(is_b, 1.0, 0.0)
    lit = tl.where(nx < 0, 1.0, 0.35)
    m_r = m_r * (1 - down) + down * (0.30 * lit * dim + 1.3 * er_)
    m_g = m_g * (1 - down) + down * (0.27 * lit * dim + 1.3 * eg_)
    m_b = m_b * (1 - down) + down * (0.23 * lit * dim + 1.3 * eb_)
    fr = tl.where(is_top | is_b | is_front, fr, tl.where(is_slip, 0.05, 0.0))

    # ---- the light of the note in its key: strongest at the back, thinning out towards the front.  In a white key
    # it shines through and colours the white; on a black one it is a sheen on the top and along the edges ----
    g_r = tl.where(is_b, tl.load(bdat + (ob + 2)), tl.load(wdat + (o + 12)))
    g_g = tl.where(is_b, tl.load(bdat + (ob + 3)), tl.load(wdat + (o + 13)))
    g_b = tl.where(is_b, tl.load(bdat + (ob + 4)), tl.load(wdat + (o + 14)))
    amp = tl.maximum(tl.maximum(g_r, g_g), g_b)
    on = tl.where(nothing | is_slip, 0.0, 1.0) * (1.0 - wood) * (0.30 + 0.70 * _smooth(-8.0, 14.0, z))
    far = _sat(1.0 - zb / 152.0)
    run_w = 0.62 * tl.exp(-zb / 48.0) + 0.38 * far
    far = _sat(1.0 - zb / 104.0)
    run_b = 0.60 * tl.exp(-zb / 40.0) + 0.40 * far
    face = 0.22 + 0.78 * _smooth(0.60, 0.99, ny)
    inside = on * tl.where(is_b, 0.34 * run_b * face, 0.30 * run_w * tl.where(is_front, 0.5, 1.0))
    tint = on * tl.where(is_w, 0.62 * _sat(1.6 * amp) * (0.25 + 0.75 * run_w), 0.0)
    hue = 1.0 / tl.maximum(amp, 1e-4)
    c_r = 1.0 - tint * (1.0 - g_r * hue)
    c_g = 1.0 - tint * (1.0 - g_g * hue)
    c_b = 1.0 - tint * (1.0 - g_b * hue)

    warm = tl.where(is_front, 1.0, 0.0)                         # the fronts see the room, not the cool dark above

    # ---- all together ----
    L_r = (a_r * ((0.40 * key + (0.085 + 0.008 * warm) * ao) * dim * c_r + er_) + fr * m_r + inside * g_r) * gap
    L_g = (a_g * ((0.361 * key + (0.088 + 0.001 * warm) * ao) * dim * c_g + eg_) + fr * m_g + inside * g_g) * gap
    L_b = (a_b * ((0.316 * key + (0.100 - 0.015 * warm) * ao) * dim * c_b + eb_) + fr * m_b + inside * g_b) * gap
    return L_r, L_g, L_b


@jit
def _back(X, V, noise, m_r, m_g, m_b, L_r, L_g, L_b):
    """over the back ends of the keys: the edge of the fallboard and the strip of red felt under it"""
    felt = _smooth(4.95, 4.55, V + 0.25 * noise)
    n = 0.75 + 0.5 * noise
    sh = 0.35 + 0.65 * _smooth(4.8, 3.0, V)
    f_r = 0.085 * n * sh + 0.10 * m_r
    f_g = 0.008 * n * sh + 0.010 * m_g
    f_b = 0.010 * n * sh + 0.012 * m_b
    L_r = L_r + (f_r - L_r) * felt
    L_g = L_g + (f_g - L_g) * felt
    L_b = L_b + (f_b - L_b) * felt
    board = _smooth(2.25, 1.85, V)
    hi = _smooth(0.55, 1.05, V) * _smooth(1.6, 1.15, V)
    L_r = L_r + (0.006 + 0.05 * hi + 0.10 * m_r - L_r) * board
    L_g = L_g + (0.006 + 0.047 * hi + 0.10 * m_g - L_g) * board
    L_b = L_b + (0.007 + 0.043 * hi + 0.10 * m_b - L_b) * board
    return L_r, L_g, L_b


@jit
def _pixel(xi, yi, noise, out_like, spos, wdat, bdat, jtab, lights, emap, tex, XC: tl.constexpr, MM: tl.constexpr,
           W4: tl.constexpr, H4: tl.constexpr, LEV: tl.constexpr, KL: tl.constexpr, EZ: tl.constexpr, EX: tl.constexpr,
           SPP: tl.constexpr, WC: tl.constexpr, BC: tl.constexpr, PX: tl.constexpr):
    R = out_like
    G = out_like
    B = out_like
    for si in range(SPP):
        X = (xi + tl.load(spos + si * 2)) * PX
        V = (yi + tl.load(spos + (si * 2 + 1))) * PX
        r, g, b = _shade(X, V, si, wdat, bdat, jtab, lights, emap, tex, XC, MM, W4, H4, LEV, KL, EZ, EX, SPP, WC, BC)
        lod = 0.0 * X + 2.5
        m_r, m_g, m_b = _screen1(tex, X, 4.0 + 3.0 * V, lod, MM, W4, H4, LEV)
        r, g, b = _back(X, V, noise, m_r, m_g, m_b, r, g, b)
        R = R + r
        G = G + g
        B = B + b
    return R / SPP, G / SPP, B / SPP


@jit
def _kernel(out, noise, spos, wdat, bdat, jtab, lights, emap, tex, W: tl.constexpr, WH: tl.constexpr,
            XC: tl.constexpr, MM: tl.constexpr, W4: tl.constexpr, H4: tl.constexpr, LEV: tl.constexpr,
            KL: tl.constexpr, EZ: tl.constexpr, EX: tl.constexpr, SPP: tl.constexpr, WC: tl.constexpr, BC: tl.constexpr,
            PX: tl.constexpr, BY: tl.constexpr, BX: tl.constexpr):
    xs = tl.program_id(0) * BX + tl.arange(0, BX)
    ys = tl.program_id(1) * BY + tl.arange(0, BY)
    m = (ys[:, None] < WH) & (xs[None, :] < W)
    xi = tl.broadcast_to(xs[None, :], (BY, BX))
    yi = tl.broadcast_to(ys[:, None], (BY, BX))
    offs = yi * W + xi
    n = tl.load(noise + offs, mask=m, other=0.0)
    zero = tl.zeros((BY, BX), tl.float32)
    r, g, b = _pixel(xi.to(tl.float32), yi.to(tl.float32), n, zero, spos, wdat, bdat, jtab, lights, emap, tex, XC, MM,
                     W4, H4, LEV, KL, EZ, EX, SPP, WC, BC, PX)
    tl.store(out + offs, r, mask=m)
    tl.store(out + WH * W + offs, g, mask=m)
    tl.store(out + 2 * WH * W + offs, b, mask=m)


# ------------------------------------------------------------------------------------------------
class _Ptr:
    """a flat tensor that can be read like a pointer: _TorchTL.load(ptr + index)"""

    def __init__(self, t, i=0):
        self.t, self.i = t, i

    def __add__(self, i):
        return _Ptr(self.t, self.i + i)


class _TorchTL:
    """the few functions of triton.language that the shader uses, on PyTorch tensors"""
    int32, float32, constexpr = torch.int32, torch.float32, None
    where, abs, sqrt, exp, log, floor = torch.where, torch.abs, torch.sqrt, torch.exp, torch.log, torch.floor

    @staticmethod
    def load(p):
        return p.t[p.i]

    @staticmethod
    def maximum(a, b):
        if not torch.is_tensor(b):
            return a.clamp(min=b)
        return torch.maximum(a, b)

    @staticmethod
    def minimum(a, b):
        if not torch.is_tensor(b):
            return a.clamp(max=b)
        return torch.minimum(a, b)


def _plain(names):
    """the shader's functions with _TorchTL in place of triton.language"""
    g = {"tl": _TorchTL, "range": range}
    for n in names:
        f = globals()[n]
        f = getattr(f, "fn", f)
        g[n] = types.FunctionType(f.__code__, g, n, f.__defaults__)
    return g


_FUNCS = ["_sat", "_smooth", "_atan", "_wall", "_clip", "_black_shadow_soft", "_black_shadow", "_pit_shadow", "_tap", "_where_on_screen",
          "_screen", "_screen1", "_black_f", "_plate", "_white_hit", "_shade", "_back", "_pixel"]


# ------------------------------------------------------------------------------------------------
def _blur(x, sigma):
    """separable gaussian blur of (3, h, w), edges repeated"""
    r = max(1, int(math.ceil(2.6 * sigma)))
    k = torch.exp(-torch.arange(-r, r + 1, device=x.device, dtype=x.dtype) ** 2 / (2 * sigma * sigma))
    k = k / k.sum()
    y = F.conv2d(F.pad(x[:, None], (r, r, 0, 0), mode="replicate"), k[None, None, None, :])
    return F.conv2d(F.pad(y, (0, 0, r, r), mode="replicate"), k[None, None, :, None])[:, 0]


class Keyboard:
    def __init__(self, dev, W=1920, H=1080, KT=842, plain=False, zoom=1):
        """plain: run the shader on PyTorch tensors even if Triton is there.  zoom: pixels drawn for each of the W x H; the
        picture above the keys is given to render() without it"""
        dev = torch.device(dev)
        self.dev, self.W, self.KT, self.WH = dev, W, KT, H - KT
        self.MM = MM = PITCH * NW / W                            # mm a pixel (of W)
        self.zoom = zoom
        self.fast = triton is not None and dev.type == "cuda" and not plain
        XC = PITCH * NW / 2
        rng = np.random.RandomState(5)
        # ---- the keys ----
        wk, bk, C = [], [], []
        for p in range(LO, HI + 1):
            if p % 12 in BLACK_PC:
                bk.append(p - LO)
                C.append((len(wk) + BLACK_OFF[p % 12]) * PITCH)  # the middle of its lane
            else:
                wk.append(p - LO)
        C = np.array(C)
        cb = C - (C - XC) / 3000.0 * 12.0                        # its base, so that the top is seen in the lane
        w = np.zeros((NW + 2, WC), np.float32)
        w[0, :5] = [-99, -98, -99, -98, -50]
        w[-1, :5] = [2000, 2001, 2000, 2001, -50]
        for i in range(NW):
            xl = i * PITCH + 0.5 + rng.uniform(-0.07, 0.07)
            xr = (i + 1) * PITCH - 0.5 + rng.uniform(-0.07, 0.07)
            near_l = np.where(np.abs(C - i * PITCH) < 4)[0]
            near_r = np.where(np.abs(C - (i + 1) * PITCH) < 4)[0]
            tl_ = cb[near_l[0]] + 6.815 + 1.0 if len(near_l) else xl
            tr_ = cb[near_r[0]] - 6.815 - 1.0 if len(near_r) else xr
            w[i + 1, :12] = [xl, xr, tl_, tr_, rng.uniform(-0.12, 0.12), 0, len(near_l) > 0, len(near_r) > 0,
                             rng.normal(0, 0.004), rng.normal(0, 0.003), 1 + rng.normal(0, 0.012),
                             0.03 * rng.uniform(0, 1)]
        b = np.zeros((NB + 2, BC), np.float32)
        b[0, 0], b[-1, 0] = -500, 2500
        b[1:-1, 0] = cb
        x8 = (np.arange(NW * 8) + 0.5) / 8 * PITCH
        jt = np.searchsorted(cb, x8, side="right").astype(np.int32)       # the last black key left of x (0 = none)
        t = lambda a, dt=torch.float32: torch.tensor(np.ascontiguousarray(a), device=dev, dtype=dt)
        self.w0, self.b0, self.jt = t(w), t(b), t(jt, torch.int32)
        self.wk, self.bk = t(wk, torch.long), t(bk, torch.long)
        # ---- the rays of a pixel, a little wider than the pixel ----
        g = (np.arange(S) + 0.5) / S
        order = np.array([(i * 3 + 1) % S for i in range(S)])
        sp = np.stack([(g - 0.5) * 1.25 + 0.5, (g[order] - 0.5) * 1.25 + 0.5], 1)
        self.spos = t(sp.ravel())
        # ---- directions to the soft box: a disc of 17 degrees; every pixel uses all S * KL of them ----
        L0 = np.array([-0.53, 0.816, -0.23])
        L0 /= np.linalg.norm(L0)
        u = np.cross(L0, [0, 0, 1.0])
        u /= np.linalg.norm(u)
        v = np.cross(L0, u)
        n = S * KL
        k = np.arange(n)
        rad, ang = 0.30 * ((k + 0.5) / n) ** 0.68, k * 2.399963           # brightest in the middle: no hard edge in the shadows
        L = L0 + (rad * np.cos(ang))[:, None] * u + (rad * np.sin(ang))[:, None] * v
        self.lights = t((L / np.linalg.norm(L, axis=1, keepdims=True)).ravel())
        # ---- the felt's nap ----
        r = torch.tensor(rng.rand(1, 1, self.WH, W), device=dev, dtype=torch.float32)
        self.noise = F.avg_pool2d(F.pad(r, (1, 1, 0, 0), mode="replicate"), (1, 3), 1)[0, 0].contiguous()
        if zoom > 1:
            self.noise = F.interpolate(self.noise[None, None], scale_factor=zoom, mode="bilinear", align_corners=False)[0, 0].contiguous()
        # ---- the notes' ends, as seen in the picture just above the keys: (88, W/4) and a height profile ----
        self.W4, self.H4 = W // 4, (KT // 32) * 8
        xc = (torch.arange(self.W4, device=dev) + 0.5) * 4 * MM
        ctr = np.zeros(88)
        ctr[wk] = (np.arange(NW) + 0.5) * PITCH
        ctr[bk] = C
        half = np.full(88, 9.0)
        half[bk] = 6.0
        dd = (xc[None] - t(ctr)[:, None]).abs()
        self.lane = torch.sigmoid((t(half)[:, None] - dd) / 0.8)
        up = (torch.arange(self.H4, device=dev).flip(0) + 0.5) * 4 * MM
        self.lane_up = torch.exp(-(up / 16.0) ** 2)
        self.args = dict(XC=XC, MM=MM, W4=self.W4, H4=self.H4, LEV=LEV, KL=KL, EZ=EZ, EX=EX, SPP=S, WC=WC, BC=BC, PX=MM / zoom)
        self.transport(cb)
        self.fn = None if self.fast else _plain(_FUNCS)["_pixel"]
        yi, xi = torch.meshgrid(torch.arange(self.WH * zoom, device=dev, dtype=torch.float32),
                                torch.arange(W * zoom, device=dev, dtype=torch.float32), indexing="ij")
        self.xi, self.yi = xi, yi

    def transport(self, cb):
        """how much each patch of the picture (17 bands of rows, W/8 columns) lights each spot of a map of the white
        keys' plane (EZ rows, denser at the back, x EX columns), past the black keys: a matrix, made once"""
        dev, MM = self.dev, self.MM
        self.bands = [0, 1, 2, 3, 4, 6, 8, 11, 15, 20, 27, 36, 48, 64, 84, 110, 150, self.H4]
        sub = 3 if dev.type == "cuda" else 1
        ys, ds = [], []                                          # heights in each band, and the height each stands for
        for lo, hi in zip(self.bands, self.bands[1:]):
            q = (np.arange(sub) + 0.5) / sub
            ys.append(17.0 + (lo + q * (hi - lo)) * 4 * MM)
            ds.append(np.full(sub, (hi - lo) * 4 * MM / sub))
        t = lambda a: torch.tensor(np.asarray(a), device=dev, dtype=torch.float32)
        cols = 4                                                 # places along x in a patch
        ye, da = t(np.concatenate(ys)), t(np.concatenate(ds)) * 8 * MM / cols
        xe = (torch.arange(self.W // 8 * cols, device=dev) + 0.5) * 8 * MM / cols
        xs = (torch.arange(EX, device=dev) + 0.5) * (PITCH * NW / EX)
        cbt = t(np.concatenate([[-900, -800], cb, [2500, 2600]]))
        j = torch.searchsorted(cbt, xs)
        shadow = _plain(_FUNCS)["_black_shadow_soft"]
        rows = []
        for iz in range(EZ):
            z = torch.tensor(150.0 * (iz / (EZ - 1)) ** 2, device=dev)
            dx = xe[None, None, :] - xs[:, None, None]
            r2 = dx * dx + ye[None, :, None] ** 2 + z * z
            k = ye[None, :, None] * z / (math.pi * r2 * r2) * da[None, :, None]
            inv = 1.0 / torch.sqrt(r2)
            for o in (-2, -1, 0, 1):                             # the two black keys on either side
                k = k * (1.0 - shadow(xs[:, None, None], 0.0 * inv, z, dx * inv, ye[None, :, None] * inv, -z * inv,
                                      cbt[j + o][:, None, None], 0.0, 2.5))
            rows.append(k.reshape(EX, len(ye) // sub, sub, -1, cols).sum((2, 4)).reshape(EX, -1))
        self.half = torch.float16 if dev.type == "cuda" else torch.float32    # half the memory to read in each frame
        self.T = torch.stack([(k * 1024).to(self.half) for k in rows]).reshape(EZ * EX, -1)

    def light(self, x):
        """the map of the light on the white keys from the picture x (3, h, w) at a quarter of its size"""
        x = F.avg_pool2d(x.flip(1), (1, 2))
        e = torch.stack([x[:, a:b].mean(1) for a, b in zip(self.bands, self.bands[1:])], 1)
        return ((self.T @ (e.reshape(3, -1).T / 16).to(self.half)).float() / 64).contiguous()

    def pyramid(self, screen, glow):
        """copies of the picture above the keys at a quarter of its size, each blurred twice as wide as the last
        (4, 8 ... 128 px), with the ends of the sounding notes added at the bottom: (LEV, h, w, 3);
        and the light they throw on the keys"""
        x = F.avg_pool2d(screen[:, self.KT - self.H4 * 4:], 4)
        x = x + 0.6 * (glow.T @ self.lane)[:, None, :] * self.lane_up[None, :, None]
        emap = self.light(x)
        out = [_blur(x, 0.8)]
        y = out[0]
        out.append(_blur(y, 1.7))
        y = out[1]
        for _ in range(2, LEV):
            y = _blur(F.avg_pool2d(y, 2), 1.7) if y.shape[1] > 26 else _blur(y, 3.4)
            out.append(F.interpolate(y[None], size=(self.H4, self.W4), mode="bilinear", align_corners=False)[0])
        return torch.stack(out).permute(0, 2, 3, 1).contiguous(), emap

    @torch.no_grad()
    def render(self, press, glow, screen):
        press, glow = press.float(), glow.float()
        glow = glow * glow.amax(1, keepdim=True).clamp(min=1e-4) ** -0.4          # a soft note still shows on its key
        w, b = self.w0.clone(), self.b0.clone()
        w[1:-1, 5] = press[self.wk] * (10.0 / 241.0)             # mm of dip a mm from the pivot, 95 mm behind the fallboard
        w[1:-1, 12:15] = glow[self.wk]
        b[1:-1, 1] = press[self.bk] * (9.5 / 190.0)
        b[1:-1, 2:5] = glow[self.bk]
        tex, emap = self.pyramid(screen.float(), glow)
        if self.fast:
            w_, h_ = self.W * self.zoom, self.WH * self.zoom
            out = torch.empty(3, h_, w_, device=self.dev)
            by, bx = 8, 32
            _kernel[(triton.cdiv(w_, bx), triton.cdiv(h_, by))](
                out, self.noise, self.spos, w, b, self.jt, self.lights, emap, tex, W=w_, WH=h_,
                BY=by, BX=bx, **self.args)
            return out
        P = lambda a: _Ptr(a.reshape(-1))
        r = self.fn(self.xi, self.yi, self.noise, torch.zeros_like(self.xi), P(self.spos), P(w), P(b), P(self.jt),
                    P(self.lights), P(emap), P(tex), **self.args)
        return torch.stack(r)


# ------------------------------------------------------------------------------------------------
def display(x):
    """linear light to the picture, with the curve of fallingnotes_fluid.py (used by the self test)"""
    x = 1.15 * x
    return ((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14)).clamp(0, 1) ** (1 / 2.2)


def _test_screen(dev, bars, W=1920, KT=842):
    """glowing glass bars on black: (key 0..87, bottom px above the keys, length px, rgb)"""
    ww = W / 52
    ctr, wi = {}, 0
    for p in range(LO, HI + 1):
        if p % 12 in BLACK_PC:
            ctr[p - LO] = ((wi + BLACK_OFF[p % 12]) * ww, 0.26 * ww)
        else:
            ctr[p - LO] = ((wi + 0.5) * ww, 0.40 * ww)
            wi += 1
    x = torch.arange(W, device=dev, dtype=torch.float32)[None] + 0.5
    y = KT - torch.arange(KT, device=dev, dtype=torch.float32)[:, None] - 0.5
    img = torch.zeros(3, KT, W, device=dev)
    for k, y0, ln, col in bars:
        c, h = ctr[k]
        qx, qy = (x - c).abs() - h + 7, (y - y0 - ln / 2).abs() - ln / 2 + 7
        d = torch.sqrt(qx.clamp(min=0) ** 2 + qy.clamp(min=0) ** 2) + torch.maximum(qx, qy).clamp(max=0) - 7
        body = torch.sigmoid(-d * 2) * (0.75 + 0.9 * torch.exp(-(d / 2.5) ** 2) + 0.25 * torch.sin(y / 17 + x / 9))
        halo = 0.10 * torch.exp(-d.clamp(min=0) / 14) + 0.03 * torch.exp(-d.clamp(min=0) / 60)
        img += torch.tensor(col, device=dev)[:, None, None] * (body + halo)
    return img


ORANGE, BLUE, CYAN, WHITE = (1.0, 0.36, 0.08), (0.10, 0.28, 1.0), (0.35, 0.85, 1.0), (1.0, 0.9, 0.75)


def cases(dev):
    """name, press, glow, screen"""
    def mk(held, extra=()):
        press, glow = torch.zeros(88, device=dev), torch.zeros(88, 3, device=dev)
        bars = list(extra)
        for k, p, col in held:
            press[k] = p
            glow[k] = torch.tensor(col, device=dev)
            bars.append((k, 0, 160, col))
        return press, glow, _test_screen(dev, bars)
    falling = [(27, 300, 120, ORANGE), (44, 230, 200, BLUE), (52, 420, 160, CYAN), (61, 150, 90, CYAN), (36, 90, 60, ORANGE)]
    zero = torch.zeros(88, device=dev), torch.zeros(88, 3, device=dev)
    yield "dark", *zero, torch.zeros(3, 842, 1920, device=dev)
    yield "none", *zero, _test_screen(dev, falling)
    yield "single", *mk([(39, 1.0, ORANGE), (66, 1.0, CYAN)], falling)
    yield "chord", *mk([(39, 1.0, ORANGE), (40, 1.0, ORANGE), (43, 1.0, ORANGE), (44, 0.6, BLUE), (46, 1.0, BLUE),
                        (49, 1.0, CYAN), (15, 1.0, ORANGE), (75, 1.0, CYAN), (76, 0.5, CYAN)], falling)
    press, glow, _ = mk([(39, 0.55, ORANGE), (40, 0.35, ORANGE), (42, 0.15, BLUE), (49, 0.5, CYAN), (51, 0.2, CYAN)])
    yield "release", press, 0.35 * glow, _test_screen(dev, falling)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--plain", action="store_true", help="the shader on PyTorch tensors, without Triton")
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    kb = Keyboard(dev, plain=a.plain)
    out = {}
    for name, press, glow, screen in cases(dev):
        img = kb.render(press, glow, screen)
        assert bool(torch.isfinite(img).all()), name
        print(f"{name:8s} min {img.min().item():.4f} max {img.max().item():.3f} mean {img.mean().item():.4f}")
        full = torch.cat([screen, img], 1)
        out[name] = (display(full) * 255 + 0.5).to(torch.uint8).permute(1, 2, 0).cpu().numpy()
    if dev.type == "cuda":
        n = 5 if a.plain else 10
        for _ in range(3):
            kb.render(press, glow, screen)
        ms = []
        for _ in range(1 if a.plain else 20):                    # the quickest of 20 runs of 10: the GPU is shared
            torch.cuda.synchronize()
            t0 = time.time()
            for _ in range(n):
                kb.render(press, glow, screen)
            torch.cuda.synchronize()
            ms.append((time.time() - t0) / n * 1000)
        print(f"{min(ms):.2f} ms a frame, median {sorted(ms)[len(ms) // 2]:.2f} ({'plain PyTorch' if a.plain else 'Triton kernel'})")
        same = bool((kb.render(press, glow, screen) == kb.render(press, glow, screen)).all())
        print("two frames with the same keys and picture are", "identical" if same else "DIFFERENT")
    np.savez_compressed(a.out, **out)


if __name__ == "__main__":
    main()
