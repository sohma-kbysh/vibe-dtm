"""Route 10 concert scene with the red and white ball from the supplied references."""

import numpy as np
import torch
import torch.nn.functional as F
from concert_stage import Stage as Studio, spot


def rgb(r, g, b):
    return np.array([r, g, b], dtype="f")[:, None, None]


def surface(materials=False):
    # Orthographic view in units of the outer shell radius. Button axis faces
    # slightly to the left. Trace the convex shell, recessed band and bezel.
    radius = 310
    y, x = np.mgrid[-radius:radius, -radius:radius].astype("f")
    x = (x + 0.5) / radius
    y = (y + 0.5) / radius
    rho = np.hypot(x, y)
    z = np.sqrt((1 - rho * rho).clip(0))
    tilt = 0.065
    yaw = -0.315
    across = x * np.cos(tilt) - y * np.sin(tilt)
    down = y * np.cos(tilt) + x * np.sin(tilt)
    axis = down - 0.067 * z
    seam = np.abs(axis) - 0.105
    gap = seam < 0
    rad = np.where(gap, 0.974, 1 - 0.008 * spot(seam, 0.013))
    mask = np.clip((rad - rho) * radius + 0.5, 0, 1)
    depth = np.sqrt(np.maximum(0, rad**2 - rho**2))
    # Intersect a turned metal housing with a convex face in local coordinates.
    # Solve for the tilted radial coordinate by iterating along the camera ray.
    button_y = down - 0.064
    face = depth.copy()
    for _ in range(7):
        local = across * np.cos(yaw) - face * np.sin(yaw)
        d = np.hypot(local, button_y)
        cap = 1.024 - 0.38 * d * d + 0.011 * spot(d - 0.393, 0.014) + 0.028 * spot(d - 0.236, 0.046)
        cap += 0.049 * np.clip((0.19 - d) / 0.018, 0, 1) + 0.014 * spot(d, 0.14)
        cap -= 0.014 * spot(d - 0.194, 0.009) + 0.013 * spot(d - 0.368, 0.01)
        hit = (cap - across * np.sin(yaw)) / np.cos(yaw)
        face = np.where(d < 0.413, np.maximum(depth, hit), depth)
    button = (d < 0.413) & (face > depth)
    if materials:
        return mask * (~gap) * (~button), axis < 0, x, y, z
    depth = np.where(button, face, depth)
    # Normals for turned surfaces and rounded edges, analytic normals elsewhere.
    gy, gx = np.gradient(depth * radius)
    scale = np.sqrt(1 + gx**2 + gy**2)
    nx, ny, nz = -gx / scale, -gy / scale, 1 / scale
    rx, ry, rz = 2 * nz * nx, 2 * nz * ny, 2 * nz * nz - 1
    key = np.maximum(0, -0.58 * nx - 0.70 * ny + 0.42 * nz)
    rim = np.maximum(0, 0.9 * nx - 0.4 * ny)
    red = rgb(0.81, 0.045, 0.058) * (0.34 + 0.67 * key + 0.12 * rim) + rgb(0.14, 0.022, 0.035) * nz
    white = rgb(0.96, 0.95, 0.93) * (0.33 + 0.35 * key + 0.25 * nz - 0.15 * ny + 0.14 * rim + 0.115 * (-nx))
    body = np.where(axis < 0, red, white)
    body *= 1 - 0.32 * spot(seam, 0.015) - 0.32 * spot(d - 0.413, 0.023)
    black = rgb(0.16, 0.16, 0.16) * (0.29 + 0.64 * key + 0.42 * rim)
    body = np.where(gap, black * (1 - 0.68 * spot(seam, 0.03)), body)
    bezel = black * (1 + 0.65 * spot(d - 0.25, 0.035))
    bezel += rgb(0.64, 0.62, 0.60) * (0.14 + 0.8 * key) * spot(d - 0.399, 0.007)
    bezel += rgb(0.47, 0.47, 0.47) * key * spot(d - 0.226, 0.029)
    bezel *= 1 - 0.76 * spot(d - 0.37, 0.013) - 0.65 * spot(d - 0.195, 0.011)
    pearl = rgb(1, 0.995, 0.975) * (0.42 + 0.35 * key + 0.19 * nz - 0.98 * button_y)
    body = np.where(button, np.where(d < 0.18, pearl, bezel), body)

    # Studio softboxes reflected in the clear coat.
    def studio(a, b, w, h, k):
        return np.exp(-np.abs((rx - a) / w) ** k - np.abs((ry - b) / h) ** k) * np.clip(
            (rz + 0.43) / 0.49, 0, 1
        )

    body += rgb(1, 0.975, 0.94) * (
        0.45 * studio(-0.55, -0.57, 0.37, 0.29, 4) + 0.13 * studio(-0.52, -0.58, 0.51, 0.39, 2)
    )
    body += rgb(1, 0.99, 0.98) * (
        0.62 * studio(0.865, -0.36, 0.046, 0.42, 4) + 0.11 * studio(0.79, -0.42, 0.127, 0.4, 2)
    )
    body += rgb(0.68, 0.65, 0.62) * (0.32 * studio(-0.93, 0.12, 0.042, 0.48, 4))
    # Restrict grazing highlights to directions facing the two lights.
    body += (
        rgb(0.52, 0.49, 0.46) * spot(rho - rad + 0.008, 0.014) * np.maximum(-nx * 0.61 - ny * 0.79, 0) ** 4
    )
    body += rgb(0.35, 0.34, 0.32) * spot(rho - rad + 0.016, 0.024) * np.maximum(nx * 0.95 - ny * 0.3, 0) ** 9
    body += rgb(0.065, 0.06, 0.05) * np.maximum(ny, 0) ** 4
    # A magnified equidistant projection of the reflected direction. The
    # environment wraps past the silhouette rather than shrinking into a disc.
    theta = np.arccos(rz.clip(-1, 1))
    factor = theta / np.maximum(0.0001, np.hypot(rx, ry))
    u = 805 + rx * factor * 177
    v = 602 + ry * factor * 164
    fresnel = 0.052 + 0.948 * (1 - nz) ** 5
    strength = np.where(button, 0.37, np.where(gap, 0.75, np.where(axis < 0, 1.38, 0.96)))
    weight = strength * np.sqrt(fresnel.clip(0, 0.28) / 0.052)
    return body, mask, u, v, weight


class Stage(Studio):
    def globe(self):
        y, x = np.mgrid[: self.top, : self.w].astype("f")
        cx, cy = 1496, 402
        # Light falling across a distant neutral wall. Keep contrast behind the score.
        wash = spot(x - 1060 - y * 0.57, 560) * spot(y + 110, 750)
        sky = rgb(0.021, 0.021, 0.024) + rgb(0.109, 0.103, 0.095) * wash
        sky += rgb(0.044, 0.043, 0.042) * spot(y - 835, 152) * spot(x - 1080, 970)
        sky += rgb(0.023, 0.021, 0.018) * spot(x - 1020 - y * 0.55, 164) * spot(y + 30, 680)
        sky *= 1 - 0.48 * spot(x - cx - 40, 248) * spot(y - cy - 331, 48)
        rng = np.random.default_rng(72)
        for _ in range(290):
            a, b = rng.integers(6, self.w - 6), rng.integers(6, self.top - 6)
            patch = np.s_[b - 5 : b + 6, a - 5 : a + 6]
            spread = rng.uniform(0.55, 2.2)
            sky[:, patch[0], patch[1]] += (
                rng.uniform(0.012, 0.14) * spot(x[patch] - a, spread) * spot(y[patch] - b, spread)
            )
        body, mask, u, v, weight = surface()
        self.region = np.s_[:, cy - 310 : cy + 310, cx - 310 : cx + 310]
        sky[self.region] = sky[self.region] * (1 - mask) + body * mask
        self.base = self.tensor(sky)
        self.grid = self.tensor(np.stack([(u + 0.5) * 2 / self.w - 1, (v + 0.5) * 2 / self.h - 1], -1))[None]
        self.weight = self.tensor(mask * weight)
        self.bounce = self.tensor(mask * np.maximum(0, (y[self.region[1:]] - cy) / 310) ** 2)

    def background(self, notes, light, keyboard, emission):
        plane = torch.cat([notes * 0.53, keyboard * 0.12 + emission * 0.7], 1) + light * 3.6
        sample = F.grid_sample(plane[None], self.grid, align_corners=False)[0]
        halo = F.grid_sample(F.avg_pool2d(plane[None], 8), self.grid, align_corners=False)[0]
        reflected = (sample * 0.62 + halo * 0.55) * self.weight
        back = self.base.clone()
        back[self.region] = (back[self.region].square() + reflected.square()).sqrt()
        spill = emission.mean((1, 2))[:, None, None]
        back[self.region] += self.bounce * (0.32 * spill + 0.8 * spill.mean())
        return notes + back * (1 - notes.amax(0).mul(5).clamp(0, 1))
