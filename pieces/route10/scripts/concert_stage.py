"""Orthographic ray tracing for a lacquered celestial globe and a studio keyboard."""

import numpy as np
import torch
import torch.nn.functional as F


def spot(x, width):
    return np.exp(-np.square(x / width))


class Stage:
    def __init__(self, device, width, height, top, keys):
        self.device, self.w, self.h, self.top, self.keys = device, width, height, top, keys
        self.globe()

    def tensor(self, x):
        return torch.as_tensor(np.ascontiguousarray(x), device=self.device, dtype=torch.float32)

    def keyboard(self):
        # Key tops, bevels, raised ebony front faces and cast shadows.
        h = self.h - self.top
        y, x = np.mgrid[:h, : self.w].astype("f")
        ids = np.zeros_like(x, dtype=np.int64)
        ivory = 0.78 + 0.115 * y / h - 0.32 * np.exp(-y / 24) - 0.10 * (x / self.w - 0.45) ** 2
        ivory += 0.007 * np.sin(x * 0.22 + 0.35 * np.sin(y * 0.019)) + 0.003 * np.cos(x * 2.3)
        for p, (a, b, black) in self.keys.items():
            if black:
                continue
            mask = (x >= a) & (x < b)
            ids[mask] = p - 21
            u = (x - a) % (b - a)
            border = np.minimum(u, b - a - u)
            vals = ivory + 0.083 * spot(u - 2.8, 1) - 0.15 * spot(b - a - u - 2.1, 1)
            vals += 0.065 * spot(y - h + 19, 2) - 0.12 * spot(y - h + 15, 1.4)
            vals = np.where(y > h - 16, 0.48 + 0.095 * spot(y - h + 13, 2) - 0.12 * spot(y - h, 5), vals)
            ivory[mask] = (vals * np.clip((border - 0.26) / 1.5, 0.095, 1))[mask]
        for p, (a, b, black) in self.keys.items():
            if not black:
                continue
            bh = h * 0.62
            mid = (a + b) * 0.5
            slant = (mid / self.w - 0.5) * 2
            u = x - mid - slant * (y / bh)
            zone = (np.abs(u) < 36) & (y < bh + 19)
            ivory[zone] *= 1 - 0.58 * np.exp(
                -np.maximum(np.abs(u[zone] - 2) - 10, 0) / 5 - np.maximum(y[zone] - bh + 1, 0) / 5
            )
            half = (b - a) * 0.49 + np.clip((y - bh + 21) / 21, 0, 1) * 1.25
            edge = half - np.abs(u)
            surface = (
                0.049 + 0.055 * spot(u + 3, 5) + 0.082 * spot(y - 70, 23) + 0.21 * spot(edge - 1.8, 0.94)
            )
            surface += 0.14 * spot(u + half - 3, 1.4) + 0.4 * spot(y - bh + 23, 1.1)
            front = 0.025 + 0.073 * spot(y - bh + 19, 5) + 0.06 * spot(edge - 1.1, 0.68)
            raised = (edge >= 0) & (y < bh - np.maximum(0, 2 - edge))
            ids[raised] = p - 21
            ivory[raised] = np.where(y < bh - 21, surface, front)[raised]
        return torch.as_tensor(ids, device=self.device), self.tensor(ivory)

    def globe(self):
        # World coordinates are pixels, +z toward camera. The foreground is a
        # transparent emissive plane at z=0. Solve sphere and bounce intersections.
        y, x = np.mgrid[: self.top, : self.w].astype("f")
        cx, cy, r = 1490, 395, 280
        nx, ny = (x - cx) / r, (y - cy) / r
        rr = np.hypot(nx, ny)
        nz = np.sqrt(np.maximum(0, 1 - rr**2))
        z = -675 + r * nz
        rx, ry, rz = 2 * nz * nx, 2 * nz * ny, 2 * nz * nz - 1
        dist = -z / np.maximum(0.001, rz)
        u, v = x + dist * rx, y + dist * ry
        self.grid = self.tensor(
            np.stack([(u + 0.5) * 2 / self.w - 1, (v + 0.5) * 2 / self.h - 1], -1).clip(-3, 3)
        )[None]
        rgb = lambda a: np.array(a, dtype="f")[:, None, None]
        sky = rgb([0.014, 0.02, 0.046]) + rgb([0.045, 0.106, 0.175]) * spot(rr, 1.55)
        sky += rgb([0.03, 0.055, 0.09]) * spot(rr - 1, 0.13)
        sky += rgb([0.02, 0.025, 0.05]) * spot(y - 791, 210)
        rng = np.random.default_rng(72)
        for i in range(620):
            a, b = rng.integers(5, self.w - 5), rng.integers(5, self.top - 5)
            patch = np.s_[b - 4 : b + 5, a - 4 : a + 5]
            sky[:, patch[0], patch[1]] += (
                rng.uniform(0.025, 0.26) * spot(x[patch] - a, rng.uniform(0.5, 1.2)) * spot(y[patch] - b, 1)
            )
        # Rotated spherical coordinates, inlaid latitude rings, graduated meridian and compass star.
        lat = -0.39 * nx + 0.846 * ny + 0.362 * nz
        lon = np.arctan2(0.908 * nx + 0.419 * ny, -0.152 * nx + 0.329 * ny - 0.932 * nz)
        ticks = spot(np.sin(60 * lon), 0.135) * (
            np.abs(lat) < np.where(np.cos(12 * lon) > 0.98, 0.075, 0.043)
        )
        bands = (
            spot(abs(lat) - 0.025, 0.008)
            + 0.72 * spot(abs(lat) - 0.68, 0.006)
            + 0.4 * spot(abs(lat) - 0.705, 0.0038)
        )
        grid = 0.34 * spot(np.sin(lon * 6), 0.056) + 0.27 * spot(
            np.sin(np.arcsin(lat.clip(-1, 1)) * 12), 0.055
        )
        compass = np.hypot(nx + 0.02, ny + 0.428)
        angle = np.arctan2(ny + 0.428, nx + 0.02)
        star = compass < (0.016 + 0.11 * np.abs(np.cos(angle * 4)) ** 12)
        inlay = np.clip(bands + ticks + grid + star + 0.8 * spot(compass - 0.154, 0.005), 0, 1)
        diffuse = np.maximum(0, -0.55 * nx - 0.66 * ny + 0.51 * nz)
        rim = (1 - nz) ** 2
        body = rgb([0.036, 0.107, 0.144]) * (0.42 + diffuse) + rgb([0.08, 0.26, 0.33]) * rim
        body += rgb([0.011, 0.046, 0.058]) * np.sin(8 * lat + 3 * np.sin(lon * 3)) ** 2
        metal = rgb([0.91, 0.59, 0.22]) * (0.25 + 0.69 * diffuse + 0.18 * rim)
        body = body * (1 - inlay) + metal * inlay

        # Area lights in the reflected direction, plus glancing edge light.
        def panel(a, b, w, h):
            return np.exp(-(((rx - a) / w) ** 6) - ((ry - b) / h) ** 6) * (rz > 0)

        body += rgb([0.61, 0.82, 0.96]) * (
            panel(-0.59, -0.63, 0.26, 0.042) + 0.46 * panel(-0.59, -0.52, 0.235, 0.017)
        )
        body += rgb([0.83, 0.51, 0.19]) * 0.64 * panel(0.76, -0.12, 0.022, 0.35)
        body += rgb([0.28, 0.58, 0.79]) * spot(rr - 0.989, 0.015) * np.maximum(0, -nx - ny)
        body += rgb([0.8, 0.4, 0.12]) * spot(rr - 0.996, 0.012) * np.maximum(0, nx + 0.6 * ny)
        mask = np.clip((1 - rr) * r + 0.5, 0, 1)
        self.base = self.tensor(sky * (1 - mask) + body * mask)
        # Exact unpolarised dielectric Fresnel; metallic inlays have tinted reflectance.
        eta = 1.53
        ct = np.sqrt(1 - (1 - nz**2) / eta**2)
        fresnel = 0.5 * (((nz - eta * ct) / (nz + eta * ct)) ** 2 + ((eta * nz - ct) / (eta * nz + ct)) ** 2)
        self.reflect = self.tensor((rz > 0) * mask * ((1 - inlay) * fresnel + inlay * rgb([0.8, 0.52, 0.2])))

    def background(self, notes, light, keyboard, emission):
        plane = torch.cat([notes, keyboard * 0.32 + emission], 1) + light * 2
        # Integrate the finite pixel footprint to keep small reflected sparks visible.
        plane = F.avg_pool2d(plane[None], 4)
        reflected = F.grid_sample(plane, self.grid, mode="bilinear", align_corners=False)[0]
        back = self.base + torch.sqrt((reflected.square() * self.reflect).clamp(min=0))
        return notes + back * (1 - notes.amax(0).mul(5).clamp(0, 1))
