"""Smoked reflective wall and two thin flame layers for the concert scene."""

import numpy as np
import torch
import torch.nn.functional as F
from ball_stage import Stage as BallStage


class Stage(BallStage):
    def globe(self):
        super().globe()
        cx, cy = 1496, 402
        y, x = np.mgrid[: self.top, : self.w].astype("f")
        # Shallow curved back wall with a slight downward tilt. Map the
        # reflected image of the score to this surface before roughness blur.
        u = (x - 960) * 0.795 + 960 + 22 * np.sin(y * 0.003 + x * 0.005)
        v = (y - 420) * 0.78 + 548 + 29 * np.cos((x - 920) * 0.0026)
        self.wall_grid = self.tensor(np.stack([2 * u / self.w - 1, 2 * v / self.h - 1], -1))[None]
        self.wall = self.tensor(np.clip(np.hypot(x - cx, y - cy) - 310, 0, 1) * (0.71 + 0.29 * y / self.top))
        self.fire_region = np.s_[:, 2:802, cx - 400 : cx + 400]
        # Solve advection on a 400x400 grid with a 2 px cell. Each shell
        # injects a distinct scalar field. The rubber and switch stay cold.
        y, x = np.mgrid[-399:401:2, -399:401:2].astype("f")
        r = np.hypot(x, y)
        axis = 0.065 * x + 0.998 * y - 0.067 * np.sqrt(np.maximum(0, 310**2 - r * r))
        outside = np.maximum(0, r - 310)
        self.x = self.tensor(x)
        self.y = self.tensor(y)
        self.fuel = self.tensor(
            np.stack([axis < -32, axis > 32]).astype("f")
            * (np.exp(-(((r - 305) / 6) ** 2)) + 0.22 * np.exp(-(((r - 282) / 16) ** 2)))
        )
        self.visible = self.tensor(
            np.clip((np.abs(axis) - 30 + outside) / 13, 0, 1)
            * np.clip((np.hypot(x + 96, y - 23) - 128) / 11, 0, 1)
            * np.clip((393 - r) / 14, 0, 1)
        )
        self.heat = torch.zeros((2, 400, 400), device=self.device)
        self.noise = self.tensor(np.random.default_rng(93).standard_normal((1, 1, 512, 512)).astype("f"))
        self.red = self.tensor(np.array([1, 0.105, 0.012])[:, None, None])
        self.white = self.tensor(np.array([1, 0.94, 0.84])[:, None, None])

    def turbulence(self, x, y):
        uv = torch.stack([x, y], -1).remainder(510) + 1
        return F.grid_sample(self.noise, (uv / 256 - 1)[None], mode="bicubic", align_corners=False)[0, 0]

    def flames(self, t):
        x, y = self.x, self.y
        # Upward drift and radial convection pull individual tongues off the silhouette.
        large = self.turbulence(x / 36, (y + 116 * t) / 44)
        small = self.turbulence(x / 13 + large * 0.55, (y + 171 * t) / 23)
        twist = large * 0.83 + small * 0.42
        rise = 2.6 + 0.52 * small + 1.3 * self.heat.sum(0)
        dx = 1.7 * x / 310 + 1.52 * twist
        dy = 1.35 * y / 310 - rise
        flow = torch.stack([x - dx, y - dy], -1) / 400
        heat = F.grid_sample(self.heat[None], flow[None], align_corners=False)[0]
        source = (0.24 + 0.2 * self.turbulence(x / 15 + large * 0.6, y / 29 + 4 * t)).clamp(0.0, 0.8)
        self.heat = (heat * 0.918 + self.fuel * source).clamp(0, 1.3)
        # Turbulent breakup, a warm core and diffuse light from the flames.
        density = (self.heat + 0.064 * small - 0.11).clamp(0, 1.1) * self.visible
        density = density * (self.heat * 10).clamp(0, 1)
        core = (density - 0.48).clamp(min=0) ** 1.4
        fire = self.red * density[0] * 0.63 + self.white * density[1] * 0.30
        fire += self.white * (core[0] * 0.52 + core[1] * 0.25)
        glow = F.avg_pool2d(fire[None], 8)
        glow = F.avg_pool2d(glow, 5, 1, 2)
        up = lambda v: F.interpolate(v, size=(800, 800), mode="bilinear", align_corners=False)[0]
        return up(fire[None]) + 0.63 * up(glow)

    def background(self, notes, light, keyboard, emission, t):
        plane = torch.cat([notes * 0.53, keyboard * 0.12 + emission * 0.7], 1) + light * 3.6
        sample = F.grid_sample(plane[None], self.grid, align_corners=False)[0]
        reduced = F.avg_pool2d(plane[None], 8)
        halo = F.grid_sample(reduced, self.grid, align_corners=False)[0]
        reflected = (sample * 0.62 + halo * 0.55) * self.weight
        back = self.base.clone()
        back[self.region] = (back[self.region].square() + reflected.square()).sqrt()
        spill = emission.mean((1, 2))[:, None, None]
        back[self.region] += self.bounce * (0.32 * spill + 0.8 * spill.mean())
        # Smoked glass: the specular image softens over a broader pool of colour.
        sharp = F.avg_pool2d(reduced, (5, 3), 1, (2, 1))
        wide = F.avg_pool2d(F.avg_pool2d(reduced, 4), 7, 1, 3)
        mirror = F.grid_sample(sharp, self.wall_grid, align_corners=False)[0]
        wash = F.grid_sample(wide, self.wall_grid, align_corners=False)[0]
        back += self.wall * (0.40 * mirror + 0.44 * wash).clamp(max=0.30)
        back[self.fire_region] += self.flames(t)
        return notes + back * (1 - notes.amax(0).mul(5).clamp(0, 1))
