"""Smoked reflective wall and photosphere with separate convective shells for the concert scene."""

import numpy as np
import torch
import torch.nn.functional as F
from ball_stage import Stage as BallStage, surface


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
            * np.clip((398 - r) / 55, 0, 1)
        )
        self.heat = torch.zeros((2, 400, 400), device=self.device)
        self.noise = self.tensor(np.random.default_rng(93).standard_normal((1, 1, 512, 512)).astype("f"))
        self.red = self.tensor(np.array([1, 0.105, 0.012])[:, None, None])
        self.white = self.tensor(np.array([1, 0.94, 0.84])[:, None, None])

        shell, red, sx, sy, z = surface(materials=True)
        self.shell = self.tensor(shell)
        self.upper = self.tensor(red).bool()
        # Azimuthal equidistant projection contracts features at the limb.
        arc = 310 * np.arccos(z) / np.maximum(0.001, np.hypot(sx, sy))
        self.sx, self.sy = self.tensor(sx * arc), self.tensor(sy * arc)
        self.limb = self.tensor((1 - z) ** 2)
        self.visible *= self.tensor(np.clip((r - 303) / 9, 0, 1))
        self.noise = F.pad(self.noise, (2, 2, 2, 2), mode="circular")

    def photosphere(self, t):
        n = self.turbulence
        x, y = self.sx, self.sy
        # Evolving counterflows stretch the granules into incandescent filaments.
        a = n(x / 96 + 0.39 * t, y / 106 + 0.74 * t)
        b = n(y / 85 - 0.41 * t, x / 83 + 0.37 * t)
        u = x + 29 * a
        v = y + 25 * b
        c = n(u / 40, v / 48 + 1.47 * t)
        d = n(v / 34 - 0.63 * t, u / 29 + 0.22 * t)
        u = u + 10 * d
        v = v + 12 * c
        e = n(u / 14, v / 20 + 1.83 * t)
        f = n((u + 4 * e) / 6.8, (v + 3 * d) / 9 + 2.2 * t)
        grain = n(u / 2.9, v / 3.4 + 2.7 * t)
        field = 0.63 * c + 0.36 * d + 0.46 * e + 0.22 * f + 0.11 * grain
        vein = torch.exp(-5.0 * field.abs())
        h = (
            0.48
            + 0.105 * a
            + 0.116 * d
            + 0.155 * e
            + 0.125 * f
            + 0.082 * grain
            + 0.47 * vein
            + 0.17 * self.limb
        ).clamp(0, 1.3)
        hot = (h - 0.62).clamp(min=0)
        red = torch.stack([0.29 + 1.07 * h, 0.46 * h * h + 0.58 * hot, 0.024 * h + 1.67 * hot * hot])
        white = torch.stack([0.24 + 0.89 * h, 0.095 + 0.98 * h, 0.042 + 0.96 * h])
        return torch.where(self.upper, red, white)

    def turbulence(self, x, y):
        uv = torch.stack([x, y], -1).remainder(512) + 2
        return F.grid_sample(self.noise, (uv / 258 - 1)[None], mode="bicubic", align_corners=False)[0, 0]

    def flames(self, t):
        x, y = self.x, self.y
        # Upward drift and radial convection pull individual tongues off the silhouette.
        large = self.turbulence(x / 36, (y + 116 * t) / 44)
        small = self.turbulence(x / 13 + large * 0.55, (y + 171 * t) / 23)
        twist = large * 0.83 + small * 0.42
        rise = 1.6 + 0.75 * small + 0.87 * self.heat.sum(0)
        dx = 4.3 * x / 310 + 2.33 * twist
        dy = 4.1 * y / 310 - rise + 1.57 * small
        flow = torch.stack([x - dx, y - dy], -1) / 400
        heat = F.grid_sample(self.heat[None], flow[None], align_corners=False)[0]
        source = (0.32 + 0.31 * self.turbulence(x / 15 + large * 0.6, y / 29 + 4 * t)).clamp(0.0, 0.8)
        self.heat = (heat * 0.914 + self.fuel * source).clamp(0, 1.3)
        # Turbulent breakup, a warm core and diffuse light from the flames.
        density = (self.heat + 0.135 * small - 0.11).clamp(0, 1.1) * self.visible
        density = density * (self.heat * 10).clamp(0, 1)
        core = (density - 0.48).clamp(min=0) ** 1.4
        fire = self.red * density[0] * 1.15 + self.white * density[1] * 0.89
        fire += self.white * (core[0] * 1.21 + core[1] * 0.25)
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
        plasma = self.photosphere(t) + 0.11 * back[self.region] + 0.52 * reflected
        excess = (plasma - 0.82).clamp(min=0)
        plasma = plasma - excess + 0.18 * (1 - torch.exp(-excess / 0.18))
        back[self.region] = torch.lerp(back[self.region], plasma, self.shell)
        back[self.fire_region] += self.flames(t)
        return notes + back * (1 - notes.amax(0).mul(5).clamp(0, 1))
