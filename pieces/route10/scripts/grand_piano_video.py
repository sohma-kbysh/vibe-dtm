#!/usr/bin/env python3
"""Show the Grand arrangement's piano take over its stereo mix."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import soundfile as sf
from PIL import Image, ImageChops, ImageDraw, ImageEnhance, ImageFilter

from _paths import ROOT
import fallingnotes

GRAND = ROOT / "renders" / "SSBU_DTM" / "Grand"
AUDIO = GRAND / "Route10_Grand.wav"
VIDEO = GRAND / "Route10_Grand_Piano.mp4"
JOBS = ROOT / "midi" / "v8" / "jobs.json"
SPLIT = 57
COLORS = {
    0: {"note": (1.0, 0.82, 0.49), "key": (1.0, 0.92, 0.68)},
    1: {"note": (0.31, 0.84, 0.79), "key": (0.44, 1.0, 0.89)},
}

# These are also applied when a drawing worker imports this script.
fallingnotes.KEY_TOP = 840
fallingnotes.SPEED = 520
fallingnotes.HANDS = COLORS
fallingnotes.NOTE_W = {False: 0.66, True: 0.56}


class GrandPainter(fallingnotes.Painter):
    """Draw the keys and bars at full size and calculate bloom at quarter size."""

    def __init__(self, notes, fade):
        super().__init__(notes, fade)
        f = fallingnotes
        self.background = Image.fromarray(
            np.rint(255 * np.concatenate([self.st[k] for k in ("lanes", "keys", "under")])).astype("uint8")
        )
        self.low_size = (f.W // 4, f.H // 4)
        self.xs = np.arange(self.low_size[0]) * 4 + 1.5

    def frame(self, time):
        f = fallingnotes
        top = f.KEY_TOP
        start, stop = np.searchsorted(self.starts, [time - self.maxdur, time + top / f.SPEED])
        frame = self.background.copy()
        draw = ImageDraw.Draw(frame)
        emission = Image.new("RGB", self.low_size)
        glow = ImageDraw.Draw(emission)
        lit = {}
        for onset, end, pitch, velocity, register in self.notes[start:stop]:
            if end <= time:
                continue
            playing = onset <= time
            strength = velocity / 127
            color = np.array(COLORS[register]["note"])
            low = top - (onset - time) * f.SPEED
            high = min(low - 8, top - (end - time) * f.SPEED + 2)
            cx = f.CX[pitch]
            half_width = f.NOTE_W[f.KEYS[pitch][2]] * f.WW / 2
            box = (cx - half_width, high, cx + half_width, min(top - 1, low))
            if box[3] >= max(box[1], 0):
                value = 0.98 if playing else 0.7 + 0.27 * strength
                draw.rounded_rectangle(
                    box,
                    f.RADIUS,
                    fill=rgb(color, 0.23 if playing else 0.13),
                    outline=rgb(color, value),
                    width=2,
                )
                glow.rectangle(tuple(v / 4 for v in box), fill=rgb(color, 0.32 if playing else 0.16))
            if playing and velocity >= lit.get(pitch, (0, 0))[0]:
                lit[pitch] = velocity, register

        intensity = np.full(self.low_size[0], 0.19)
        keys = frame.crop((0, top, f.W, top + f.WHITE_H))
        key_draw = ImageDraw.Draw(keys)
        for pitch, (velocity, register) in sorted(lit.items(), key=lambda item: f.KEYS[item[0]][2]):
            x0, x1, black = f.KEYS[pitch]
            a, b = round(x0) + int(not black), round(x1)
            height = f.BLACK_H if black else f.WHITE_H
            color = np.array(COLORS[register]["key"])
            strength = 0.75 + 0.25 * velocity / 127
            shade = self.st["shade_b"][:height, :1] if black else self.st["shade_w"][:height, 2:3]
            if black:
                shade = 0.45 + 0.55 * shade
            strip = np.clip(shade * color * strength * 255, 0, 255).astype("uint8")
            key_image = Image.fromarray(strip[:, None]).resize((b - a, height))
            keys.paste(key_image, (a, 0))
            glow.rectangle((a / 4, top / 4, (b - 1) / 4, (top + height - 1) / 4), fill=rgb(color, 0.26))
            intensity += 0.85 * (velocity / 127) * np.exp(-(((self.xs - f.CX[pitch]) / 45) ** 2))
        for pitch, (x0, x1, black) in f.KEYS.items():
            if black and pitch not in lit:
                a, b = round(x0), round(x1)
                keys.paste(self.background.crop((a, top, b, top + f.BLACK_H)), (a, 0))
        frame.paste(keys, (0, top))
        line = np.clip(intensity[:, None] * f.LINE[None, :] * 255, 0, 255).astype("uint8")
        line = Image.fromarray(line[None, :, :])
        frame.paste(line.resize((f.W, 3), Image.Resampling.BILINEAR), (0, top - 1))
        emission.paste(line, (0, top // 4))
        self.paint_sparks(time, draw, glow)

        near = emission.filter(ImageFilter.GaussianBlur(2.3))
        far = emission.filter(ImageFilter.GaussianBlur(8.5))
        bloom = ImageChops.add(near, far, scale=1.25)
        frame = ImageChops.add(frame, bloom.resize(frame.size, Image.Resampling.BILINEAR))
        brightness = min(1.0, time / 0.4)
        if time > self.fade[0]:
            brightness = max(0.0, (self.fade[1] - time) / (self.fade[1] - self.fade[0])) ** 1.5
        if brightness < 1:
            frame = ImageEnhance.Brightness(frame).enhance(brightness)
        return np.asarray(frame)

    def paint_sparks(self, time, draw, glow):
        f = fallingnotes
        sp = self.sp
        start, stop = np.searchsorted(sp["birth"], [time - f.LIFE_MAX, time])
        age = time - sp["birth"][start:stop]
        keep = age < sp["life"][start:stop]
        age = age[keep]
        if not age.size:
            return
        g = {name: values[start:stop][keep] for name, values in sp.items()}
        x = (
            g["x0"]
            + g["vx"] * age
            + g["amp"] * np.sin(2 * np.pi * g["freq"] * age + g["phase"]) * np.minimum(1, 3 * age)
        )
        y = f.KEY_TOP - 3 + g["vy"] * age + 0.5 * f.GRAVITY * age**2
        fraction = age / g["life"]
        brightness = np.clip(g["bright"] * (1 - fraction) ** 1.6 * np.minimum(1, age / 0.02), 0, 1)
        colors = f.SPARK_HOT * (1 - fraction[:, None]) + f.SPARK_COOL * fraction[:, None]
        for px, py, color, value in zip(x, y, colors, brightness):
            draw.point((px, py), fill=rgb(color, value))
            if value > 0.3:
                glow.point((px / 4, py / 4), fill=rgb(color, value / 2))


def rgb(color, scale):
    return tuple(int(c * scale * 255) for c in color)


fallingnotes.Painter = GrandPainter


def piano_notes():
    jobs = json.loads(JOBS.read_text())
    midi = ROOT / next(job["midi"] for job in jobs["jobs"] if job["name"] == "piano")
    notes = [
        (start, end, pitch, velocity, int(pitch < SPLIT))
        for start, end, pitch, velocity in fallingnotes.midi_notes(midi)
    ]
    return notes, jobs["fade"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--still", type=float)
    parser.add_argument("--gpu-notes", type=Path, help="Export note data for fallingnotes_gpu.py")
    args = parser.parse_args()
    notes, fade = piano_notes()
    if args.gpu_notes:
        parts = [
            {
                "name": name,
                "color": COLORS[register]["note"],
                "layer": 2 - register,
                "alpha": 0.92,
                "sparks": 1.0,
                "notes": [
                    [round(start, 6), round(end, 6), pitch, velocity]
                    for start, end, pitch, velocity, lane in notes
                    if lane == register
                ],
            }
            for register, name in enumerate(("Piano upper", "Piano lower"))
        ]
        args.gpu_notes.write_text(json.dumps(dict(parts=parts, fade=fade, length=sf.info(AUDIO).duration)))
    elif args.still is not None:
        fallingnotes.still(notes, args.still, VIDEO.with_suffix(".png"), fade)
    else:
        print(f"{len(notes)} piano notes", flush=True)
        with TemporaryDirectory(dir=GRAND) as directory:
            temporary = Path(directory) / VIDEO.name
            fallingnotes.render(notes, AUDIO, temporary, fade, workers=args.workers, seg_s=10)
            temporary.replace(VIDEO)
        print(VIDEO, flush=True)


if __name__ == "__main__":
    main()
