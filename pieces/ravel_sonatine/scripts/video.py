#!/usr/bin/env python3
"""
video.py -- the falling-notes video over a finished mix: the notes, colours, titles and sound for
dtm/fallingnotes_fluid.py, which draws it on a CUDA machine.

    python video.py v6_NYSteinway      -> midi/video_notes.json, renders/Ravel_Sonatine_<tag>_video.wav

The upper staff is blue, the lower one amber; in both the tune is lighter than the rest.  A bar is as
long as its key is held (the pedal is not shown).  The mix starts LEAD_S late, so that the first notes
have room to fall, and each movement's title stands in the silence before it.
"""
from __future__ import annotations

import argparse
import base64
import json
import zlib

import numpy as np
import soundfile as sf
from PIL import Image, ImageDraw, ImageFont

from _paths import ROOT

W, H, KT = 1920, 1080, 842       # the renderer's picture, and its keyboard's top edge
FALL_S = KT / 480                # a note is in sight this long before it is played
LEAD_S = 4.0
EVENTS_LEAD = 0.5                # build.py's first note; mix.py starts each movement .01 s before its own
MIX_PRE_S = 0.01
TUNE = ("mel", "mel2", "dbl")
# (staff, tune): colour, layer (higher in front), alpha, sparks
PARTS = {
    "upper_tune": dict(staff=1, tune=True, color=(0.42, 0.84, 1.00), layer=5, alpha=0.94, sparks=0.75),
    "lower_tune": dict(staff=2, tune=True, color=(1.00, 0.80, 0.40), layer=4, alpha=0.94, sparks=0.75),
    "upper": dict(staff=1, tune=False, color=(0.26, 0.55, 1.00), layer=3, alpha=0.88, sparks=0.35),
    "lower": dict(staff=2, tune=False, color=(1.00, 0.54, 0.18), layer=2, alpha=0.88, sparks=0.35),
}
FONT = "/System/Library/Fonts/Supplemental/Baskerville.ttc"
REGULAR, ITALIC = 0, 2
TITLES = [[("Maurice Ravel", 44, REGULAR), ("Sonatine", 104, REGULAR), ("I.  Modéré", 50, ITALIC)],
          [("II.  Mouvement de menuet", 62, ITALIC)], [("III.  Animé", 62, ITALIC)]]


def caption(lines, t0: float, t1: float) -> dict:
    """centred lines of (text, size, face) as an opacity mask"""
    im = Image.new("L", (W, KT), 0)
    d = ImageDraw.Draw(im)
    fonts = [ImageFont.truetype(FONT, size, index=face) for _, size, face in lines]
    y = 330 - sum(size for _, size, _ in lines) * 0.75
    for (text, size, _), font in zip(lines, fonts):
        d.text((W / 2, y + size * 0.75), text, fill=255, font=font, anchor="mm")
        y += size * 1.5
    x0, y0, x1, y1 = im.getbbox()
    mask = np.asarray(im.crop((x0, y0, x1, y1)))
    return dict(t0=round(t0, 3), t1=round(t1, 3), fade=0.6, color=(0.96, 0.95, 0.92), x=x0, y=y0, w=x1 - x0, h=y1 - y0,
                mask=base64.b64encode(zlib.compress(mask.tobytes(), 9)).decode())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tag")
    a = ap.parse_args()
    mix = ROOT / "renders" / f"Ravel_Sonatine_{a.tag}.wav"
    info = json.loads(mix.with_suffix(".json").read_text())
    parts = {k: [] for k in PARTS}
    captions, before = [], None
    for m in (1, 2, 3):
        ev = json.loads((ROOT / "midi" / f"mvt{m}.events.json").read_text())
        shift = LEAD_S + info[f"mvt{m}"]["start_s"] + MIX_PRE_S - EVENTS_LEAD
        for e in ev:
            name = next(k for k, c in PARTS.items() if c["staff"] == e["staff"] and c["tune"] == (e["role"] in TUNE))
            parts[name].append([round(e["on"] + shift, 4), round(e["off"] + shift, 4), e["pitch"], e["vel"]])
        first = min(e["on"] for e in ev) + shift
        # from after the last key is up to when the new notes have fallen to the title
        captions.append(caption(TITLES[m - 1], 0.3 if before is None else max(before + 1.0, first - 6.5), first - 0.62 * FALL_S))
        before = max(e["off"] for e in ev) + shift
    x, sr = sf.read(mix, always_2d=True, dtype="int32")
    x = np.concatenate([np.zeros((int(LEAD_S * sr), x.shape[1]), x.dtype), x])
    out = ROOT / "renders" / f"Ravel_Sonatine_{a.tag}_video.wav"
    sf.write(out, x, sr, subtype="PCM_24")
    length = len(x) / sr
    spec = dict(parts=[dict(name=k, color=c["color"], layer=c["layer"], alpha=c["alpha"], sparks=c["sparks"], notes=sorted(parts[k]))
                       for k, c in PARTS.items()], fade=[round(length - 2.5, 3), round(length - 0.1, 3)], length=length, captions=captions)
    (ROOT / "midi" / "video_notes.json").write_text(json.dumps(spec))
    print({k: len(v) for k, v in parts.items()}, sum(len(v) for v in parts.values()), "notes,", f"{length:.2f} s")
    print("titles", [(c["t0"], c["t1"]) for c in captions], "the last key is up at", round(before, 2))
    print("wrote midi/video_notes.json and", out.name)


if __name__ == "__main__":
    main()
