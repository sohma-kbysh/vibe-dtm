#!/usr/bin/env python3
"""
video.py -- the falling-notes video over a finished mix: the notes, colours, titles and sound for
dtm/fallingnotes_bright.py, which draws it on a CUDA machine.

    python video.py v7_NYSteinway [--mvt N]    -> midi/video_notes.json, renders/Ravel_Sonatine_<tag>_video.wav
                                               (one movement: midi/video_notes_N.json, ..._<tag>_<N_movement>_video.wav)

The right hand is pale rose, the left hand crimson.  A bar is as long as its key is held (the pedal is not
shown).  The mix starts LEAD_S late, so that the first notes have room to fall, and each movement's title
stands in the silence before it.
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
ZOOM = 2                         # the titles are drawn this much larger, for a video of 3840 x 2160
LEAD_S = 4.0
EVENTS_LEAD = 0.5                # build.py's first note; mix.py starts each movement .01 s before its own
MIX_PRE_S = 0.01
# hand: colour, layer (higher in front), alpha, sparks
PARTS = {
    "right": dict(color=(1.00, 0.70, 0.66), layer=3, alpha=0.92, sparks=0.5),
    "left": dict(color=(0.95, 0.26, 0.36), layer=2, alpha=0.92, sparks=0.5),
}
# The upper staff is the right hand's and the lower one the left's, also where one beam runs over both.  The
# exceptions, from the first edition: (movement, bar): hand, the beats (None: every note but the grace notes), the keys
OTHER_HAND = {
    (1, 23): [("left", (1 / 2,), (74, 76))],                    # "m.g."
    (1, 48): [("left", (1 / 2,), (74, 76))],                    # the same bar in the repeat
    (3, 53): [("right", (2 / 3, 5 / 6), None),                  # the MusicXML has these runs on one staff each,
              ("left", (7 / 6, 4 / 3, 3 / 2), None)],           # the edition hands them over, as in bar 156
    (3, 127): [("right", (0,), (68,))],                         # the tune's last note
    (3, 172): [("left", None, (85, 90))],                       # the last chord: the left hand over the right
}
FONT = "/System/Library/Fonts/Supplemental/Baskerville.ttc"
REGULAR, ITALIC = 0, 2
TITLES = [[("Maurice Ravel", 44, REGULAR), ("Sonatine", 104, REGULAR), ("I.  Modéré", 50, ITALIC)],
          [("II.  Mouvement de menuet", 62, ITALIC)], [("III.  Animé", 62, ITALIC)]]


def hand(m: int, e: dict) -> str:
    for h, beats, keys in OTHER_HAND.get((m, e["bar"]), []):
        if (not e["grace"] if beats is None else any(abs(e["beat"] - b) < 1e-3 for b in beats)) and (keys is None or e["pitch"] in keys):
            return h
    return "right" if e["staff"] == 1 else "left"


def caption(lines, t0: float, t1: float) -> dict:
    """centred lines of (text, size, face) as an opacity mask"""
    im = Image.new("L", (W * ZOOM, KT * ZOOM), 0)
    d = ImageDraw.Draw(im)
    fonts = [ImageFont.truetype(FONT, size * ZOOM, index=face) for _, size, face in lines]
    y = 330 - sum(size for _, size, _ in lines) * 0.75
    for (text, size, _), font in zip(lines, fonts):
        d.text((W * ZOOM / 2, (y + size * 0.75) * ZOOM), text, fill=255, font=font, anchor="mm")
        y += size * 1.5
    x0, y0, x1, y1 = im.getbbox()
    x0, y0, x1, y1 = x0 // ZOOM, y0 // ZOOM, -(-x1 // ZOOM), -(-y1 // ZOOM)
    mask = np.asarray(im.crop((x0 * ZOOM, y0 * ZOOM, x1 * ZOOM, y1 * ZOOM)))
    return dict(t0=round(t0, 3), t1=round(t1, 3), fade=0.6, color=(0.96, 0.95, 0.92), x=x0, y=y0, w=x1 - x0, h=y1 - y0, zoom=ZOOM,
                mask=base64.b64encode(zlib.compress(mask.tobytes(), 9)).decode())


def bar_starts(ev) -> list:
    """when each bar begins: its first note, or, if it begins with a rest or a tie, reckoned from its first two beats"""
    out = []
    for b in sorted({e["bar"] for e in ev}):
        at = {}
        for e in ev:
            if e["bar"] == b and not e["grace"]:
                at[e["beat"]] = min(e["on"], at.get(e["beat"], 1e9))
        beats = sorted(at)
        if beats and beats[0] < 1e-3:
            out.append(at[beats[0]])
        elif len(beats) > 1:
            out.append(at[beats[0]] - beats[0] * (at[beats[1]] - at[beats[0]]) / (beats[1] - beats[0]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tag")
    ap.add_argument("--mvt", type=int, choices=(1, 2, 3))
    a = ap.parse_args()
    mix = ROOT / "renders" / f"Ravel_Sonatine_{a.tag}.wav"
    info = json.loads(mix.with_suffix(".json").read_text())
    if a.mvt:
        mix = next(mix.parent.glob(f"{mix.stem}_{a.mvt}_*[a-z].wav"))
        info[f"mvt{a.mvt}"]["start_s"] = info["mvt1"]["start_s"]      # each file starts as the whole does
    parts = {k: [] for k in PARTS}
    captions, bars, before = [], [], None
    for m in (a.mvt,) if a.mvt else (1, 2, 3):
        ev = json.loads((ROOT / "midi" / f"mvt{m}.events.json").read_text())
        shift = LEAD_S + info[f"mvt{m}"]["start_s"] + MIX_PRE_S - EVENTS_LEAD
        for e in ev:
            parts[hand(m, e)].append([round(e["on"] + shift, 4), round(e["off"] + shift, 4), e["pitch"], e["vel"]])
        bars += [round(t + shift, 4) for t in bar_starts(ev)]
        first = min(e["on"] for e in ev) + shift
        # from after the last key is up to when the new notes have fallen to the title
        captions.append(caption(TITLES[m - 1], 0.3 if before is None else max(before + 1.0, first - 6.5), first - 0.62 * FALL_S))
        before = max(e["off"] for e in ev) + shift
    x, sr = sf.read(mix, always_2d=True, dtype="int32")
    x = np.concatenate([np.zeros((int(LEAD_S * sr), x.shape[1]), x.dtype), x])
    out = mix.with_name(mix.stem + "_video.wav")
    sf.write(out, x, sr, subtype="PCM_24")
    length = len(x) / sr
    spec = dict(parts=[dict(name=k, color=c["color"], layer=c["layer"], alpha=c["alpha"], sparks=c["sparks"], notes=sorted(parts[k]))
                       for k, c in PARTS.items()], fade=[round(length - 2.5, 3), round(length - 0.1, 3)], length=length, captions=captions,
                bars=bars)
    notes = ROOT / "midi" / (f"video_notes_{a.mvt}.json" if a.mvt else "video_notes.json")
    notes.write_text(json.dumps(spec))
    print({k: len(v) for k, v in parts.items()}, sum(len(v) for v in parts.values()), "notes,", f"{length:.2f} s")
    print("titles", [(c["t0"], c["t1"]) for c in captions], "the last key is up at", round(before, 2))
    print(f"wrote midi/{notes.name} and", out.name)


if __name__ == "__main__":
    main()
