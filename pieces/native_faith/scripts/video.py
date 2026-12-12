#!/usr/bin/env python3
"""
video.py -- falling-notes videos over a finished mix.

    python video.py v6 --export       -> midi/video_notes.json: every part's notes, colour and layer,
                                         for dtm/fallingnotes_gpu.py (run on a CUDA machine)
    python video.py v6                -> renders/Native_Faith_v6_piano.mp4: the piano alone, drawn on
                                         the CPU by dtm/fallingnotes.py (the first version)
    python video.py v6 --still 20     -> one frame of that, as a PNG

The parts, front to back: the piano (gold: the right hand palest, the left hand deepest) in front of
everything, then the saw lead, the marimba, the strings (red), the bass (violet) and the drums.  The
drums have no pitch: each drum is drawn on a key no pitched part uses, the kick and toms at the
bottom of the keyboard (A0-D#1), the hi-hats and cymbals at the top (E7-B7), small and dim.
"""
from __future__ import annotations

import argparse
import json

from _paths import ROOT  # also puts dtm/ on sys.path

import fallingnotes

HAND = {"piano_rh": 0, "piano_2": 0, "piano_lh": 1}

# name: stems, colour (r, g, b), layer (higher in front), alpha, sparks (a strike's share of the
# piano's), drawn length of a hit for the drums (s)
PARTS = {
    "piano_rh": dict(stems=["piano_rh"], color=(1.00, 0.84, 0.44), layer=8, alpha=0.92, sparks=1.0),
    "piano_lh": dict(stems=["piano_lh"], color=(1.00, 0.66, 0.18), layer=7, alpha=0.92, sparks=1.0),
    "piano_2": dict(stems=["piano_2"], color=(1.00, 0.76, 0.34), layer=6, alpha=0.90, sparks=0.8),
    "lead": dict(stems=["lead"], color=(1.00, 0.32, 0.86), layer=5, alpha=0.85, sparks=0.6),
    "marimba": dict(stems=["marimba"], color=(0.25, 0.95, 0.78), layer=4, alpha=0.85, sparks=0.6),
    "strings": dict(stems=["strings"], color=(1.00, 0.20, 0.24), layer=3, alpha=0.78, sparks=0.30),
    "bass": dict(stems=["bass"], color=(0.45, 0.38, 1.00), layer=2, alpha=0.80, sparks=0.40),
    "drums": dict(stems=["dr_kick", "dr_snare", "dr_hats", "dr_toms", "dr_cymbals"], color=(0.62, 0.70, 0.90),
                  layer=1, alpha=0.38, sparks=0.12, hit_s=0.09),
}
# each drum on a key that no pitched part uses (they use 29-94)
DRUM_KEYS = {35: 21, 36: 21, 41: 22, 43: 23, 45: 24, 37: 25, 38: 26, 40: 27,
             42: 100, 44: 101, 46: 102, 49: 104, 57: 105, 51: 106, 55: 107}


def piano_notes() -> tuple[list, list]:
    spec = json.loads((ROOT / "midi" / "jobs.json").read_text())
    out = []
    for j in spec["jobs"]:
        stem = j.get("stem", j["name"])
        if stem in HAND and not j.get("layer"):
            out += [(s, e, p, v, HAND[stem]) for s, e, p, v in fallingnotes.midi_notes(ROOT / j["midi"])]
    return sorted(out), spec["fade"]


def export(tag: str) -> None:
    import soundfile as sf
    spec = json.loads((ROOT / "midi" / "jobs.json").read_text())
    parts = []
    for name, cfg in PARTS.items():
        notes = []
        for j in spec["jobs"]:
            if j.get("stem", j["name"]) in cfg["stems"] and not j.get("layer"):
                notes += fallingnotes.midi_notes(ROOT / j["midi"])
        if "hit_s" in cfg:
            notes = [(s, s + cfg["hit_s"], DRUM_KEYS[p], v) for s, e, p, v in notes if p in DRUM_KEYS]
        parts.append(dict(name=name, color=cfg["color"], layer=cfg["layer"], alpha=cfg["alpha"], sparks=cfg["sparks"],
                          notes=[[round(s, 4), round(e, 4), p, v] for s, e, p, v in sorted(notes)]))
        print(f"  {name:9s} {len(notes):5d} notes")
    length = sf.info(str(ROOT / "renders" / f"Native_Faith_{tag}.wav")).duration
    out = ROOT / "midi" / "video_notes.json"
    out.write_text(json.dumps(dict(parts=parts, fade=spec["fade"], length=length)))
    print("wrote", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tag")
    ap.add_argument("--still", type=float)
    ap.add_argument("--export", action="store_true")
    a = ap.parse_args()
    if a.export:
        export(a.tag)
        return
    ns, fade = piano_notes()
    out = ROOT / "renders" / f"Native_Faith_{a.tag}_piano"
    if a.still is not None:
        fallingnotes.still(ns, a.still, f"{out}_{a.still:g}s.png", fade)
        print("wrote", f"{out}_{a.still:g}s.png")
    else:
        print(f"{len(ns)} notes")
        fallingnotes.render(ns, ROOT / "renders" / f"Native_Faith_{a.tag}.wav", f"{out}.mp4", fade)
        print("wrote", f"{out}.mp4")


if __name__ == "__main__":
    main()
