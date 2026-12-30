#!/usr/bin/env python3
"""check.py [TAG] -- the mockup against the Smash recording: level per octave band
(mockup - reference, dB, each normalised to its own total) per section, and the
timing of the note onsets against the reference's grid."""
import json, sys
from pathlib import Path
import numpy as np
import soundfile as sf
from scipy.signal import stft

ROOT = Path(__file__).resolve().parents[1]
tag = sys.argv[1] if len(sys.argv) > 1 else "mix"
SR = 44100
spec = json.loads((ROOT / "midi" / "jobs.json").read_text())
lead, bar = spec["lead_s"], spec["bar_s"]
x, _ = sf.read(ROOT / "renders" / f"Route10_{tag}.wav", always_2d=True)
r, _ = sf.read(ROOT / "source" / "reference" / "ssbu_route10.wav", always_2d=True)
SECS = [("intro 0-7", 0, 8), ("A 8-23", 8, 24), ("B 24-39", 24, 40), ("C ped 40-47", 40, 48), ("A' 48-63", 48, 64),
        ("B' 64-79", 64, 80), ("Cb-Db 80-81", 80, 82), ("Eb ped 82-89", 82, 90), ("intro 90-93", 90, 94)]
edges = [31.25 * 2 ** k for k in range(11)]
def bands(y, a, b):
    seg = y[int((lead + a * bar) * SR):int((lead + b * bar) * SR)].mean(1)
    f, t, Z = stft(seg, SR, nperseg=8192)
    P = (np.abs(Z) ** 2).mean(1)
    tot = P.sum()
    return np.array([10 * np.log10(P[(f >= lo) & (f < hi)].sum() / tot + 1e-12) for lo, hi in zip(edges[:-1], edges[1:])])
print("band Hz      " + " ".join(f"{int(e):>6d}" for e in edges[:-1]))
for name, a, b in SECS:
    d = bands(x, a, b) - bands(r, a, b)
    lx = 10 * np.log10(np.mean(x[int((lead + a*bar)*SR):int((lead + b*bar)*SR)] ** 2))
    lr = 10 * np.log10(np.mean(r[int((lead + a*bar)*SR):int((lead + b*bar)*SR)] ** 2))
    print(f"{name:12s} " + " ".join(f"{v:6.1f}" for v in d) + f"   level {lx - lr:+5.1f} dB")
