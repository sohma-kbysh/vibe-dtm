#!/usr/bin/env python3
"""m03_roll.py BAR0 NBARS [LO HI] -- CQT piano roll of the Masters version, bars BAR0..,
with bar (thick) and beat lines (analysis/fig/masters_roll_<BAR0>.png)."""
import json, sys
from pathlib import Path
import numpy as np, librosa, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[2]
d = json.load(open(ROOT / "analysis/cache/masters_bars.json")); BAR, T0 = d["bar"], d["T0"]
b0, nb = int(sys.argv[1]), int(sys.argv[2])
lo, hi = (int(sys.argv[3]), int(sys.argv[4])) if len(sys.argv) > 4 else (28, 100)
t0 = T0 + b0 * BAR
y, sr = librosa.load(ROOT / "source/reference/masters_route10.wav", sr=22050, mono=True, offset=t0, duration=nb * BAR)
hop = 128
S = librosa.amplitude_to_db(np.abs(librosa.cqt(y, sr=sr, hop_length=hop, fmin=librosa.midi_to_hz(lo), n_bins=(hi - lo) * 3, bins_per_octave=36)), ref=np.max)
fig, ax = plt.subplots(figsize=(4 * nb, 12))
ax.imshow(S, origin="lower", aspect="auto", extent=[0, len(y) / sr / BAR, lo - 0.5, hi - 0.5], vmin=-50, vmax=0, cmap="magma")
for k in range(nb * 4 + 1):
    ax.axvline(k / 4, color="w", lw=2.5 if k % 4 == 0 else 0.5, alpha=0.8)
for p in range(lo, hi):
    if p % 12 == 0:
        ax.axhline(p, color="c", lw=0.6, alpha=0.6)
names = "C C# D Eb E F F# G Ab A Bb B".split()
ax.set_yticks(range(lo, hi)); ax.set_yticklabels([f"{names[p % 12]}{p // 12 - 1}" for p in range(lo, hi)], fontsize=6)
ax.set_xticks(np.arange(nb) + 0.5); ax.set_xticklabels([f"M{b0 + i}" for i in range(nb)])
fig.tight_layout(); fig.savefig(ROOT / f"analysis/fig/masters_roll_{b0:02d}.png", dpi=45)
