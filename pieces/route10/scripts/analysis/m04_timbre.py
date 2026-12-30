#!/usr/bin/env python3
"""m04_timbre.py -- linear spectrograms (0-4 kHz) of two bars from each part of the Masters
version, to see the instruments: vibrato (bowed strings), steady reeds (accordion),
decaying attacks (piano, harp, guitar), dense upper harmonics (brass)."""
import json
from pathlib import Path
import numpy as np, librosa, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[2]
d = json.load(open(ROOT / "analysis/cache/masters_bars.json")); BAR, T0 = d["bar"], d["T0"]
WIN = [("M4-5 intro", 4), ("M12-13", 12), ("M21-22 quiet", 21), ("M28-29", 28)]
fig, axs = plt.subplots(len(WIN), 1, figsize=(20, 5 * len(WIN)))
for ax, (name, b) in zip(axs, WIN):
    y, sr = librosa.load(ROOT / "source/reference/masters_route10.wav", sr=22050, mono=True, offset=T0 + b * BAR, duration=2 * BAR)
    S = librosa.amplitude_to_db(np.abs(librosa.stft(y, n_fft=4096, hop_length=128)), ref=np.max)
    f = librosa.fft_frequencies(sr=sr, n_fft=4096)
    k = f <= 4000
    ax.imshow(S[k], origin="lower", aspect="auto", extent=[0, 2, 0, 4000], vmin=-65, vmax=0, cmap="magma")
    for j in range(9):
        ax.axvline(j / 4, color="w", lw=2 if j % 4 == 0 else 0.5)
    ax.set_title(name, fontsize=16); ax.set_yticks(range(0, 4001, 250))
fig.tight_layout(); fig.savefig(ROOT / "analysis/fig/masters_timbre.png", dpi=40)
