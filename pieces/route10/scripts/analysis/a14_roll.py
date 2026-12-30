"""a14_roll.py BAR0 NBARS LO HI [tag] -- a readable CQT piano roll of bars
BAR0..BAR0+NBARS-1: one row per semitone (labelled), 16th grid with bar
lines, the harmonic part only (or 'perc' for the percussive part)."""
import json, sys
from pathlib import Path
import numpy as np
import librosa
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
REF = ROOT / "source" / "reference" / "ssbu_route10.wav"
d = json.load(open(ROOT / "analysis" / "cache" / "lines.json")); T0, u = d["T0"], d["unit"]
b0, nbar, lo, hi = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], sys.argv[4]
part = sys.argv[5] if len(sys.argv) > 5 else "h"
t0 = T0 + b0 * 8 * u - 0.3; t1 = T0 + (b0 + nbar) * 8 * u + 0.1
sr, hop = 44100, 128
y, _ = librosa.load(REF, sr=sr, mono=True, offset=t0, duration=t1 - t0)
yh, yp = librosa.effects.hpss(y, margin=2.0)
x = yp if part == "perc" else yh
m0, m1 = int(librosa.note_to_midi(lo)), int(librosa.note_to_midi(hi))
C = librosa.amplitude_to_db(np.abs(librosa.cqt(x, sr=sr, hop_length=hop, fmin=librosa.midi_to_hz(m0) * 2 ** (-1/48),
                                               n_bins=(m1 - m0) * 2, bins_per_octave=24)), ref=np.max)
C = C[::2] * 0.5 + C[1::2] * 0.5
fig, ax = plt.subplots(figsize=(nbar * 8 * 0.8, (m1 - m0) * 0.32 + 0.6))
ax.imshow(C, origin="lower", aspect="auto", extent=[t0, t1, m0 - .5, m1 - .5], vmin=-50, vmax=0, cmap="magma")
for k in range(nbar * 8 + 1):
    t = T0 + (b0 * 8 + k) * u
    ax.axvline(t, color="w", lw=2.5 if k % 8 == 0 else 0.9 if k % 2 == 0 else 0.3, alpha=0.9 if k % 2 == 0 else 0.35)
    if k % 8 == 0 and k < nbar * 8:
        ax.text(t + 0.02, m1 - 1, f"bar {b0 + k // 8}", color="c", fontsize=10, va="top")
names = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
ax.set_yticks(range(m0, m1)); ax.set_yticklabels([f"{names[m % 12]}{m // 12 - 1}" for m in range(m0, m1)], fontsize=11)
for m in range(m0, m1):
    if m % 12 == 0:
        ax.axhline(m - .5, color="y", lw=0.5, alpha=0.6)
ax.set_xlim(T0 + b0 * 8 * u - 0.05, t1)
fig.tight_layout()
out = ROOT / "analysis" / "fig" / f"roll_{part}_{b0:03d}_{nbar}_{lo}{hi}.png"
fig.savefig(out, dpi=55)
print(out)
