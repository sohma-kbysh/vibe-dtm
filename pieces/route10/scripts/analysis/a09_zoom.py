"""a09_zoom.py T0 T1 [lo hi] -- CQT of the reference between T0 and T1 s, with the
16th grid (unit index mod 16 labelled), to read rhythms and notes by eye."""
import json, sys
from pathlib import Path
import numpy as np
import librosa
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
REF = ROOT / "source" / "reference" / "ssbu_route10.wav"
g = json.load(open(ROOT / "analysis" / "cache" / "grid3.json"))
t0, t1 = float(sys.argv[1]), float(sys.argv[2])
lo = sys.argv[3] if len(sys.argv) > 3 else "C1"
hi = sys.argv[4] if len(sys.argv) > 4 else "C7"
sr, hop = 44100, 128
y, _ = librosa.load(REF, sr=sr, mono=True, offset=t0, duration=t1 - t0)
fmin = librosa.note_to_hz(lo)
nb = int(librosa.note_to_midi(hi) - librosa.note_to_midi(lo))
C = librosa.amplitude_to_db(np.abs(librosa.cqt(y, sr=sr, hop_length=hop, fmin=fmin, n_bins=nb)), ref=np.max)
fig, ax = plt.subplots(figsize=(min(40, (t1 - t0) * 3), nb / 7))
ext = [t0, t1, librosa.note_to_midi(lo) - .5, librosa.note_to_midi(hi) - .5]
ax.imshow(C, origin="lower", aspect="auto", extent=ext, vmin=-55, vmax=0, cmap="magma")
u, gp = g["unit"], g["g0"]
k0 = int(np.ceil((t0 - gp) / u))
for k in range(k0, int((t1 - gp) / u) + 1):
    t = gp + k * u
    m = k % 16
    ax.axvline(t, color="w" if m % 4 == 0 else "c", lw=1.2 if m % 4 == 0 else 0.4, alpha=0.6 if m % 4 == 0 else 0.3)
    ax.text(t, ext[3] + 0.3, str(m), color="k", fontsize=7, ha="center")
for midi in range(int(ext[2] + 1), int(ext[3])):
    if midi % 12 == 0:
        ax.axhline(midi, color="y", lw=0.4, alpha=0.5)
        ax.text(t0, midi, f"C{midi//12-1}", color="y", fontsize=8, va="center")
ax.set_xlabel("s")
fig.tight_layout()
out = ROOT / "analysis" / "fig" / f"zoom_{t0:06.2f}_{lo}{hi}.png"
fig.savefig(out, dpi=60)
print(out)
