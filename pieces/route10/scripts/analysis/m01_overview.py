#!/usr/bin/env python3
"""m01_overview.py -- the Pokémon Masters EX version (source/reference/masters_route10.wav):
tempo (onset autocorrelation), loop length (chroma lag similarity), key, and a
figure of level and spectrum over the first 4 minutes (analysis/fig/masters_overview.png)."""
import json
from pathlib import Path
import numpy as np, librosa, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
y, sr = librosa.load(ROOT / "source/reference/masters_route10.wav", sr=22050, mono=True)
hop = 256
env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop)
e = env[: int(120 * sr / hop)] - env[: int(120 * sr / hop)].mean()
ac = np.correlate(e, e, "full")[len(e) - 1:]
lags = np.arange(len(ac)) * hop / sr
for lo, hi, name in ((0.25, 0.55, "beat"), (0.1, 0.25, "sub")):
    m = (lags > lo) & (lags < hi)
    i = np.argmax(ac[m]); L = lags[m][i]
    print(f"{name}: autocorr peak at {L*1000:.1f} ms -> {60/L:.2f} per min")
tg = librosa.feature.tempo(onset_envelope=env, sr=sr, hop_length=hop, aggregate=None)
print("librosa tempo median", np.median(tg))
# loop: chroma lag similarity
hop2 = 2048
C = librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=hop2, bins_per_octave=36)
C = C / (np.linalg.norm(C, axis=0, keepdims=True) + 1e-9)
n = C.shape[1]; fps = sr / hop2
best = []
for L in range(int(40 * fps), int(200 * fps)):
    best.append((np.mean(np.sum(C[:, :n - L] * C[:, L:], 0)), L / fps))
best.sort(reverse=True)
print("loop candidates (similarity, s):", [(round(s, 3), round(t, 2)) for s, t in best[:6]])
key = librosa.feature.chroma_cqt(y=y[: int(120 * sr)], sr=sr).mean(1)
names = "C C# D Eb E F F# G Ab A Bb B".split()
print("chroma mean:", " ".join(f"{names[i]}:{key[i]:.2f}" for i in np.argsort(-key)[:7]))
rms = librosa.feature.rms(y=y, hop_length=hop2)[0]
S = librosa.amplitude_to_db(np.abs(librosa.cqt(y[: int(240 * sr)], sr=sr, hop_length=hop2, fmin=librosa.note_to_hz("C1"), n_bins=96)), ref=np.max)
fig, ax = plt.subplots(2, 1, figsize=(22, 9), sharex=True, gridspec_kw=dict(height_ratios=[1, 3]))
t = np.arange(len(rms)) / fps
ax[0].plot(t, 20 * np.log10(rms + 1e-6)); ax[0].set_xlim(0, 240); ax[0].grid(alpha=.3)
ax[1].imshow(S, origin="lower", aspect="auto", extent=[0, S.shape[1] / fps, 0, 96], vmin=-60, vmax=0, cmap="magma")
ax[1].set_yticks(range(0, 96, 12)); ax[1].set_yticklabels([f"C{k+1}" for k in range(8)])
ax[1].set_xticks(range(0, 241, 10)); ax[1].grid(alpha=.2)
fig.tight_layout(); (ROOT / "analysis/fig").mkdir(parents=True, exist_ok=True)
fig.savefig(ROOT / "analysis/fig/masters_overview.png", dpi=50)
