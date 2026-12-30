"""a08_meter.py -- the grid is 1/3 of 0.4245 s.  How do its units group:
by 3 (12/8 at 141 bpm) or by 4 (4/4 16ths at 106 bpm)?  Onset strength per
grid position mod 12 and mod 16, overall and in the low band, and the
autocorrelation of the grid-sampled envelope."""
import json
from pathlib import Path
import numpy as np
import librosa

ROOT = Path(__file__).resolve().parents[2]
REF = ROOT / "source" / "reference" / "ssbu_route10.wav"
OUT = ROOT / "analysis" / "cache"
ph = json.load(open(OUT / "phase.json"))
beat = ph["beat"]; u = beat / 3
sr, hop = 44100, 64
y, _ = librosa.load(REF, sr=sr, mono=True)
fr = sr / hop
env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop)
envl = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop, fmax=200, n_mels=20)
envh = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop, fmin=3000, n_mels=40)
def at(e, t):
    i = np.round(np.asarray(t) * fr).astype(int)
    return np.max(np.stack([e[np.clip(i + d, 0, len(e) - 1)] for d in (-1, 0, 1)]), 0)
p0 = ph["p16"] + beat * 0.146 + 0.003
best = max((at(env, np.arange(p, len(y)/sr - .3, u)).mean(), p) for p in np.arange(p0 - 0.01, p0 + 0.01, 0.0005))[1]
g = np.arange(best, len(y) / sr - 0.3, u)
print(f"unit {u*1000:.2f} ms, grid phase {best:.4f} s, {len(g)} units")
E, L, H = at(env, g), at(envl, g), at(envh, g)
for name, M in [("mod 12", 12), ("mod 16", 16), ("mod 24", 24)]:
    print(name)
    for lab, X in [("all ", E), ("low ", L), ("high", H)]:
        print("  ", lab, " ".join(f"{X[k::M].mean():4.2f}" for k in range(M)))
Z = E - E.mean()
ac = np.correlate(Z, Z, "full")[len(Z) - 1:]; ac /= ac[0]
print("autocorr by lag (units):", " ".join(f"{k}:{ac[k]:.2f}" for k in range(1, 49)))
json.dump({"unit": u, "g0": best}, open(OUT / "grid3.json", "w"))
