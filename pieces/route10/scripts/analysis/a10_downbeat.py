"""a10_downbeat.py -- where the bar starts: harmony changes (chroma of the 8
units before vs after) and bass changes, averaged by grid position mod 16."""
import json
from pathlib import Path
import numpy as np
import librosa

ROOT = Path(__file__).resolve().parents[2]
REF = ROOT / "source" / "reference" / "ssbu_route10.wav"
OUT = ROOT / "analysis" / "cache"
g = json.load(open(OUT / "grid3.json")); u, g0 = g["unit"], g["g0"]
sr, hop = 22050, 128
y, _ = librosa.load(REF, sr=sr, mono=True)
yh = librosa.effects.harmonic(y, margin=2.0)
fr = sr / hop
C = np.abs(librosa.cqt(yh, sr=sr, hop_length=hop, fmin=librosa.note_to_hz("C1"), n_bins=84))
np.save(OUT / "cqt_h.npy", C.astype(np.float32))
chroma = librosa.feature.chroma_cqt(C=C, sr=sr, hop_length=hop, bins_per_octave=12)
n = int((len(y) / sr - g0) / u) - 1
t = g0 + np.arange(n) * u
idx = (t * fr).astype(int)
cu = np.stack([chroma[:, idx[k]:idx[k] + max(1, int(u * fr))].mean(1) for k in range(n)], 1)
lo = C[:36]
bu = np.stack([lo[:, idx[k] + 2:idx[k] + max(3, int(u * fr))].mean(1) for k in range(n)], 1)
def nrm(M):
    return M / (np.linalg.norm(M, axis=0, keepdims=True) + 1e-9)
W = 8
nov = np.zeros(n); novb = np.zeros(n)
for k in range(W, n - W):
    a, b = nrm(cu[:, k - W:k].mean(1, keepdims=True)), nrm(cu[:, k:k + W].mean(1, keepdims=True))
    nov[k] = 1 - float((a * b).sum())
    a, b = nrm(bu[:, k - 4:k].mean(1, keepdims=True)), nrm(bu[:, k:k + 4].mean(1, keepdims=True))
    novb[k] = 1 - float((a * b).sum())
print("harmony change by unit mod 16:", " ".join(f"{k}:{nov[k::16][1:-1].mean():.3f}" for k in range(16)))
print("bass change    by unit mod 16:", " ".join(f"{k}:{novb[k::16][1:-1].mean():.3f}" for k in range(16)))
np.save(OUT / "chroma_u.npy", cu); np.save(OUT / "bass_u.npy", bu)
