"""a11_lines.py -- a first transcription on the grid (bar = 16 units of
141.5 ms from 0.306 s): per 16th the strongest bass pitch (harmonic salience,
E1..B2... range) and the strongest upper pitch (melody range), with onsets;
per half bar a chord label.  Written as text, one line per bar."""
import json
from pathlib import Path
import numpy as np
import librosa

ROOT = Path(__file__).resolve().parents[2]
REF = ROOT / "source" / "reference" / "ssbu_route10.wav"
OUT = ROOT / "analysis" / "cache"
g = json.load(open(OUT / "grid3.json")); u = g["unit"]; T0 = g["g0"] + u
sr, hop = 22050, 128
fr = sr / hop
C = np.load(OUT / "cqt_h.npy")          # C1.., 84 bins, harmonic part
y, _ = librosa.load(REF, sr=sr, mono=True)
env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop)
L = np.log1p(30 * C / C.max())
H = [(0, 1.0), (12, 0.7), (19, 0.5), (24, 0.35), (28, 0.25)]
sal = np.zeros_like(L)
for off, w in H:
    sal[:84 - off] += w * L[off:]
nb = int((C.shape[1] / fr - T0) / u) - 1
names = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
def nn(m): return f"{names[m % 12]}{m // 12 - 1}"
def unit(k, M):
    a = int((T0 + k * u) * fr) + 2; b = a + max(2, int(u * fr) - 3)
    return M[:, a:b].mean(1)
BL, BH = 28 - 24, 55 - 24      # bass E1..G3 as bins from C1
ML, MH = 60 - 24, 96 - 24      # melody C4..C7
rows = []
for k in range(nb):
    s = unit(k, sal)
    b = BL + int(np.argmax(s[BL:BH])); bv = float(s[b])
    m = ML + int(np.argmax(s[ML:MH])); mv = float(s[m])
    a = int((T0 + k * u) * fr)
    o = float(env[max(0, a - 2):a + 3].max())
    rows.append((b + 24, bv, m + 24, mv, o))
chroma = np.load(OUT / "chroma_u.npy")
shift = int(round((T0 - g["g0"]) / u))
TPL = {}
for r in range(12):
    for q, iv in [("", (0, 4, 7)), ("m", (0, 3, 7)), ("7", (0, 4, 7, 10)), ("m7", (0, 3, 7, 10)),
                  ("dim", (0, 3, 6)), ("aug", (0, 4, 8)), ("sus4", (0, 5, 7)), ("maj7", (0, 4, 7, 11))]:
        v = np.zeros(12); v[[(r + i) % 12 for i in iv]] = 1
        TPL[names[r] + q] = v / np.linalg.norm(v)
def chord(c):
    c = c / (np.linalg.norm(c) + 1e-9)
    best = sorted(((float(c @ v), n) for n, v in TPL.items()), reverse=True)
    return best[0][1]
lines = []
bars = nb // 16
for bar in range(bars):
    ks = range(bar * 16, bar * 16 + 16)
    t = T0 + bar * 16 * u
    bass = ""; mel = ""
    prevb = prevm = None
    for k in ks:
        b, bv, m, mv, o = rows[k]
        bass += (nn(b).ljust(4) if (b != prevb or o > 1.5) else "-   ")
        mel += (nn(m).ljust(4) if (m != prevm or o > 1.5) else "-   ")
        prevb, prevm = b, m
    ch = [chord(chroma[:, shift + bar * 16 + h * 8: shift + bar * 16 + h * 8 + 8].sum(1)) for h in (0, 1)]
    lines.append(f"bar {bar:3d} {t:7.2f}s  {ch[0]:6s}{ch[1]:6s}\n   B: {bass}\n   M: {mel}")
open(ROOT / "analysis" / "lines_auto.txt", "w").write("\n".join(lines) + "\n")
json.dump({"T0": T0, "unit": u, "rows": rows}, open(OUT / "lines.json", "w"))
print("\n".join(lines[:12]))
