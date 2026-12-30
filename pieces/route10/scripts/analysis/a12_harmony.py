"""a12_harmony.py -- per half bar: the bass notes (lowest salient pitch at each
onset) and the pitch classes by weight (chroma of the harmonic part, the
melody register left out), to name the chords by hand."""
import json
from pathlib import Path
import numpy as np
import librosa

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "analysis" / "cache"
d = json.load(open(OUT / "lines.json")); T0, u, rows = d["T0"], d["unit"], d["rows"]
sr, hop = 22050, 128; fr = sr / hop
C = np.load(OUT / "cqt_h.npy")
names = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
# chroma from C2..C5 only (accompaniment), log-compressed
mid = np.log1p(20 * C[12:48] / C.max())
nb = (len(rows)) // 16
out = []
for bar in range(nb):
    s = f"{bar:3d} {T0 + bar*16*u:6.1f}s |"
    for h in (0, 1):
        k0 = bar * 16 + h * 8
        a, b = int((T0 + k0 * u) * fr), int((T0 + (k0 + 8) * u) * fr)
        v = mid[:, a:b].mean(1)
        pc = np.zeros(12)
        for i, x in enumerate(v):
            pc[i % 12] += x
        pc /= pc.max()
        top = [names[i] + ("" if pc[i] > .8 else "'" if pc[i] > .6 else ",") for i in np.argsort(pc)[::-1][:5] if pc[i] > 0.45]
        bs = []
        for k in range(k0, k0 + 8):
            bn = names[rows[k][0] % 12]
            if not bs or bs[-1] != bn:
                bs.append(bn)
        s += f" bass {'-'.join(bs):18s} pcs {' '.join(top):26s}|"
    out.append(s)
open(ROOT / "analysis" / "harmony_auto.txt", "w").write("\n".join(out) + "\n")
print("\n".join(out))
