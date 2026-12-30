#!/usr/bin/env python3
"""m02_align.py -- which bar of the game's original (the fan MIDI) each bar of the Masters
version plays: chroma per 8th of the audio against the MIDI's pitch classes per 8th,
for the bar phase that fits best. Writes analysis/cache/masters_bars.json."""
import json, sys
from pathlib import Path
import numpy as np, librosa, mido

ROOT = Path(__file__).resolve().parents[2]
LOOP = float(sys.argv[1]) if len(sys.argv) > 1 else 68.55
BAR = LOOP / 40
y, sr = librosa.load(ROOT / "source/reference/masters_route10.wav", sr=22050, mono=True, duration=200)
hop = 128
C = librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=hop, bins_per_octave=36)
fps = sr / hop
m = mido.MidiFile(ROOT / "source/vgmusic/PBW-Route-10.mid")
q = m.ticks_per_beat / 2                                     # 8ths
M = np.zeros((12, 40 * 8))
for tr in m.tracks:
    if "Perc" in tr.name or "Clap" in tr.name or "Cymbal" in tr.name:
        continue
    t, on = 0, {}
    for x in tr:
        t += x.time
        if x.type == "note_on" and x.velocity:
            on[x.note] = t
        elif x.type in ("note_on", "note_off") and x.note in on:
            s = on.pop(x.note)
            for k in range(int(s // q), int(max(s + 1, t) // q + 0.999)):
                if k < M.shape[1]:
                    M[x.note % 12, k] += 1
M /= np.linalg.norm(M, axis=0, keepdims=True) + 1e-9
def audio_bars(T0, nb):
    out = np.zeros((nb, 12, 8))
    for b in range(nb):
        for k in range(8):
            a = int((T0 + (b * 8 + k) * BAR / 8) * fps); z = int((T0 + (b * 8 + k + 1) * BAR / 8) * fps)
            v = C[:, a:z].mean(1); out[b, :, k] = v / (np.linalg.norm(v) + 1e-9)
    return out
best = None
nb = 40
for T0 in np.arange(0, BAR, 0.01):
    A = audio_bars(T0, nb)
    S = np.array([[np.sum(A[i] * M[:, j * 8:(j + 1) * 8]) / 8 for j in range(40)] for i in range(nb)])
    score = np.mean(S.max(1))
    if best is None or score > best[0]:
        best = (score, T0, S)
score, T0, S = best
print(f"bar {BAR:.4f} s ({240 / BAR:.2f} bpm), first downbeat {T0:.2f} s, mean best similarity {score:.3f}")
rows = []
for i in range(nb):
    j = int(np.argmax(S[i])); top = np.argsort(-S[i])[:3]
    rows.append(dict(bar=i, t=round(T0 + i * BAR, 2), orig=j, sim=round(float(S[i, j]), 2),
                     alt=[int(x) for x in top[1:]]))
    print(f"  M{i:2d} {T0 + i * BAR:6.2f} s -> orig {j:2d} ({S[i, j]:.2f})  next {[int(x) for x in top[1:]]}")
(ROOT / "analysis/cache").mkdir(parents=True, exist_ok=True)
json.dump(dict(bar=BAR, T0=T0, rows=rows), open(ROOT / "analysis/cache/masters_bars.json", "w"), indent=1)
