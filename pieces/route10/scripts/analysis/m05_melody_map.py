#!/usr/bin/env python3
"""m05_melody_map.py -- the Masters version's bars against the original's tune: the audio's
pitch classes in the melody range (G4-C7) per 8th against the fan MIDI's Harmonica (+ Piccolo)
per 8th, bar by bar, for bar phases T0 + k beats."""
import json
from pathlib import Path
import numpy as np, librosa, mido
ROOT = Path(__file__).resolve().parents[2]
d = json.load(open(ROOT / "analysis/cache/masters_bars.json")); BAR, T0 = d["bar"], d["T0"]
y, sr = librosa.load(ROOT / "source/reference/masters_route10.wav", sr=22050, mono=True, duration=150)
hop = 128; fps = sr / hop
lo = 67
Q = np.abs(librosa.cqt(y, sr=sr, hop_length=hop, fmin=librosa.midi_to_hz(lo), n_bins=29 * 3, bins_per_octave=36))
Q = Q.reshape(29, 3, -1).max(1)                       # semitones G4..B6
Cm = np.zeros((12, Q.shape[1]))
for i in range(29):
    Cm[(lo + i) % 12] += Q[i]
m = mido.MidiFile(ROOT / "source/vgmusic/PBW-Route-10.mid"); q = m.ticks_per_beat / 2
M = np.zeros((12, 80 * 8))
for tr in m.tracks:
    if tr.name not in ("Harmonica",):
        continue
    t, on = 0, {}
    for x in tr:
        t += x.time
        if x.type == "note_on" and x.velocity: on[x.note] = t
        elif x.type in ("note_on", "note_off") and x.note in on:
            s = on.pop(x.note)
            for k in range(int(s // q), int(max(s + 1, t) // q + 0.999)):
                if k < M.shape[1]: M[x.note % 12, k] += 1
M /= np.linalg.norm(M, axis=0, keepdims=True) + 1e-9
def bars(T):
    out = np.zeros((40, 12, 8))
    for b in range(40):
        for k in range(8):
            a = int((T + (b * 8 + k) * BAR / 8) * fps); z = int((T + (b * 8 + k + 1) * BAR / 8) * fps)
            v = Cm[:, a:z].mean(1); out[b, :, k] = v / (np.linalg.norm(v) + 1e-9)
    return out
for shift in range(4):
    T = T0 + shift * BAR / 4
    A = bars(T)
    S = np.array([[np.sum(A[i] * M[:, j * 8:(j + 1) * 8]) / 8 for j in range(4, 40)] for i in range(40)])
    best = S.argmax(1) + 4
    print(f"phase +{shift} beat(s): mean best {S.max(1)[8:].mean():.3f}; bars M8-39 -> orig", list(best[8:]))
