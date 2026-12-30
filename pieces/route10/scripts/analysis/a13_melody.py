"""a13_melody.py -- the predominant upper line with pYIN (G3..C7, harmonic part):
per 16th the pitch, voicing and the vibrato depth (cents, 4-8 Hz), then per bar
the notes with their lengths in 16ths.  Bars of the first pass (0-44)."""
import json
from pathlib import Path
import numpy as np
import librosa

ROOT = Path(__file__).resolve().parents[2]
REF = ROOT / "source" / "reference" / "ssbu_route10.wav"
OUT = ROOT / "analysis" / "cache"
d = json.load(open(OUT / "lines.json")); T0, u = d["T0"], d["unit"]
sr, hop = 22050, 128
y, _ = librosa.load(REF, sr=sr, mono=True, duration=T0 + 46 * 16 * u)
yh = librosa.effects.harmonic(y, margin=3.0)
f0, vf, vp = librosa.pyin(yh, fmin=librosa.note_to_hz("G3"), fmax=librosa.note_to_hz("C7"),
                          sr=sr, hop_length=hop, frame_length=2048)
np.save(OUT / "pyin_f0.npy", np.stack([f0, vp]))
fr = sr / hop
midi = librosa.hz_to_midi(f0)
names = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
def nn(m): return f"{names[int(m) % 12]}{int(m) // 12 - 1}"
units = []
for k in range(45 * 16):
    a = int((T0 + k * u) * fr) + 2; b = int((T0 + (k + 1) * u) * fr) - 1
    seg = midi[a:b]; p = vp[a:b]
    ok = np.isfinite(seg) & (p > 0.3)
    if ok.sum() >= (b - a) * 0.5:
        units.append((int(round(np.median(seg[ok]))), float(np.std(seg[ok]) * 100)))
    else:
        units.append((None, 0.0))
lines = []
for bar in range(45):
    notes = []
    for k in range(bar * 16, bar * 16 + 16):
        m = units[k][0]
        if notes and notes[-1][0] == m:
            notes[-1][1] += 1
        else:
            notes.append([m, 1])
    s = " ".join((nn(m) if m is not None else ".") + ("" if n == 1 else f"*{n}") for m, n in notes)
    vib = np.mean([units[k][1] for k in range(bar * 16, bar * 16 + 16) if units[k][0] is not None] or [0])
    lines.append(f"{bar:3d} (sd {vib:4.0f}c)  {s}")
open(ROOT / "analysis" / "melody_auto.txt", "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
