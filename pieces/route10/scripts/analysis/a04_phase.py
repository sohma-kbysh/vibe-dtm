"""a04_phase.py -- with the tempo from the loop (240 beats = 101.889 s), the
phase of the 16th grid, the downbeats, and the loop's place."""
import json
from pathlib import Path
import numpy as np
import librosa

ROOT = Path(__file__).resolve().parents[2]
REF = ROOT / "source" / "reference" / "ssbu_route10.wav"
OUT = ROOT / "analysis" / "cache"
sr, hop = 44100, 64
y, _ = librosa.load(REF, sr=sr, mono=True)
fr = sr / hop
LOOP = 101.8890
beat = LOOP / 240
env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop)
envl = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop, fmax=250, n_mels=24)
def at(e, t):
    return e[np.clip(np.round(np.asarray(t) * fr).astype(int), 0, len(e) - 1)]
# phase of the 16th grid
best = max((at(env, np.arange(p, len(y) / sr - 0.3, beat / 4)).mean(), p) for p in np.arange(0, beat / 4, 0.0005))
p16 = best[1]
print(f"tempo {60/beat:.3f} bpm, 16th grid phase {p16:.4f} s, contrast {best[0]:.3f} vs half-off "
      f"{at(env, np.arange(p16 + beat/8, len(y)/sr - 0.3, beat/4)).mean():.3f}")
t16 = np.arange(p16, len(y) / sr - 0.3, beat / 4)
e16 = at(env, t16); l16 = at(envl, t16)
print("by 16th mod 16 (all):", np.round([e16[k::16].mean() for k in range(16)], 2))
print("by 16th mod 16 (low):", np.round([l16[k::16].mean() for k in range(16)], 2))
json.dump({"beat": beat, "p16": p16, "bpm": 60 / beat}, open(OUT / "phase.json", "w"))
