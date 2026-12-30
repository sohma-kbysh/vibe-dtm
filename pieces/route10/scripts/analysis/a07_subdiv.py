"""a07_subdiv.py -- is the beat divided in 2, 3, 4 or 6?  For each, the best
phase and how much stronger the grid's onsets are than the midpoints."""
import json
from pathlib import Path
import numpy as np
import librosa

ROOT = Path(__file__).resolve().parents[2]
REF = ROOT / "source" / "reference" / "ssbu_route10.wav"
ph = json.load(open(ROOT / "analysis" / "cache" / "phase.json"))
beat = ph["beat"]
sr, hop = 44100, 64
y, _ = librosa.load(REF, sr=sr, mono=True)
fr = sr / hop
on = librosa.onset.onset_detect(y=y, sr=sr, hop_length=hop, units="time", backtrack=False,
                                delta=0.05)
print(len(on), "onsets")
# phase histogram of onsets modulo one beat
frac = ((on - ph["p16"]) / beat) % 1.0
h, e = np.histogram(frac, bins=48, range=(0, 1))
for i in range(48):
    print(f"{e[i]:.3f} {'#' * int(h[i] / max(h) * 60)}")
