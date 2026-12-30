"""a06_intro.py -- the first seconds: onsets on the grid, the bass and the top note."""
import json
from pathlib import Path
import numpy as np
import librosa

ROOT = Path(__file__).resolve().parents[2]
REF = ROOT / "source" / "reference" / "ssbu_route10.wav"
ph = json.load(open(ROOT / "analysis" / "cache" / "phase.json"))
beat, p16 = ph["beat"], ph["p16"]
sr = 44100
y, _ = librosa.load(REF, sr=sr, mono=True, duration=14)
on = librosa.onset.onset_detect(y=y, sr=sr, hop_length=128, units="time", backtrack=False)
env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=128)
C = np.abs(librosa.cqt(y, sr=sr, hop_length=128, fmin=librosa.note_to_hz("C1"), n_bins=96))
names = librosa.midi_to_note(np.arange(24, 120))
for t in on:
    g = (t - p16) / (beat / 4)
    i = int(t * sr / 128)
    v = C[:, i + 3:i + 25].mean(1)
    top = np.argsort(v)[::-1][:4]
    print(f"{t:6.3f}s  16th#{g:6.2f}  str {env[i]:5.2f}  rms {20*np.log10(np.sqrt(np.mean(y[int(t*sr):int(t*sr)+2000]**2))+1e-9):6.1f}  peaks {' '.join(names[top])}")
