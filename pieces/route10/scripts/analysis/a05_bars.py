"""a05_bars.py -- downbeats from harmony changes, then the bar list: per bar
its time, chroma, bass and a chord label; the form from bar similarity."""
import json
from pathlib import Path
import numpy as np
import librosa

ROOT = Path(__file__).resolve().parents[2]
REF = ROOT / "source" / "reference" / "ssbu_route10.wav"
OUT = ROOT / "analysis" / "cache"
ph = json.load(open(OUT / "phase.json"))
beat, b0 = ph["beat"], ph["p16"] + 2 * ph["beat"] / 4
sr = 22050
y, _ = librosa.load(REF, sr=sr, mono=True)
yh, yp = librosa.effects.hpss(y, margin=2.0)
hop = 256
fr = sr / hop
C = np.abs(librosa.cqt(yh, sr=sr, hop_length=hop, fmin=librosa.note_to_hz("C1"), n_bins=84))
chroma = librosa.feature.chroma_cqt(C=C, sr=sr, hop_length=hop)
beats = np.arange(b0, len(y) / sr - beat, beat)
def seg(M, t0, t1):
    a, b = int(t0 * fr), max(int(t1 * fr), int(t0 * fr) + 1)
    return M[:, a:b].mean(1)
cb = np.stack([seg(chroma, t, t + beat) for t in beats], 1)
cbn = cb / (np.linalg.norm(cb, axis=0, keepdims=True) + 1e-9)
nov = 1 - (cbn[:, 1:] * cbn[:, :-1]).sum(0)   # change INTO beat i+1
print("chroma change into beat, by (beat index mod 4):",
      [round(float(nov[(np.arange(len(nov)) + 1) % 4 == k].mean()), 3) for k in range(4)])
# bass: lowest strong CQT peak per beat in C1..C4 (36 bins)
low = C[:36]
bass = []
for t in beats:
    v = seg(low, t + 0.02, t + beat * 0.6)
    bass.append(int(np.argmax(v)) + 24)  # midi of C1 = 24
names = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
json.dump({"beats": beats.tolist(), "nov": nov.tolist(), "bass": bass, "chroma": cb.T.tolist()},
          open(OUT / "beats.json", "w"))
for off in range(4):
    print(f"offset {off}: bass changes on beat 1 of bar: "
          f"{np.mean([bass[i] != bass[i-1] for i in range(1, len(bass)) if (i - off) % 4 == 0]):.2f}, "
          f"other beats {np.mean([bass[i] != bass[i-1] for i in range(1, len(bass)) if (i - off) % 4 != 0]):.2f}")
