"""a01_overview.py -- first look at the reference (SSBU "Route 10"):
loudness over time, tempo and beat grid, key per section, a spectrogram."""
import json
from pathlib import Path
import numpy as np
import librosa
import librosa.display
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
REF = ROOT / "source" / "reference" / "ssbu_route10.wav"
OUT = ROOT / "analysis"
(OUT / "cache").mkdir(parents=True, exist_ok=True)

y, sr = librosa.load(REF, sr=22050, mono=True)
dur = len(y) / sr
hop = 512
rms = librosa.feature.rms(y=y, hop_length=hop)[0]
t = librosa.times_like(rms, sr=sr, hop_length=hop)
db = 20 * np.log10(rms + 1e-9)
print(f"duration {dur:.2f} s")
for s in range(0, int(dur), 5):
    m = (t >= s) & (t < s + 5)
    print(f"{s:4d}s {db[m].mean():6.1f} dB", end="   " if (s // 5) % 4 != 3 else "\n")
print()
onset_env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop)
tempo, beats = librosa.beat.beat_track(onset_envelope=onset_env, sr=sr, hop_length=hop, units="time")
tempo = float(np.atleast_1d(tempo)[0])
ibi = np.diff(beats)
print(f"tempo {tempo:.2f} bpm, {len(beats)} beats, first beat {beats[0]:.3f} s, median IBI {np.median(ibi):.4f} s ({60/np.median(ibi):.2f} bpm)")
# local tempo every 10 s
for s in range(0, int(dur), 10):
    m = (beats[1:] >= s) & (beats[1:] < s + 10)
    if m.sum() > 2:
        print(f"  {s:4d}-{s+10}s {60/np.median(ibi[m]):6.2f} bpm")
# key per 15 s window (Krumhansl profiles)
maj = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
mnr = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
names = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
chroma = librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=hop)
tc = librosa.times_like(chroma, sr=sr, hop_length=hop)
def key_of(c):
    best = []
    for k in range(12):
        best.append((np.corrcoef(c, np.roll(maj, k))[0, 1], names[k] + " major"))
        best.append((np.corrcoef(c, np.roll(mnr, k))[0, 1], names[k] + " minor"))
    best.sort(reverse=True)
    return best[:2]
print("key per 15 s:")
for s in range(0, int(dur), 15):
    m = (tc >= s) & (tc < s + 15)
    k = key_of(chroma[:, m].mean(1))
    print(f"  {s:4d}s  {k[0][1]:9s} {k[0][0]:.2f}   ({k[1][1]} {k[1][0]:.2f})")
print("whole:", key_of(chroma.mean(1)))
json.dump({"duration": dur, "tempo": tempo, "beats": beats.tolist()}, open(OUT / "cache" / "overview.json", "w"))
S = librosa.amplitude_to_db(np.abs(librosa.stft(y, n_fft=4096, hop_length=1024)), ref=np.max)
fig, ax = plt.subplots(2, 1, figsize=(22, 9), sharex=True)
librosa.display.specshow(S, sr=sr, hop_length=1024, x_axis="time", y_axis="log", ax=ax[0], vmin=-80)
ax[1].plot(t, db); ax[1].set_ylabel("RMS dB"); ax[1].grid(alpha=.3)
ax[1].set_xticks(np.arange(0, dur, 10))
fig.tight_layout(); fig.savefig(OUT / "fig" / "overview.png", dpi=70)
