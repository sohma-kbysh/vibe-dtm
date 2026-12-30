"""a03_period.py -- the beat period from long-lag autocorrelation of the onset
envelope, and the loop period from cross-correlation, both to < 1 ms."""
from pathlib import Path
import numpy as np
import librosa

ROOT = Path(__file__).resolve().parents[2]
REF = ROOT / "source" / "reference" / "ssbu_route10.wav"
sr, hop = 44100, 64
y, _ = librosa.load(REF, sr=sr, mono=True)
env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop)
env = env - np.convolve(env, np.ones(301) / 301, mode="same")
fr = sr / hop
n = len(env)
F = np.fft.rfft(env, 2 * n)
ac = np.fft.irfft(F * np.conj(F))[:n]
ac /= ac[0]
def peak(lag_s, w=0.03):
    a, b = int((lag_s - w) * fr), int((lag_s + w) * fr)
    i = a + int(np.argmax(ac[a:b]))
    d = 0.5 * (ac[i - 1] - ac[i + 1]) / (ac[i - 1] - 2 * ac[i] + ac[i + 1])
    return (i + d) / fr, ac[i]
b = 60 / 143.4
for k in [1, 4, 16, 32, 64, 128, 243, 244]:
    lag, v = peak(k * b, w=min(0.2, 0.15 * b * max(1, k / 8)))
    print(f"{k:4d} beats: lag {lag:9.4f} s  -> beat {lag/k*1000:8.3f} ms = {60*k/lag:8.3f} bpm   (ac {v:.3f})")
# loop period: the onset envelope against itself near 101.8 s
for guess in [101.8]:
    lag, v = peak(guess, 1.5)
    print(f"loop: {lag:.4f} s (ac {v:.3f})")
    for nb in [240, 242, 243, 244, 246]:
        print(f"   as {nb} beats: {60*nb/lag:.3f} bpm")
