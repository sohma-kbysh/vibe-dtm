"""a02_grid.py -- exact tempo and phase (the reference is sequenced: one tempo),
the bar phase, and the loop: its length in bars and where it starts."""
import json
from pathlib import Path
import numpy as np
import librosa

ROOT = Path(__file__).resolve().parents[2]
REF = ROOT / "source" / "reference" / "ssbu_route10.wav"
OUT = ROOT / "analysis" / "cache"
sr, hop = 44100, 128
y, _ = librosa.load(REF, sr=sr, mono=True)
env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop, aggregate=np.median)
fr = sr / hop
def score(bpm, phase, sub=4):
    step = 60 / bpm / sub
    tt = np.arange(phase, len(y) / sr - 0.2, step)
    idx = np.round(tt * fr).astype(int)
    return env[idx].mean()
best = (0, 0, 0)
for bpm in np.arange(142.5, 144.5, 0.01):
    step = 60 / bpm / 4
    for ph in np.arange(0, step, 0.002):
        s = score(bpm, ph)
        if s > best[0]:
            best = (s, bpm, ph)
s0, bpm, ph = best
# refine
for b in np.arange(bpm - 0.012, bpm + 0.012, 0.001):
    for p in np.arange(ph - 0.003, ph + 0.003, 0.0002):
        s = score(b, p)
        if s > best[0]:
            best = (s, b, p)
s0, bpm, ph = best
print(f"grid: {bpm:.3f} bpm, first 16th at {ph:.4f} s (score {s0:.3f} vs off-grid {score(bpm, ph + 60/bpm/8):.3f})")
# which 16th position in the beat is strongest -> beat phase
beat = 60 / bpm
pos = [score(bpm / 1, ph + k * beat / 4, sub=1) for k in range(4)]
print("strength by 16th within the beat:", np.round(pos, 3))
b0 = ph + int(np.argmax(pos)) * beat / 4
# bar phase: low-band onsets (bass / downbeats) by beat position mod 4
yl = librosa.effects.preemphasis(y, coef=-0.97)  # de-emphasis: favour lows
envl = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop, fmax=300, n_mels=32)
def at(e, t):
    return e[np.clip(np.round(np.asarray(t) * fr).astype(int), 0, len(e) - 1)]
beats = np.arange(b0, len(y) / sr - 0.2, beat)
lowb = at(envl, beats)
print("low-band onset by beat mod 4:", [round(float(lowb[k::4].mean()), 3) for k in range(4)])
allb = at(env, beats)
print("all-band onset by beat mod 4:", [round(float(allb[k::4].mean()), 3) for k in range(4)])
# loop: chroma per beat, compare lag L beats
C = librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=512)
fc = sr / 512
cb = np.stack([C[:, int(t * fc):int((t + beat) * fc)].mean(1) for t in beats[:-1]], 1)
cb /= np.linalg.norm(cb, axis=0, keepdims=True) + 1e-9
res = []
for L in range(64, 400):
    sim = (cb[:, :-L] * cb[:, L:]).sum(0)
    res.append((L, sim.mean()))
res.sort(key=lambda r: -r[1])
print("best loop lags (beats):", [(L, round(s, 3)) for L, s in res[:8]])
L = res[0][0]
sim = (cb[:, :-L] * cb[:, L:]).sum(0)
# loop start: first beat from which the similarity stays high
run = np.convolve(sim > 0.9, np.ones(16) / 16, mode="valid")
start = int(np.argmax(run > 0.9))
print(f"loop {L} beats = {L/4} bars = {L*beat:.3f} s; similarity >0.9 from beat {start} ({beats[start]:.2f} s) "
      f"until beat {start + int(np.where(run > 0.5)[0][-1] - np.argmax(run > 0.9))}")
json.dump({"bpm": bpm, "first16": ph, "beat0": b0, "beat": beat, "loop_beats": L,
           "sim": sim.tolist()}, open(OUT / "grid.json", "w"))
