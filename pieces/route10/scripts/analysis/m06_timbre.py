"""m06_timbre.py -- who plays the tune where.  For every melody note of the
original (fan MIDI, Harmonica) at its place in the Masters version, at the note's
own pitch and an octave up/down: the level of its fundamental and harmonics over
the note (decay in dB per second), its vibrato (pitch sd in cents, rate), and
which octave is strongest.  Summed per 4 bars."""
import json
from pathlib import Path
import numpy as np
import librosa
import mido

ROOT = Path(__file__).resolve().parents[2]
REF = ROOT / "source" / "reference" / "masters_route10.wav"
d = json.load(open(ROOT / "analysis" / "cache" / "masters_bars.json")); T0, u = d["T0"], d["bar"] / 8
sr = 44100
y, _ = librosa.load(REF, sr=sr, mono=True)
m = mido.MidiFile(ROOT / "source" / "vgmusic" / "PBW-Route-10.mid")
tpb = m.ticks_per_beat
def notes(name):
    for tr in m.tracks:
        if tr.name == name:
            t = 0; on = {}; out = []
            for x in tr:
                t += x.time
                if x.type == "note_on" and x.velocity > 0: on[x.note] = t
                elif x.type in ("note_off", "note_on") and x.note in on:
                    s = on.pop(x.note); out.append((s / (tpb / 4), (t - s) / (tpb / 4), x.note))
            return out
import sys
mel = notes(sys.argv[1] if len(sys.argv) > 1 else "Harmonica")
MAP = [(4, 4, 16), (20, 20, 16), (44, 4, 16), (60, 20, 16)]   # (Masters bar, orig bar, n bars): two loops
n_fft, hop = 8192, 256
S = np.abs(librosa.stft(y, n_fft=n_fft, hop_length=hop))
freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
fr = sr / hop
def band(f):
    i = int(round(f / (sr / n_fft)))
    return S[max(0, i - 2):i + 3]
rows = []
for sb, ob, nb in MAP:
    for (p16, d16, pitch) in mel:
        o = int(p16 // 16)
        if not (ob <= o < ob + nb) or d16 < 4:
            continue
        sbar = sb + (o - ob)
        t0 = T0 + (sbar * 8 + (p16 - o * 16) / 2) * u
        dur = d16 / 2 * u
        a, b = int((t0 + 0.03) * fr), int((t0 + dur - 0.02) * fr)
        if b - a < 6: continue
        res = {}
        for oc in (-12, 0, 12):
            f0 = librosa.midi_to_hz(pitch + oc)
            lv = [20 * np.log10(band(f0 * h)[:, a:b].max(0) + 1e-9) for h in (1, 2, 3)]
            res[oc] = float(np.mean([v.mean() for v in lv]))
        best = max(res, key=res.get)
        f0 = librosa.midi_to_hz(pitch + best)
        # envelope of the fundamental+2nd harmonic, decay slope
        env = 20 * np.log10(band(f0)[:, a:b].max(0) + band(2 * f0)[:, a:b].max(0) + 1e-9)
        tt = np.arange(len(env)) / fr
        slope = float(np.polyfit(tt, env, 1)[0])
        # vibrato: peak frequency of the 2nd harmonic by parabolic interpolation
        i0 = int(round(2 * f0 / (sr / n_fft)))
        seg = S[i0 - 6:i0 + 7, a:b]
        k = np.argmax(seg, 0)
        k = np.clip(k, 1, seg.shape[0] - 2)
        al, be, ga = (np.log(seg[k - 1, range(seg.shape[1])] + 1e-9), np.log(seg[k, range(seg.shape[1])] + 1e-9),
                      np.log(seg[k + 1, range(seg.shape[1])] + 1e-9))
        off = 0.5 * (al - ga) / (al - 2 * be + ga + 1e-9)
        fpk = (i0 - 6 + k + off) * sr / n_fft
        cents = 1200 * np.log2(fpk / (2 * f0))
        cents = cents - np.convolve(cents, np.ones(9) / 9, mode="same") if len(cents) > 12 else cents * 0
        vib = float(np.std(cents[4:-4])) if len(cents) > 12 else float("nan")
        rows.append((sbar, pitch, best, res[best] - max(v for kk, v in res.items() if kk != best), slope, vib, dur))
print("smash bar | notes | octave (-12/0/+12 counts) | median decay dB/s | median vibrato sd cents")
for g in range(0, 100, 4):
    rr = [r for r in rows if g <= r[0] < g + 4]
    if not rr: continue
    octs = [sum(1 for r in rr if r[2] == oc) for oc in (-12, 0, 12)]
    print(f"{g:3d}-{g+3:3d} | {len(rr):2d} | {octs} | {np.median([r[4] for r in rr]):6.1f} | {np.nanmedian([r[5] for r in rr]):5.1f}")
json.dump(rows, open(ROOT / "analysis" / "cache" / "masters_timbre.json", "w"))
