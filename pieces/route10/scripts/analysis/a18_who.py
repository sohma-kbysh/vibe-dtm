"""a18_who.py -- who plays what in the Smash recording? For every sustained note the mockup gives the accordion or
the violin, measure in a recording at that note's time: the pitch wobble of its harmonics 1-3
(vibrato, 4-9 Hz, cents) and how narrow its spectral lines are (accordion reeds: steady, narrow;
bowed strings: vibrato, a section's lines wider). Grouped by section and role.

    python a18_who.py REF.wav [MIX.wav ...]   (REF's first downbeat 0.306 s, the mixes' 0.271 s)

Runs with the repository's main venv (it imports build.py for the parts' notes and roles).
"per" is the share of a note's pitch wobble at 4.5-7.5 Hz (periodic vibrato); in a full mix it
does not separate the instruments.
"""
import sys
from collections import defaultdict

import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfiltfilt, stft

from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import build  # noqa: E402

build.S = build.score_a_src()
tags = []
_add = build.add


def add(part, bar, length, pitch, vel):
    f = sys._getframe(1)
    if f.f_code.co_name == "take":
        role, fn = f.f_locals["track"], sys._getframe(2).f_code.co_name
    else:
        role = fn = f.f_code.co_name
    tags.append((part, role, fn, bar, length, pitch))
    _add(part, bar, length, pitch, vel)


build.add = add
build.build_song()
BAR = build.BAR


def section(bar):
    if bar < 4:
        return "00 intro (light)"
    o = (bar - 4) % 90
    for lo, hi, nm in ((0, 4, "01 intro"), (4, 20, "02 A"), (20, 36, "03 B"), (36, 44, "04 C pedal"),
                       (44, 60, "05 A2"), (60, 76, "06 B2"), (76, 78, "07 Cb-Db"), (78, 86, "08 Eb pedal"),
                       (86, 90, "09 intro")):
        if lo <= o < hi:
            return nm


def load(path):
    x, sr = sf.read(path, always_2d=True, dtype="float32")
    assert sr == 44100
    return x.mean(1)


SR = 44100
NFFT, HOP = 8192, 256
SOS = butter(2, [4, 9], btype="band", fs=SR / HOP, output="sos")


def measure(y, t0, t1, pitch):
    seg = y[int(t0 * SR):int(t1 * SR)]
    if len(seg) < NFFT + 40 * HOP:
        return None
    fr, _, Z = stft(seg, SR, nperseg=NFFT, noverlap=NFFT - HOP, window="hann", boundary=None, padded=False)
    S = np.abs(Z)
    f0 = 440 * 2 ** ((pitch - 69) / 12)
    out = []
    for h in (1, 2, 3):
        fc = h * f0
        m = np.where((fr > fc * 2 ** (-0.7 / 12)) & (fr < fc * 2 ** (0.7 / 12)))[0]
        if len(m) < 5:
            continue
        sub = S[m]
        k = sub.argmax(0)
        fk = []
        for j, kk in enumerate(k):
            if 0 < kk < len(m) - 1:
                a, b, c = np.log(sub[kk - 1:kk + 2, j] + 1e-12)
                d = 0.5 * (a - c) / (a - 2 * b + c - 1e-12)
                fk.append(fr[m[kk]] + d * (fr[1] - fr[0]))
            else:
                fk.append(fr[m[kk]])
        cents = 1200 * np.log2(np.array(fk) / fc)
        cents -= np.median(cents)
        fm = np.std(sosfiltfilt(SOS, cents))
        from scipy.signal import welch
        fs = SR / HOP
        fw, Pw = welch(cents - cents.mean(), fs, nperseg=min(len(cents), 256), nfft=1024)
        per = Pw[(fw >= 4.5) & (fw <= 7.5)].sum() / (Pw[(fw >= 1) & (fw <= 15)].sum() + 1e-12)
        # line narrowness: the long-term spectrum's energy within +-15 cents of its peak / within +-60
        P = (sub ** 2).mean(1)
        pk = fr[m[P.argmax()]]
        c_rel = 1200 * np.log2(fr[m] / pk)
        nar = P[np.abs(c_rel) <= 15].sum() / (P[np.abs(c_rel) <= 60].sum() + 1e-12)
        level = 10 * np.log10(P.max() + 1e-12)
        out.append((fm, nar, per))
    if not out:
        return None
    o = np.array(out)
    return o[:, 0].mean(), o[:, 1].mean(), o[:, 2].mean()


paths = sys.argv[1:]
ys = [load(p) for p in paths]
leads = [0.306] + [0.271] * (len(paths) - 1)
groups = defaultdict(list)
for part, role, fn, bar, length, pitch in tags:
    if part not in ("accordion", "violin") or length * BAR < 0.45:
        continue
    r = role
    if fn == "pedal" and part == "accordion":
        r = "pedal top" if length >= 1.5 else "pedal chords"
    if role == "Strings - Low":
        r = "intro top" if pitch >= 70 else "intro low"
    key = (section(bar), part, r, fn)
    row = []
    for y, lead in zip(ys, leads):
        t0 = lead + bar * BAR + 0.12
        t1 = lead + (bar + length) * BAR - 0.04
        row.append(measure(y, t0, t1, pitch))
    if all(r is not None for r in row):
        groups[key].append((pitch, row))

names = [p.split("/")[-1][:14] for p in paths]
print(f"{'section':18s} {'mockup part':10s} {'role':16s} {'n':>3s} {'pitch':>9s}   " +
      "  ".join(f"{n:>14s} vib narrow per" for n in names))
for key in sorted(groups):
    rows = groups[key]
    ps = [p for p, _ in rows]
    cells = []
    for i in range(len(paths)):
        fm = np.median([r[i][0] for _, r in rows])
        nar = np.median([r[i][1] for _, r in rows])
        per = np.median([r[i][2] for _, r in rows])
        cells.append(f"{fm:13.1f}  {nar:5.2f}  {per:4.2f}")
    print(f"{key[0]:18s} {key[1]:10s} {key[2][:16]:16s} {len(rows):3d} {min(ps):4d}-{max(ps):<4d} " + " ".join(cells))
