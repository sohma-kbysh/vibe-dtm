#!/usr/bin/env python3
"""
mix.py -- the rendered movements in a hall, mastered into
renders/Ravel_Sonatine_<tag>.wav (24-bit) / .mp3 (320 kbps), the whole work, and
renders/Ravel_Sonatine_<tag>_<n>_<movement>.wav / .mp3, one file each; the measurements in .json.

  each movement   high-pass under A0, stereo width (piano.SIDE), a send to a real hall
                  (MAIR, St Paul's Hall from its front centre) at WET_TO_DRY_DB
  master          one gain for all three movements, so they keep their levels as played: up to
                  TARGET_LUFS for the whole work, but no more than leaves the true-peak limiter
                  LIMIT_MAX_DB to do.  No compressor
  ends            each movement until it has died away (below END_DB), a short fade to digital
                  silence, PAUSE_S to the next one's first note

    python mix.py [tag] [--dry DIR] [--side WIDTH]     DIR: mvt1..3.wav of another piano, dry
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import lfilter, oaconvolve, resample_poly

from _paths import ROOT  # also puts dtm/ on sys.path

import hall
from mixing import butter, place, tp_limiter
import piano

SR = 44100
CACHE = ROOT / "_render_cache.nosync" / "jobs"
OUT = ROOT / "renders"
NAME, TITLE, COMPOSER = "Ravel_Sonatine", "Sonatine, M. 40", "Maurice Ravel"
MOVEMENTS = {"mvt1": ("1_Modere", "I. Modéré"), "mvt2": ("2_Menuet", "II. Mouvement de menuet"),
             "mvt3": ("3_Anime", "III. Animé")}

HPF_HZ = 22                 # 4th order; below A0 (27.5 Hz: -0.7 dB) there are only thumps, as strong as 25-60 Hz
# No EQ: the keys are evened in piano.py, and the movements measure -16 dB at 2-4 kHz and -32..-39 dB
# at 4-8 kHz re the whole: neither dull nor hard
WET_TO_DRY_DB = -1.0        # as reverberant at 1-4 kHz as a recording of the work in a hall, measured over the same bars
HALL_RETURN_EQ = (90, 12000)
HALL_SHELVES = ((600, -5.0), (3000, -2.0))    # less of the hall below: it is what blurs the running notes
TARGET_LUFS = -20.0
CEILING_DB = -1.0
LIMIT_MAX_DB = 3.0
LEAD_S, PAUSE_S = 0.5, 2.5  # before the first note of a file; silence between the movements
END_DB, FADE_S = -80.0, 1.0


def in_hall(x: np.ndarray, side: float = piano.SIDE) -> tuple[np.ndarray, np.ndarray]:
    """a rendered movement -> (dry, hall)"""
    x = np.concatenate([x, np.zeros((4 * SR, 2))])
    y = place(butter(x, HPF_HZ, "highpass", 4), 0.0, side)
    ir = hall.mair_send_ir((1,))
    wet = np.stack([oaconvolve(y[:, c], ir[:, c])[:len(y)] for c in range(2)], 1)
    wet = butter(butter(wet, HALL_RETURN_EQ[0], "highpass", 2), HALL_RETURN_EQ[1], "lowpass", 2)
    for hz, db in HALL_SHELVES:
        wet = shelf(wet, hz, db)
    return y, wet


def shelf(x: np.ndarray, hz: float, db: float) -> np.ndarray:
    """db below hz, nothing well above it (first order)"""
    g, k = 10 ** (db / 20), np.tan(np.pi * hz / SR)
    return lfilter([1 + g * k, g * k - 1], [1 + k, k - 1], x, axis=0)


def energy(x: np.ndarray) -> float:
    return float((x ** 2).sum())


def true_peak_db(x: np.ndarray) -> float:
    return float(20 * np.log10(np.abs(resample_poly(x, 4, 1, axis=0)).max()))


def ebur128(path) -> dict:
    """integrated loudness, loudness range and true peak, as ffmpeg measures the file"""
    r = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-i", str(path), "-af", "ebur128=peak=true:framelog=quiet",
                        "-f", "null", "-"], capture_output=True, text=True, check=True).stderr
    s = r[r.rindex("Summary:"):]
    val = lambda k: float(re.search(rf"{k}:\s+(-?[\d.]+|-inf)", s)[1])
    return dict(lufs=val("I"), lra=val("LRA"), true_peak_db=val("Peak"))


def write(path, x: np.ndarray, title: str, track: int | None = None) -> dict:
    sf.write(path, x, SR, subtype="PCM_24")
    meta = [f"title={title}", f"artist={COMPOSER}", f"composer={COMPOSER}", f"album={TITLE}"] + ([f"track={track}"] if track else [])
    subprocess.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(path), "-codec:a", "libmp3lame", "-b:a", "320k",
                    *[a for m in meta for a in ("-metadata", m)], str(path.with_suffix(".mp3"))], check=True)
    return dict(ebur128(path), length_s=round(len(x) / SR, 2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tag", nargs="?", default="mix")
    ap.add_argument("--dry", type=Path, default=CACHE)
    ap.add_argument("--side", type=float, default=piano.SIDE)
    a = ap.parse_args()
    import pyloudnorm as pyln
    halls, info = [], {}
    for name in MOVEMENTS:
        x, sr = sf.read(a.dry / f"{name}.wav", always_2d=True)
        assert sr == SR
        halls.append(in_hall(x, a.side))
    # one hall for the whole work.  Measured on the music: the response has unit energy over all
    # frequencies, but answers the piano's range several dB more strongly
    send = WET_TO_DRY_DB - 10 * np.log10(sum(energy(w) for _, w in halls) / sum(energy(y) for y, _ in halls))
    parts = [y + w * 10 ** (send / 20) for y, w in halls]
    for name, (y, w) in zip(MOVEMENTS, halls):
        info[name] = dict(wet_to_dry_db=round(send + 10 * np.log10(energy(w) / energy(y)), 1))
    del halls
    lufs = pyln.Meter(SR).integrated_loudness(np.concatenate(parts))
    peak = max(true_peak_db(y) for y in parts)
    gain = min(TARGET_LUFS - lufs, CEILING_DB + LIMIT_MAX_DB - peak)

    OUT.mkdir(exist_ok=True)
    whole, t = [np.zeros((int(LEAD_S * SR), 2))], LEAD_S
    for i, (name, y) in enumerate(zip(MOVEMENTS, parts)):
        pre = y * 10 ** (gain / 20)
        z, gr = tp_limiter(pre, CEILING_DB)
        on = np.abs(pre).max(1) > 1e-3
        act = np.abs(z[on]).max(1) / np.abs(pre[on]).max(1) < 10 ** (-0.1 / 20)
        loud = np.where(np.abs(z).max(1) > 10 ** (END_DB / 20))[0]
        a0, b0 = max(0, loud[0] - int(0.01 * SR)), min(len(z), loud[-1] + int(FADE_S * SR))
        z = z[a0:b0].copy()
        k = min(int(FADE_S * SR), len(z))
        z[-k:] *= np.cos(np.linspace(0, np.pi / 2, k))[:, None] ** 2
        z[:int(0.005 * SR)] *= np.linspace(0, 1, int(0.005 * SR))[:, None]
        file, title = MOVEMENTS[name]
        one = np.concatenate([np.zeros((int(LEAD_S * SR), 2)), z, np.zeros((int(0.5 * SR), 2))])
        info[name].update(start_s=round(t, 2), **write(OUT / f"{NAME}_{a.tag}_{file}.wav", one, f"{TITLE}: {title}", i + 1),
                          limiter_max_db=round(gr, 2), limiter_acts_s=round(float(act.sum() / SR), 2))
        last = i == len(MOVEMENTS) - 1
        whole += [z, np.zeros((int((0.5 if last else PAUSE_S) * SR), 2))]
        t += len(z) / SR + PAUSE_S
    path = OUT / f"{NAME}_{a.tag}.wav"
    m = write(path, np.concatenate(whole), TITLE)
    info = dict(whole=dict(m, gain_db=round(gain, 1), hall_send_db=round(send, 1), held_back_db=round(TARGET_LUFS - lufs - gain, 1),
                           limiter_max_db=min(v["limiter_max_db"] for v in info.values())), **info)
    path.with_suffix(".json").write_text(json.dumps(info, indent=1) + "\n")
    print(json.dumps(info, indent=1))
    print("wrote", path, "and .mp3, and one of each per movement")


if __name__ == "__main__":
    main()
