#!/usr/bin/env python3
"""
mix.py -- mix and master the rendered parts into renders/Route10_<tag>.wav (24-bit)
and .mp3 (320 kbps).

  each part   high-pass, EQ, placed in the stereo field (mixing.place), its trim, and
              its share of one room reverb (a send, set as a wet / dry energy ratio)
  sections    the reference's dynamics: the mix's level per bar is moved towards the
              Smash recording's (smoothed over 2 bars, at most +-DYN_MAX_DB), so that
              its calm sections (intro, the C and Eb pedals) are as soft as there
  master      glue compressor -> the reference's loudness -> true-peak limiter at
              CEILING_DB -> fade (as the reference's, FADE_S in build.py)

    python mix.py [--out TAG] [--solo part,part] [--no-dyn]
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess

import numpy as np
import pedalboard as pb
import pyloudnorm as pyln
import soundfile as sf
from scipy.ndimage import uniform_filter1d
from scipy.signal import fftconvolve, resample_poly

from _paths import ROOT  # also puts dtm/ on sys.path

from mixing import butter, eq_board, place, tp_limiter

SR = 44100
SET = os.environ.get("ROUTE10_SET", "")          # see render.py
CACHE = ROOT / "_render_cache.nosync" / (f"jobs_{SET}" if SET else "jobs")
JOBS = ROOT / "midi" / SET / "jobs.json" if SET else ROOT / "midi" / "jobs.json"
OUT = ROOT / "renders"
REF = ROOT / "source" / "reference" / "ssbu_route10.wav"
TITLE = "Route 10 (Smash Bros. arrangement) - mockup"

# trim dB, pan (-1..1), stereo width kept, high-pass Hz, EQ, reverb wet/dry dB
STEMS = {
    # the bandoneon: the Smash accordion's 3rd-4th harmonics (1.2-2.4 kHz) are 10-20 dB stronger
    "accordion": dict(lufs=-23.2, pan=-0.15, side=0.4, hpf=120, eq=[("peak", 400, -2.5, 0.9), ("peak", 1600, 8.0, 0.7), ("peak", 3500, 2.0, 0.9)],
                      verb=-11.0),
    # the same part rendered in Cubase with HALion Sonic SE's "[GM 022] Accordion" (--swap
    # accordion=WAV@accordion_halion): already close to the Smash accordion below 1.5 kHz, its
    # 4th-12th harmonics 5-13 dB weaker; this shelf brings them to within 3.4 dB on average
    "accordion_halion": dict(lufs=-23.2, pan=-0.15, side=0.4, hpf=120, eq=[("hshelf", 2200, 8.0, 0.7)], verb=-11.0),
    # BBC SO Discover strings (their own hall in the samples: less of the room): set by loudness
    "violins":   dict(lufs=-27.5, pan=-0.30, side=0.5, hpf=150, eq=[], verb=-15.0),
    "violins_spicc": dict(lufs=-30.0, pan=-0.30, side=0.5, hpf=150, eq=[], verb=-15.0),
    "violins2_spicc": dict(lufs=-32.0, pan=-0.15, side=0.5, hpf=150, eq=[], verb=-15.0),
    "violas_spicc": dict(lufs=-32.0, pan=0.15, side=0.5, hpf=140, eq=[("peak", 300, -3.0, 0.9)], verb=-15.0),
    # --orch: winds, brass, harp, timpani (BBC SO Discover)
    "flute":     dict(lufs=-30.0, pan=-0.05, side=0.4, hpf=200, eq=[], verb=-14.0),
    "clarinet":  dict(lufs=-31.0, pan=0.10, side=0.4, hpf=120, eq=[], verb=-14.0),
    "horns":     dict(lufs=-29.0, pan=-0.25, side=0.5, hpf=80, eq=[("peak", 300, -2.5, 0.9)], verb=-13.0),
    "trombones": dict(lufs=-30.0, pan=0.25, side=0.5, hpf=60, eq=[], verb=-13.0),
    "basstrombone": dict(lufs=-32.0, pan=0.30, side=0.4, hpf=35, eq=[], verb=-14.0),
    "harp":      dict(lufs=-31.0, pan=-0.45, side=0.5, hpf=80, eq=[], verb=-12.0),
    "timpani":   dict(lufs=-30.0, pan=0.0, side=0.4, hpf=35, eq=[], verb=-12.0),
    "violas":    dict(lufs=-33.0, pan=0.15, side=0.5, hpf=100, eq=[], verb=-15.0),
    "celli":     dict(lufs=-31.0, pan=0.30, side=0.4, hpf=50, eq=[], verb=-15.0),
    "piano":     dict(trim=-4.0, pan=0.05, side=0.5, hpf=90, eq=[("peak", 450, -3.0, 0.9), ("peak", 2500, 2.0, 0.9)],
                      verb=-13.0),
    "guitar":    dict(lufs=-27.3, pan=0.45, side=0.4, hpf=90, eq=[("peak", 300, -1.5, 1.0)],
                      verb=-13.0),
    "bass":      dict(lufs=-28.5, pan=0.05, side=0.2, hpf=40, eq=[("lshelf", 60, -3.0, 0.7), ("peak", 160, 2.0, 0.9)],
                      verb=-24.0),
    "bass_arco": dict(lufs=-36.0, pan=0.05, side=0.3, hpf=36, eq=[], verb=-18.0),
    "claps":     dict(trim=-1.0, pan=0.20, side=0.5, hpf=300, eq=[], verb=-10.0),
    "shaker":    dict(lufs=-40.0, pan=0.25, side=0.6, hpf=2000, lpf=10000, eq=[], verb=-14.0),   # VSCO's shaker: its air above 12 kHz, which the reference lacks, cut
    # ROUTE10_SET=orig (build_orig.py): the game's own instruments
    "pads":      dict(lufs=-29.0, pan=-0.20, side=0.6, hpf=150, eq=[], verb=-14.0),
    "counter_va": dict(lufs=-29.5, pan=0.20, side=0.5, hpf=110, eq=[], verb=-15.0),
    "counter_vc": dict(lufs=-32.0, pan=0.30, side=0.4, hpf=60, eq=[], verb=-15.0),
    "flutes":    dict(lufs=-28.5, pan=-0.10, side=0.4, hpf=250, eq=[], verb=-13.0),
    "kick":      dict(trim=-4.0, pan=0.0, side=0.1, hpf=35, eq=[("peak", 60, 1.5, 1.0)], verb=-24.0),
    "sidestick": dict(trim=0.0, pan=0.10, side=0.3, hpf=200, eq=[], verb=-14.0),
    "cymbals":   dict(trim=-9.0, pan=-0.15, side=0.6, hpf=400, eq=[], verb=-12.0),
    "revcym":    dict(trim=-4.0, pan=0.0, side=0.7, hpf=400, eq=[], verb=-12.0),
}
# ROUTE10_SET=arr (build_arr.py, the purchased orchestral score): seated as an orchestra; the BBC
# SO stems keep their recorded balance (velocity = dynamic layer), the others set by loudness
ARR_STEMS = {
    "vn1": dict(trim=0.0, pan=-0.45, side=0.6, hpf=150, eq=[], verb=-16.0),
    "vn2": dict(trim=1.0, pan=-0.20, side=0.6, hpf=150, eq=[], verb=-16.0),
    "vla": dict(trim=3.0, pan=0.15, side=0.6, hpf=110, eq=[], verb=-16.0),
    "vc": dict(trim=-3.0, pan=0.35, side=0.5, hpf=50, eq=[], verb=-16.0),
    "cb": dict(trim=0.0, pan=0.45, side=0.4, hpf=35, eq=[], verb=-17.0),
    "picc": dict(trim=0.0, pan=-0.12, side=0.4, hpf=400, eq=[], verb=-14.0),
    "fl": dict(trim=0.0, pan=-0.08, side=0.4, hpf=250, eq=[], verb=-14.0),
    "ob": dict(trim=0.0, pan=0.06, side=0.4, hpf=200, eq=[], verb=-14.0),
    "cl": dict(trim=0.0, pan=-0.04, side=0.4, hpf=120, eq=[], verb=-14.0),
    "bsn": dict(trim=2.0, pan=0.10, side=0.4, hpf=50, eq=[], verb=-14.0),
    "hn": dict(trim=-4.5, pan=-0.30, side=0.5, hpf=60, eq=[], verb=-13.0),
    "tpt": dict(trim=-4.0, pan=0.12, side=0.4, hpf=150, eq=[], verb=-13.0),
    "tbn": dict(trim=-4.0, pan=0.28, side=0.4, hpf=60, eq=[], verb=-13.0),
    "btbn": dict(trim=-2.0, pan=0.34, side=0.4, hpf=40, eq=[], verb=-13.0),
    "tuba": dict(trim=0.0, pan=0.40, side=0.3, hpf=30, eq=[], verb=-14.0),
    "timp": dict(trim=0.0, pan=-0.05, side=0.4, hpf=35, eq=[], verb=-12.0),
    "accordion": dict(lufs=-21.0, pan=-0.05, side=0.3, hpf=120, eq=[("peak", 400, -2.0, 0.9), ("peak", 2200, 2.0, 0.8)],
                      verb=-13.0),
    "piano": dict(lufs=-24.0, pan=-0.25, side=0.5, hpf=60, eq=[("peak", 450, -2.0, 0.9)], verb=-14.0),
    "guitar": dict(lufs=-28.0, pan=0.30, side=0.4, hpf=90, eq=[("peak", 300, -1.5, 1.0)], verb=-14.0),
    "bass": dict(lufs=-27.0, pan=0.05, side=0.2, hpf=35, eq=[("peak", 160, 1.5, 0.9)], verb=-22.0),
    "drums": dict(lufs=-28.0, pan=0.0, side=0.5, hpf=35, eq=[], verb=-16.0),
    "tenordrums": dict(lufs=-31.0, pan=0.10, side=0.5, hpf=60, eq=[], verb=-13.0),
    "tambourine": dict(lufs=-31.0, pan=0.22, side=0.5, hpf=500, eq=[], verb=-13.0),
    "claps": dict(lufs=-29.0, pan=0.0, side=0.5, hpf=300, eq=[], verb=-12.0),
    "revcym": dict(lufs=-30.0, pan=0.0, side=0.7, hpf=400, eq=[], verb=-12.0),
}


def stem_of(name):
    if SET == "arr":
        return ARR_STEMS.get(name) or ARR_STEMS[name.split("_")[0]]
    return STEMS[name]


VERB = dict(rt60=1.3, hf_rt60=0.7, predelay_ms=15.0, seed=1)
VERB_RETURN_EQ = (180, 8000)
GLUE = (-18.0, 1.6, 20, 200)
CEILING_DB = -1.0
# --orch (jobs.json "orch"): the orchestra thickens 250-500 Hz (+5.5 dB against the Masters
# version) and dulls 2-8 kHz (-2.5); the Masters version has more 62-125 Hz
ORCH_MASTER_EQ = [("lshelf", 45, -3.5, 0.7), ("peak", 95, 2.5, 0.9), ("peak", 330, -4.5, 0.8), ("hshelf", 2500, 2.0, 0.7)]
DYN_MAX_DB = 8.0


def reverb_ir(rt60, hf_rt60, predelay_ms, seed, length_s=2.5):
    rng = np.random.default_rng(seed)
    n = int(length_s * SR)
    t = np.arange(n) / SR
    ir = np.zeros((n, 2))
    for c in range(2):
        noise = rng.standard_normal(n)
        lo = butter(noise[:, None], 4000, "lowpass", 2)[:, 0]
        ir[:, c] = lo * 10 ** (-3 * t / rt60) + (noise - lo) * 10 ** (-3 * t / hf_rt60)
    ir *= np.minimum(1.0, t / 0.03)[:, None]
    d = int(predelay_ms * SR / 1000)
    ir = np.concatenate([np.zeros((d, 2)), ir])[:n]
    return ir / np.sqrt((ir ** 2).sum() / 2)


def bar_db(x, lead, bar, nbars):
    """RMS dB per bar (mono)"""
    m = x.mean(1) if x.ndim == 2 else x
    out = []
    for k in range(nbars):
        a, b = int((lead + k * bar) * SR), int((lead + (k + 1) * bar) * SR)
        seg = m[a:b]
        out.append(10 * np.log10(np.mean(seg ** 2) + 1e-12) if len(seg) else -120.0)
    return np.array(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="mix")
    ap.add_argument("--solo", default="")
    ap.add_argument("--no-dyn", action="store_true")
    ap.add_argument("--lufs", type=float, help="master loudness (default: the Smash reference's)")
    ap.add_argument("--title", default=TITLE)
    ap.add_argument("--swap", action="append", default=[], metavar="STEM=WAV[@SETTINGS]",
                    help="use another render for a stem (e.g. the accordion rendered in Cubase), at the "
                         "stem's settings or at STEMS[SETTINGS]; cut or padded to the stem's length")
    a = ap.parse_args()
    swap = {}
    for kv in a.swap:
        name, rest = kv.split("=", 1)
        path, _, key = rest.partition("@")
        swap[name] = (path, key)
    spec = json.loads(JOBS.read_text())
    solo = set(a.solo.split(",")) if a.solo else None
    meter = pyln.Meter(SR)
    mix, send, report = None, None, {}
    for job in spec["jobs"]:
        name = job["name"]
        if solo and name not in solo:
            continue
        s = stem_of(name)
        x, sr = sf.read(CACHE / f"{name}.wav", dtype="float32", always_2d=True)
        if name in swap:
            path, key = swap[name]
            s = STEMS[key] if key else s
            w, sr = sf.read(path, dtype="float32", always_2d=True)
            w = w[:len(x)]
            x = np.concatenate([w, np.zeros((len(x) - len(w), w.shape[1]), np.float32)])
        y = butter(x.astype(np.float64), s["hpf"], "highpass", 2)
        if "lpf" in s:
            y = butter(y, s["lpf"], "lowpass", 4)
        if s["eq"]:
            y = pb.Pedalboard(eq_board(s["eq"]))(y.T.astype(np.float32), SR).T.astype(np.float64)
        y = place(y, s["pan"], s["side"]) * 10 ** (s.get("trim", 0.0) / 20)
        if "lufs" in s:                      # a stem set by its loudness while it plays
            y *= 10 ** ((s["lufs"] - meter.integrated_loudness(y[:int(spec["fade"][0] * SR)])) / 20)
        report[name] = round(float(meter.integrated_loudness(y[:int(spec["fade"][0] * SR)])), 1)
        if mix is None:
            mix, send = np.zeros_like(y), np.zeros_like(y)
        mix += y
        send += y * 10 ** (s["verb"] / 20)
    ir = reverb_ir(**VERB)
    wet = np.stack([fftconvolve(send[:, c], ir[:, c])[:len(send)] for c in range(2)], 1)
    wet = butter(butter(wet, VERB_RETURN_EQ[0], "highpass", 2), VERB_RETURN_EQ[1], "lowpass", 2)
    mix = mix + wet
    ref, rsr = sf.read(REF, dtype="float32", always_2d=True)
    assert rsr == SR
    lead, bar = spec["lead_s"], spec["bar_s"]
    nb = int((spec["fade"][0] - lead) / bar)
    gains = np.zeros(nb)
    if not a.no_dyn:
        # per bar: the reference's level re its mean minus the mix's, smoothed over 2 bars
        r, m = bar_db(ref, lead, bar, nb), bar_db(mix, lead, bar, nb)
        d = (r - r.mean()) - (m - m.mean())
        gains = np.clip(uniform_filter1d(d, 2, mode="nearest"), -DYN_MAX_DB, DYN_MAX_DB)
        t = lead + (np.arange(nb) + 0.5) * bar
        g = np.interp(np.arange(len(mix)) / SR, t, gains)
        mix *= 10 ** (g / 20)[:, None]
    if spec.get("orch"):
        mix = pb.Pedalboard(eq_board(ORCH_MASTER_EQ))(mix.T.astype(np.float32), SR).T.astype(np.float64)
    thr, ratio, att, rel = GLUE
    pre = pb.Pedalboard([pb.Compressor(threshold_db=thr, ratio=ratio, attack_ms=att, release_ms=rel)])(
        mix.T.astype(np.float32), SR).T.astype(np.float64)
    f0, f1 = (int(t * SR) for t in spec["fade"])
    target = a.lufs if a.lufs is not None else meter.integrated_loudness(ref[:f0].astype(np.float64))
    trim = target - meter.integrated_loudness(pre[:f0])
    out, gr = tp_limiter(pre * 10 ** (trim / 20), CEILING_DB)
    out = np.clip(out, -10 ** (CEILING_DB / 20), 10 ** (CEILING_DB / 20))[:f1]
    out[f0:] *= (1 - np.linspace(0, 1, f1 - f0))[:, None] ** 2
    OUT.mkdir(exist_ok=True)
    wav = OUT / f"Route10_{a.out}.wav"
    sf.write(wav, out.astype(np.float32), SR, subtype="PCM_24")
    subprocess.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(wav), "-codec:a", "libmp3lame",
                    "-b:a", "320k", "-metadata", f"title={a.title}", str(wav.with_suffix(".mp3"))], check=True)
    up = np.abs(resample_poly(out, 4, 1, axis=0)).max()
    info = dict(stems_lufs=report, reference_lufs=round(float(target), 2), master_trim_db=round(trim, 1),
                limiter_gr_db=round(gr, 2), dyn_gain_db=dict(min=round(float(gains.min()), 1),
                                                            max=round(float(gains.max()), 1)),
                true_peak_dbfs=round(20 * np.log10(up), 2), length_s=round(len(out) / SR, 2))
    (OUT / f"Route10_{a.out}.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info, indent=1))
    print("wrote", wav, "and .mp3")


if __name__ == "__main__":
    main()
