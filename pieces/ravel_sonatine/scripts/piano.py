#!/usr/bin/env python3
"""
piano.py -- the piano for render.py: the Salamander Grand Piano V3 (dtm/salamander.py's aligned
SFZ) voiced and with working dampers, written to _render_cache.nosync/piano.sfz.

  voicing   as sampled, neighbouring keys differ by up to 6 dB at the same velocity (A3 / C4, F#5 / A5),
            the level hardly moves inside a velocity layer and jumps 2-4 dB between the soft
            ones, and the closely miked keys sit up to 13 dB left or right.  Every sample is measured
            (first 0.5 s, K-weighted, with the stereo width mix.py uses) and gets a gain,
            a velocity curve, a pan and (per key zone) a bell, so that level, brightness and
            place follow smooth surfaces fitted to the piano itself: its own dynamics
            (28 dB from velocity 13 to 120) and its own balance of bass and treble are kept
  dampers   sfizz holds everything from CC64 = 1 up: no half pedal.  Here a key let go is damped
            at a rate that follows CC64 all the time: DAMPED or less full damping, FREE or more none,
            between them a half pedal.  The keys above F6 have no dampers and ring on
  noises    the strings' release resonance sounds when the dampers land (LAND), the key noise when
            the key comes up, also under the pedal; the pedal's own noise on CC102 / CC103,
            which render.py sends once per pedal stroke

    python piano.py          write the SFZ and print what was corrected
"""
from __future__ import annotations

import hashlib
import re
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import soundfile as sf

from _paths import REPO, ROOT

SRC = REPO / "libraries" / "Salamander" / "SalamanderGrandPiano-aligned.sfz"
CACHE = ROOT / "_render_cache.nosync"
OUT = CACHE / "piano.sfz"
SIDE = 0.6                              # the stereo width kept in the mix (mixing.place)

# damper: release time (s, sfizz's: -78 dB in that time) by key with the pedal up; as shipped 1.0 for all
DAMP_S = ((21, 0.9), (36, 0.65), (60, 0.45), (88, 0.3))
DAMPED, LAND, FREE = 30, 40, 80         # CC64: full damping, the release resonance sounds, no damping
HALF_RATIO = 50.0                       # damping time just under FREE re pedal up (geometric between)
PEDAL_DOWN_DB, PEDAL_UP_DB = -26, -25   # pedal noise; as shipped -20 / -19, for microphones in the piano

ILD_DB = (2.0, -2.0)                    # place of the lowest / highest key: left-right level difference
PAN_MAX, LEVEL_MAX, EQ_MAX = 60, 9.0, 6.0      # limits of the corrections (sfizz pan units, dB, dB)
EQ_SHARE, EQ_BW, EQ_TOP_KEY = 0.7, 2.0, 88     # share of a brightness error corrected, bell width (octaves)
WINDOW_S = 0.5
NOTE = re.compile(r"sample=(samples/[A-G]#?\d+v(\d+)\.flac) offset=(\d+) lokey=(\d+) hikey=(\d+) "
                  r"lovel=(\d+)(?: hivel=(\d+))?(?: pitch_keycenter=(\d+))?")
BANDS = 20 * 2 ** (np.arange(0, 31) / 3)       # third octaves, 20 Hz - 20 kHz


def folder(text: str):
    return (SRC.parent / re.search(r"default_path=(\S+)", text)[1]).resolve()


def bands(job) -> np.ndarray:
    """(band, [LL, RR, LR]) K-weighted energy of a sample's first WINDOW_S in third octaves"""
    from pyloudnorm import Meter
    from scipy.signal import freqz
    path, offset = job
    x, sr = sf.read(path, always_2d=True, start=offset, frames=int(WINDOW_S * 48000))
    k = int(0.03 * sr)
    x[-k:] *= np.linspace(1, 0, k)[:, None]
    X = np.fft.rfft(x, axis=0)
    f = np.fft.rfftfreq(len(x), 1 / sr)
    for flt in Meter(sr)._filters.values():
        X = X * freqz(flt.b, flt.a, f, fs=sr)[1][:, None] * flt.passband_gain
    e = np.stack([np.abs(X[:, 0]) ** 2, np.abs(X[:, 1]) ** 2, (X[:, 0] * X[:, 1].conj()).real], 1) * 2 / len(x) ** 2
    return np.stack([np.bincount(np.digitize(f, BANDS), e[:, c], len(BANDS) + 1)[1:-1] for c in range(3)], 1)


def placed(e: np.ndarray, p: float) -> tuple[np.ndarray, np.ndarray]:
    """left and right energy after sfizz's pan p (-100..100) and the mix's width"""
    th = (p / 100 + 1) * np.pi / 4
    gl, gr = np.sqrt(2) * np.cos(th), np.sqrt(2) * np.sin(th)
    a, b = (1 + SIDE) / 2, (1 - SIDE) / 2
    ll, rr, lr = e[..., 0] * gl * gl, e[..., 1] * gr * gr, e[..., 2] * gl * gr
    return a * a * ll + b * b * rr + 2 * a * b * lr, b * b * ll + a * a * rr + 2 * a * b * lr


def bell_db(f, fc, gain, bw=EQ_BW, sr=44100):
    """the peaking EQ's response (RBJ, bandwidth in octaves)"""
    w0, A = 2 * np.pi * fc / sr, 10 ** (gain / 40)
    al = np.sin(w0) * np.sinh(np.log(2) / 2 * bw * w0 / np.sin(w0))
    z = np.exp(-2j * np.pi * np.asarray(f) / sr)
    h = (1 + al * A - 2 * np.cos(w0) * z + (1 - al * A) * z ** 2) / (1 + al / A - 2 * np.cos(w0) * z + (1 - al / A) * z ** 2)
    return 20 * np.log10(np.abs(h))


def basis(key, vel) -> np.ndarray:
    k, v = (np.asarray(key, float) - 64) / 44, (np.asarray(vel, float) - 70) / 57
    return np.stack([k ** i * v ** j for i in range(5) for j in range(3)], -1)


def surface(keys, vels, y) -> np.ndarray:
    """a smooth surface over key and velocity through y (keys, layers), outliers weighted down"""
    K, V = np.meshgrid(keys, vels, indexing="ij")
    X, y, w = basis(K, V).reshape(-1, 15), y.ravel(), np.ones(y.size)
    for _ in range(50):
        c = np.linalg.lstsq(X * w[:, None], y * w, rcond=None)[0]
        w = 1 / np.sqrt(np.maximum(1, np.abs(y - X @ c)))
    return c


def damper_curve() -> str:
    """CC64 -> added release time, 0..1 of (HALF_RATIO - 1) x the key's own"""
    x = np.clip((np.arange(128) - DAMPED) / (FREE - DAMPED), 0, 1)
    y = (HALF_RATIO ** x - 1) / (HALF_RATIO - 1)
    return "<curve> curve_index=20 " + " ".join(f"v{i:03d}={y[i]:.5f}" for i in range(128) if i in (0, 127) or 0 < x[i] < 1 or i in (DAMPED, FREE))


def write(verbose: bool = False) -> str:
    """write OUT (unless it is up to date) -> its hash"""
    text = SRC.read_text()
    tag = hashlib.sha1(text.encode() + open(__file__, "rb").read()).hexdigest()
    if not verbose and OUT.exists() and OUT.read_text().startswith(f"// {tag}\n"):
        return tag
    src = folder(text)
    regs = [(m[1], int(m[3]), int(m[4]), int(m[5]), int(m[6]), int(m[7] or 127), int(m[8] or 60), int(m[2]) - 1)
            for m in NOTE.finditer(text)]
    keys = np.array(sorted({r[6] for r in regs}))
    assert len(regs) == 16 * len(keys) == 480
    with ProcessPoolExecutor() as px:
        E = np.array(list(px.map(bands, [(str(src / r[0]), r[1]) for r in regs], chunksize=8)))
    e = np.empty((len(keys), 16, *E.shape[1:]))
    lo, hi = np.empty((2, 16), int)
    for r, v in zip(regs, E):
        e[np.searchsorted(keys, r[6]), r[7]] = v
        lo[r[7]], hi[r[7]] = r[4], r[5]
    vel = (lo + hi) / 2
    vel[0] = 20
    shipped = 20 * np.log10(1 - 0.73 * (1 - (vel / 127) ** 2))       # amp_veltrack=73
    f0 = 440 * 2 ** ((keys - 69) / 12)
    fc = np.sqrt(BANDS[:-1] * BANDS[1:])

    pans, eqs, after = np.zeros(len(keys)), np.zeros(len(keys)), np.empty((len(keys), 16, len(fc)))
    grid = np.arange(-PAN_MAX, PAN_MAX + 1)
    for i, k in enumerate(keys):
        n = (e[i] / e[i][..., :2].sum((1, 2))[:, None, None]).sum((0, 1))
        ild = [10 * np.log10(l / r) for l, r in (placed(n, p) for p in grid)]
        pans[i] = grid[np.argmin(np.abs(np.array(ild) - np.interp(k, (21, 108), ILD_DB)))]
        after[i] = sum(placed(e[i], pans[i]))
    edge = np.maximum(1000, 2.5 * f0)
    bright = np.array([[10 * np.log10(z[fc > edge[i]].sum() / z.sum()) for z in after[i]] for i in range(len(keys))])
    err = bright - basis(*np.meshgrid(keys, vel, indexing="ij")) @ surface(keys, vel, bright)
    eqs = np.where(keys < EQ_TOP_KEY, np.clip(-EQ_SHARE * np.median(err[:, 3:13], 1), -EQ_MAX, EQ_MAX), 0)
    eqs[np.abs(eqs) < 1] = 0
    for i in range(len(keys)):
        if eqs[i]:
            after[i] *= 10 ** (bell_db(fc, 1.8 * edge[i], eqs[i]) / 10)
    raw = 10 * np.log10(after.sum(2))
    c = surface(keys, vel, raw + shipped)
    fix = np.clip(basis(*np.meshgrid(keys, vel, indexing="ij")) @ c - raw - shipped, -LEVEL_MAX, LEVEL_MAX)

    body = [damper_curve(), "", "<global> amp_veltrack=100 ampeg_dynamic=1", ""]
    for r in regs:
        i, l = np.searchsorted(keys, r[6]), r[7]
        v = np.unique(np.r_[np.arange(r[4], r[5], 3), r[5]])
        g = basis(r[6], v) @ c
        g = g - g[np.argmin(np.abs(v - vel[l]))] + shipped[l] + fix[i, l]       # = the surface, but for LEVEL_MAX
        top = g.max()
        s = (f"<region> sample={r[0]} offset={r[1]} lokey={r[2]} hikey={r[3]} lovel={r[4]} hivel={r[5]} "
             f"pitch_keycenter={r[6]} volume={top:.2f} pan={pans[i]:.0f} ")
        s += " ".join(f"amp_velcurve_{a}={10 ** ((b - top) / 20):.4f}" for a, b in zip(v, g))
        if eqs[i]:
            s += f" eq1_freq={1.8 * edge[i]:.0f} eq1_bw={EQ_BW} eq1_gain={eqs[i]:.1f}"
        if r[2] >= 89:                                                          # no dampers
            s += " loop_mode=one_shot"
        else:
            t = np.interp(r[6], *zip(*DAMP_S))
            s += (f" ampeg_release={t:.2f} ampeg_release_oncc64={t * (HALF_RATIO - 1):.1f} ampeg_release_curvecc64=20 "
                  f"sustain_lo={FREE}")
        body.append(s)
    rel = text[text.index("//Release string resonances"):text.index("//pedalAction")]
    res, key = rel.split("//HammerNoise")
    body += ["", "<global>", res.replace("trigger=release ", f"trigger=release sustain_lo={LAND} "),
             "//HammerNoise" + key.replace("trigger=release ", "trigger=release_key "), f"""//pedalAction
<group> group=1 hikey=-1 lokey=-1 on_locc102=127 on_hicc102=127 off_by=2 volume={PEDAL_DOWN_DB}
<region> sample=samples/pedalD1.flac lorand=0 hirand=0.5
<region> sample=samples/pedalD2.flac lorand=0.5 hirand=1
<group> group=2 hikey=-1 lokey=-1 on_locc103=127 on_hicc103=127 volume={PEDAL_UP_DB}
<region> sample=samples/pedalU1.flac lorand=0 hirand=0.5
<region> sample=samples/pedalU2.flac lorand=0.5 hirand=1
"""]
    CACHE.mkdir(exist_ok=True)
    OUT.write_text(f"// {tag}\n// {SRC.name}, voiced (scripts/piano.py)\n<control> default_path={src}/\n" + "\n".join(body))
    if verbose:
        print("key   pan  bell dB   gain dB: as shipped -> voiced, layers 1-16")
        for i, k in enumerate(keys):
            print(f"{k:3d}  {pans[i]:+4.0f}  {eqs[i]:+5.1f}   " + " ".join(f"{v:+5.1f}" for v in fix[i]))
        print(f"level re the surface: {np.std(fix):.1f} dB rms before, {np.abs(fix).max():.1f} dB at most\nwrote {OUT}")
    return tag


if __name__ == "__main__":
    write(verbose=True)
