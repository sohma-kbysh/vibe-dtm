"""Build the Grand arrangement after ssbu_grand_score.py. All audio from instrumental renders."""

import subprocess
import numpy as np
import soundfile as sf
import pedalboard as pb
from scipy.ndimage import gaussian_filter1d
from ssbu_grand_score import WORK, DEST, BAR
from ssbu_hall import (
    CHANNELS,
    SOURCE,
    STEMS,
    CREDIT,
    SR,
    FADE,
    OUT,
    SENDS,
    METER,
    room,
    butter,
    place,
    amplitude,
    power,
    tp_limiter,
)
from mixing import eq_board

# Extra gain over the original stems, then individual tone shaping.
CLOSE = {
    "accordion": (2, [(790, 1.7, 0.8), (2300, 2, 0.72)]),
    "reeds": (2.1, [(1050, 1, 0.66)]),
    "guitar": (2.6, [(320, -1.8, 0.9), (2200, 3.0, 0.85)]),
    "piano": (1, [(375, -1.8, 0.8), (1750, 1.3, 0.7)]),
    "violins": (0.4, [(710, 0.7, 0.8), (3400, -1.1, 1)]),
    "violins_spicc": (0, []),
    "violas": (-0.3, []),
    "celli": (2.1, [(245, 1, 0.8)]),
    "bass_arco": (1.7, []),
    "bass": (-2.6, [(95, -1.4, 0.7), (630, 2, 0.9)]),
    "pulse": (-2, []),
}
# Orchestral parts, calibrated for their actual BBC patches.
PLAYERS = {
    "Bow": (12.2, 0.32, 0.85, 78, [(300, -1.7, 0.8), (1370, 1.5, 0.7)]),
    "Basses": (6.3, 0.09, 0.52, 38, [(92, -1.6, 0.85), (700, 1.5, 0.9)]),
    "Horns": (-5.4, -0.35, 0.9, 125, [(390, -1.6, 0.8), (1400, 1, 0.9)]),
    "Bones": (3.3, 0.24, 0.78, 78, [(290, -1, 0.95)]),
    "Timpani": (8.3, -0.055, 0.68, 45, [(100, -1, 0.7)]),
}


def read(path, n=-1):
    x, s = sf.read(path, dtype="float32", frames=n)
    assert s == SR and x.shape[1] == 2 and np.isfinite(x).all() and (n < 0 or len(x) == n)
    return x


def strip(x, trim, pan, width, hp, bands):
    effects = [pb.HighpassFilter(cutoff_frequency_hz=hp)]
    effects += eq_board([("peak", *b) for b in bands])
    x = pb.Pedalboard(effects)(x, SR)
    return place(x, pan, width).astype("float32") * amplitude(trim)


def curve(length, points, smooth=0.1):
    hop = 441
    xp, yp = zip(*points)
    grid = np.arange(0, length + hop, hop)
    db = gaussian_filter1d(np.interp(grid / SR, xp, yp), smooth * SR / hop)
    return np.interp(np.arange(length), grid, amplitude(db)).astype("float32")[:, None]


def performance(n):
    # Extra momentum on the 3+3+2 accents. Broad envelope leaves the strum intact.
    pattern = [
        (0, 1.6),
        (0.10, 0),
        (0.35, -0.6),
        (0.375, 1.2),
        (0.49, -0.2),
        (0.72, -0.6),
        (0.75, 0.9),
        (0.9, -0.2),
        (0.965, -0.4),
    ]
    beat = curve(n, [(0.285 + BAR * (i + u), db) for i in range(199) for u, db in pattern], 0.012)
    close = np.zeros((n, 2), "float32")
    wet = np.zeros_like(close)
    for name, (g, p, w, hp, _) in CHANNELS.items():
        if name == "guitar":
            g, p, w = -7.5, 0.32, 1.05
        if name == "accordion":
            p, w = -0.035, 0.51
        if name.startswith("violin"):
            p, w = -0.35, 0.89
        gain, bands = CLOSE.get(name, (0, []))
        x = strip(read(STEMS / (name + ".wav"), n), g + gain, p, w, hp, bands)
        if name in ("guitar", "piano", "bass"):
            x *= beat
        if name in ("bass", "accordion", "guitar"):
            drive = {"bass": 5.8, "accordion": 3.4, "guitar": 4.5}[name]
            x = 0.72 * x + 0.28 * np.tanh(x * drive) / drive
        close += x
        if name in SENDS:
            wet += room(name, x) * amplitude(3.4 if name not in ("pulse", "bass") else 0.5)
        print("Stage", name, flush=True)
    strings_brass = np.zeros_like(close)
    for name, settings in PLAYERS.items():
        x = strip(read(WORK / (name + ".wav"), n), *settings)
        strings_brass += x
    # Leave the room audible around the band, with a wide stereo decay.
    wet = place(wet, 0, 1.22).astype("float32")
    return close, wet, strings_brass


def additions(players):
    path = WORK / "Grand_Additions.wav"
    gain = min(amplitude(-1.8) / np.max(np.abs(players)), amplitude(-19 - METER.integrated_loudness(players)))
    sf.write(path, players * gain, SR, subtype="PCM_24")
    encode(path, "Route 10 - Additional orchestra only")


def stage_gain(n):
    # Maintain the dynamics of the opening, interludes and final repeat.
    sections = [
        (0, -4),
        (4, -2),
        (8, 0),
        (16, 0),
        (24, 0),
        (32, 0.65),
        (40, -2.7),
        (48, 0),
        (56, 0.45),
        (64, 0.7),
        (72, 1.1),
        (78, 1.3),
        (82, -2.2),
        (90, -1.4),
    ]
    envelope = []
    for i in [0, 90, 180]:
        for j, g in sections:
            if i and j == 0:
                continue
            t = 0.283 + BAR * (i + j)
            envelope.extend([(t - 0.45, envelope[-1][1] if envelope else g), (t + 0.07, g)])
    gain = curve(n, envelope) * curve(n, FADE, 0.025)
    return gain


def mix(refresh=False):
    source = read(SOURCE)
    n = len(source)
    paths = [WORK / (key + ".wav") for key in ("band", "hall", "orchestra")]
    if refresh or not all(p.is_file() for p in paths):
        for path, x in zip(paths, performance(n)):
            sf.write(path, x, SR, subtype="FLOAT")
    close, wet, players = [read(p, n) for p in paths]
    gain = stage_gain(n)
    close *= gain
    wet *= gain
    players *= gain
    additions(players)
    dry = source * amplitude(-6.8) + close * 0.96
    for name, x in [("close", close), ("dry", dry), ("orchestra", players), ("wet", wet)]:
        print(name, round(10 * np.log10(power(x)), 2), flush=True)
    y = dry + players + wet
    y = butter(y, 29, "highpass").astype("float32")
    board = pb.Pedalboard(
        eq_board([("peak", 290, -0.9, 0.8), ("hshelf", 4800, 1.5, 0.75)])
        + [pb.Compressor(threshold_db=-16, ratio=1.45, attack_ms=37, release_ms=145)]
    )
    y = board(y, SR)
    y[:1000] *= np.linspace(0, 1, 1000)[:, None]
    y[-SR // 4 :] *= np.linspace(1, 0, SR // 4)[:, None]
    y *= amplitude(-12.8 - METER.integrated_loudness(y))
    y, gr = tp_limiter(y, -1.3, window_ms=24)
    print("limiter", gr, "LUFS", METER.integrated_loudness(y), flush=True)
    assert np.isfinite(y).all()
    return y


def encode(path, title):
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-i",
            str(path),
            "-c:a",
            "libmp3lame",
            "-b:a",
            "320k",
            "-metadata",
            "title=" + title,
            "-metadata",
            "comment=" + CREDIT,
            str(DEST / (path.stem + ".mp3")),
        ],
        check=True,
    )


def bounce(y):
    title = "Route 10 - Grand"
    wav = DEST / "Route10_Grand.wav"
    with sf.SoundFile(wav, mode="w", samplerate=SR, channels=2, subtype="PCM_24") as f:
        f.title = title
        f.comment = CREDIT
        f.write(y)
    encode(wav, title)
    hall = read(OUT / "Hall" / "Route10_Hall.wav")
    clips = []
    for x in (hall, y):
        start = round((0.283 + BAR * 71.72) * SR)
        clip = x[start : start + round(SR * 12.5)].copy()
        ramp = np.linspace(0, 1, round(0.05 * SR))[:, None]
        clip[: len(ramp)] *= ramp
        clip[-len(ramp) :] *= ramp[::-1]
        clip *= amplitude(-15.5 - METER.integrated_loudness(clip))
        assert np.max(np.abs(clip)) < 0.98
        clips.append(clip)
    ab = WORK / "Hall_vs_Grand.wav"
    sf.write(ab, np.concatenate([clips[0], np.zeros((SR // 2, 2)), clips[1]]), SR, subtype="PCM_24")
    encode(ab, "Route 10 - Hall / Grand")


if __name__ == "__main__":
    import sys

    bounce(mix("--cached" not in sys.argv))
