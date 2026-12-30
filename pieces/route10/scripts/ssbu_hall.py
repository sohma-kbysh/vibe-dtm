"""Route 10, hall arrangement. Use the Tone 2 master and its individual pre-master sends."""

import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pyloudnorm as pyln
import soundfile as sf
from scipy.ndimage import gaussian_filter1d
from scipy.signal import oaconvolve

from _paths import ROOT
from ssbu_mix_v8 import CHANNELS, OUT, SR
from ssbu_v8 import FADE
from mixing import butter, place, tp_limiter
from hall import mair_send_ir

STEMS = ROOT / "_scratch.nosync" / "tone_test" / "stems"
SOURCE = OUT / "Tone_2" / "Route10_SSBU_Tone2.wav"
DEST = OUT / "Hall"
CREDIT = (
    "Hall IR: H. Lee and C. Millns, MAIR, University of Huddersfield, St Paul's Hall. "
    "Decca Tree, direct sound removed, filtered and mixed in stereo. "
    "https://github.com/APL-Huddersfield/MAIR-Library-and-Renderer "
    "CC BY 4.0 https://creativecommons.org/licenses/by/4.0/"
)
# MAIR stage positions, return level re each instrument, extra delay in ms, HP/LP.
# The BBC strings already carry their recorded room in the Tone 2 mix.
SENDS = {
    "accordion": ((1,), -8.4, 14, 185, 8500),
    "reeds": ((5,), -9.5, 10, 205, 7750),
    "guitar": ((6,), -8.0, 12, 155, 9000),
    "piano": ((3, 4), -7.8, 10, 145, 8200),
    "bass": ((7,), -17.5, 8, 120, 4600),
    "pulse": ((11, 12), -20, 6, 115, 4500),
    "claps": ((9,), -7.0, 5, 275, 8600),
    "brush": ((8,), -12.5, 5, 950, 10000),
    "shaker": ((12,), -11.0, 6, 1150, 10800),
}
METER = pyln.Meter(SR)


def amplitude(db):
    return 10 ** (db / 20)


def power(x):
    return np.mean(np.square(x), dtype=np.float64)


def room(part, x):
    positions, level, delay, hp, lp = SENDS[part]
    # Apply filters to the response once, before convolution. Keep the two
    # sides of the piano at distinct locations on the left of the stage.
    wet = np.zeros_like(x)
    sources = x.T if len(positions) == 2 and part == "piano" else [x.mean(axis=1)]
    locations = [(i,) for i in positions] if len(sources) == 2 else [positions]
    for source, location in zip(sources, locations):
        ir = mair_send_ir(location, centre=0.54)
        ir = butter(butter(ir, hp, "highpass"), lp, "lowpass").astype(np.float32)
        offset = round(delay * SR / 1000)
        for channel in range(2):
            response = oaconvolve(source, ir[:, channel])
            wet[offset:, channel] += response[: len(x) - offset]
    wet *= np.sqrt(power(x) / power(wet)) * amplitude(level)
    return wet


def follow_mix(mix, raw):
    """Follow Tone 2's broad section dynamics without gating the room between notes."""
    hop = SR // 20
    n = len(mix) // hop

    def contour(x):
        frames = x[: n * hop].reshape(n, hop, 2)
        rms = np.mean(frames**2, axis=(1, 2))
        return 10 * np.log10(gaussian_filter1d(rms, 6) + 1e-12)

    # Use the known end fade separately so smoothing cannot lift its tail.
    times, db = zip(*FADE)
    centres = (np.arange(n) + 0.5) * hop / SR
    fade = np.interp(centres, times, db)
    offset = contour(mix) - contour(raw) - fade
    offset = gaussian_filter1d(np.clip(offset, -10, 13), 5)
    return amplitude(np.interp(np.arange(len(mix)) / SR, centres, offset + fade)).astype(np.float32)


def hall_mix(original):
    raw = np.zeros_like(original)
    reflections = np.zeros_like(original)
    parts = dict(CHANNELS, guitar=(-7.5, 0.27, 0.96, 102, -14))
    for name, (trim, pan, width, hp, _) in parts.items():
        x, sr = sf.read(STEMS / (name + ".wav"), dtype="float32")
        assert sr == SR and x.shape == original.shape and np.isfinite(x).all()
        direct = place(butter(x, hp, "highpass"), pan, width).astype(np.float32)
        direct *= amplitude(trim)
        raw += direct
        if name in SENDS:
            reflections += room(name, direct)
            print("Hall send", name, flush=True)
    reflections *= follow_mix(original, raw)[:, None]
    reflections[-SR // 5 :] *= np.linspace(1, 0, SR // 5)[:, None]
    print("Hall return dB relative to Tone 2", 10 * np.log10(power(reflections) / power(original)))
    y = original + reflections
    y *= amplitude(-12.8 - METER.integrated_loudness(y))
    y, reduction = tp_limiter(y, -1.25, window_ms=24)
    print("Limiter dB", reduction, "LUFS", METER.integrated_loudness(y))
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


def comparison(original, result):
    # Same phrase twice at identical loudness, spanning the transition into the interlude.
    clips = []
    for x in (original, result):
        clip = x[round(41.0 * SR) : round(54.5 * SR)].copy()
        ramp = np.linspace(0, 1, round(0.06 * SR))[:, None]
        clip[: len(ramp)] *= ramp
        clip[-len(ramp) :] *= ramp[::-1]
        clip *= amplitude(-15 - METER.integrated_loudness(clip))
        clips.append(clip)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "Tone2_vs_Hall.wav"
        sf.write(path, np.concatenate([clips[0], np.zeros((SR // 2, 2)), clips[1]]), SR, subtype="PCM_24")
        encode(path, "Route 10 - Tone 2 / Hall")


if __name__ == "__main__":
    original, rate = sf.read(SOURCE, dtype="float32")
    assert rate == SR
    result = hall_mix(original)
    assert np.isfinite(result).all()
    DEST.mkdir(exist_ok=True)
    wav = DEST / "Route10_Hall.wav"
    with sf.SoundFile(wav, mode="w", channels=2, samplerate=SR, subtype="PCM_24") as f:
        f.title = "Route 10 - Hall Arrangement"
        f.comment = CREDIT
        f.write(result)
    encode(wav, "Route 10 - Hall Arrangement")
    comparison(original, result)
