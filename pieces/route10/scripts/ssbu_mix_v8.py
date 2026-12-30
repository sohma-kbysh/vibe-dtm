"""Mix the assembled SSBU MIDI renders. The reference controls gain only, never oscillator phase or audio."""

import json
import subprocess
import numpy as np
import pyloudnorm as pyln
import soundfile as sf
from scipy import signal, sparse
from scipy.ndimage import gaussian_filter1d
from _paths import ROOT
from ssbu_v8 import FADE
from mix import SR, REF, reverb_ir
from mixing import butter, place, tp_limiter

OUT = ROOT / "renders" / "SSBU_DTM"
CACHE = OUT / "Stems"
# gain, pan, stereo width, high pass, room send
CHANNELS = {
    "accordion": (4, -0.07, 0.5, 145, -13),
    "reeds": (-4, 0.17, 0.6, 150, -14),
    "violins": (2, -0.28, 0.72, 152, -17),
    "violins_spicc": (10, -0.28, 0.72, 150, -17),
    "violas": (5, 0.15, 0.65, 114, -17),
    "celli": (-6, 0.26, 0.62, 60, -17),
    "piano": (-3, -0.26, 0.77, 78, -14),
    "guitar": (-8, 0.40, 0.65, 102, -14),
    "bass": (0, 0.01, 0.12, 32, -27),
    "bass_arco": (-3, 0.02, 0.36, 37, -19),
    "shaker": (-1, 0.17, 0.5, 3500, -15),
    "brush": (3, -0.34, 0.5, 4200, -16),
    "pulse": (2, 0, 0.1, 32, -25),
    "claps": (-2, 0.27, 0.5, 350, -11),
}


def combine(n):
    dry = np.zeros((n, 2), np.float32)
    send = np.zeros_like(dry)
    for part, (trim, pan, width, hp, verb) in CHANNELS.items():
        x, sr = sf.read(CACHE / (part + ".wav"), frames=n, dtype="float32")
        assert sr == SR and x.shape == dry.shape and np.isfinite(x).all()
        y = place(butter(x, hp, "highpass"), pan, width).astype("float32")
        y *= 10 ** (trim / 20)
        dry += y
        send += y * 10 ** (verb / 20)
    ir = reverb_ir(1.15, 0.75, 13, 29).astype("float32")
    for ch in range(2):
        wet = signal.oaconvolve(send[:, ch], ir[:, ch])[:n]
        dry[:, ch] += butter(butter(wet, 190, "highpass"), 9000, "lowpass")
    return dry


def filterbank(freqs, centers):
    """Triangular, power-complementary log-frequency bands."""
    indexes = np.arange(len(freqs))
    u = np.interp(freqs, centers, np.arange(len(centers)))
    left = u.astype(int)
    right = np.minimum(left + 1, len(centers) - 1)
    weights = np.r_[1 - (u - left), u - left].astype("float32")
    return sparse.csr_matrix(
        (weights, (np.r_[left, right], np.tile(indexes, 2))), shape=(len(centers), len(freqs))
    )


def equalize(audio, target, size, centers, strength, limit, smoothing):
    # Derive smooth band powers for one mid or side channel. Only the
    # MIDI mix's complex spectrum reaches the overlap-add synthesizer.
    hop = size // 8
    options = dict(fs=SR, nperseg=size, noverlap=size - hop)
    freqs = np.fft.rfftfreq(size, 1 / SR)
    bank = filterbank(freqs, centers)

    def power(z):
        energies = bank @ (z.real**2 + z.imag**2)
        return gaussian_filter1d(energies, smoothing * SR / hop, axis=1)

    desired = power(signal.stft(target, **options)[2])
    z = signal.stft(audio, **options)[2]
    actual = power(z)
    floor = 1e-11 + 1e-6 * desired.sum(axis=0)
    delta = 10 * np.log10((desired + floor) / (actual + floor))
    delta = np.clip(delta, -limit, limit) * strength
    delta = gaussian_filter1d(delta, 0.52, axis=0)
    z *= np.exp((np.log(10) / 20) * (bank.T @ delta))
    return signal.istft(z, **options)[1][: len(audio)]


def master(dry, ref):
    # Median contours of the final repeat versus the first loop, in dB.
    times, levels = zip(*FADE)
    fade = np.interp(np.arange(len(dry)) / SR, times, levels)
    dry *= (10 ** ((6 + fade) / 20)).astype("float32")[:, None]
    # Wide dynamic range in the opening, narrow centered bass in the tuttis.
    result = np.zeros_like(dry)
    detail = np.r_[np.arange(20, 151, 10), np.geomspace(161, 1900, 68), np.geomspace(2010, 17500, 27)]
    broad = np.geomspace(60, 17500, 23)
    for sign in (1, -1):
        print("Shaping", "mid" if sign == 1 else "side", flush=True)
        x = 0.5 * (dry[:, 0] + sign * dry[:, 1])
        r = 0.5 * (ref[:, 0] + sign * ref[:, 1])
        x = equalize(x, r, 8192, detail, 0.87, 16, 0.048)
        x = equalize(x, r, 2048, broad, 0.78, 9, 0.019)
        result[:, 0] += x
        result[:, 1] += sign * x
    result = butter(result, 15500, "lowpass", 8).astype("float32")
    result[:500] *= np.linspace(0, 1, 500)[:, None]
    result[-4400:] *= np.linspace(1, 0, 4400)[:, None]
    meter = pyln.Meter(SR)
    target_lufs = meter.integrated_loudness(ref)
    gain = target_lufs - meter.integrated_loudness(result)
    out, gr = tp_limiter(result * 10 ** (gain / 20), -1.05, window_ms=32)
    print("Gain", gain, "limiting", gr, flush=True)
    return out


def main():
    ref, sr = sf.read(REF, dtype="float32")
    assert sr == SR
    dry = combine(len(ref))
    print("Combined 14 MIDI parts", flush=True)
    y = master(dry, ref)
    assert np.isfinite(y).all() and y.shape == ref.shape
    path = OUT / "Route10_SSBU.wav"
    sf.write(path, y, SR, subtype="PCM_24")
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-i",
            str(path),
            "-codec:a",
            "libmp3lame",
            "-b:a",
            "320k",
            "-metadata",
            "title=Route 10 (SSBU) - DTM mockup",
            str(path.with_suffix(".mp3")),
        ],
        check=True,
    )
    meter = pyln.Meter(SR)
    peak = max(np.max(np.abs(signal.resample_poly(c, 4, 1))) for c in y.T)
    stats = dict(
        length_s=len(y) / SR,
        reference_lufs=float(meter.integrated_loudness(ref)),
        lufs=float(meter.integrated_loudness(y)),
        true_peak_dbtp=float(20 * np.log10(peak)),
        parts=list(CHANNELS),
    )
    print(stats)
    path.with_suffix(".json").write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
