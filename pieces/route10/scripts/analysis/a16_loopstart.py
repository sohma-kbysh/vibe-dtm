"""a16_loopstart.py -- bar n against bar n+90 (bars of 8 units = the original's
bars): spectral similarity, to find where the loop body begins."""
import json
from pathlib import Path
import numpy as np
import librosa

ROOT = Path(__file__).resolve().parents[2]
REF = ROOT / "source" / "reference" / "ssbu_route10.wav"
d = json.load(open(ROOT / "analysis" / "cache" / "lines.json")); T0, u = d["T0"], d["unit"]
sr = 22050
y, _ = librosa.load(REF, sr=sr, mono=True)
B = 8 * u
def feat(n):
    a = int((T0 + n * B) * sr); seg = y[a:a + int(B * sr)]
    M = np.abs(librosa.stft(seg, n_fft=2048, hop_length=512))
    return np.log1p(100 * M / (M.max() + 1e-9)).mean(1)
for n in list(range(0, 12)) + list(range(84, 90)):
    a, b = feat(n), feat(n + 90)
    c = np.corrcoef(a, b)[0, 1]
    ra = 20 * np.log10(np.sqrt(np.mean(y[int((T0+n*B)*sr):int((T0+(n+1)*B)*sr)]**2)) + 1e-9)
    rb = 20 * np.log10(np.sqrt(np.mean(y[int((T0+(n+90)*B)*sr):int((T0+(n+91)*B)*sr)]**2)) + 1e-9)
    print(f"bar {n:3d} vs {n+90:3d}: corr {c:.3f}   level {ra:6.1f} / {rb:6.1f} dB")
