#!/usr/bin/env python3
"""
check_video.py -- check every frame of the falling-notes video against the notes it should show.

    python check_video.py VIDEO.mp4 video_notes.json [--jobs 8] [--starts S]

--jobs pieces of the video are checked side by side; --starts: a clip that begins at second S of the piece.  Each frame
is decoded (ffmpeg; a 4K video at half size) and must have, while the fade gain g is at least 0.05:
  notes  when any note is in sight (from 1.75 s before it starts until it ends), a notes area whose mean
         grey is >= 5 g;
  bars   for every bar in sight whose middle is at least 4 px tall, a middle (the renderer's geometry) whose
         mean grey is >= 12 g;
  played (the look of fallingnotes_glass.py) while g is at least 0.5, a key that has been down for 0.08 s or more looks
         different from itself at rest (brightness and colour, mean difference >= 12 g; at rest: 0.55 s, before the
         first note), and a key that is not played, nor any within three keys of it, looks the same (<= 26 g);
  keys   white keys over the black-key rows >= 120 g, black keys at least 80 g darker, and the line along the
         keyboard >= 150 g.
The thresholds come from the good part of the first render (0-274.8 s): there the lowest values were 15.5,
34 (a dim drum bar), 179, 120 and 249, against 0 in the broken frames.  Prints the failing seconds and exits
1 if there are any.
"""
import argparse
import json
import math
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

W, H, FPS = 1920, 1080, 60
KT = 842
BH = int((H - KT) * 0.62)
SPEED = 480.0
LO, HI = 21, 108
BLACK_OFF = {1: -0.10, 3: 0.10, 6: -0.12, 8: 0.0, 10: 0.12}


def keyboard():
    """the renderer's key layout: centre x, half width of a bar, and the columns to sample on the keys"""
    ww, keys, wi = W / 52, {}, 0
    for p in range(LO, HI + 1):
        if p % 12 in BLACK_OFF:
            c, bw = (wi + BLACK_OFF[p % 12]) * ww, 0.58 * ww
            keys[p] = (c - bw / 2, c + bw / 2, True)
        else:
            keys[p] = (wi * ww, (wi + 1) * ww, False)
            wi += 1
    cx = np.array([(keys[p][0] + keys[p][1]) / 2 for p in range(LO, HI + 1)])
    hw = np.where([keys[p][2] for p in range(LO, HI + 1)], 0.26 * ww, 0.40 * ww)
    white, black = np.zeros(W, bool), np.zeros(W, bool)
    for p, (x0, x1, b) in keys.items():
        a, bb = int(round(x0)), int(round(x1))
        if b:
            black[a + 2:bb - 2] = True
        else:
            white[a + 3:bb - 3] = True
    white &= ~np.convolve(black, np.ones(9), "same").astype(bool)       # clear of the black keys
    return cx, hw, white, black


def ffmpeg():
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        return "ffmpeg"


def frames(video, f0, n):
    """n frames from frame f0 on: brightness (H, W) and the two colour differences (H / 2, W / 2), 0..255"""
    ff = subprocess.Popen([ffmpeg(), "-v", "error", "-threads", "2", "-ss", f"{max(0, f0 - 0.5) / FPS:.5f}", "-i", video,
                           "-frames:v", str(n), "-fps_mode", "passthrough", "-vf", f"scale={W}:{H}:flags=area", "-f", "rawvideo",
                           "-pix_fmt", "yuv420p", "-"], stdout=subprocess.PIPE, bufsize=W * H * 3)
    size = W * H * 3 // 2
    while len(buf := ff.stdout.read(size)) == size:
        a = np.frombuffer(buf, np.uint8)
        yield (a[:W * H].reshape(H, W).astype(np.float32) - 16) * (255 / 219), a[W * H:].reshape(2, H // 2, W // 2).astype(np.float32)
    ff.wait()


def load(path):
    spec = json.load(open(path))
    a = np.concatenate([np.array(p["notes"], dtype=np.float64).reshape(-1, 4) for p in spec["parts"] if p["notes"]])
    a = a[(a[:, 2] >= LO) & (a[:, 2] <= HI)]
    return spec, a[:, 0], a[:, 1], (a[:, 2] - LO).astype(int)


def segment(video, path, f0, n, starts, keys_too):
    """the checks of n frames from frame f0 of the video on"""
    spec, S, E, K = load(path)
    fade, total = spec.get("fade"), int(math.ceil(spec["length"] * FPS))
    CX, HW, white, black = keyboard()
    rows = slice(KT + 12, KT + BH - 12)
    is_black = np.array([p % 12 in BLACK_OFF for p in range(LO, HI + 1)])
    # the pixels that show each key alone: a black key's top, a white key in front of the black ones
    box = [(slice(KT + 30, KT + 130) if b else slice(KT + 168, KT + 226), slice(int(c - 0.7 * h), int(c + 0.7 * h) + 1))
           for c, h, b in zip(CX, HW, is_black)]
    half = [tuple(slice(s.start // 2, s.stop // 2) for s in b) for b in box]
    look = lambda y, c, g: np.array([[y[b].mean() / g, *((c[(slice(None), *h)].mean((1, 2)) - 128) / g)] for b, h in zip(box, half)])
    rest = look(*next(frames(video, 33, 1)), 1.0) if keys_too else None
    fails = {"notes": [], "bars": [], "keys": [], "played": [], "still": []}
    low = {"notes": np.inf, "bars": np.inf, "white keys": np.inf, "white - black": np.inf, "line": np.inf, "played": np.inf, "still": 0.0}
    done = 0
    for img, col in frames(video, f0, n):
        f = f0 + done + int(round(starts * FPS))
        t, done = f / FPS, done + 1
        g = min(1.0, t / 0.5)
        if fade and t > fade[0]:
            g = max(0.0, 1 - (t - fade[0]) / (fade[1] - fade[0])) ** 1.5
        if g < 0.05 or f >= total:
            continue
        vis = np.nonzero((S - t < KT / SPEED) & (E > t))[0]
        if len(vis):
            m = img[:KT].mean() / g
            low["notes"] = min(low["notes"], m)
            if m < 5:
                fails["notes"].append(f)
        worst = np.inf
        for i in vis:
            ybot = KT - (S[i] - t) * SPEED
            ytop = min(KT - (E[i] - t) * SPEED + 1.5, ybot - 10)
            y0, y1 = int(math.ceil(max(ytop, 0))) + 3, int(math.floor(min(ybot, KT))) - 3
            if y1 - y0 >= 4:
                x0, x1 = int(round(CX[K[i]] - 0.5 * HW[K[i]])), int(round(CX[K[i]] + 0.5 * HW[K[i]]))
                worst = min(worst, img[y0:y1, x0:x1].mean() / g)
        low["bars"] = min(low["bars"], worst)
        if worst < 12:
            fails["bars"].append(f)
        kw, kb, ln = img[rows][:, white].mean() / g, img[rows][:, black].mean() / g, img[KT - 2:KT + 1].mean() / g
        low["white keys"], low["white - black"], low["line"] = \
            min(low["white keys"], kw), min(low["white - black"], kw - kb), min(low["line"], ln)
        if kw < 120 or kw - kb < 80 or ln < 150:
            fails["keys"].append(f)
        if keys_too and g >= 0.5:
            held, busy = np.zeros(88, bool), np.zeros(88, bool)
            held[K[(S + 0.08 <= t) & (E - 0.02 > t)]] = True
            busy[K[(S - 0.05 <= t) & (E + 0.25 > t)]] = True                           # down, or on its way
            quiet = np.convolve(busy, np.ones(7), "same") == 0
            d = np.abs(look(img, col, g) - rest).sum(1)
            if held.any():
                low["played"] = min(low["played"], d[held].min())
                if d[held].min() < 12:
                    fails["played"].append(f)
            if quiet.any():
                low["still"] = max(low["still"], d[quiet].max())
                if d[quiet].max() > 26:
                    fails["still"].append(f)
    return done, fails, low


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("notes")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--starts", type=float)
    ap.add_argument("--flat", action="store_true", help="the first look (fallingnotes_gpu.py): its keys do not move")
    ap.add_argument("--frames", type=int, help="frames of a clip")
    a = ap.parse_args()
    n = a.frames or int(math.ceil(load(a.notes)[0]["length"] * FPS))
    cuts = np.linspace(0, n, a.jobs + 1).astype(int)
    count = np.diff(cuts)
    count[-1] += 1                                               # one more than there should be, to see extra frames
    j = a.jobs
    with ProcessPoolExecutor(j) as pool:
        res = list(pool.map(segment, [a.video] * j, [a.notes] * j, cuts[:-1].tolist(), count.tolist(), [a.starts or 0.0] * j,
                            [not a.flat and a.starts is None] * j))
    f = sum(r[0] for r in res)
    print(f"{a.video}: {f} frames decoded, {n} expected" + ("" if f == n else "  <-- WRONG LENGTH"))
    fails = {k: [x for r in res for x in r[1][k]] for k in res[0][1]}
    for k, v in fails.items():
        print(f"  {k}: {len(v)} frames fail" + (f", the first {v[0]} ({v[0] / FPS:.3f} s)" if v else ""))
    print("  the worst values / g:", ", ".join(f"{k} {(max if k == 'still' else min)(r[2][k] for r in res):.1f}" for k in res[0][2]))
    secs = sorted({x // FPS for v in fails.values() for x in v})
    runs = []
    for s in secs:
        if runs and s == runs[-1][1] + 1:
            runs[-1][1] = s
        else:
            runs.append([s, s])
    print(f"  seconds that fail: {len(secs)} of {math.ceil(n / FPS)}" +
          (": " + ", ".join(f"{a}" if a == b else f"{a}-{b}" for a, b in runs) if runs else ""))
    sys.exit(0 if f == n and not secs else 1)


if __name__ == "__main__":
    main()
