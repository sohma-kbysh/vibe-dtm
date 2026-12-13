#!/usr/bin/env python3
"""
check_video.py -- check every frame of the falling-notes video against the notes it should show.

    python check_video.py VIDEO.mp4 video_notes.json

Each frame is decoded to grey (ffmpeg) and must have, while the fade gain g is at least 0.05:
  notes  when any note is in sight (from 1.75 s before it starts until it ends), a notes area whose mean
         grey is >= 5 g;
  bars   for every bar in sight whose middle is at least 4 px tall, a middle (the renderer's geometry) whose
         mean grey is >= 12 g;
  keys   white keys over the black-key rows >= 120 g, black keys at least 80 g darker, and the line along the
         keyboard >= 150 g.
The thresholds come from the good part of the first render (0-274.8 s): there the lowest values were 15.5,
34 (a dim drum bar), 179, 120 and 249, against 0 in the broken frames.  Prints the failing seconds and exits
1 if there are any.
"""
import json
import math
import subprocess
import sys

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


def main():
    video, notes_path = sys.argv[1:3]
    spec = json.load(open(notes_path))
    fade, n = spec.get("fade"), int(math.ceil(spec["length"] * FPS))
    a = np.concatenate([np.array(p["notes"], dtype=np.float64).reshape(-1, 4) for p in spec["parts"] if p["notes"]])
    a = a[(a[:, 2] >= LO) & (a[:, 2] <= HI)]
    S, E, K = a[:, 0], a[:, 1], (a[:, 2] - LO).astype(int)
    CX, HW, white, black = keyboard()
    rows = slice(KT + 12, KT + BH - 12)

    ff = subprocess.Popen(["ffmpeg", "-v", "error", "-i", video, "-f", "rawvideo", "-pix_fmt", "gray", "-"],
                          stdout=subprocess.PIPE, bufsize=W * H * 4)
    fails = {"notes": [], "bars": [], "keys": []}
    low = {"notes": np.inf, "bars": np.inf, "white keys": np.inf, "white - black": np.inf, "line": np.inf}
    f = 0
    while True:
        buf = ff.stdout.read(W * H)
        if len(buf) < W * H:
            break
        t, f = f / FPS, f + 1
        g = min(1.0, t / 0.5)
        if fade and t > fade[0]:
            g = max(0.0, 1 - (t - fade[0]) / (fade[1] - fade[0])) ** 1.5
        if g < 0.05 or f > n:
            continue
        img = np.frombuffer(buf, np.uint8).reshape(H, W)
        vis = np.nonzero((S - t < KT / SPEED) & (E > t))[0]
        if len(vis):
            m = img[:KT].mean() / g
            low["notes"] = min(low["notes"], m)
            if m < 5:
                fails["notes"].append(f - 1)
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
            fails["bars"].append(f - 1)
        kw, kb, ln = img[rows][:, white].mean() / g, img[rows][:, black].mean() / g, img[KT - 2:KT + 1].mean() / g
        low["white keys"], low["white - black"], low["line"] = \
            min(low["white keys"], kw), min(low["white - black"], kw - kb), min(low["line"], ln)
        if kw < 120 or kw - kb < 80 or ln < 150:
            fails["keys"].append(f - 1)
    ff.wait()

    ok = f == n
    print(f"{video}: {f} frames decoded, {n} expected" + ("" if ok else "  <-- WRONG LENGTH"))
    for k, v in fails.items():
        print(f"  {k}: {len(v)} frames fail" + (f", the first {v[0]} ({v[0] / FPS:.3f} s)" if v else ""))
    print("  lowest values / g:", ", ".join(f"{k} {v:.1f}" for k, v in low.items()))
    secs = sorted({fr // FPS for v in fails.values() for fr in v})
    runs = []
    for s in secs:
        if runs and s == runs[-1][1] + 1:
            runs[-1][1] = s
        else:
            runs.append([s, s])
    print(f"  seconds that fail: {len(secs)} of {math.ceil(n / FPS)}" +
          (": " + ", ".join(f"{a}" if a == b else f"{a}-{b}" for a, b in runs) if runs else ""))
    sys.exit(0 if ok and not secs else 1)


if __name__ == "__main__":
    main()
