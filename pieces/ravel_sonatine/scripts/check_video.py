#!/usr/bin/env python3
"""
check_video.py -- check every frame of the falling-notes video against the notes it should show.

    python check_video.py VIDEO.mp4 video_notes.json [--jobs 8] [--from S --to S]

The video is decoded to grey in --jobs pieces side by side.  While the fade gain g is at least 0.05, a frame must have
  bars    for every bar in sight whose middle is at least 4 px tall, a middle (the renderer's geometry) whose
          mean grey is >= 60 g: smoke may pass in front, but not hide it;
  still   keys at rest that have no played key within three keys, and no bar less than 0.9 s above them or the key
          beside, look as they do at rest (difference <= 14 g; black keys, which mirror the lights and the smoke, 24 g);
  keys    white keys at rest >= 90 g along their fronts, and the black keys at least 55 g darker;
  played  a key that has been down for 0.1 s or more (and stays down) looks different from the same key at rest
          (mean difference over the key >= 8 g; "at rest" is the frame at 4.2 s, before the first note).
Two bars that follow each other on a key must be seen apart at least once on their way down (a gap 40 g darker than
the first bar, in its middle or on one side: later on, smoke may fill it, and a bar on the next key may cover a side).  And the video must have as many frames as the notes say.  Prints the
lowest (highest) values and the seconds that fail, and exits 1 if there are any.
"""
import argparse
import json
import math
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

W, H, FPS = 1920, 1080, 60
KT, SPEED, REST = 842, 480.0, 4.2
LO, HI = 21, 108
BLACK_OFF = {1: -0.10, 3: 0.10, 6: -0.12, 8: 0.0, 10: 0.12}
LIMIT = {"bars": 60, "white keys": 90, "white - black": 55, "played": 8, "still": 14}
APART = 40


def ffmpeg():
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        return "ffmpeg"


def keyboard():
    """centre x, half width of a bar, black or not, and the pixels (rows, columns) that show each key alone"""
    ww, cx, black, box, wi = W / 52, [], [], [], 0
    for p in range(LO, HI + 1):
        b = p % 12 in BLACK_OFF
        c = (wi + BLACK_OFF[p % 12]) * ww if b else (wi + 0.5) * ww
        wi += not b
        cx.append(c)
        black.append(b)
        r = 0.18 * ww if b else 0.36 * ww
        box.append((slice(KT + 30, KT + 140) if b else slice(KT + 165, KT + 234), slice(int(c - r), int(c + r) + 1)))
    black = np.array(black)
    return np.array(cx), np.where(black, 0.26 * ww, 0.40 * ww), black, box


def frames(video, f0, n):
    ff = subprocess.Popen([ffmpeg(), "-v", "error", "-threads", "1", "-ss", f"{max(0, f0 - 0.5) / FPS:.5f}", "-i", video,
                           "-frames:v", str(n), "-vf", f"scale={W}:{H}:flags=area", "-f", "rawvideo", "-pix_fmt", "gray", "-"], stdout=subprocess.PIPE, bufsize=W * H * 2)
    while len(buf := ff.stdout.read(W * H)) == W * H:
        yield np.frombuffer(buf, np.uint8).reshape(H, W)
    ff.wait()


def load(path):
    spec = json.load(open(path))
    notes = np.concatenate([np.array(p["notes"], dtype=np.float64).reshape(-1, 4) for p in spec["parts"] if p["notes"]])
    notes = notes[(notes[:, 2] >= LO) & (notes[:, 2] <= HI)]
    notes = notes[np.lexsort((notes[:, 0], notes[:, 2]))]
    S, E, K = notes[:, 0], notes[:, 1], (notes[:, 2] - LO).astype(int)
    follow = np.append((K[1:] == K[:-1]) & ((S[1:] - E[:-1]) * SPEED >= 14), False)          # the next note, same key
    return spec, S, E, K, follow


def segment(video, path, f0, n):
    """the checks of n frames from frame f0 on"""
    spec, S, E, K, follow = load(path)
    fade = spec.get("fade")
    CX, HW, black, box = keyboard()
    rest = next(frames(video, int(REST * FPS), 1)).astype(np.float32)
    fails = {k: [] for k in ("bars", "keys", "played", "still")}
    apart = {}                                                      # pair of bars: the clearest gap seen
    low = dict.fromkeys(LIMIT, np.inf)
    low["still"], done = 0.0, 0
    for img in frames(video, f0, n):
        f = f0 + done
        t, done = f / FPS, done + 1
        g = min(1.0, t / 0.8)
        if fade and t > fade[0]:
            g = max(0.0, 1 - (t - fade[0]) / (fade[1] - fade[0])) ** 1.5
        if g < 0.05:
            continue

        def middle(i, y0, y1, a=-0.5, b=0.5):
            x0, x1 = int(round(CX[K[i]] + a * HW[K[i]])), int(round(CX[K[i]] + b * HW[K[i]]))
            return img[y0:y1, x0:x1].mean() / g

        bar = np.inf
        for i in np.nonzero((S - t < KT / SPEED) & (E > t))[0]:
            ybot = KT - (S[i] - t) * SPEED
            ytop = min(KT - (E[i] - t) * SPEED + 1.5, ybot - 12)
            y0, y1 = int(math.ceil(max(ytop, 0))) + 3, int(math.floor(min(ybot, KT))) - 3
            if y1 - y0 < 4:
                continue
            m = middle(i, y0, y1)
            bar = min(bar, m)
            if follow[i] and ytop > 20:
                up = KT - (S[i + 1] - t) * SPEED
                if ytop - up >= 12:                              # its nearest rows, against this bar's top
                    c = (ytop + max(up, ytop - 24)) / 2
                    for side in ((-0.5, 0.5), (-0.8, -0.3), (0.3, 0.8)):            # a bar on the next key may cover one side
                        gap = middle(i, y0, min(y1, y0 + 12), *side) - middle(i, int(c) - 2, int(c) + 3, *side)
                        apart[i] = max(apart.get(i, 0), gap)
        low["bars"] = min(low["bars"], bar)
        if bar < LIMIT["bars"]:
            fails["bars"].append(f)

        down = np.zeros(88, bool)
        down[K[(S - 0.02 <= t) & (E + 0.35 > t)]] = True                        # down, or on its way up
        held = np.zeros(88, bool)
        held[K[(S + 0.1 <= t) & (E - 0.02 > t)]] = True
        soon = np.zeros(88, bool)
        soon[K[(S > t) & (S - 0.9 <= t)]] = True
        near = (np.convolve(down, np.ones(7), "same") > 0) | (np.convolve(soon, np.ones(3), "same") > 0)
        val = np.array([img[b].mean() for b in box]) / g
        diff = np.array([np.abs(img[b] / g - rest[b]).mean() for b in box])
        free = ~down
        w, d = val[free & ~black].min(), val[free & ~black].mean() - val[free & black].mean()
        low["white keys"], low["white - black"] = min(low["white keys"], w), min(low["white - black"], d)
        if w < LIMIT["white keys"] or d < LIMIT["white - black"]:
            fails["keys"].append(f)
        if held.any():
            low["played"] = min(low["played"], diff[held].min())
            if diff[held].min() < LIMIT["played"]:
                fails["played"].append(f)
        if (~near).any() and g > 0.5:
            moved = (diff * np.where(black, LIMIT["still"] / 24, 1.0))[~near].max()
            low["still"] = max(low["still"], moved)
            if moved > LIMIT["still"]:
                fails["still"].append(f)
    return done, fails, low, apart


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("notes")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--from", dest="t0", type=float, default=0.0)
    ap.add_argument("--to", type=float)
    a = ap.parse_args()
    spec, S, _, _, follow = load(a.notes)
    total = int(math.ceil(spec["length"] * FPS))
    first, last = int(round(a.t0 * FPS)), total if a.to is None else min(total, int(round(a.to * FPS)))
    cuts = np.linspace(first, last, a.jobs + 1).astype(int)
    count = np.diff(cuts)
    count[-1] += last == total                                  # (one more than asked at the end, to see extra frames)
    with ProcessPoolExecutor(a.jobs) as pool:
        res = list(pool.map(segment, [a.video] * a.jobs, [a.notes] * a.jobs, cuts[:-1].tolist(), count.tolist()))
    n, want = sum(r[0] for r in res), last - first
    print(f"{a.video}: {n} frames decoded, {want} expected" + ("" if n == want else "  <-- WRONG LENGTH"))
    fails = {k: [f for r in res for f in r[1][k]] for k in res[0][1]}
    for k, v in fails.items():
        print(f"  {k}: {len(v)} frames fail" + (f", the first at {v[0] / FPS:.3f} s, seconds {sorted({f // FPS for f in v})[:20]}" if v else ""))
    best = {}
    for r in res:
        for i, v in r[3].items():
            best[i] = max(best.get(i, 0), v)
    if last == total and first == 0:                            # (a pair cut by the ends of a part is not judged)
        best = {i: best.get(i, 0) for i in np.nonzero(follow)[0]}
        merged = [i for i, v in best.items() if v < APART]
        print(f"  repeated notes: {len(best)} pairs, {len(merged)} never seen apart" + (f", the first at {S[merged[0]]:.2f} s" if merged else "") +
              f"; the faintest gap {min(best.values()):.1f}")
    else:
        merged = []
    print("  the worst values / g:", ", ".join(f"{k} {(max if k == 'still' else min)(r[2][k] for r in res):.1f}" for k in LIMIT))
    sys.exit(0 if n == want and not any(fails.values()) and not merged else 1)


if __name__ == "__main__":
    main()
