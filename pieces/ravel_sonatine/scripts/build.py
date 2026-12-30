#!/usr/bin/env python3
"""
build.py -- from the score (score.py, score_fixes.py) and the plan (plan.py) to a performance.

    $PY scripts/build.py            -> midi/jobs/mvt1..3.mid, midi/jobs.json, midi/mvt*.events.json

What it decides: when each note starts (tempo map, phrase arches, breaths, the melody a little ahead,
rolled chords, grace notes before the beat), how loud it is (the printed dynamic, its role in the
texture, accents, the line's contour), how long it is held, and where the pedal changes. The MIDI is
at a fixed 120 bpm: ticks are time.
"""
from __future__ import annotations

import json
import math
import random
import re
import sys
from bisect import bisect_right
from collections import defaultdict
from fractions import Fraction as F

import mido
import numpy as np

import plan
import score
from _paths import ROOT

TPQ = 960
TPS = TPQ * 2                                    # 120 bpm
FIG_MAX = {1: F(1, 6), 2: F(1, 16), 3: F(1, 3)}  # running figures: notes no longer than this
REPEAT = {2: (1, 12)}                            # bars played twice
GRACE_S = {1: .075, 2: .085, 3: .040}            # one grace note, seconds

# Salamander, velocity -> level in dB (velocity 127 = 0), measured by render.py's test
VEL_DB = json.loads((ROOT / "scripts" / "velocity_db.json").read_text()) if (ROOT / "scripts" / "velocity_db.json").exists() \
    else [[1, -45], [20, -34], [40, -25], [60, -17.5], [80, -11], [100, -5.5], [127, 0]]


def velocity(db):
    v, d = zip(*VEL_DB)
    return int(min(127, max(10, round(float(np.interp(db + TOP_DB, d, v))))))


TOP_DB = -3.0                                    # fff melody, against velocity 127
CATCH_S = .02                                    # a key is held this long after the pedal is down


# ---- places -------------------------------------------------------------------------------------

class Line:
    """the bars in the order played: quarters from the start of the performance"""

    def __init__(self, s):
        order = [(b.num, 1) for b in s.bars]
        if s.mvt in REPEAT:
            a, b = REPEAT[s.mvt]
            order = [(n, 1) for n in range(a, b + 1)] + [(n, 2) for n in range(a, b + 1)] + [(n, 1) for n in range(b + 1, len(s.bars) + 1)]
        self.order, self.start, q = order, {}, F(0)
        for n, p in order:
            self.start[(n, p)] = q
            q += s.bars[n - 1].length
        self.end = q

    def at(self, word):
        m = re.fullmatch(r"(r?)(\d+)(?:\+([\d.]+))?", word)
        n, p = int(m[2]), 2 if m[1] else 1
        base = self.end if (n, p) not in self.start else self.start[(n, p)]
        return base + (F(m[3]).limit_denominator(48) if m[3] else 0)


def points(line, text, value):
    xs, ys = [], []
    for tok in text.replace("\n", " ").split(","):
        w, v = tok.split()
        x = float(line.at(w))
        assert not xs or x >= xs[-1] - 1e-9, f"plan out of order at {tok}"
        xs.append(x), ys.append(value(v))
    return np.array(xs), np.array(ys)


def curve(pts, x):
    """piecewise linear; at a jump the later value counts"""
    xs, ys = pts
    i = bisect_right(xs, x + 1e-9) - 1
    if i < 0:
        return ys[0]
    if i >= len(xs) - 1:
        return ys[-1]
    a, b = xs[i], xs[i + 1]
    return ys[i] if b - a < 1e-9 else ys[i] + (ys[i + 1] - ys[i]) * (x - a) / (b - a)


def level(word):
    m = re.fullmatch(r"([pmf]+)([+-]*)", word)
    return plan.DB[m[1]] + plan.STEP * (m[2].count("+") - m[2].count("-"))


# ---- time ---------------------------------------------------------------------------------------

class Clock:
    def __init__(self, mvt, line):
        pts = points(line, plan.TEMPO[mvt], float)
        swell, slow, _ = plan.ARCH[mvt]
        ph = [float(line.at(w)) for w in plan.PHRASES[mvt].split()]
        n = 96                                    # steps per quarter
        N = int(float(line.end) * n) + 1
        q = np.arange(N) / n
        bpm = np.array([curve(pts, x) for x in q])
        for a, b in zip(ph, ph[1:]):
            i = (q >= a) & (q < b)
            x = (q[i] - a) / (b - a)
            bpm[i] *= 1 + swell * (np.sin(np.pi * np.clip(x * 1.05, 0, 1)) - .55) - slow * np.exp(-((1 - x) * (b - a)) / .6)
        # a slow wandering of the pulse, about 1 %
        rng = np.random.default_rng(100 + mvt)
        knots = np.arange(0, float(line.end) + 2, 1.0)
        w = np.convolve(rng.standard_normal(len(knots) + 4), [.2, .3, .3, .2], "same")[2:-2]
        bpm *= 1 + (.012 if mvt < 3 else .006) * np.interp(q, knots, w)
        dt = 60 / bpm / n
        self.q = np.append(q, q[-1] + 1 / n)
        self.t = np.append(0, np.cumsum(dt))
        self.bpm = bpm
        self.holds = sorted((float(line.at(w)), s) for w, s in plan.HOLD[mvt])

    def __call__(self, q):
        q = float(q)
        return float(np.interp(q, self.q, self.t)) + sum(s for p, s in self.holds if p <= q + 1e-9)


# ---- notes --------------------------------------------------------------------------------------

def rangeset(text):
    out = set()
    for w in text.split():
        a, _, b = w.partition("-")
        out |= set(range(int(a), int(b or a) + 1))
    return out


def struck(s, line):
    """the notes in playing order, unisons merged; each a dict"""
    first = defaultdict(list)
    for n in s.notes:
        first[n.bar].append(n)
    fig = set()
    by = defaultdict(list)
    for n in s.notes:
        if not n.grace:
            by[(n.bar, n.staff, n.voice)].append(n)
    for k, v in by.items():
        if len({n.on for n in v}) >= (4 if s.mvt < 3 else 3) and max(n.head for n in v) <= FIG_MAX[s.mvt]:
            fig |= {n.id for n in v}
        elif s.mvt != 2 and len({n.on for n in v}) >= 8:
            fig |= {n.id for n in v if n.head <= (F(1, 8) if s.mvt == 1 else F(1, 3))}
    out = []
    for num, ps in line.order:
        off = line.start[(num, ps)] - s.bars[num - 1].start
        merged = {}
        for n in first[num]:
            k = (n.on, n.pitch, n.grace)
            e = dict(q=n.on + off, dur=n.dur, pitch=n.pitch, bar=num, beat=n.on - s.bars[num - 1].start, ps=ps, staff=n.staff,
                     voices={(n.staff, n.voice)}, marks=set(n.marks), grace=n.grace, fig=n.id in fig, head=n.head,
                     held=getattr(n, "held", F(0)), stem=n.stem, unison=False)
            if k in merged:
                o = merged[k]
                o["dur"], o["head"] = max(o["dur"], n.dur), max(o["head"], n.head)
                o["marks"] |= n.marks
                o["voices"] |= e["voices"]
                o["fig"] = o["fig"] and e["fig"]
                o["unison"] = True
            else:
                merged[k] = e
        out += merged.values()
    return out


def roles(mvt, ev, line):
    on = defaultdict(list)
    for e in ev:
        if not e["grace"]:
            on[(e["q"], e["staff"])].append(e)
    figstaff = {(e["bar"], e["ps"], e["staff"]) for e in ev if e["fig"]}
    for (q, st), v in on.items():
        v.sort(key=lambda e: e["pitch"])
        real = [e for e in v if not e["fig"]]
        for e in v:
            e["role"] = "fig" if e["fig"] else "inner"
        if not real:
            continue
        if st == 1:
            top = real[-1]
            under = (top["bar"], top["ps"], 1) in figstaff
            # quarter stems that point down out of a figure are its bass line, not the tune
            top["role"] = "line" if (under and top["stem"] == "down" and mvt == 3) else "mel"
        else:
            fig = (real[0]["bar"], real[0]["ps"], 2) in figstaff
            if fig and all(e["pitch"] > 47 for e in real) and mvt == 3:
                for e in real:
                    e["role"] = "line"
            else:
                real[0]["role"] = "bass"
    for text, st, which, role in plan.VOICING[mvt]:
        bars = rangeset(text)
        for (q, s_), v in on.items():
            if s_ != st or v[0]["bar"] not in bars:
                continue
            for e in v:
                hit = which == "all" and not e["fig"] or which == "top" and e is v[-1] and not e["fig"] or \
                    which == "rest" and e is not v[-1] and not e["fig"] or which.isdigit() and (st, which) in e["voices"] and \
                    (not e["fig"] or role in ("mel", "mel2"))
                if hit:
                    e["role"] = role
    for w in plan.PROMOTE[mvt].split():
        v = on[(line.at(w), 1)]
        v[-1]["role"] = "mel"
    for e in ev:
        if e["grace"]:
            e["role"] = "grace"


def accents(mvt, line, ev):
    want = {1: set(), 2: set()}
    for h, st in (("R", 1), ("L", 2)):
        for w in plan.ACCENTS[mvt][h].split():
            want[st].add(line.at(w))
            if mvt in REPEAT and int(re.match(r"\d+", w)[0]) <= REPEAT[mvt][1]:
                want[st].add(line.at("r" + w))
    top = {}
    for e in ev:
        k = (e["q"], e["staff"])
        if not e["grace"] and not (e["fig"] and mvt == 1):
            top[k] = max(top.get(k, 0), e["pitch"])
    for e in ev:
        a = 0.
        if "accent" in e["marks"]:
            a = 1.
        if e["q"] in want[e["staff"]] and not e["grace"]:
            lead = e["pitch"] == top.get((e["q"], e["staff"])) or e["staff"] == 2 and not e["fig"]
            a = max(a, 1. if lead else .5)
        # III, "tres marque": the tune's long notes
        if mvt == 3 and 4 <= e["bar"] <= 9 and e["staff"] == 1 and not e["fig"] and e["head"] >= F(1, 2):
            a = max(a, .8)
        e["acc"] = a


def main():
    jobs, changes = {}, []                       # changes: for check.py, the jumps and breaths planned
    for mvt in (1, 2, 3):
        rnd = random.Random(7 * mvt)
        s = score.load(mvt)
        line = Line(s)
        T = Clock(mvt, line)
        ev = struck(s, line)
        roles(mvt, ev, line)
        accents(mvt, line, ev)
        words = [tok.split()[0] for tok in plan.TEMPO[mvt].replace("\n", " ").split(",")]
        for w in [w for w, v in zip(words, words[1:]) if w == v] + [w for w, _ in plan.HOLD[mvt]]:
            num, _, beat = w.lstrip("r").partition("+")
            changes.append({"mvt": mvt, "bar": int(num), "beat": float(beat or 0), "why": "planned: a new tempo, a breath or a fermata"})
        dyn = points(line, plan.DYN[mvt], level)
        _, _, dswell = plan.ARCH[mvt]
        ph = [float(line.at(w)) for w in plan.PHRASES[mvt].split()]
        rolls = {line.at(w) for w in plan.ROLLS[mvt].split()}

        # -- loudness
        mel = sorted((e for e in ev if e.get("role") == "mel"), key=lambda e: (e["q"], e["pitch"]))
        mq = [float(e["q"]) for e in mel]
        for e in ev:
            q = float(e["q"])
            i = max(0, bisect_right(ph, q + 1e-9) - 1)
            x = (q - ph[i]) / max(1e-9, (ph[i + 1] if i + 1 < len(ph) else q + 1) - ph[i])
            db = curve(dyn, q) + dswell * (math.sin(math.pi * min(1, x)) - .5)
            r = e["role"]
            db += (0 if e["held"] else -3.5) if r == "grace" else plan.ROLE[r] + plan.ROLE_MORE[mvt].get(r, 0)
            loud = min(1., max(0., (curve(dyn, q) + 13.5) / 10.5))          # 0 at p, 1 at f: the texture closes up
            if r in ("fig", "inner", "chord", "bass", "dbl", "line"):
                db += loud * (3.0 if r in ("fig", "inner") else 2.0)
            if r in ("mel", "mel2", "dbl"):
                # contour: against the line's mean over two bars around; long notes a little more
                a, b = bisect_right(mq, q - 3), bisect_right(mq, q + 3)
                near = [m["pitch"] for m in mel[a:b]]
                if near and r == "mel":
                    db += max(-1.8, min(1.8, .22 * (e["pitch"] - sum(near) / len(near))))
                db += .8 if e["head"] >= 1 else -.6 if e["head"] <= F(1, 4) else 0
            if e["fig"] and mvt == 3 and e["beat"].denominator == 1:
                db += .8                                               # the beat inside the running notes
            if mvt == 2 and not e["grace"]:
                db += .7 if e["beat"] == 0 else -.5 if e["beat"] in (F(1, 2),) and r != "mel" else 0
            db += e["acc"] * plan.ACCENT * (1 - .5 * loud) * (1 if e["role"] != "fig" else .7)
            # the treble dies away sooner, the bass strings are strong
            db += (.14 * max(0, e["pitch"] - 67) if r in ("mel", "mel2", "dbl") else .05 * max(0, e["pitch"] - 76)) \
                - .06 * max(0, 45 - e["pitch"])
            e["db"] = db + rnd.gauss(0, .55 if not e["fig"] else .8)
            e["vel"] = velocity(e["db"])

        # -- when
        groups = defaultdict(list)
        for e in ev:
            if not e["grace"]:
                groups[e["q"]].append(e)
        for q, g in sorted(groups.items()):
            t0, bpm = T(q), 60 / max(.05, T(q + F(1, 8)) - T(q)) / 8
            soft = 1 - min(1., max(0., (curve(dyn, float(q)) + 16.5) / 13))
            for hand in (1, 2):
                h = sorted((e for e in g if e["staff"] == hand), key=lambda e: e["pitch"])
                rolled = h and (any("arpeggiate" in e["marks"] for e in h) or q in rolls)
                chord = [e for e in h if not e["fig"]]
                step = 0.
                if rolled and len(chord) > 1:
                    span = min(.30, .42 * 60 / bpm) * (.55 if curve(dyn, float(q)) > -9 else 1)
                    step = min(.055, span / (len(chord) - 1))
                for i, e in enumerate(h):
                    dt = rnd.gauss(0, .0035)
                    if step and e in chord:
                        dt += (chord.index(e) - (len(chord) - 1)) * step + .012
                    elif e["role"] == "mel":
                        dt -= .006 + .010 * soft
                    elif e["role"] in ("fig", "inner", "chord"):
                        dt += .004 * soft
                    e["on"] = t0 + dt
            # both hands rolled: the left first, then the right
            if g and all("arpeggiate" in e["marks"] for e in g if not e["fig"]) and {e["staff"] for e in g} == {1, 2}:
                right = min(e["on"] for e in g if e["staff"] == 1)
                left = max(e["on"] for e in g if e["staff"] == 2)
                for e in g:
                    if e["staff"] == 2:
                        e["on"] += min(0, right - .045 - left)
        # grace notes: before the beat, the last one just before the main note
        gr = defaultdict(list)
        for e in ev:
            if e["grace"]:
                gr[(e["q"], e["staff"] if mvt < 3 else 0, e["grace"][1])].append(e)
        for (q, st, n), g in gr.items():
            main_on = min((e["on"] for e in groups[q] if e["staff"] == st or mvt == 3), default=T(q))
            one = GRACE_S[mvt] * (1.35 if mvt == 2 and (g[0]["bar"] >= 65) else 1)
            before = max((e["on"] for e in ev if not e["grace"] and e["staff"] == st and e["q"] < q and "on" in e), default=-9.)
            if mvt == 1:                                              # they leave the note before them its time
                one = min(one, .7 * (main_on - before) / n)
            for k, e in enumerate(sorted(g, key=lambda e: (e["grace"][0], e["pitch"]))):
                i = e["grace"][0]
                if mvt == 2 and e["bar"] == 81:                       # the bass struck before the chord
                    i, one = 0, .16
                if mvt == 3:                                          # eight notes over two hands, counted together
                    i = k
                    n = len(g)
                e["on"] = main_on - (n - i) * one + rnd.gauss(0, .003)
                e["vel"] = min(127, e["vel"] + (6 if mvt == 3 else 0) - (16 if (mvt, e["pitch"]) == (3, 69) else 0))   # Gx -> A#
                e["dur"] = e["held"] + F(1, 16) if e["held"] else F(0)
                e["gend"] = main_on + .03 if not e["held"] else None

        # -- how long
        for e in ev:
            if e["grace"] and e["gend"]:
                e["off"] = e["gend"]
                continue
            end = T(e["q"] + e["dur"])
            if "staccato" in e["marks"]:
                e["off"] = e["on"] + .55 * (end - T(e["q"]))
            elif e["role"] in ("mel", "dbl", "fig", "mel2"):
                e["off"] = end + .018
            else:
                e["off"] = end - .012
            e["off"] = max(e["off"], e["on"] + .05)
        # one key, one hammer: a repeated note is let go before it is struck again
        ev.sort(key=lambda e: (e["on"], e["pitch"]))
        last = {}
        for e in ev:
            p = last.get(e["pitch"])
            if p is not None and p["off"] > e["on"] - .035:
                e["off"] = max(e["off"], p["off"])        # a longer note on that key goes on in the new one
                p["off"] = max(p["on"] + .025, e["on"] - .035)
                if p["off"] >= e["on"]:
                    p["off"] = e["on"] - .004
            last[e["pitch"]] = e

        lead = .5 - min(e["on"] for e in ev)
        for e in ev:
            e["on"] += lead
            e["off"] += lead
        ped, log = pedal(mvt, s, line, T, lead, ev)
        end = max(max(e["off"] for e in ev), ped[-1][0])
        write(mvt, ev, ped)
        jobs[f"mvt{mvt}"] = {"midi": f"jobs/mvt{mvt}.mid", "length_s": round(end, 3)}
        vs = [e["vel"] for e in ev]
        print(f"mvt {mvt}: {len(ev)} notes, {end:.1f} s ({int(end // 60)}:{end % 60:04.1f}), velocity {min(vs)}..{max(vs)}, "
              f"{len(ped) // 2} pedals, {sum(b - a for a, b in log) / end:.0%} of the time down")
    (ROOT / "midi" / "jobs.json").write_text(json.dumps(jobs, indent=1) + "\n")
    (ROOT / "midi" / "tempo_changes.json").write_text(json.dumps(changes, indent=0) + "\n")


# ---- pedal --------------------------------------------------------------------------------------

def pedal(mvt, s, line, T, lead, ev):
    """syncopated pedalling: up with the new harmony, down again once it sounds"""
    grid = F(plan.PEDAL_GRID[mvt])
    cand = set()
    for num, ps in line.order:
        q0, L = line.start[(num, ps)], s.bars[num - 1].length
        k = F(0)
        while k < L:
            cand.add(q0 + k)
            k += grid
    holds = [(line.at(a), line.at(b)) for a, b in plan.PEDAL_HOLD[mvt]]
    lifts = [(line.at(a), line.at(b)) for a, b in plan.PEDAL_LIFT[mvt]]
    starts = {a for a, _ in holds} | {b for _, b in holds if b < line.end}
    starts |= {line.at(w) for w in plan.PEDAL_CHANGE[mvt].split()}
    cand |= starts
    cand = sorted(q for q in cand if not any(a < q < b for a, b in holds))
    main = sorted((e for e in ev if not e["grace"]), key=lambda e: e["q"])
    qs = [e["q"] for e in main]
    barq = {line.start[k] for k in line.start}
    changes, since = [], None
    for i, q in enumerate(cand):
        nxt = cand[i + 1] if i + 1 < len(cand) else line.end
        new = main[bisect_right(qs, q - F(1, 1000)):bisect_right(qs, nxt - F(1, 1000))]
        here = [e for e in new if e["q"] == q]
        if not here:
            continue
        if since is None:
            changes.append(q)
            since = q
            continue
        ring = [e for e in main[bisect_right(qs, since - F(1, 1000)):bisect_right(qs, q - F(1, 1000))]]
        clash = 0.
        for n in new:
            worst = 0.
            for r in ring:
                d = abs(n["pitch"] - r["pitch"])
                w = {1: 1., 2: .35}.get(min(d % 12, 12 - d % 12), 0)
                if d % 12 in (0,) or not w:
                    continue
                w *= 1.3 if min(n["pitch"], r["pitch"]) < 57 else .6 if min(n["pitch"], r["pitch"]) > 74 else 1
                w *= .5 if r["role"] in ("fig",) else 1
                w *= .7 if d > 12 else 1
                worst = max(worst, w)
            clash += worst * float(min(n["dur"], F(1)))
        low = min(here, key=lambda e: e["pitch"])
        old = min((r["pitch"] for r in ring), default=200)
        bass = low["role"] == "bass" and low["pitch"] < 55 and low["pitch"] % 12 != old % 12
        if q in starts or q in barq or bass or clash > .55:
            changes.append(q)
            since = q
    ons = sorted(e["on"] for e in ev)
    cc, log, down = [], [], None
    # with the main notes, not their graces; but the run into III's last chord is in its pedal
    at = [min([e["on"] for e in ev if e["q"] == q and (mvt == 3 or not e["grace"])] + [T(q) + lead]) for q in changes]
    at.append(T(line.end) + lead)
    for i, q in enumerate(changes):
        t, gap = at[i], at[i + 1] - at[i]
        nq = changes[i + 1] if i + 1 < len(changes) else line.end
        if down is not None:
            cc.append((t - .004, 0))
            log.append((down, t))
            down = None
        if any(a <= q < b for a, b in lifts):         # without pedal: up, and not down again
            continue
        lift = next((a for a, b in lifts if q <= a < nq), None)
        if lift is not None:
            gap = T(lift) + lead - t
        # long enough up for the dampers: the low strings need more
        prev = changes[i - 1] if i else q
        low = min((e["pitch"] for e in ev if prev <= e["q"] < q), default=60)
        down = t + min(float(np.interp(low, *zip(*plan.PEDAL_UP_S))), plan.PEDAL_UP_MAX * gap)
        cc.append((down, 127))
        # the fingers hold what was just struck until the pedal has it
        for k, e in enumerate(ev):
            if t - .03 <= e["on"] <= down and e["off"] < down + CATCH_S and "staccato" not in e["marks"] and not (e["grace"] and not e["held"]):
                again = next((x["on"] for x in ev[k + 1:] if x["pitch"] == e["pitch"]), 1e9)
                e["off"] = max(e["off"], min(down + CATCH_S, again - .035))
        if lift is not None:
            up = T(lift) + lead
            cc.append((up, 0))
            log.append((down, up))
            down = None
    tail = {1: 4.5, 2: 5.5, 3: 2.2}[mvt]
    if down is not None:
        up = max(e["off"] for e in ev) + tail
        cc.append((up, 0))
        log.append((down, up))
    pedal.changes = changes
    return cc, log


def write(mvt, ev, ped):
    msgs = []
    for e in ev:
        msgs.append((round(e["off"] * TPS), 0, mido.Message("note_off", note=e["pitch"], velocity=64)))
        msgs.append((round(e["on"] * TPS), 2, mido.Message("note_on", note=e["pitch"], velocity=e["vel"])))
    for t, v in ped:
        msgs.append((round(t * TPS), 1, mido.Message("control_change", control=64, value=v)))
    msgs.sort(key=lambda m: (m[0], m[1]))
    mf = mido.MidiFile(ticks_per_beat=TPQ)
    tr = mido.MidiTrack()
    mf.tracks.append(tr)
    tr.append(mido.MetaMessage("set_tempo", tempo=500000))
    t = 0
    for tick, _, m in msgs:
        tr.append(m.copy(time=tick - t))
        t = tick
    (ROOT / "midi" / "jobs").mkdir(parents=True, exist_ok=True)
    mf.save(ROOT / "midi" / "jobs" / f"mvt{mvt}.mid")
    rows = [{"bar": e["bar"], "beat": round(float(e["beat"]), 6), "pitch": e["pitch"], "staff": e["staff"], "on": round(e["on"], 5),
             "off": round(e["off"], 5), "vel": e["vel"], "grace": bool(e["grace"]), "pass": e["ps"], "role": e["role"]} for e in ev]
    (ROOT / "midi" / f"mvt{mvt}.events.json").write_text("[\n" + ",\n".join(json.dumps(r) for r in rows) + "\n]\n")


if __name__ == "__main__":
    main()
