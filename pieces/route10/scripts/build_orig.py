#!/usr/bin/env python3
"""
build_orig.py -- the game's own Route 10, as faithfully as the score allows: the
40 bars read from a MuseScore transcription (source/score_b/transcription.txt,
local), at its 140 bpm, in its instruments:

  Strings 1  sustained two- and three-note chords     -> BBC SO violins
  Strings 2  the counter-line, Eb3-G4                  -> BBC SO violas + celli
  Flutes     thirds, 8va                               -> BBC SO flutes
  Accordion  the tune (bars 13-20: the flutes have it) -> GM accordion
  Guitar     three-note chords, strummed 0,2,3,4,6,10,12,14 in 16ths -> MF guitar
  Bass       pizzicato                                 -> BBC SO basses pizz.
  Drums      kick 0,6,10,14; side stick on 2 and 4; crash at the sections;
             hand claps in the intro bars; a reverse cymbal into bars 5 and 21

Form: intro 4, the loop (bars 5-40) twice, then its first 8 bars fading.
Writes midi/orig/<part>.mid and midi/orig/jobs.json; render and mix with
ROUTE10_SET=orig (render.py, mix.py --no-dyn).
"""
from __future__ import annotations

import json
import random
import re

import mido

from _paths import ROOT

TXT = ROOT / "source" / "score_b" / "transcription.txt"
OUT = ROOT / "midi" / "orig"
SF2 = "libraries/GeneralUser_GS/GeneralUser-GS.sf2"
TPQ = 960
SEC_PER_BEAT = 0.5                      # job MIDIs at 120 bpm
BPM = 140.0
SIX = 60 / BPM / 4                      # a 16th
BAR = 16 * SIX
LEAD = 0.5
INTRO, LOOP = range(1, 5), range(5, 41)
FADE_BARS = 8
STRUM = (0, 2, 3, 4, 6, 10, 12, 14)
STRUM_S = 0.011
NOTE = {n: i for i, n in enumerate("C C# D Eb E F F# G Ab A Bb B".split())}
NOTE.update({"Db": 1, "D#": 3, "Gb": 6, "G#": 8, "A#": 10, "Cb": 11})

PARTS = {
    "pads":       dict(engine="bbc", preset="bbc_violin1", prog=48, vel=56),
    "counter_va": dict(engine="bbc", preset="bbc_viola", prog=41, vel=70),
    "counter_vc": dict(engine="bbc", preset="bbc_cello", prog=42, vel=62),
    "flutes":     dict(engine="bbc", preset="bbc_flute", prog=73, vel=80),
    "accordion":  dict(engine="sf2", bank=0, prog=23, vel=92),
    "guitar":     dict(engine="sfizz", prog=24, vel=74,
                       sfz="libraries/MF_ConcertGuitar/pkg/mf-natural-concert-guitar-ogg/mf-natural-concert-guitar-ogg.sfz"),
    "bass":       dict(engine="bbc", preset="bbc_bass_pizz", prog=45, vel=92),
    "kick":       dict(engine="sf2", bank=0, prog=0, drums=True),
    "sidestick":  dict(engine="sf2", bank=0, prog=0, drums=True),
    "cymbals":    dict(engine="sf2", bank=0, prog=0, drums=True),
    "claps":      dict(engine="sf2", bank=0, prog=0, drums=True),
    "revcym":     dict(engine="sf2", bank=0, prog=119, vel=90),
}
SCORE_PART = dict(s1="pads", s2="counter", fl="flutes", acc="accordion", gtr="guitar", bs="bass")


def midi_of(name: str) -> int:
    m = re.fullmatch(r"([A-G][b#]?)(-?\d)", name)
    return NOTE[m[1]] + 12 * (int(m[2]) + 1)


def read_score() -> dict[int, dict[str, list]]:
    """bar -> part -> [(16th, length in 16ths, pitch, grace)]"""
    bars, cur = {}, None
    for line in TXT.read_text().splitlines():
        line = "" if line.lstrip().startswith("#") else line.strip()
        if not line:
            continue
        if line.startswith("bar "):
            cur = bars.setdefault(int(line[4:]), {})
            continue
        part, *toks = line.split()
        notes, t, grace = [], 0, None
        if part == "gtr":
            for tok in toks:
                chord, on = tok.split("@")
                ons = STRUM if on == "R" else tuple(int(x) for x in on.split(","))
                for o in ons:
                    nxt = [s for s in STRUM if s > o]
                    ln = (nxt[0] if nxt else 16) - o
                    notes += [(o, ln, midi_of(p), None) for p in chord.split("+")]
            cur[part] = notes
            continue
        for tok in toks:
            if tok.startswith("~"):
                grace = midi_of(tok[1:])
                continue
            what, ln = tok.split(":")
            ln = int(ln)
            if what == "-":
                notes.append((t, ln, "tie", None))
            elif what != "r":
                notes += [(t, ln, midi_of(p), grace) for p in what.split("+")]
            grace = None
            t += ln
        assert t == 16, (cur, part, t)
        cur[part] = notes
    return bars


def form() -> list[int]:
    return list(INTRO) + list(LOOP) * 2 + list(LOOP)[:FADE_BARS]


def build() -> dict[str, list]:
    score = read_score()
    out: dict[str, list] = {k: [] for k in PARTS}
    rnd = random.Random(10)
    order = form()
    last: dict[str, list] = {}                 # a part's last notes, to lengthen over a tie
    for k, b in enumerate(order):
        t0 = LEAD + k * BAR
        for sp, notes in score[b].items():
            part = SCORE_PART[sp]
            rank = {}
            if part == "guitar":
                for o in {n[0] for n in notes}:
                    ps = sorted(n[2] for n in notes if n[0] == o)
                    rank.update({(o, p): i for i, p in enumerate(ps)})
            for tg in (["counter_va", "counter_vc"] if part == "counter" else [part]):
                added = []
                for o, ln, p, grace in notes:
                    if p == "tie":
                        for n in last.get(tg, []):
                            n[1] += ln * SIX
                        continue
                    v = PARTS[tg]["vel"]
                    on = t0 + o * SIX + rnd.gauss(0, 0.003)
                    if part == "guitar":
                        on += STRUM_S * rank[(o, p)]
                        v += {0: 8, 6: 4, 10: 2}.get(o, -6 if o in (2, 3) else 0)
                    if part == "accordion" and o == 0:
                        v += 6
                    lift = 12 if tg == "bass" and p < 28 else 0
                    if grace is not None:
                        g = 0.45 * SIX
                        out[tg].append([on, g * 0.9, grace + lift, v - 10])
                        on += g
                    n = [on, (t0 + (o + ln) * SIX - on) * (0.93 if tg == "accordion" else 1.0), p + lift, v]
                    out[tg].append(n)
                    added.append((o, n))
                if added:
                    mo = max(o for o, _ in added)
                    last[tg] = [n for o, n in added if o == mo]
        # drums, as on the page
        kick = (0, 3, 6, 10, 14) if b in (3, 4, 39, 40) else (0, 6, 10, 14)
        stick = (4, 9, 12) if b == 28 else (4, 12, 13) if b in (12, 20) else (4, 12)
        for o in kick:
            out["kick"].append([t0 + o * SIX, SIX, 36, 96 if o == 0 else 84])
        for o in stick:
            out["sidestick"].append([t0 + o * SIX, SIX, 37, 74 if o in (4, 12) else 62])
        if b in (5, 13, 21, 29, 33):
            out["cymbals"].append([t0, 8 * SIX, 49, 96])
            out["cymbals"].append([t0, 4 * SIX, 55, 84])
        if b in INTRO or b in (37, 38, 39, 40):
            for o in (0, 6, 10, 14):
                out["claps"].append([t0 + o * SIX, SIX, 39, 92 if o == 0 else 80])
        if b in (4, 20, 40):
            out["revcym"].append([t0 + 8 * SIX - 0.05, 8 * SIX, 60, PARTS["revcym"]["vel"]])
    return out


def write_job(path, name, events):
    tr = mido.MidiTrack([mido.MetaMessage("set_tempo", tempo=500000, time=0),
                         mido.MetaMessage("track_name", name=name, time=0)])
    now = 0
    for t, msg in sorted(events, key=lambda e: (e[0], e[1].type == "note_on")):
        tick = int(round(t / SEC_PER_BEAT * TPQ))
        tr.append(msg.copy(time=tick - now))
        now = tick
    m = mido.MidiFile(ticks_per_beat=TPQ)
    m.tracks.append(tr)
    m.save(path)


def main():
    song = build()
    OUT.mkdir(parents=True, exist_ok=True)
    for f in OUT.glob("*.mid"):
        f.unlink()
    n_bars = len(form())
    fade = (LEAD + (n_bars - FADE_BARS) * BAR, LEAD + n_bars * BAR)
    jobs = []
    for name, spec in PARTS.items():
        notes = sorted(song[name])
        if not notes:
            continue
        # a repeated pitch: the earlier note ends where the next one starts
        last = {}
        for n in notes:
            if n[2] in last and last[n[2]][0] + last[n[2]][1] > n[0] - 0.005:
                last[n[2]][1] = max(0.02, n[0] - last[n[2]][0] - 0.005)
            last[n[2]] = n
        ch = 9 if spec.get("drums") else 0
        ev = [(0.0, mido.Message("control_change", channel=ch, control=7, value=127)),
              (0.0, mido.Message("control_change", channel=ch, control=11, value=127))]
        if spec["engine"] == "sf2":
            ev = [(0.0, mido.Message("control_change", channel=ch, control=0, value=0 if ch == 9 else spec["bank"])),
                  (0.0, mido.Message("program_change", channel=ch, program=spec["prog"]))] + ev
        for on, ln, p, v in notes:
            v = int(max(1, min(127, v)))
            ev += [(on, mido.Message("note_on", channel=ch, note=p, velocity=v)),
                   (on + max(0.03, ln), mido.Message("note_off", channel=ch, note=p, velocity=0))]
        write_job(OUT / f"{name}.mid", name, ev)
        job = dict(name=name, engine=spec["engine"], midi=f"midi/orig/{name}.mid", stem=name,
                   end=round(max(n[0] + n[1] for n in notes), 3), notes=len(notes))
        if spec["engine"] == "sf2":
            job.update(sf2=SF2, bank=spec["bank"], prog=spec["prog"])
        for k in ("sfz", "preset"):
            if k in spec:
                job[k] = spec[k]
        jobs.append(job)
        print(f"  {name:11s} {spec['engine']:6s} {len(notes):5d} notes")
    (OUT / "jobs.json").write_text(json.dumps(dict(bpm=BPM, lead_s=LEAD, bar_s=round(BAR, 6), orch=False,
                                                   fade=[round(x, 3) for x in fade], jobs=jobs), indent=1))
    print(f"{n_bars} bars, {BPM:g} bpm, fade {fade[0]:.1f}-{fade[1]:.1f} s")


if __name__ == "__main__":
    main()
