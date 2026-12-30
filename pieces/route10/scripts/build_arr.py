#!/usr/bin/env python3
"""
build_arr.py -- the orchestral arrangement the user bought: "Unova Route 10"
(Pokémon Black / White OST, arr. Gabe Nunag, MuseScore), 121 bars at 140 bpm,
read from screenshots of its score (source/score_a, local) into
source/score_a/transcription/pNN.txt (format: that folder's FORMAT.md), and
played as written:

  strings, woodwinds (piccolo included), brass, timpani  BBC SO Discover
      (long notes long; 16ths and staccato notes short; pizz. / arco; tremolo)
  accordion                                             GeneralUser GS (Accordion)
  piano                                                 Salamander Grand Piano
  acoustic guitar (capo 3, from its TAB)                MF Natural Concert Guitar
  acoustic bass (from its TAB)                          BBC SO basses pizzicato
  drum set, tenor drums, tambourine, claps, reverse cymbal   GeneralUser GS

Pitches are read as written; the piccolo sounds an octave up, the guitar, the
bass and the contrabasses an octave down. Dynamics set the velocity (and the
BBC patches' dynamic layer); hairpins ramp it.

Writes midi/arr/<job>.mid and midi/arr/jobs.json; render and mix with
ROUTE10_SET=arr (render.py, mix.py --no-dyn).
"""
from __future__ import annotations

import json
import random
import re
from fractions import Fraction

import mido

from _paths import ROOT

TXT = ROOT / "source" / "score_a" / "transcription"
OUT = ROOT / "midi" / "arr"
SF2 = "libraries/GeneralUser_GS/GeneralUser-GS.sf2"
TPQ = 960
SEC_PER_BEAT = 0.5
BPM = 140.0
LEAD = 0.5
NOTE = {n: i for i, n in enumerate("C C# D Eb E F F# G Ab A Bb B".split())}
NOTE.update({"Db": 1, "D#": 3, "Gb": 6, "G#": 8, "A#": 10, "Cb": 11, "B#": 0, "Fb": 4, "E#": 5,
             "Cn": 0, "Dn": 2, "En": 4, "Fn": 5, "Gn": 7, "An": 9, "Bn": 11, "C##": 2, "F##": 7, "Bbb": 9, "Ebb": 2})
DYN = dict(ppp=30, pp=40, p=52, mp=64, mf=78, f=92, ff=106, fff=118, fp=92, sfz=110, sf=108, fz=108)
OCTAVE = dict(picc=12, gtr=-12, bass=-12, cb=-12)
# the score has six dynamics in all; the horns' fff is on their fanfare into bar 46 (bar 45) and is
# never cancelled: from bar 46 they go back to the score's default, mf
DYN_RESET = {("hn", 46): "mf"}
OTTAVA = {("pno_r", b): 12 for b in range(98, 107)}   # the piano's treble-8va clef, bars 98-106
GTR_OPEN = (64, 59, 55, 50, 45, 40)            # e B G D A E
BASS_OPEN = (43, 38, 33, 28)                   # G D A E
CAPO = 3
SHORT_S = 0.16                                 # notes this short (or staccato) on the short patches
PERC = {   # dset / td staff positions (as treble) -> GM drum keys
    "dset": {"F4": 36, "E4": 35, "C5": 38, "xC5": 37, "xG5": 42, "oG5": 46, "xD4": 44, "xA5": 49, "xB5": 57,
             "xF5": 51, "F5": 50, "E5": 48, "D5": 47, "B4": 45, "A4": 43, "G4": 41, "xE5": 52, "xC6": 55},
    "td": {"E5": 50, "D5": 48, "C5": 47, "B4": 45, "A4": 43, "G4": 41, "F4": 41,
           "xE5": 50, "xD5": 48, "xC5": 37, "xB4": 45, "xA4": 43},
}
WOODWIND = dict(picc="bbc_piccolo", fl="bbc_flute", ob="bbc_oboe", cl="bbc_clarinet", bsn="bbc_bassoon")
BRASS = dict(hn="bbc_horn", tpt="bbc_trumpet", tbn="bbc_trombone", btbn="bbc_basstrombone", tuba="bbc_tuba")
STRINGS = dict(vn1="bbc_violin1", vn2="bbc_violin2", vla="bbc_viola", vc="bbc_cello", cb="bbc_bass")
PIZZ = dict(vn1="bbc_violin1_pizz", vn2="bbc_violin2_pizz", vla="bbc_viola_pizz", vc="bbc_cello_pizz",
            cb="bbc_bass_pizz")
TREM = dict(vn1="bbc_violin1_trem", vn2="bbc_violin2_trem", vla="bbc_viola_trem", vc="bbc_cello_trem",
            cb="bbc_bass")


def midi_of(name: str) -> int:
    m = re.fullmatch(r"([A-G](?:##|bb|#|b|n)?)(-?\d)", name)
    if not m:
        raise ValueError(name)
    return NOTE[m[1]] + 12 * (int(m[2]) + 1)


def frac(s: str) -> Fraction:
    return Fraction(s) if "/" in s else Fraction(s).limit_denominator(64)


# ---------------------------------------------------------------- reading
def read() -> tuple[dict, dict, dict]:
    """bars: bar -> part.voice -> [tokens]; marks: bar -> [mark words]; texts: bar -> [(part, words)]"""
    bars, marks, texts = {}, {}, {}
    cur = None
    for f in sorted(TXT.glob("p[0-9][0-9].txt")):
        for line in f.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("bar "):
                cur = int(line.split()[1])
                bars.setdefault(cur, {})
                continue
            if line.startswith("mark "):
                marks.setdefault(cur, []).append(line[5:].strip())
                continue
            if line.startswith("text "):
                _, part, *w = line.split()
                texts.setdefault(cur, []).append((part, " ".join(w)))
                continue
            part, *toks = line.split()
            if "." not in part:
                part += ".1"
            bars[cur][part] = toks
    for b in sorted(bars):                     # a one-bar repeat sign: the bar before again
        for part, toks in bars[b].items():
            if toks == ["%"]:
                prev = bars.get(b - 1, {}).get(part)
                bars[b][part] = list(prev) if prev else ["r:16"]
    return bars, marks, texts


def form(marks: dict, nbars: int) -> list[int]:
    """the bars in playing order: repeats and first / second endings unrolled"""
    start = next((b for b in sorted(marks) if "repeat-start" in marks[b]), 1)
    end = next((b for b in sorted(marks) if "repeat-end" in marks[b]), None)
    e1 = sorted(b for b in marks if "ending 1" in marks[b])
    e2 = sorted(b for b in marks if "ending 2" in marks[b])
    if end is None:
        return list(range(1, nbars + 1))
    order = list(range(1, end + 1))
    resume = e2[0] if e2 else end + 1
    order += [b for b in range(start, end + 1) if b not in e1]
    order += list(range(resume, nbars + 1))
    return order


# ---------------------------------------------------------------- notes
def parse_pitch(part: str, p: str) -> list[int]:
    if part in ("tamb", "clap", "revcym"):
        return [{"tamb": 54, "clap": 39, "revcym": 60}[part]]
    if part in PERC:
        return [PERC[part][q] for q in p.split("+") if q in PERC[part]]
    if p.startswith("t"):                      # TAB frets, top line first
        frets = p[1:].split(".")
        opens = GTR_OPEN if part == "gtr" else BASS_OPEN
        capo = CAPO if part == "gtr" else 0
        return sorted(o + capo + int(f) for o, f in zip(opens, frets) if f not in ("-", "x", ""))
    return sorted(midi_of(q) + OCTAVE.get(part, 0) for q in p.split("+"))


def events(bars, marks, texts, order):
    """part -> [dict(t (16ths from the start), len, pitches, dyn, arts, grace, voice)] in playing order"""
    out: dict[str, list] = {}
    last: dict[str, list] = {}
    state = {}                                  # part -> pizz / trem flags
    for k, b in enumerate(order):
        base = bar_start(order, k)
        for part, words in texts.get(b, []):
            w = words.lower()
            if "pizz" in w:
                state.setdefault(part, {})["pizz"] = True
            if "arco" in w:
                state.setdefault(part, {})["pizz"] = False
        for pv, toks in bars.get(b, {}).items():
            part, voice = pv.split(".")
            t = Fraction(0)
            dyn, grace = None, None
            if (part, b) in DYN_RESET and voice == "1":
                out.setdefault(part, []).append(dict(t=base, dynmark=DYN_RESET[(part, b)]))
            for tok in toks:
                if tok.startswith("!"):
                    dyn = tok[1:]
                    out.setdefault(part, []).append(dict(t=base + t, dynmark=dyn))
                    continue
                if tok.startswith("~"):
                    grace = tok[1:]
                    continue
                m = re.fullmatch(r"(.+?):([0-9./]+)([*'>^_f]*)", tok)
                if not m:
                    raise ValueError(f"bar {b} {pv}: {tok}")
                what, ln, arts = m[1], frac(m[2]), m[3]
                if what == "-":
                    for n in last.get(pv, []):
                        n["len"] += ln
                    t += ln
                    continue
                if what == "r":
                    t += ln
                    last[pv] = []
                    continue
                pitches = [q + OTTAVA.get((part, b), 0) for q in parse_pitch(part, what)]
                n = dict(t=base + t, len=ln, pitches=pitches, arts=arts, voice=voice, bar=b,
                         pizz=state.get(part, {}).get("pizz", False))
                if grace:
                    n["grace"] = [q + OTTAVA.get((part, b), 0) for q in parse_pitch(part, grace)]
                out.setdefault(part, []).append(n)
                last[pv] = [n]
                grace = None
                t += ln
    return out


def bar_start(order, k):
    """16ths from the start to bar order[k] (bar 1 is a 2-beat pickup)"""
    return sum(8 if b == 1 else 16 for b in order[:k])


def tempo_map(marks, order):
    """16th -> seconds. `tempo N` sets the tempo from its bar; `rit.` / `accel.` move it
    evenly, 16th by 16th, from their bar to the next bar with a tempo mark"""
    tempo_at = {b: float(m.split()[1]) for b in marks for m in marks[b] if m.startswith("tempo ")}
    ramp_at = {b for b in marks for m in marks[b] if m.startswith(("rit", "accel"))}
    times, now, cur, ramp = [], 0.0, BPM, None
    for k, b in enumerate(order):
        if b in tempo_at:
            cur, ramp = tempo_at[b], None
        if b in ramp_at:
            goal = next((b2 for b2 in sorted(tempo_at) if b2 > b), None)
            if goal is not None:
                n16 = sum(8 if x == 1 else 16 for x in range(b, goal))
                ramp = [cur, tempo_at[goal], n16, 0]
        for i in range(8 if b == 1 else 16):
            if ramp:
                t0, t1, n, j = ramp
                bpm = t0 + (t1 - t0) * (j + 0.5) / n
                ramp[3] += 1
            else:
                bpm = cur
            times.append(now)
            now += 60 / bpm / 4
    times.append(now)

    def sec(x):
        x = float(x)
        i = min(int(x), len(times) - 2)
        return LEAD + times[i] + (times[i + 1] - times[i]) * (x - i)
    return sec


def velocities(evs):
    """the dynamic in force at each note, hairpins ramped to the next mark"""
    for part, lst in evs.items():
        cur = DYN["mf"]
        marks = [e for e in lst if "dynmark" in e]
        for i, e in enumerate(lst):
            if "dynmark" in e:
                d = e["dynmark"]
                if d in DYN:
                    cur = DYN[d]
                elif d in ("<", ">"):
                    nxt = next((m for m in marks if m["t"] > e["t"] and m["dynmark"] in DYN), None)
                    goal = DYN[nxt["dynmark"]] if nxt and nxt["t"] - e["t"] <= 48 else cur + (14 if d == "<" else -14)
                    span = (nxt["t"] - e["t"]) if nxt and nxt["t"] - e["t"] <= 48 else 32
                    e["ramp"] = (e["t"], span, cur, goal)
                continue
            e["vel"] = cur
        ramps = [e["ramp"] for e in lst if "ramp" in e]
        for e in lst:
            if "vel" not in e:
                continue
            for t0, span, a, g in ramps:
                if t0 <= e["t"] < t0 + span:
                    e["vel"] = a + (g - a) * float((e["t"] - t0) / span)
            arts = e.get("arts", "")
            e["vel"] += 10 if ">" in arts else 14 if "^" in arts else 0
    return evs


# ---------------------------------------------------------------- jobs
def job_of(part, n, dur_s):
    """(job name, engine spec) for one note"""
    short = "'" in n["arts"] or dur_s < SHORT_S
    if part in STRINGS:
        if n["pizz"]:
            return f"{part}_pizz", dict(engine="bbc", preset=PIZZ[part])
        if "*" in n["arts"]:
            return f"{part}_trem", dict(engine="bbc", preset=TREM[part])
        return (f"{part}_stacc", dict(engine="bbc", preset=STRINGS[part] + "_stacc")) if short else \
               (part, dict(engine="bbc", preset=STRINGS[part]))
    if part in WOODWIND or part in BRASS:
        pr = {**WOODWIND, **BRASS}[part]
        return (f"{part}_stacc", dict(engine="bbc", preset=pr + "_stacc")) if short else (part, dict(engine="bbc", preset=pr))
    if part == "timp":
        return "timp", dict(engine="bbc", preset="bbc_timpani")
    if part == "bass":
        return "bass", dict(engine="bbc", preset="bbc_bass_pizz")
    if part in ("pno_r", "pno_l"):
        return "piano", dict(engine="sfizz", sfz="libraries/Salamander/SalamanderGrandPiano-aligned.sfz", prog=0)
    if part == "gtr":
        return "guitar", dict(engine="sfizz", prog=24,
                              sfz="libraries/MF_ConcertGuitar/pkg/mf-natural-concert-guitar-ogg/mf-natural-concert-guitar-ogg.sfz")
    if part == "acc":
        return "accordion", dict(engine="sf2", bank=0, prog=21)
    if part == "revcym":
        return "revcym", dict(engine="sf2", bank=0, prog=119)
    return {"dset": "drums", "td": "tenordrums", "tamb": "tambourine", "clap": "claps"}[part], \
        dict(engine="sf2", bank=0, prog=0, drums=True)


def build():
    bars, marks, texts = read()
    nbars = max(bars)
    order = form(marks, nbars)
    sec = tempo_map(marks, order)
    evs = velocities(events(bars, marks, texts, order))
    rnd = random.Random(121)
    jobs: dict[str, dict] = {}
    for part, lst in evs.items():
        for n in lst:
            if "vel" not in n or not n["pitches"]:
                continue
            on, off = sec(n["t"]), sec(n["t"] + n["len"])
            dur = off - on
            name, spec = job_of(part, n, dur)
            j = jobs.setdefault(name, dict(spec=spec, notes=[]))
            v = n["vel"]
            if "'" in n["arts"]:
                off = on + min(dur * 0.5, 0.18)
            elif spec.get("drums") or part in ("timp", "revcym"):
                off = on + max(dur, 0.1)
            else:
                off = on + dur * (0.97 if dur > 0.3 else 0.9)
            on += rnd.gauss(0, 0.003)
            if n.get("grace"):
                for p in n["grace"]:
                    j["notes"].append([on - 0.055, 0.05, p, v - 8])
            if part == "timp" and "*" in n["arts"]:          # a roll: 32nds
                t = on
                while t < off - 0.02:
                    for p in n["pitches"]:
                        j["notes"].append([t, 0.06, p, v - 14 + rnd.gauss(0, 3)])
                    t += 60 / BPM / 8
                continue
            for i, p in enumerate(n["pitches"]):
                s = on + (0.010 * i if part == "gtr" else 0.0)
                j["notes"].append([s, max(0.03, off - s), p, v + (rnd.gauss(0, 2) if not spec.get("drums") else 0)])
    end = max(sec(bar_start(order, len(order))), max(n[0] + n[1] for j in jobs.values() for n in j["notes"]))
    return jobs, order, end


def write_job(path, name, spec, notes):
    ch = 9 if spec.get("drums") else 0
    ev = [(0.0, mido.Message("control_change", channel=ch, control=7, value=127)),
          (0.0, mido.Message("control_change", channel=ch, control=11, value=127))]
    if spec["engine"] == "sf2":
        ev = [(0.0, mido.Message("control_change", channel=ch, control=0, value=0)),
              (0.0, mido.Message("program_change", channel=ch, program=spec["prog"]))] + ev
    notes = sorted(notes)
    lastp = {}
    for n in notes:                             # a repeated pitch: the earlier note ends first
        if n[2] in lastp and lastp[n[2]][0] + lastp[n[2]][1] > n[0] - 0.004:
            lastp[n[2]][1] = max(0.02, n[0] - lastp[n[2]][0] - 0.004)
        lastp[n[2]] = n
    for on, ln, p, v in notes:
        v = int(max(1, min(127, round(v))))
        ev += [(max(0.0, on), mido.Message("note_on", channel=ch, note=p, velocity=v)),
               (max(0.0, on) + ln, mido.Message("note_off", channel=ch, note=p, velocity=0))]
    tr = mido.MidiTrack([mido.MetaMessage("set_tempo", tempo=500000, time=0),
                         mido.MetaMessage("track_name", name=name, time=0)])
    now = 0
    for t, msg in sorted(ev, key=lambda e: (e[0], e[1].type == "note_on")):
        tick = int(round(t / SEC_PER_BEAT * TPQ))
        tr.append(msg.copy(time=tick - now))
        now = tick
    m = mido.MidiFile(ticks_per_beat=TPQ)
    m.tracks.append(tr)
    m.save(path)


def main():
    jobs, order, end = build()
    OUT.mkdir(parents=True, exist_ok=True)
    for f in OUT.glob("*.mid"):
        f.unlink()
    spec_out = []
    for name in sorted(jobs):
        j = jobs[name]
        write_job(OUT / f"{name}.mid", name, j["spec"], j["notes"])
        job = dict(name=name, engine=j["spec"]["engine"], midi=f"midi/arr/{name}.mid", stem=name,
                   end=round(max(n[0] + n[1] for n in j["notes"]), 3), notes=len(j["notes"]))
        if j["spec"]["engine"] == "sf2":
            job.update(sf2=SF2, bank=j["spec"]["bank"], prog=j["spec"]["prog"])
        for k in ("sfz", "preset"):
            if k in j["spec"]:
                job[k] = j["spec"][k]
        spec_out.append(job)
        print(f"  {name:14s} {job['engine']:6s} {job['notes']:5d} notes")
    stop = end + 3.0                             # the last chord's ring and the room
    (OUT / "jobs.json").write_text(json.dumps(dict(bpm=BPM, lead_s=LEAD, bar_s=round(240 / BPM, 6), orch=True,
                                                   fade=[round(stop - 0.3, 3), round(stop, 3)], jobs=spec_out), indent=1))
    print(f"{len(order)} bars played ({order[0]}..{order[-1]}), ends {end:.1f} s ({int(end // 60)}:{end % 60:04.1f})")


if __name__ == "__main__":
    main()
