#!/usr/bin/env python3
"""
score.py -- read the Sonatine's MusicXML (source/tpc/, the Tonal Piano Corpus's Finale export of
the 1905 Durand edition) into plain lists.

    s = load(mvt)      mvt 1..3
    s.bars             [Bar(num, start, length, beats, beat_type)]      quarters from the movement's start
    s.notes            [Note], ties joined; grace notes carry grace = (index, count) before their main note
    s.dynamics / s.wedges / s.fermatas

The corrections in FIXES (found by comparing with the first edition and, for the first movement, with
two other encodings: see docs/score_check.md) are applied here, so everything downstream reads the
corrected text.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from fractions import Fraction as F

from _paths import ROOT

STEP = dict(C=0, D=2, E=4, F=5, G=7, A=9, B=11)
NAMES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]


def name(p: int) -> str:
    return f"{NAMES[p % 12]}{p // 12 - 1}"


@dataclass
class Bar:
    num: int
    start: F
    length: F
    beats: int
    beat_type: int


@dataclass
class Note:
    on: F                       # quarters from the movement's start
    dur: F                      # sounding length as written (ties joined)
    pitch: int
    bar: int
    staff: int
    voice: str
    marks: set = field(default_factory=set)     # accent staccato tenuto arpeggiate fermata slur_start slur_stop
    grace: tuple | None = None                  # (index, count) in its group
    stem: str = ""
    head: F = F(0)              # written length of the first notehead (before ties)
    id: int = 0

    @property
    def off(self):
        return self.on + self.dur


@dataclass
class Score:
    mvt: int
    bars: list
    notes: list
    dynamics: list              # (quarter, staff, mark)
    wedges: list                # (start, end, staff, "crescendo" | "diminuendo")
    length: F

    def bar(self, num) -> Bar:
        return self.bars[num - 1]


def load(mvt: int, fixes: bool = True) -> Score:
    root = ET.parse(ROOT / "source" / "tpc" / f"Sonatine{mvt}.xml").getroot()
    bars, notes, dyn, wedges = [], [], [], []
    pos = F(0)
    div, beats, bt = 1, 4, 4
    open_ties, open_wedges, pending_grace = {}, {}, []
    for m in root.find("part").findall("measure"):
        num = int(m.get("number"))
        t, end, last_on = F(0), F(0), F(0)
        for e in m:
            if e.tag == "attributes":
                if e.find("divisions") is not None:
                    div = int(e.findtext("divisions"))
                if e.find("time") is not None:
                    beats, bt = int(e.find("time").findtext("beats")), int(e.find("time").findtext("beat-type"))
            elif e.tag == "backup":
                t -= F(int(e.findtext("duration")), div)
            elif e.tag == "forward":
                t += F(int(e.findtext("duration")), div)
                end = max(end, t)
            elif e.tag == "direction":
                st = int(e.findtext("staff") or 1)
                off = F(int(e.findtext("offset") or 0), div)
                at = pos + t + off
                for d in e.iter("dynamics"):
                    dyn.append((at, st, "".join(x.tag for x in d)))
                for w in e.iter("wedge"):
                    key = (w.get("number", "1"), st)
                    if w.get("type") == "stop":
                        if key in open_wedges:
                            a, kind = open_wedges.pop(key)
                            wedges.append((a, at, st, kind))
                    else:
                        open_wedges[key] = (at, w.get("type"))
            elif e.tag == "note":
                grace = e.find("grace") is not None
                chord = e.find("chord") is not None
                d = F(0) if grace else F(int(e.findtext("duration")), div)
                on = last_on if chord else t
                staff, voice = int(e.findtext("staff") or 1), e.findtext("voice") or "1"
                if e.find("rest") is None and e.find("pitch") is not None:
                    p = e.find("pitch")
                    pitch = 12 * (int(p.findtext("octave")) + 1) + STEP[p.findtext("step")] + int(float(p.findtext("alter") or 0))
                    marks = set()
                    for n in e.findall("notations"):
                        for a in n.findall("articulations"):
                            marks |= {x.tag for x in a}
                        if n.find("arpeggiate") is not None:
                            marks.add("arpeggiate")
                        if n.find("fermata") is not None:
                            marks.add("fermata")
                        for s in n.findall("slur"):
                            marks.add("slur_" + s.get("type"))
                    ties = {x.get("type") for x in e.findall("tie")}
                    note = Note(pos + on, d, pitch, num, staff, voice, marks, None, e.findtext("stem") or "", d)
                    if grace:
                        note.dur = {"16th": F(1, 4), "eighth": F(1, 2), "32nd": F(1, 8)}.get(e.findtext("type"), F(1, 4))
                        note.head = note.dur
                        note.grace = (0, 0)
                        if chord:
                            note.grace = "chord"
                        pending_grace.append(note)
                        notes.append(note)
                    else:
                        k = (pitch, staff)
                        prev = open_ties.pop(k, None) if "stop" in ties else None
                        if prev is not None and prev.off == note.on:
                            prev.dur += d
                            prev.marks |= {x for x in marks if x in ("fermata", "slur_stop")}
                            note = prev
                        else:
                            if "stop" in ties:
                                note.marks.add("orphan_tie")
                            notes.append(note)
                        if "start" in ties:
                            open_ties[k] = note
                if not grace and pending_grace and not chord:
                    # number the grace group (chord members share an index)
                    i = -1
                    for g in pending_grace:
                        if g.grace != "chord":
                            i += 1
                        g.grace = (i, 0)
                    for g in pending_grace:
                        g.grace = (g.grace[0], i + 1)
                    pending_grace = []
                if not grace and not chord:
                    last_on = t
                    t += d
                    end = max(end, t)
                elif grace and not chord:
                    last_on = t
        length = F(beats * 4, bt)
        if end != length:
            print(f"mvt {mvt} bar {num}: music lasts {end} quarters, the bar {length}")
        bars.append(Bar(num, pos, length, beats, bt))
        pos += length
    s = Score(mvt, bars, notes, dyn, wedges, pos)
    if fixes:
        try:
            from score_fixes import apply
        except ImportError:
            apply = None
        if apply:
            apply(s)
    s.notes.sort(key=lambda n: (n.on, n.grace is None, n.grace[0] if n.grace else 0, n.staff, n.pitch))
    for i, n in enumerate(s.notes):
        n.id = i
    return s


if __name__ == "__main__":
    for i in (1, 2, 3):
        s = load(i)
        print(f"mvt {i}: {len(s.bars)} bars, {len(s.notes)} notes, {float(s.length):g} quarters, "
              f"range {name(min(n.pitch for n in s.notes))}..{name(max(n.pitch for n in s.notes))}, "
              f"orphan ties {[(n.bar, name(n.pitch)) for n in s.notes if 'orphan_tie' in n.marks]}, "
              f"graces {[(n.bar, name(n.pitch), n.grace) for n in s.notes if n.grace]}")
