#!/usr/bin/env python3
"""
score_fixes.py -- where the MusicXML (source/tpc/) differs from the first edition (Durand 1905,
D. & F. 6624), as read from the scans. docs/score_check.md says how each was found.

    FIXES   bar = measure number in the XML, beat = quarters from the bar line
            from -> to     a wrong pitch (both noteheads of a unison pair)
            to = None      not struck: tied from the same pitch before it (a grace note or a main note)
            from = None    a missing note, with staff and dur
    RESTRUCK  for check.py: score.py already strikes these again
    HOLDS   notes that sound longer than the XML says (the edition writes a longer value)
"""
from fractions import Fraction as F

STEP = dict(C=0, D=2, E=4, F=5, G=7, A=9, B=11)


def pitch(s):
    alt = s.count("#") - s[1:].count("b")
    return 12 * (int(s[-1]) + 1) + STEP[s[0]] + alt


# a plain literal: check.py reads it without running this file
FIXES = [
    # I
    {"mvt": 1, "bar": 5, "beat": "3/8", "from": "E4", "to": "F#4", "why": "inner tremolo note"},
    {"mvt": 1, "bar": 30, "beat": "3/8", "from": "E4", "to": "F#4", "why": "the same bar in the repeat"},
    {"mvt": 1, "bar": 27, "beat": 0, "from": "G#3", "to": None, "why": "tied from bar 26"},
    {"mvt": 1, "bar": 57, "beat": 1, "from": "F#4", "to": None, "why": "tied from the first beat"},
    {"mvt": 1, "bar": 59, "beat": 1, "from": "F#6", "to": None, "why": "tied from the first beat"},
    {"mvt": 1, "bar": 61, "beat": 1, "from": "F#6", "to": None, "why": "tied from the first beat"},
    {"mvt": 1, "bar": 62, "beat": "3/2", "from": "B4", "to": "Bb4", "why": "flat missing"},
    {"mvt": 1, "bar": 63, "beat": 0, "from": "B4", "to": "B5", "why": "inner voice is under the 8va line"},
    {"mvt": 1, "bar": 63, "beat": "1/2", "from": "A4", "to": "A5", "why": "inner voice is under the 8va line"},
    {"mvt": 1, "bar": 104, "beat": 0, "from": "A#3", "to": "B3", "why": "as in bar 23"},
    {"mvt": 1, "bar": 109, "beat": 0, "from": "A#5", "to": "A#4", "why": "chord an octave too high"},
    {"mvt": 1, "bar": 109, "beat": 0, "from": "C#6", "to": "C#5", "why": "chord an octave too high"},
    {"mvt": 1, "bar": 109, "beat": 0, "from": "G#6", "to": "G#5", "why": "chord an octave too high"},
    # II
    {"mvt": 2, "bar": 6, "beat": 1, "from": "Gb4", "to": "G4", "why": "natural missing"},
    {"mvt": 2, "bar": 13, "beat": 0, "from": "F6", "to": None, "why": "tied from the grace note"},
    {"mvt": 2, "bar": 55, "beat": 0, "from": "Db6", "to": None, "why": "tied from bar 54"},
    {"mvt": 2, "bar": 61, "beat": "3/4", "from": "Cb5", "to": "C5", "why": "natural missing"},
    {"mvt": 2, "bar": 62, "beat": 0, "from": "F4", "to": None, "why": "tied from bar 61"},
    {"mvt": 2, "bar": 81, "beat": 0, "from": "Db2", "to": None, "why": "tied from the grace note"},
    {"mvt": 2, "bar": 81, "beat": 0, "from": "Ab2", "to": None, "why": "tied from the grace note"},
    # III
    {"mvt": 3, "bar": 40, "beat": 4, "from": "G#4", "to": "G4", "why": "natural missing"},
    {"mvt": 3, "bar": 42, "beat": 0, "from": "G#4", "to": "B2", "why": "chord read in the treble clef"},
    {"mvt": 3, "bar": 42, "beat": 0, "from": "D5", "to": "F#3", "why": "chord read in the treble clef"},
    {"mvt": 3, "bar": 45, "beat": "19/4", "from": "A4", "to": "A#4", "why": "sharp missing"},
    {"mvt": 3, "bar": 53, "beat": 0, "from": "G#7", "to": "G#6", "why": "melody is not under the 8va line"},
    {"mvt": 3, "bar": 53, "beat": 1, "from": "E7", "to": None, "why": "melody is not under the 8va line (E6 is there already)"},
    {"mvt": 3, "bar": 53, "beat": "11/6", "from": "A6", "to": "G#6", "why": "last note of the sextuplet, as in the first one"},
    {"mvt": 3, "bar": 55, "beat": 2, "from": None, "to": "A3", "why": "missing from the left-hand chord", "staff": 2, "dur": 1},
    {"mvt": 3, "bar": 60, "beat": 0, "from": "A1", "to": "A0", "why": "8a bassa"},
    {"mvt": 3, "bar": 72, "beat": 0, "from": "A6", "to": None, "why": "melody is not under the 8va line (A5 is there already)"},
    {"mvt": 3, "bar": 72, "beat": 1, "from": "G6", "to": None, "why": "melody is not under the 8va line (G5 is there already)"},
    {"mvt": 3, "bar": 72, "beat": 2, "from": "E6", "to": None, "why": "melody is not under the 8va line (E5 is there already)"},
    {"mvt": 3, "bar": 73, "beat": 2, "from": "A5", "to": None, "why": "melody is not under the 8va line (A4 is there already)"},
    {"mvt": 3, "bar": 73, "beat": 2, "from": "A4", "to": "A#4", "why": "sharp of the chord still holds"},
    {"mvt": 3, "bar": 73, "beat": 0, "from": "D#6", "to": None, "why": "melody is not under the 8va line (D#5 is there already)"},
    {"mvt": 3, "bar": 73, "beat": 1, "from": "C#6", "to": None, "why": "melody is not under the 8va line (C#5 is there already)"},
    {"mvt": 3, "bar": 140, "beat": 0, "from": "A5", "to": "C#6", "why": "first note of the theme"},
    {"mvt": 3, "bar": 143, "beat": 4, "from": "E#4", "to": "E4", "why": "as in bars 144-145"},
    {"mvt": 3, "bar": 146, "beat": "17/4", "from": "Db4", "to": "F4", "why": "as in bar 148"},
    {"mvt": 3, "bar": 146, "beat": "9/2", "from": "Eb4", "to": "G4", "why": "as in bar 148"},
    {"mvt": 3, "bar": 146, "beat": "19/4", "from": "G4", "to": "Bb4", "why": "as in bar 148"},
    {"mvt": 3, "bar": 156, "beat": 0, "from": "E#7", "to": "E#6", "why": "melody is not under the 8va line"},
    {"mvt": 3, "bar": 156, "beat": 1, "from": "C#7", "to": None, "why": "melody is not under the 8va line (C#6 is there already)"},
    {"mvt": 3, "bar": 156, "beat": "11/6", "from": "F#6", "to": "E#6", "why": "last note of the sextuplet, as in the first one"},
    {"mvt": 3, "bar": 157, "beat": 3, "from": "E#4", "to": "E4", "why": "natural still holds"},
    {"mvt": 3, "bar": 160, "beat": "7/3", "from": "E#3", "to": "F#3", "why": "as in bars 159 and 161"},
    {"mvt": 3, "bar": 162, "beat": "7/3", "from": "E#4", "to": "E4", "why": "natural missing"},
    {"mvt": 3, "bar": 172, "beat": 0, "from": "A#5", "to": None, "why": "tied from the last grace note (the other five are struck again)"},
]

# struck again although the XML has a tie stop there (only the A#5 is tied from the grace notes)
RESTRUCK = [(3, 172, 0, "A#4"), (3, 172, 0, "C#5"), (3, 172, 0, "F#5")]

HOLDS = [
    (3, 33, 0, "B3", 3),
]


def apply(s):
    byon = {}
    for n in s.notes:
        byon.setdefault((n.bar, n.on - s.bars[n.bar - 1].start), []).append(n)
    for f in FIXES:
        if f["mvt"] != s.mvt:
            continue
        beat = F(f["beat"])
        here = byon.get((f["bar"], beat), [])
        if f["from"] is None:
            like = next(n for n in here if n.staff == f["staff"])
            new = type(like)(like.on, F(f["dur"]), pitch(f["to"]), f["bar"], f["staff"], like.voice, set(),
                             None, like.stem, F(f["dur"]))
            s.notes.append(new)
            continue
        hit = [n for n in here if n.pitch == pitch(f["from"]) and n.grace is None]
        assert hit, f"fix does not match the score: {f}"
        if f["to"] is None:
            for h in hit:
                old = [n for n in s.notes if n.pitch == h.pitch and n is not h and
                       (n.off == h.on or (n.grace and n.on == h.on))]
                if old:
                    q = old[-1]
                    if q.grace:
                        q.held = h.dur                      # the grace note goes on into the main note
                    else:
                        q.dur += h.dur
                s.notes.remove(h)
        else:
            for h in hit:
                h.pitch = pitch(f["to"])
    for m, bar, beat, p, dur in HOLDS:
        if m == s.mvt:
            for n in byon[(bar, F(beat))]:
                if n.pitch == pitch(p):
                    n.dur = max(n.dur, dur)
