#!/usr/bin/env python3
"""
build.py -- a mockup of the Super Smash Bros. arrangement of "Route 10" (Pokémon
Black / White; arranged by Midiplex for Smash 4 / Ultimate), the "Latin" (tango)
version: the game's notes from the fan MIDI (source/vgmusic, local) laid out in
the Smash version's form and tempo, measured from its audio (analysis/REPORT.md).

What the analysis found, and what this file does with it:
  * tempo: one 8th = 101.889 s / 720 = 141.51 ms, i.e. 212 bpm; a bar is the
    original's bar (1.132 s), so the original's notes play as written, 1.51x faster
  * the form (bars): light intro 4, then a 90-bar loop played twice, then the
    loop's first 15 bars fading out:
        intro 4 | A 16 | B 16 | C pedal 8 | A 16 | B 16 (last 4 reharmonised) |
        Cb-Db 2 | Eb pedal 8 | intro 4
  * the melody, the counter-melody (the original's strings), the bass and the
    guitar's chords are the original's; the C / Eb pedal sections, the
    reharmonised end of the second B (Fm Bb Ab Db, Cb Db -> Eb) and their lines
    are read from the Smash audio
  * the band (SmashWiki): accordion, violin, piano, nylon guitar, double bass
    (pizz.), and light percussion (claps in the intros, as the original)

Writes midi/jobs/<part>.mid, midi/jobs.json and midi/arrangement.mid.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import mido

from _paths import ROOT

MIDI = ROOT / "midi"
SRC = ROOT / "source" / "vgmusic" / "PBW-Route-10.mid"
SF2 = "libraries/GeneralUser_GS/GeneralUser-GS.sf2"
TPQ = 960
SEC_PER_BEAT = 0.5                 # job MIDIs at 120 bpm
UNIT = 101.8890 / 720              # one 8th of the Smash version (its loop = 720 8ths)
BAR = 8 * UNIT
LEAD = 0.306 - 0.035               # the reference's first downbeat, less the 35 ms the mockup's
                                   # onsets were measured late against it (v3, check)
BPM = 60 / (2 * UNIT)
FADE_S = (208.5, 224.8)            # the reference fades from about 3:28 to its end
DYN = dict(pp=38, p=52, mp=66, mf=80, f=94, ff=108)

PARTS = {
    # a real bandoneon (a 1930 ELA, sampled by Jörg Bleymehl; free for any music; libraries/Bellows, local)
    "accordion": dict(engine="sf2", sf2="libraries/Bellows/download/Bandoneon_V2.5.sf2", bank=0, prog=23),
    "violins": dict(engine="bbc", preset="bbc_violin1", prog=40),              # BBC SO Discover strings
    "violins_spicc": dict(engine="bbc", preset="bbc_violin1_stacc", prog=40),
    "violas": dict(engine="bbc", preset="bbc_viola", prog=41),
    "celli": dict(engine="bbc", preset="bbc_cello", prog=42),
    "piano": dict(engine="sfizz", sfz="libraries/Salamander/SalamanderGrandPiano-aligned.sfz", prog=0),
    "guitar": dict(engine="sfizz", prog=24,                                                    # MF Natural Concert Guitar
                   sfz="libraries/MF_ConcertGuitar/pkg/mf-natural-concert-guitar-ogg/mf-natural-concert-guitar-ogg.sfz"),
    "bass": dict(engine="bbc", preset="bbc_bass_pizz", prog=45),
    "bass_arco": dict(engine="bbc", preset="bbc_bass", prog=43),
    "claps": dict(engine="sf2", bank=0, prog=0, drums=True),
    "shaker": dict(engine="sfizz", sfz="libraries/VSCO_custom/vsco_shaker.sfz", prog=0),     # a real shaker (VSCO, CC0)
}
# --orch: the same tango with an orchestra around it (after the Pokémon Masters EX version:
# the strings' counter-line an octave down on cellos and violas in B, the piccolo's thirds
# an octave down on flutes; plus string marcato, horns, harp, trombones, timpani)
ORCH_PARTS = {
    "violins2_spicc": dict(engine="bbc", preset="bbc_violin2_stacc", prog=48),
    "violas_spicc": dict(engine="bbc", preset="bbc_viola_stacc", prog=48),
    "flute": dict(engine="bbc", preset="bbc_flute", prog=73),
    "clarinet": dict(engine="bbc", preset="bbc_clarinet", prog=71),
    "horns": dict(engine="bbc", preset="bbc_horn", prog=60),
    "trombones": dict(engine="bbc", preset="bbc_trombone", prog=57),
    "basstrombone": dict(engine="bbc", preset="bbc_basstrombone", prog=57),
    "harp": dict(engine="bbc", preset="bbc_harp", prog=46),
    "timpani": dict(engine="bbc", preset="bbc_timpani", prog=47),
}
ORCH = False
BASS_LOW = 28                       # the basses' lowest string, E1
GUITAR_RANGE = (40, 79)             # the MF guitar's notes, E2-G5 (above: harmonics and noises)
STRUM_S = 0.011                     # a chord's notes, low to high
SPICC_MAX_S = 0.17                  # the violin line: shorter notes spiccato, longer ones long bows


def read_src() -> dict[str, list]:
    """track name -> [(start, length, pitch, velocity)] in the original's 16ths"""
    m = mido.MidiFile(SRC)
    q = m.ticks_per_beat / 4
    out = {}
    for tr in m.tracks:
        t, on, ns = 0, {}, []
        for x in tr:
            t += x.time
            if x.type == "note_on" and x.velocity > 0:
                on[x.note] = (t, x.velocity)
            elif x.type in ("note_off", "note_on") and x.note in on:
                s, v = on.pop(x.note)
                ns.append((s / q, (t - s) / q, x.note, v))
        out[tr.name] = sorted(ns)
    return out


def score_src() -> dict[str, list]:
    """the same tracks from the purchased transcription (source/score_b, local; build_orig.py
    reads it), laid out as the fan MIDI is: the 40 bars, then bars 5-40 again (76 bars).
    The tune (accordion) and the flutes' thirds as written, grace notes a short note before;
    "Strings - High" the second strings' line an octave up (where the fan MIDI has it, and the
    Smash violin plays it), "Strings - Low" the intro's chords, then that line as written;
    the guitar's three-note chords in the score's strum, the bass, the claps"""
    import build_orig
    sc = build_orig.read_score()
    order = list(range(1, 41)) + list(range(5, 41))
    out = {k: [] for k in ("Harmonica", "Piccolo", "Strings - High", "Strings - Low", "Nylon Guitar", "Bass", "Claps")}
    last = {}
    for k, b in enumerate(order):
        t0 = 16 * k
        for part, notes in sc[b].items():
            if part == "s1":
                targets = [("Strings - Low", 0)] if b <= 4 else []
            else:
                targets = dict(acc=[("Harmonica", 0)], fl=[("Piccolo", 0)], gtr=[("Nylon Guitar", 0)], bs=[("Bass", 0)],
                               s2=[("Strings - High", 12)] + ([("Strings - Low", 0)] if b > 4 else []))[part]
            for name, tr in targets:
                added = []
                for o, ln, pitch, grace in notes:
                    if pitch == "tie":
                        for n in last.get(name, []):
                            n[1] += ln
                        continue
                    v = 100
                    if part == "gtr":
                        v += 3 * {0: 8, 6: 4, 10: 2, 2: -6, 3: -6}.get(o, 0)
                    if grace is not None:
                        out[name].append([t0 + o - 0.4, 0.4, grace + tr, v - 10])
                    n = [t0 + o, ln, pitch + tr, v]
                    out[name].append(n)
                    added.append((o, n))
                if added:
                    mo = max(o for o, _ in added)
                    last[name] = [n for o, n in added if o == mo]
        if b <= 4 or b >= 37:
            out["Claps"] += [[t0 + o, 1, 39, 100] for o in (0, 6, 10, 14)]
    return {k: sorted(tuple(n) for n in v) for k, v in out.items()}


# where the three sources of the original's bass disagree, the one the Smash recording plays
# (its bass register's chroma at all four of the bar's plays, analysis: a source wins where it
# beats the orchestral score by 0.2 or more): orig bar -> {16th: source}; elsewhere the score
SMASH_BASS = {7: {6: "B", 8: "B", 12: "B"}, 8: {12: "B"}, 10: {6: "B", 10: "B"}, 11: {12: "B", 14: "B"},
              15: {6: "B", 8: "B", 12: "B"}, 16: {12: "B"}, 18: {6: "B", 10: "B"}, 19: {12: "B", 14: "B"},
              23: {6: "B", 8: "B", 10: "B", 12: "B", 14: "B"}, 25: {14: "B"}, 27: {12: "B"},
              31: {12: "B", 14: "B"}, 35: {12: "B"}}
# the strings' counter-line: the transcription's, but in these bars the fan MIDI's F-Ab-Eb (the
# orchestral score's violas have it too), which the Smash violin plays (Ab 1.00 vs F 0.17-0.46)
COUNTER_FAN = (20, 24, 28, 32)
# bars where the orchestral score's guitar changes the original's chord (Ab -> Fm in 23 and 31,
# Bb -> Gm in 33, Gm -> Eb in 35); the Smash recording keeps the original's (its middle register
# follows v7 there 0.04-0.10 better): the transcription's chords, on six strings
GUITAR_B = (23, 31, 33, 35)


def score_a_src() -> dict[str, list]:
    """the original's tracks from the purchased orchestral score ("Unova Route 10", arr. Gabe
    Nunag; build_arr.py reads it): its bars 2-41 follow the original's 40 bars (its bar 1 is a
    pickup), laid out as the fan MIDI is (76 bars; its bar 41 runs on into its own bridge, so the
    original's last bar, the upbeat into A, is its bar 5 again). From it: the tune with its
    chromatic grace notes (F#-G, C#-D, A-Bb), the flutes' thirds, the guitar's six-string
    chords (its TAB, capo 3), the bass (its TAB) where the Smash recording agrees (SMASH_BASS),
    the claps. From the transcription: the intro's chords and guitar (the score's intro is its
    own), the counter-line (COUNTER_FAN from the fan MIDI)."""
    import build_arr
    bars, marks, texts = build_arr.read()
    order = list(range(2, 41)) + [5] + list(range(6, 41)) + [5]
    evs = build_arr.events(bars, marks, texts, order)
    names = dict(acc="Harmonica", fl="Piccolo", gtr="Nylon Guitar", bass="Bass", clap="Claps")
    out = {v: [] for v in names.values()}
    for part, track in names.items():
        for n in evs.get(part, []):
            if "pitches" not in n:
                continue
            t, ln = float(n["t"]), float(n["len"])
            v = 100
            if part == "gtr":
                v += 3 * {0: 8, 6: 4, 10: 2, 2: -6, 3: -10}.get(round(t) % 16, 0)
            for g in n.get("grace", []):
                out[track].append((t - 0.4, 0.4, g, v - 10))
            for p in n["pitches"]:
                out[track].append((t, ln, p, v))
    B, F = score_src(), read_src()
    orig = lambda k: k if k < 40 else k - 36                 # layout bar -> the original's bar
    in_bars = lambda notes, ks: [n for n in notes if any(16 * k <= n[0] < 16 * k + 16 for k in ks)]
    intro = [k for k in range(76) if orig(k) < 4]
    out["Nylon Guitar"] = [n for n in out["Nylon Guitar"] if n not in in_bars(out["Nylon Guitar"], intro)] \
        + in_bars(B["Nylon Guitar"], intro)
    out["Strings - Low"] = list(B["Strings - Low"])
    fan = [k for k in range(76) if orig(k) in COUNTER_FAN]
    out["Strings - High"] = [n for n in B["Strings - High"] if n not in in_bars(B["Strings - High"], fan)] \
        + in_bars(F["Strings - High"], fan)
    # the bass: per 8th, the source the Smash recording plays
    src = dict(A=out["Bass"], B=B["Bass"], F=F["Bass"])
    bass = []
    for k in range(76):
        dec = SMASH_BASS.get(orig(k), {})
        if not dec:
            bass += in_bars(src["A"], [k])
            continue
        cur = None
        for slot in range(0, 16, 2):
            t0 = 16 * k + slot
            notes = src[dec.get(slot, "A")]
            starts = [n for n in notes if t0 <= n[0] < t0 + 2]
            if starts:
                for n in sorted(starts):
                    cur = [n[0], min(n[1], t0 + 2 - n[0]) if n[0] + n[1] > t0 + 2 else n[1], n[2], n[3]]
                    cur.append(n[0] + n[1])                  # the source note's own end
                    bass.append(cur)
                continue
            held = next((n for n in notes if n[0] < t0 < n[0] + n[1]), None)
            if held is None:
                cur = None
            elif cur is not None and cur[2] == held[2] and cur[0] + cur[1] >= t0 - 1e-6:
                cur[1] = min(t0 + 2, held[0] + held[1]) - cur[0]
            else:
                cur = [t0, min(2, held[0] + held[1] - t0), held[2], held[3], held[0] + held[1]]
                bass.append(cur)
        for n in bass:
            if 16 * k <= n[0] < 16 * k + 16 and len(n) == 5:
                n[1] = max(n[1], min(n[4], 16 * k + 16) - n[0]) if n is bass[-1] else n[1]
    out["Bass"] = [tuple(n[:4]) for n in bass]
    gb = [k for k in range(76) if orig(k) in GUITAR_B]
    gtr = [n for n in out["Nylon Guitar"] if n not in in_bars(out["Nylon Guitar"], gb)]
    for k in gb:
        root = min((n for n in out["Bass"] if n[0] >= 16 * k), key=lambda n: n[0])[2]
        by_t = {}
        for n in in_bars(B["Nylon Guitar"], [k]):
            by_t.setdefault(n[0], []).append(n)
        for t, ns in by_t.items():
            ch = sorted(n[2] for n in ns)
            for q in sorted({40 + (root - 40) % 12} | set(ch) | {ch[0] + 12}):
                gtr.append((t, ns[0][1], q, ns[0][3]))
    out["Nylon Guitar"] = gtr
    return {k: sorted(tuple(n) for n in v) for k, v in out.items()}


S = read_src()
song: dict[str, list] = {k: [] for k in list(PARTS) + list(ORCH_PARTS) + ["violin"]}     # part -> [(bar, length in bars, pitch, velocity)]


def add(part, bar, length, pitch, vel):
    song[part].append((bar, length, pitch, int(max(1, min(127, vel)))))


def take(part, track, ob0, ob1, at, dyn, tr=0, pickup=False, cut=None):
    """the original's track, bars ob0..ob1-1, placed at Smash bar `at`; with pickup the
    window starts and ends an 8th early (a phrase's upbeat belongs to the phrase)"""
    lo, hi = ob0 * 16 - (2 if pickup else 0), ob1 * 16 - (2 if pickup else 0)
    for p, d, pitch, v in S[track]:
        if lo <= p < hi:
            b = at + (p - ob0 * 16) / 16
            ln = d / 16
            if cut is not None:
                ln = min(ln, cut - b)
            if ln > 0:
                add(part, b, ln, pitch + tr, dyn + (v - 100) * 0.3)


def chord_at(ob):
    """the original's harmony at its bar ob: (bass root pitch, guitar dyad)"""
    root = next(p for s, d, p, v in S["Bass"] if s >= ob * 16)
    dy = sorted(p for s, d, p, v in S["Nylon Guitar"] if s == ob * 16)
    if not dy:                                     # no guitar on the downbeat: its first dyad in the bar
        t0 = min(s for s, d, p, v in S["Nylon Guitar"] if s >= ob * 16)
        dy = sorted(p for s, d, p, v in S["Nylon Guitar"] if s == t0)
    up = sorted({p for p in dy if p >= 55})        # a six-string chord: its notes from G3 up, the top three
    return root, (up[-3:] if len(up) >= 2 else dy)


def voicing(root, dyad):
    """the guitar's dyad and the root (or the fifth, if the root is in the dyad) under it"""
    pcs = {p % 12 for p in dyad}
    extra = root % 12 if root % 12 not in pcs else (root + 7) % 12
    low = min(dyad)
    e = low - ((low - extra) % 12 or 12)
    if low - e > 9:
        e += 12
    return sorted(set(dyad) | {e})


def piano_comp(at, nbars, chords, dyn, roots=None):
    """tango marcato: a short chord on every beat, the 1st and 3rd heavier; the left hand
    plays the bar's root in octaves (C2-B3) on 1 and 3 (the reference's 125-250 Hz)"""
    for i in range(nbars):
        notes = chords[i]
        for k, acc in ((0, 10), (2, -12), (4, 4), (6, -12)):
            for p in notes:
                add("piano", at + i + k / 8, 0.085, p, dyn + acc)
        if roots is not None:
            r = 36 + (roots[i] - 36) % 12
            for k, acc in ((0, 6), (4, 0)):
                for o in (0, 12):
                    add("piano", at + i + k / 8, 0.2, r + o, dyn + acc - (6 if o else 0))


def shaker(at, nbars, dyn):
    """maracas on every 8th, the 3-3-2 accents (the reference's 8-16 kHz)"""
    for i in range(nbars):
        for k in range(8):
            acc = 10 if k in (0, 3, 6) else 0
            add("shaker", at + i + k / 8, 1 / 16, 70, dyn + acc)


def guitar_pattern(at, nbars, chords, dyn, roots=None):
    """the original guitar's strum (the score): 16ths 0, 2, 3, 4, 6, 10, 12, 14; with roots, the
    chord on six strings as the orchestral score's TAB voices them (the root on a low string,
    the triad, its lowest note an octave up)"""
    on = (0, 2, 3, 4, 6, 10, 12, 14)
    if roots is not None:
        chords = [sorted({40 + (r - 40) % 12} | set(ch) | {ch[0] + 12}) for ch, r in zip(chords, roots)]
    for i in range(nbars):
        for j, k in enumerate(on):
            acc = {0: 8, 6: 4, 10: 2, 2: -6, 3: -6}.get(k, 0)
            ln = ((on + (16,))[j + 1] - k) / 16
            for p in chords[i]:
                add("guitar", at + i + k / 16, ln, p, dyn - 2 + acc)


def bass_pattern(at, nbars, roots, dyn):
    """the original's bass rhythm in 16ths 0 (6), 6 (4), 10, 12, 14: root, fifth, root, third, fifth"""
    for i in range(nbars):
        r, third = roots[i]
        for p16, d16, iv, acc in ((0, 6, 0, 8), (6, 4, 7, 0), (10, 2, 0, -4), (12, 2, third, -4), (14, 2, 7, -6)):
            add("bass", at + i + p16 / 16, d16 / 16, r + iv, dyn + acc)


def strings_marcato(at, nbars, chords, dyn, hits=((0, 6), (2, -8), (4, 2), (6, -8))):
    """the string section's tango marcato: spiccato chords on the beats, the violas the
    chord as voiced, the second violins its upper notes an octave up"""
    for i in range(nbars):
        ch = chords[i]
        for k, acc in hits:
            for p in ch:
                add("violas_spicc", at + i + k / 8, 1 / 8, p, dyn + acc)
            for p in ch[-2:]:
                add("violins2_spicc", at + i + k / 8, 1 / 8, p + 12, dyn + acc - 2)


def horn_pads(at, nbars, dyads, dyn):
    for i in range(nbars):
        for p in dyads[i]:
            add("horns", at + i, 1.0, p, dyn)


def harp_arp(at, nbars, notes8, dyn):
    for i in range(nbars):
        for k, p in enumerate(notes8):
            add("harp", at + i + k / 8, 0.5, p, dyn - (0 if k % 4 == 0 else 6))


def orig_section(at, ob, nbars, dyn, melody, counter, piccolo_to=None, reharm_end=False):
    """a stretch of the original: the tune on `melody`, the strings' line on `counter`,
    the original's guitar and bass, piano comping on the original's chords"""
    n_orig = nbars - (4 if reharm_end else 0)       # the reharmonised end is end_of_b2's
    for name, track, tr in melody:
        take(name, track, ob, ob + n_orig, at, dyn + 8, tr=tr, pickup=True)
    for name, track, tr in counter:
        take(name, track, ob, ob + n_orig, at, dyn - 4, tr=tr, pickup=True)
    if piccolo_to:
        name, b0, b1, tr = piccolo_to
        if ORCH:                                       # the flutes, an octave down (Masters)
            name, tr = "flute", tr - 12
        take(name, "Piccolo", b0, b1, at + (b0 - ob), dyn + 2, tr=tr, pickup=True)
    take("guitar", "Nylon Guitar", ob, ob + n_orig, at, dyn - 6)
    take("bass", "Bass", ob, ob + n_orig, at, dyn + 4)
    if ORCH:
        chords = [voicing(*chord_at(ob + i)) for i in range(n_orig)]
        if dyn >= DYN["f"]:
            # B: the counter-line an octave down on cellos and violas (Masters), horns on the
            # guitar's dyads, the strings' marcato, timpani on the phrase starts
            for name in ("celli", "violas"):
                take(name, "Strings - High", ob, ob + n_orig, at, dyn - 6, tr=-12, pickup=True)
            horn_pads(at, n_orig, [chord_at(ob + i)[1] for i in range(n_orig)], dyn - 16)
            strings_marcato(at, n_orig, chords, dyn - 14)
            for i in range(0, n_orig, 4):
                r = chord_at(ob + i)[0]
                add("timpani", at + i, 0.5, 41 + (r - 41) % 12, dyn - 6)
        else:
            # A: the marcato and the cellos' roots in its second half
            strings_marcato(at + 8, n_orig - 8, chords[8:], dyn - 18)
            for i in range(8, n_orig):
                add("celli", at + i, 1.0, 48 + (chord_at(ob + i)[0] - 48) % 12, dyn - 14)
    elif dyn >= DYN["f"]:
        for i in range(n_orig):
            add("celli", at + i, 1.0, 48 + (chord_at(ob + i)[0] - 48) % 12, dyn - 18)
    piano_comp(at, n_orig, [voicing(*chord_at(ob + i)) for i in range(n_orig)], dyn - 8,
               roots=[chord_at(ob + i)[0] for i in range(n_orig)])
    shaker(at, nbars, dyn - 22)


def end_of_b2(at, dyn):
    """the last 4 bars of the second B, reharmonised: Fm | Bb | Ab | Db (-> Cb Db -> Eb)"""
    F1, Bb1, Ab1, Db2 = 29, 34, 32, 37
    roots = [(F1, 3), (Bb1, 4), (Ab1, 4), (Db2, 4)]
    bass_pattern(at, 4, roots, dyn + 4)
    guitar_pattern(at, 4, [[56, 60, 65], [58, 62, 65], [56, 60, 63], [56, 61, 65]], dyn - 6, roots=[r for r, _ in roots])
    piano_comp(at, 4, [[56, 60, 65], [58, 62, 65], [56, 60, 63], [56, 61, 65]], dyn - 8, roots=[r for r, _ in roots])
    # the tune: the original's bars 68-70, then Db5 held (heard as C#5 in the Smash audio)
    take("accordion", "Harmonica", 68, 71, at, dyn + 8, pickup=True, cut=at + 3)
    add("accordion", at + 3, 1.0, 73, dyn + 8)
    take("violin", "Strings - High", 68, 71, at, dyn - 4, pickup=True)
    add("violin", at + 3, 1.0, 65, dyn - 4)
    if ORCH:
        take("horns", "Harmonica", 68, 71, at, dyn, tr=-12, pickup=True, cut=at + 3)
        add("horns", at + 3, 1.0, 61, dyn)
        for name in ("celli", "violas"):
            take(name, "Strings - High", 68, 71, at, dyn - 6, tr=-12, pickup=True)
        brass(at, [[53, 56, 60], [53, 58, 62], [51, 56, 60], [53, 56, 61]], [41, 46, 44, 37], dyn - 10, 4)
        strings_marcato(at, 4, [[56, 60, 65], [58, 62, 65], [56, 60, 63], [56, 61, 65]], dyn - 12)


def brass(at, chords, roots, dyn, cresc):
    """trombones' chords and the bass trombone's roots, one a bar, growing by cresc dB a bar;
    timpani on each root"""
    for i, (ch, r) in enumerate(zip(chords, roots)):
        for p in ch:
            add("trombones", at + i, 1.0, p, dyn + i * cresc / max(1, len(chords) - 1))
        add("basstrombone", at + i, 1.0, r, dyn + 2 + i * cresc / max(1, len(chords) - 1))
        add("timpani", at + i, 0.5, 41 + (r - 41) % 12, dyn + i * cresc / max(1, len(chords) - 1))


def transition(at, dyn):
    """Cb (B major) | Db, into Eb"""
    bass_pattern(at, 1, [(35, 4)], dyn + 4)                 # B1
    bass_pattern(at + 1, 1, [(37, 4)], dyn + 4)             # Db2
    guitar_pattern(at, 2, [[59, 63, 66], [61, 65, 68]], dyn - 6, roots=[35, 37])
    piano_comp(at, 2, [[59, 63, 66], [61, 65, 68]], dyn - 6, roots=[35, 37])
    shaker(at, 2, dyn - 22)
    for p in (71, 75, 78):                                   # B4 D#5 F#5
        add("accordion", at, 1.0, p, dyn + 4)
    for k, p in enumerate((80, 77, 73, 77)):                 # Ab5 F5 Db5 F5
        add("accordion", at + 1 + k / 4, 0.25, p, dyn + 8)
    add("violin", at, 1.0, 75, dyn)                          # D#5
    add("violin", at + 1, 1.0, 77, dyn + 4)                  # F5
    if ORCH:
        brass(at, [[54, 59, 63], [53, 56, 61]], [35, 37], dyn - 4, 6)
        for p in (59, 63):                                   # B3 D#4 | Db4 F4
            add("horns", at, 1.0, p, dyn - 4)
        for p in (61, 65):
            add("horns", at + 1, 1.0, p, dyn)


def pedal(at, root, chords, line, dyn, top):
    """the calm sections: the bass in octaves held 2 bars and picked up by its fifth on
    the last 8th, the accordion's chords one a bar, the violin's falling line"""
    for k in range(0, 8, 2):
        add("bass_arco", at + k, 2 - 1 / 8, root, dyn + 10)          # basses, the cellos an octave up,
        add("celli", at + k, 2 - 1 / 8, root + 12, dyn + 4)          # the violas the fifth and octave
        for iv in (19, 24):
            add("violas", at + k, 2.0, root + iv, dyn - 2)
        for o in (0, 12):
            add("bass", at + k + 2 - 1 / 8, 1 / 8, root - 5 + o, dyn)
    shaker(at, 8, dyn - 26)
    for i, ch in enumerate(chords):
        for p in ch:
            add("accordion", at + i, 1.0, p, dyn - 8)
    for k in range(0, 8, 2):                                 # the high held note (G5 / Bb5 in the reference)
        add("accordion", at + k, 2.0, top, dyn - 2)
    for half in (0, 4):
        for b, ln, p in line:
            add("violin", at + half + b, ln, p, dyn + 6)
    if ORCH:
        # the harp's arpeggio under it, the line doubled by the clarinet (C) / the horns (Eb)
        harp_arp(at, 8, [root + 12 + iv for iv in (0, 7, 12, 15, 19, 24, 27, 31)], dyn - 2)
        for half in (0, 4):
            for b, ln, p in line:
                add("clarinet" if root % 12 == 0 else "horns", at + half + b, ln, p, dyn + 2)
        add("timpani", at, 0.5, 41 + (root - 41) % 12, dyn)
        if root % 12 == 3:                                   # Eb: the bass trombone holds the root
            for k in range(0, 8, 2):
                add("basstrombone", at + k, 2 - 1 / 8, root, dyn - 6)


def intro(at, dyn, light=False):
    """the original's intro: the strings' chords, its bass, guitar and claps. Strings in the
    Smash recording too: their spectral lines are wider and less steady than the accordion's
    tune (who.py: 15-cent share 0.54-0.64 against the tune's 0.71); the top voice on the
    violins, the others on the violas"""
    for s0, d, p, v in S["Strings - Low"]:
        if s0 < 4 * 16:
            top = p == max(q for s1, _, q, _ in S["Strings - Low"] if s1 == s0)
            add("violin" if top else "violas", at + s0 / 16, d / 16, p, dyn + (v - 100) * 0.3 - (0 if top else 4))
    take("bass", "Bass", 0, 4, at, dyn + (-8 if light else 4))
    if light:
        return
    take("guitar", "Nylon Guitar", 0, 4, at, dyn - 8)
    take("claps", "Claps", 0, 4, at, dyn - 10)
    piano_comp(at, 4, [voicing(*chord_at(i)) for i in range(4)], dyn - 14)
    shaker(at, 4, dyn - 20)
    if ORCH:
        # the intro's chords stabbed 3-3-2 by the strings, horns holding C and G, timpani
        chords = []
        for ob in range(4):
            ch = sorted(p for s0, d, p, v in S["Strings - Low"] if s0 <= ob * 16 < s0 + d or ob * 16 <= s0 < ob * 16 + 2)
            chords.append([p for p in ch if p >= 55][:3] or [60, 67])
        strings_marcato(at, 4, chords, dyn - 10, hits=((0, 6), (3, 0), (6, -2)))
        for k in (0, 2):
            for p in (60, 67):
                add("horns", at + k, 2.0, p, dyn - 14)
        add("timpani", at, 0.5, 48, dyn - 4)


def body(b):
    """the 90-bar loop starting at Smash bar b"""
    intro(b, DYN["mp"])
    # the piccolo's thirds (high held dyads): violins, with vibrato in the Smash recording
    orig_section(b + 4, 4, 16, DYN["mf"], melody=[("accordion", "Harmonica", 0)],
                 counter=[("violin", "Strings - High", 0)], piccolo_to=("violin", 11, 20, 0))
    orig_section(b + 20, 20, 16, DYN["f"], melody=[("accordion", "Harmonica", 0)],
                 counter=[("violin", "Strings - High", 0)], piccolo_to=("violin", 27, 35, 0))
    c_line = [(1 + 7 / 8, 1 / 8, 67), (2, 0.5, 67), (2.5, 0.25, 68), (2.75, 0.25, 67), (3, 3 / 8, 65), (3 + 3 / 8, 5 / 8, 63)]
    pedal(b + 36, 36, [[60, 67, 75], [60, 67, 74], [60, 67, 72], [60, 67, 72]] * 2, c_line, DYN["p"], top=79)
    # A again: the violins take the tune an octave down (vibrato, measured) and keep the strings'
    # line (no steady accordion line there: who.py), the accordion rests
    orig_section(b + 44, 40, 16, DYN["mf"], melody=[("violin", "Harmonica", -12)],
                 counter=[("violin", "Strings - High", 0)], piccolo_to=("violin", 47, 56, 0))
    orig_section(b + 60, 56, 16, DYN["f"], melody=[("accordion", "Harmonica", 0)],
                 counter=[("violin", "Strings - High", 0)], piccolo_to=("violin", 63, 68, 0), reharm_end=True)
    end_of_b2(b + 72, DYN["f"])
    transition(b + 76, DYN["f"])
    eb_line = [(1 + 7 / 8, 1 / 8, 70), (2, 0.5, 70), (2.5, 0.25, 68), (2.75, 0.25, 67), (3, 3 / 8, 65), (3 + 3 / 8, 5 / 8, 63)]
    pedal(b + 78, 39, [[63, 70, 79], [63, 70, 77], [63, 70, 75], [63, 70, 75]] * 2, eb_line, DYN["mp"], top=82)
    intro(b + 86, DYN["mf"])


def build_song():
    intro(0, DYN["p"], light=True)
    body(4)
    body(94)
    body(184)                                                # cut at the fade's end
    end_bar = (FADE_S[1] - LEAD) / BAR
    for k in song:
        song[k] = [n for n in song[k] if n[0] < end_bar]
    for n in song.pop("violin"):                       # BBC Discover: long bows / spiccato by length
        song["violins" if n[1] * BAR >= SPICC_MAX_S else "violins_spicc"].append(n)


def humanise(notes, part, seed):
    rnd = random.Random(seed)
    out = []
    rank = {}
    if part == "guitar":                               # strummed: each chord low to high
        by_start = {}
        for n in notes:
            by_start.setdefault(round(n[0], 6), []).append(n[2])
        rank = {(k, p): sorted(v).index(p) for k, v in by_start.items() for p in v}
    for b, ln, p, v in notes:
        t = LEAD + b * BAR + rnd.gauss(0, 0.004) + STRUM_S * rank.get((round(b, 6), p), 0)
        if part == "guitar":
            while p > GUITAR_RANGE[1]:
                p -= 12
            while p < GUITAR_RANGE[0]:
                p += 12
        if part.startswith("bass") and p < BASS_LOW:
            p += 12
        if part.startswith("violins") and p < 55:      # below the violin's G string
            p += 12
        dur = ln * BAR * (0.92 if part == "accordion" else 1.0)
        out.append((max(0.0, t), max(0.03, t + dur), p, int(max(1, min(127, v + rnd.gauss(0, 3))))))
    return sorted(out)


def bellows(notes, step=0.025):
    """the bellows: expression (CC 11) that swells through each held note (from 92 to 120 at 60%
    of it, back to 108 at its end) and sits at 112 under short ones; a chord follows its longest note"""
    if not notes:
        return []
    end = max(off for on, off, p, v in notes)
    n = int(end / step) + 2
    cc = [112.0] * n
    held = [0.0] * n
    for on, off, p, v in notes:
        d = off - on
        if d < 0.2:
            continue
        for k in range(int(on / step), min(n, int(off / step) + 1)):
            if d < held[k]:
                continue
            x = (k * step - on) / d
            val = 92 + 28 * x / 0.6 if x < 0.6 else 120 - 12 * (x - 0.6) / 0.4
            cc[k], held[k] = max(64.0, min(127.0, val)), d
    out, last = [], None
    for k, c in enumerate(cc):
        c = int(round(c))
        if c != last:
            out.append((k * step, c))
            last = c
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


def fix_overlaps(notes):
    """a repeated pitch: the earlier note ends where the next one starts"""
    last = {}
    out = []
    for i, (on, off, p, v) in enumerate(notes):
        if p in last:
            j = last[p]
            o = out[j]
            if o[1] > on - 0.005:
                out[j] = (o[0], max(o[0] + 0.02, on - 0.005), o[2], o[3])
        last[p] = len(out)
        out.append((on, off, p, v))
    return out


def main():
    global ORCH, S
    ap = argparse.ArgumentParser()
    ap.add_argument("--orch", action="store_true", help="the tango with an orchestra around it")
    ap.add_argument("--src", choices=("orch", "score", "fan"), default="orch",
                    help="the original's notes: the purchased orchestral score with the Smash recording's "
                         "bass (default), the purchased transcription, or the fan MIDI")
    a = ap.parse_args()
    ORCH = a.orch
    if a.src == "score":
        S = score_src()
    elif a.src == "orch":
        S = score_a_src()
    if ORCH:
        PARTS.update(ORCH_PARTS)
    build_song()
    (MIDI / "jobs").mkdir(parents=True, exist_ok=True)
    for f in (MIDI / "jobs").glob("*.mid"):
        f.unlink()
    jobs, merged = [], mido.MidiFile(ticks_per_beat=TPQ)
    merged.tracks.append(mido.MidiTrack([mido.MetaMessage("set_tempo", tempo=500000, time=0)]))
    for i, (name, spec) in enumerate(PARTS.items()):
        notes = fix_overlaps(humanise(song[name], name, seed=i))
        if not notes:
            continue
        ch = 9 if spec.get("drums") else 0
        ev = [(0.0, mido.Message("control_change", channel=ch, control=7, value=127)),
              (0.0, mido.Message("control_change", channel=ch, control=11, value=127))]
        if spec["engine"] == "sf2":
            ev = [(0.0, mido.Message("control_change", channel=ch, control=0, value=0 if ch == 9 else spec["bank"])),
                  (0.0, mido.Message("program_change", channel=ch, program=spec["prog"]))] + ev
        for on, off, p, v in notes:
            ev += [(on, mido.Message("note_on", channel=ch, note=p, velocity=v)),
                   (off, mido.Message("note_off", channel=ch, note=p, velocity=0))]
        if name == "accordion":
            ev += [(t, mido.Message("control_change", channel=ch, control=11, value=c)) for t, c in bellows(notes)]
        write_job(MIDI / "jobs" / f"{name}.mid", name, ev)
        job = dict(name=name, engine=spec["engine"], midi=f"midi/jobs/{name}.mid", stem=name,
                   end=round(max(n[1] for n in notes), 3), notes=len(notes))
        if spec["engine"] == "sf2":
            job.update(sf2=spec.get("sf2", SF2), bank=spec["bank"], prog=spec["prog"])
        if "sfz" in spec:
            job["sfz"] = spec["sfz"]
        if "preset" in spec:
            job["preset"] = spec["preset"]
        jobs.append(job)
        tr = mido.MidiTrack([mido.MetaMessage("track_name", name=name, time=0)])
        c = 9 if ch == 9 else [k for k in range(16) if k != 9][i % 15]
        if c != 9:
            tr.append(mido.Message("program_change", channel=c, program=spec["prog"], time=0))
        now = 0
        for t, msg in sorted(ev, key=lambda e: (e[0], e[1].type == "note_on")):
            if msg.type not in ("note_on", "note_off"):
                continue
            tick = int(round(t / SEC_PER_BEAT * TPQ))
            tr.append(msg.copy(channel=c, time=tick - now))
            now = tick
        merged.tracks.append(tr)
        print(f"  {name:10s} {spec['engine']:6s} {len(notes):5d} notes, ends {job['end']:7.2f} s")
    merged.save(MIDI / "arrangement.mid")
    (MIDI / "jobs.json").write_text(json.dumps(dict(bpm=round(BPM, 3), lead_s=LEAD, bar_s=round(BAR, 6), orch=ORCH,
                                                    fade=list(FADE_S), jobs=jobs), indent=1))
    print(f"{BPM:.2f} bpm, bar {BAR:.4f} s, fade {FADE_S[0]}-{FADE_S[1]} s")


if __name__ == "__main__":
    main()
