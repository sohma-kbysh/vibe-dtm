#!/usr/bin/env python
"""Independent checker for the Ravel Sonatine performance.

Proves that midi/<mvt>.events.json and midi/jobs/<mvt>.mid play exactly the
notes of source/tpc/Sonatine{1,2,3}.xml (after ties and scripts/score_fixes.py)
and that the rendered audio is sound.  It has its own MusicXML reader and does
not import any other script of this folder; from score_fixes.py it reads two plain
literals: FIXES (corrections; "to": null = tied from the same pitch before it, a
grace note included) and the optional RESTRUCK (ties of the XML that are not played).

  check.py                     all checks on the piece folder
  check.py --no-audio          score / events / MIDI only
  check.py --score-report      only what the reader finds in the MusicXML
  check.py --root DIR          another folder (DIR/midi, optional DIR/source/tpc,
                               DIR/scripts/score_fixes.py, DIR/renders)
  check.py --wav mvt2=a.wav --wav full=b.wav      explicit audio files

Optional DIR/midi/tempo_changes.json lists intended tempo changes, so that they
are not flagged: [{"mvt":1,"bar":28,"beat":0,"why":"Animé"}, ...] (beat optional).

PASS / FAIL decide the exit code; WARN and INFO do not.
"""
import argparse
import ast
import json
import re
import sys
import xml.etree.ElementTree as ET
from bisect import bisect_left
from collections import Counter, defaultdict
from fractions import Fraction as F
from pathlib import Path

PIECE = Path(__file__).resolve().parent.parent
MVTS = (1, 2, 3)
# order in which the bars of the XML file are played: (first, last) ranges
ORDER = {1: [(1, 109)], 2: [(1, 12), (1, 12), (13, 82)], 3: [(1, 172)]}
STEP = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
NAMES = "C C# D Eb E F F# G Ab A Bb B".split()
MAXLIST = 25
OCTAVE_COPY = "melody is not under the 8va line"         # a "to": null fix with this reason removes the note


# ------------------------------------------------------------------ output
class Log:
    def __init__(self):
        self.count = Counter()
        self.failed = []

    def line(self, status, title, detail="", items=(), limit=MAXLIST):
        self.count[status] += 1
        if status == "FAIL":
            self.failed.append(title)
        print(f"{status:4}  {title}" + (f": {detail}" if detail else ""))
        items = list(items)
        for it in items[:limit]:
            print("        " + it)
        if len(items) > limit:
            print(f"        ... and {len(items) - limit} more")

    def check(self, ok, title, detail="", items=(), limit=MAXLIST):
        self.line("PASS" if ok else "FAIL", title, detail, items, limit)


def nn(m):
    return f"{NAMES[m % 12]}{m // 12 - 1}"


def q(x):
    """score position as text, exact"""
    x = F(x).limit_denominator(960)
    return str(x) if x.denominator in (1, 2, 4, 8) else f"{x}(={float(x):.3f})"


def name_to_midi(s):
    m = re.fullmatch(r"([A-Ga-g])(##|#|x|bb|b|)(-?\d)", s.strip())
    if not m:
        raise ValueError(f"unreadable pitch name {s!r}")
    alt = {"": 0, "#": 1, "##": 2, "x": 2, "b": -1, "bb": -2}[m[2]]
    return STEP[m[1].upper()] + alt + 12 * (int(m[3]) + 1)


# ------------------------------------------------------------------ score
class Head:
    """one written notehead"""
    __slots__ = ("bar", "beat", "abs", "dur", "midi", "name", "staff", "voice", "grace",
                 "start", "stop", "arp", "slur", "seq", "muted", "chord", "again")

    def where(self):
        return (f"bar {self.bar} beat {q(self.beat)} {self.name} (midi {self.midi}) "
                f"staff {self.staff} voice {self.voice}")


class Strike:
    """one key stroke: a chain of tied noteheads, unisons merged"""
    def __init__(self, h):
        self.heads = [h]
        self.bar, self.beat, self.abs, self.midi = h.bar, h.beat, h.abs, h.midi
        self.end = h.abs + h.dur
        self.grace, self.arp = h.grace, h.arp
        self.staves, self.voices = {h.staff}, {h.voice}


class Score:
    def __init__(self, path, mvt, fixes=(), restruck=()):
        self.mvt, self.path = mvt, path
        self.heads, self.bars = [], {}          # bar -> (abs start, nominal length)
        self.marks = defaultdict(list)          # bar -> tempo words / fermatas
        self.fermata = set()
        self.voice_fill = []                    # (bar, staff, voice, start, end)
        self.odd = defaultdict(list)            # inconsistencies found
        self.fix_msgs, self.fix_errors = [], []
        self._read()
        self._fix([f for f in fixes if f["mvt"] == mvt])
        self._restrike([r for r in restruck if r[0] == mvt])
        self._ties()

    # --- reading
    def _read(self):
        part = ET.parse(self.path).getroot().find("part")
        div = beats = btype = None
        start = F(0)
        seq = 0
        for bar, me in enumerate(part.findall("measure"), 1):
            pos = last = top = F(0)
            fill = {}
            for e in me:
                if e.tag == "attributes":
                    if e.find("divisions") is not None:
                        div = int(e.findtext("divisions"))
                    t = e.find("time")
                    if t is not None:
                        beats, btype = int(t.findtext("beats")), int(t.findtext("beat-type"))
                elif e.tag == "backup":
                    pos -= F(int(e.findtext("duration")), div)
                    if pos < 0:
                        self.odd["backup"].append(f"bar {bar}: backup before the bar start ({q(pos)})")
                elif e.tag == "forward":
                    pos += F(int(e.findtext("duration")), div)
                    top = max(top, pos)
                elif e.tag == "direction":
                    for w in e.iter("words"):
                        if (w.text or "").strip():
                            self.marks[bar].append(w.text.strip())
                    if e.find("sound") is not None and e.find("sound").get("tempo"):
                        self.marks[bar].append("tempo=" + e.find("sound").get("tempo"))
                elif e.tag == "note":
                    grace = e.find("grace") is not None
                    chord = e.find("chord") is not None
                    dur = F(0) if grace else F(int(e.findtext("duration")), div)
                    on = last if chord else pos
                    staff, voice = int(e.findtext("staff") or 1), e.findtext("voice") or "1"
                    if e.find("notations/fermata") is not None:
                        self.fermata.add(bar)
                    p = e.find("pitch")
                    if p is not None:
                        alter = int(p.findtext("alter") or 0)
                        h = Head()
                        h.bar, h.beat, h.abs, h.dur = bar, on, start + on, dur
                        h.midi = STEP[p.findtext("step")] + alter + 12 * (int(p.findtext("octave")) + 1)
                        h.name = (p.findtext("step") + ("#" * alter if alter > 0 else "b" * -alter)
                                  + p.findtext("octave"))
                        h.staff, h.voice, h.grace, h.chord = staff, voice, grace, chord
                        ties = {t.get("type") for t in e.findall("tie")}
                        tied = {t.get("type") for t in e.findall("notations/tied")}
                        if ties != tied:
                            self.odd["tie/tied"].append(f"bar {bar} beat {q(on)} {h.name}: <tie> {sorted(ties)} "
                                                        f"but <tied> {sorted(tied)}")
                        h.start, h.stop = "start" in ties | tied, "stop" in ties | tied
                        h.arp = e.find("notations/arpeggiate") is not None
                        h.slur = {(s.get("type"), s.get("number", "1")) for s in e.findall("notations/slur")}
                        h.seq, h.muted, h.again = seq, False, False
                        self.heads.append(h)
                    seq += 1
                    if not chord:
                        last, pos = on, on + dur
                        f = fill.setdefault((staff, voice), [on, on])
                        f[1] = max(f[1], pos)
                    top = max(top, pos)
            nominal = F(4 * beats, btype)
            if top != nominal:
                self.odd["bar length"].append(f"bar {bar}: contents end at {q(top)}, time signature gives {q(nominal)}")
            for (staff, voice), (a, b) in fill.items():
                if b > nominal:
                    self.odd["overflow"].append(f"bar {bar} staff {staff} voice {voice}: ends at {q(b)} of {q(nominal)}")
            self.bars[bar] = (start, max(top, nominal))
            start += max(top, nominal)
        # same voice sounding twice at once
        lanes = defaultdict(list)
        for h in self.heads:
            if not h.grace and not h.chord:
                lanes[(h.staff, h.voice)].append(h)
        for hs in lanes.values():
            hs.sort(key=lambda h: h.abs)
            for a, b in zip(hs, hs[1:]):
                if b.abs < a.abs + a.dur:
                    self.odd["voice overlap"].append(f"{b.where()}: starts before {a.name} of the same voice ends")

    # --- corrections
    def _beat(self, bar, x):
        x = F(x) if isinstance(x, str) else F(x).limit_denominator(960)
        here = {h.beat for h in self.heads if h.bar == bar}
        near = min(here, key=lambda b: abs(b - x), default=None)
        return near if near is not None and abs(near - x) <= F(1, 90) else x

    def _fix(self, fixes):
        want = []                                       # resolve all targets first
        for f in fixes:
            tag = f"mvt {f['mvt']} bar {f['bar']} beat {f['beat']} {f.get('from')} -> {f.get('to')}"
            if f["bar"] not in self.bars:
                self.fix_errors.append(f"{tag}: no such bar")
                continue
            beat = self._beat(f["bar"], f["beat"])
            if f.get("from") is None:
                want.append((f, tag, beat, None))
                continue
            m = name_to_midi(f["from"])
            at = [h for h in self.heads if (h.bar, h.beat, h.midi) == (f["bar"], beat, m)]
            hit = [h for h in at if h.grace == f["grace"]] if "grace" in f else \
                  [h for h in at if not h.grace] or at
            if not hit:
                there = sorted({h.name for h in self.heads if (h.bar, h.beat) == (f["bar"], beat)})
                self.fix_errors.append(f"{tag}: no such note there (written: {' '.join(there) or 'nothing'})")
                continue
            if all(h.name != f["from"].strip() for h in hit):
                self.fix_msgs.append(f"{tag}: matched the enharmonic spelling {hit[0].name}")
            want.append((f, tag, beat, hit))
        touched = {id(h) for _, _, _, hit in want if hit for h in hit}
        for f, tag, beat, hit in want:
            if hit is None:                              # a missing note
                if "dur" not in f or f.get("to") is None:
                    self.fix_errors.append(f"{tag}: an added note needs 'to' and 'dur'")
                    continue
                if any((h.bar, h.beat, h.midi) == (f["bar"], beat, name_to_midi(f["to"])) for h in self.heads):
                    self.fix_errors.append(f"{tag}: this note is already in the score")
                    continue
                h = Head()
                h.bar, h.beat, h.abs = f["bar"], beat, self.bars[f["bar"]][0] + beat
                h.dur, h.name, h.midi = F(str(f["dur"])).limit_denominator(960), f["to"], name_to_midi(f["to"])
                h.staff = f.get("staff") or (1 if h.midi >= 60 else 2)
                h.voice, h.grace, h.chord = "added", bool(f.get("grace")), False
                h.start = h.stop = h.arp = h.muted = h.again = False
                h.slur, h.seq = set(), 10 ** 6
                self.heads.append(h)
            elif f.get("to") is None and f.get("why", "").startswith(OCTAVE_COPY):
                low = [h for h in self.heads if h.bar == f["bar"] and h.beat == beat and h.midi == hit[0].midi - 12
                       and not h.grace]
                if low:                                  # the same melody note stays an octave lower
                    self.heads = [h for h in self.heads if not any(h is x for x in hit)]
                    self.fix_msgs.append(f"{tag}: removed, {low[0].name} at the same onset stays")
                else:
                    self.fix_errors.append(f"{tag}: called a copy at the octave, but {nn(hit[0].midi - 12)} is not there")
            elif f.get("to") is None:                    # tied, not struck
                for h in hit:
                    h.muted = True
            else:
                new = name_to_midi(f["to"])
                for h in hit:
                    chain, cur = [h], h                   # carry the new pitch along the tie
                    while cur.start:
                        nxt = [x for x in self.heads if x.stop and x.midi == h.midi and not x.grace
                               and x.abs == cur.abs + cur.dur and x.staff == cur.staff
                               and x is not cur and id(x) not in touched]
                        if not nxt:
                            break
                        cur = nxt[0]
                        chain.append(cur)
                    if len(chain) > 1:
                        self.fix_msgs.append(f"{tag}: also changes the notes tied to it at "
                                             + ", ".join(f"bar {c.bar} beat {q(c.beat)}" for c in chain[1:]))
                    for c in reversed(chain):
                        c.midi, c.name = new, f["to"]

    def _restrike(self, items):
        """RESTRUCK: the XML has a tie stop, the edition strikes the note again"""
        for _, bar, beat, name in items:
            b, m = self._beat(bar, beat), name_to_midi(name)
            at = [h for h in self.heads if (h.bar, h.beat, h.midi, h.grace) == (bar, b, m, False)]
            tag = f"mvt {self.mvt} bar {bar} beat {beat} {name} restruck"
            if not at:
                self.fix_errors.append(f"{tag}: no such note there")
            elif not any(h.stop for h in at) or any(h.muted for h in at):
                self.fix_errors.append(f"{tag}: the score has no tie to undo there")
            else:
                for h in at:
                    h.again = h.stop
                self.fix_msgs.append(f"{tag}: overrides a tie of the MusicXML")

    # --- ties and unisons
    def _ties(self):
        self.heads.sort(key=lambda h: (h.abs, not h.grace, h.seq))
        chains, open_ = [], []
        for h in self.heads:
            if h.muted:
                prev = [c for c in chains if c.midi == h.midi and
                        (c.abs < h.abs <= c.end or (c.grace and not h.grace and c.abs == h.abs))]
                if prev:
                    prev[-1].heads.append(h)
                    prev[-1].end = max(prev[-1].end, h.abs + h.dur)
                else:
                    self.fix_errors.append(f"mvt {self.mvt} {h.where()}: \"to\": null, but no earlier {h.name} "
                                           "reaches this onset")
                open_ = [o for o in open_ if not (o[1].midi == h.midi and o[0].abs + o[0].dur == h.abs)]
                if h.start and prev:
                    open_.append((h, prev[-1]))
                continue
            if h.again:                                  # the tie that ends here is not played
                open_ = [o for o in open_ if not (o[1].midi == h.midi and o[0].abs + o[0].dur == h.abs)]
            elif h.stop:
                cand = [o for o in open_ if o[1].midi == h.midi and o[0].abs + o[0].dur == h.abs]
                cand.sort(key=lambda o: (o[0].staff != h.staff, o[0].voice != h.voice))
                if cand:
                    o = cand[0]
                    open_.remove(o)
                    o[1].heads.append(h)
                    o[1].end = max(o[1].end, h.abs + h.dur)
                    o[1].staves.add(h.staff)
                    if h.start:
                        open_.append((h, o[1]))
                    continue
                before = [c for c in chains if c.midi == h.midi and c.abs < h.abs]
                self.odd["stop without start"].append(
                    h.where() + ("; previous " + nn(h.midi) + f" struck bar {before[-1].bar} beat {q(before[-1].beat)}, "
                                 f"ends {q(h.abs - before[-1].end)} quarters earlier" if before else "; never before"))
            c = Strike(h)
            chains.append(c)
            if h.start:
                open_.append((h, c))
        for h, c in open_:
            t = h.abs + h.dur
            nxt = [x for x in self.heads if x.abs == t and x is not h and not (x.grace and not h.grace)]
            same = [x for x in nxt if x.midi == h.midi]
            line = sorted({x.name for x in nxt if x.staff == h.staff})
            self.odd["start without stop"].append(
                h.where() + f" dur {q(h.dur)}; at its end "
                + (f"{same[0].name} is written without a stop" if same else
                   f"there is no {h.name} (staff {h.staff} has: {' '.join(line) or 'no onset'})"))
        # unisons
        merged = {}
        self.unisons = []
        for c in chains:
            k = (c.abs, c.midi, c.grace)
            if k in merged:
                m = merged[k]
                self.unisons.append(c)
                m.end, m.arp = max(m.end, c.end), m.arp or c.arp
                m.staves |= c.staves
                m.voices |= c.voices
                m.heads += c.heads
            else:
                merged[k] = c
        self.strikes = sorted(merged.values(), key=lambda c: (c.abs, not c.grace, c.midi))
        # a key that is struck while another voice still holds it
        by, held = defaultdict(list), []
        for c in self.strikes:
            by[c.midi].append(c)
        for cs in by.values():
            for i, a in enumerate(cs):
                for b in cs[i + 1:]:
                    if b.abs >= a.end:
                        break
                    if b.abs == a.abs:
                        continue
                    tie = [h for h in a.heads if h.abs == b.abs]
                    held.append((
                        b.abs, b.midi, f"bar {b.bar} beat {q(b.beat)} {b.heads[0].name} (midi {b.midi}) staff {b.heads[0].staff} "
                        f"voice {b.heads[0].voice}: held since bar {a.bar} beat {q(a.beat)} by staff {a.heads[0].staff} "
                        f"voice {a.heads[0].voice} until {q(a.end - b.abs)} quarters later"
                        + ("  [the same onset is a TIE STOP in the other voice]" if tie else "")))
        self.odd["restrike of a held key"] = [t for _, _, t in sorted(held)]
        # equal pitches joined by a slur of their own and no tie: maybe a tie entered as a slur
        lanes = defaultdict(list)
        for h in self.heads:
            if not h.grace:
                lanes[(h.staff, h.voice)].append(h)
        for hs in lanes.values():
            at = defaultdict(list)
            for h in hs:
                at[h.abs].append(h)
            for h in hs:
                if h.start or not any(t == "start" for t, _ in h.slur):
                    continue
                for n in at.get(h.abs + h.dur, []):
                    if n.midi == h.midi and not n.stop and {s for t, s in h.slur if t == "start"} & \
                            {s for t, s in n.slur if t == "stop"}:
                        self.odd["slur between equal pitches"].append(
                            f"{h.where()} to bar {n.bar} beat {q(n.beat)}: slurred, not tied")

    # --- performance order
    def unroll(self):
        out, pos, seen = [], F(0), Counter()
        for a, b in ORDER[self.mvt]:
            for bar in range(a, b + 1):
                seen[bar] += 1
                out.append((bar, seen[bar], pos))
                pos += self.bars[bar][1]
        self.length = pos
        self.start_of = {(bar, v): p for bar, v, p in out}
        self.visits = seen
        return out


ODD_TITLES = [
    ("backup", "backup beyond the bar start"),
    ("bar length", "bar length differs from the time signature"),
    ("overflow", "voice overflowing its bar"),
    ("voice overlap", "voice overlapping itself"),
    ("tie/tied", "<tie> and <tied> disagree"),
    ("start without stop", "tie start without a stop on the same pitch"),
    ("stop without start", "tie stop without a start (counted as struck)"),
    ("restrike of a held key", "onset on a key still held by another voice"),
    ("slur between equal pitches", "hint: equal pitches joined by a slur, no tie"),
]


def score_report(scores):
    for m, s in scores.items():
        main = [c for c in s.strikes if not c.grace]
        print(f"\nmvt {m}: {len(s.bars)} bars, {len(s.heads)} noteheads, struck {len(main)} + graces "
              f"{len(s.strikes) - len(main)}; {len(s.unisons)} unisons merged, "
              f"{sum(len(c.heads) for c in s.strikes) - len(s.strikes) - len(s.unisons)} tied continuations")
        if m == 2:
            rep = [c for c in s.strikes if c.bar <= 12]
            print(f"       with bars 1-12 twice: struck {len(main) + sum(not c.grace for c in rep)} + graces "
                  f"{len(s.strikes) - len(main) + sum(c.grace for c in rep)}")
        for key, title in ODD_TITLES:
            items = s.odd.get(key, [])
            print(f"  {title}: {len(items) or 'none'}")
            for it in items:
                print("      " + it)


# ------------------------------------------------------------------ inputs
def load_literal(path, name, default=None):
    """read the literal `name = [...]` without running the file"""
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        targets = node.targets if isinstance(node, ast.Assign) else [node.target] if isinstance(node, ast.AnnAssign) else []
        if any(isinstance(t, ast.Name) and t.id == name for t in targets):
            return ast.literal_eval(node.value)
    if default is None:
        raise ValueError(f"no {name} list in {path}")
    return default


class Ev:
    __slots__ = ("bar", "beat", "pitch", "staff", "on", "off", "vel", "grace", "visit", "abs", "arp", "pas")

    def where(self):
        return (f"bar {self.bar} beat {q(self.beat)} {nn(self.pitch)}" + (" grace" if self.grace else "")
                + (f" pass {self.visit}" if self.visit > 1 else ""))


def load_events(path, score):
    beats = {b: sorted({h.beat for h in score.heads if h.bar == b}) for b in score.bars}
    out, bad = [], []
    for d in json.loads(path.read_text(encoding="utf-8")):
        e = Ev()
        e.bar, e.pitch, e.staff = int(d["bar"]), int(d["pitch"]), d.get("staff")
        e.on, e.off, e.vel, e.grace = float(d["on"]), float(d["off"]), d["vel"], bool(d.get("grace"))
        e.pas = int(d.get("pass", 1))
        x = F(d["beat"]) if isinstance(d["beat"], str) else F(d["beat"]).limit_denominator(960)
        near = min(beats.get(e.bar, []), key=lambda b: abs(b - x), default=x)
        e.beat = near if abs(near - x) <= F(1, 90) else x
        e.visit = e.pas if score.visits.get(e.bar, 1) > 1 else 1
        e.arp = False
        if (e.bar, e.visit) in score.start_of:
            e.abs = score.start_of[e.bar, e.visit] + e.beat
            out.append(e)
        else:
            e.abs = F(0)
            bad.append(f"{e.where()}: bar {e.bar} pass {e.pas} is not in the score")
    out.sort(key=lambda e: (e.on, e.pitch))
    return out, bad


def load_midi(path):
    """note list and control data, straight from the messages"""
    import mido
    mid = mido.MidiFile(str(path))
    msgs = []
    for ti, tr in enumerate(mid.tracks):
        t = 0
        for i, msg in enumerate(tr):
            t += msg.time
            msgs.append((t, ti, i, msg))
    msgs.sort(key=lambda m: m[:3])
    tempi = [(t, m.tempo) for t, _, _, m in msgs if m.type == "set_tempo"]
    pts = [(0, 0.0, 500000)]                              # tick, second, tempo
    for t, tempo in tempi:
        t0, s0, u0 = pts[-1]
        pts.append((t, s0 + (t - t0) * u0 / 1e6 / mid.ticks_per_beat, tempo))

    def sec(t):
        i = max(k for k, p in enumerate(pts) if p[0] <= t)
        return pts[i][1] + (t - pts[i][0]) * pts[i][2] / 1e6 / mid.ticks_per_beat

    r = dict(notes=[], overlap=[], stray=[], hanging=[], badvel=[], zero=[], cc=defaultdict(list),
             tempi=sorted({u for _, u in tempi} | ({500000} if not tempi or tempi[0][0] > 0 else set())),
             end=sec(max((m[0] for m in msgs), default=0)), channels=set())
    down = {}                                             # one piano: a key exists once
    for t, _, _, m in msgs:
        s = sec(t)
        if m.type == "note_on" and m.velocity > 0:
            r["channels"].add(m.channel)
            if m.note in down:
                a = down.pop(m.note)
                r["overlap"].append(f"{nn(m.note)} at {s:.3f} s is still down since {a[0]:.3f} s")
                r["notes"].append((a[0], s, m.note, a[1]))
            down[m.note] = (s, m.velocity)
        elif m.type in ("note_off", "note_on"):
            if m.note not in down:
                r["stray"].append(f"{nn(m.note)} note-off at {s:.3f} s without a note-on")
                continue
            on, vel = down.pop(m.note)
            if s - on <= 0:
                r["zero"].append(f"{nn(m.note)} at {on:.3f} s has length {s - on:.4f} s")
            r["notes"].append((on, s, m.note, vel))
        elif m.type == "control_change":
            r["cc"][m.control].append((s, m.value))
    for p, (on, vel) in sorted(down.items(), key=lambda x: x[1]):
        r["hanging"].append(f"{nn(p)} from {on:.3f} s never ends")
        r["notes"].append((on, r["end"], p, vel))
    r["notes"].sort()
    return r


def job_length(path, mvt):
    """length_s of a movement in jobs.json, whatever the nesting"""
    want = f"mvt{mvt}"

    def walk(o, key=""):
        if isinstance(o, dict):
            if "length_s" in o and any(want in str(x) for x in [key, *o.values()] if isinstance(x, str)):
                return o["length_s"]
            for k, v in o.items():
                r = walk(v, k)
                if r is not None:
                    return r
        elif isinstance(o, list):
            for v in o:
                r = walk(v, key)
                if r is not None:
                    return r
    return walk(json.loads(path.read_text(encoding="utf-8")))


# ------------------------------------------------------------------ checks 1-5
def check_notes(log, s, evs, bad):
    """1: each struck note of the score exactly once per pass"""
    tag = f"mvt {s.mvt}"
    if bad:
        log.check(False, f"{tag} 1 events lie in existing bars", f"{len(bad)}", bad)
    strikes = [(c, v, s.start_of[c.bar, v] + c.beat) for c in s.strikes
               for v in range(1, s.visits.get(c.bar, 0) + 1)]
    for grace in (False, True):
        kind = "graces" if grace else "struck notes"
        want = {(c.bar, v, c.beat, c.midi): c for c, v, _ in strikes if c.grace == grace}
        need = Counter(k for c, v, _ in strikes if c.grace == grace for k in [(c.bar, v, c.beat, c.midi)])
        got = Counter((e.bar, e.visit, e.beat, e.pitch) for e in evs if e.grace == grace)
        miss, extra = list((need - got).elements()), list((got - need).elements())
        items, used = [], set()
        for k in sorted(miss):
            same = [i for i, x in enumerate(extra) if i not in used and x[:3] == k[:3]]
            near = [i for i, x in enumerate(extra) if i not in used and x[:2] == k[:2] and x[3] == k[3]]
            p = f"bar {k[0]} beat {q(k[2])} {nn(k[3])}" + (f" pass {k[1]}" if k[1] > 1 else "")
            c = want[k]
            p += f" (staff {'/'.join(map(str, sorted(c.staves)))}, voice {'/'.join(sorted(c.voices))})"
            if same:
                i = min(same, key=lambda i: abs(extra[i][3] - k[3]))
                used.add(i)
                items.append(f"{p}: wrong pitch, played {nn(extra[i][3])}")
            elif near:
                i = near[0]
                used.add(i)
                items.append(f"{p}: played at beat {q(extra[i][2])}")
            else:
                items.append(f"{p}: missing")
        cont = {(h.bar, h.beat, h.midi) for c in s.strikes for h in c.heads
                if (h.stop and not h.again) or h.muted}
        for i, k in enumerate(extra):
            if i in used:
                continue
            why = "played twice" if k in need else \
                "restruck, but it is tied from before" if (k[0], k[2], k[3]) in cont else "not in the score"
            items.append(f"bar {k[0]} beat {q(k[2])} {nn(k[3])}" + (f" pass {k[1]}" if k[1] > 1 else "") + f": extra, {why}")
        log.check(not items, f"{tag} 1 {kind} as in the score",
                  f"score {sum(need.values())}, events {sum(got.values())}"
                  + (f", {len(items)} differences" if items else ""), items)
    wrong, arp = [], {(c.bar, v, c.beat, c.midi) for c, v, _ in strikes if c.arp}
    staves = defaultdict(set)
    for c, v, _ in strikes:
        staves[c.bar, v, c.beat, c.midi] |= {h.staff for h in c.heads}
    for e in evs:
        k = (e.bar, e.visit, e.beat, e.pitch)
        e.arp = k in arp
        if k in staves and e.staff is not None and e.staff not in staves[k]:
            wrong.append(f"{e.where()}: staff {e.staff}, written on {sorted(staves[k])}")
    if wrong:
        log.line("WARN", f"{tag} 1 staff labels", f"{len(wrong)} differ from the score", wrong, 10)


def check_midi(log, s, evs, mid, length):
    """2: events against the MIDI file"""
    tag = f"mvt {s.mvt} 2"
    tol = 0.002
    by_e, by_m = defaultdict(list), defaultdict(list)
    for e in evs:
        by_e[e.pitch].append(e)
    for n in mid["notes"]:
        by_m[n[2]].append(n)
    items, late, voff = [], [], 0
    for p in sorted(set(by_e) | set(by_m)):
        es, ms = sorted(by_e[p], key=lambda e: e.on), sorted(by_m[p])
        i = j = 0
        while i < len(es) or j < len(ms):
            if j >= len(ms) or (i < len(es) and es[i].on < ms[j][0] - 0.1):
                items.append((es[i].on, f"{es[i].where()} at {es[i].on:.3f} s: not in the MIDI file"))
                i += 1
            elif i >= len(es) or ms[j][0] < es[i].on - 0.1:
                items.append((ms[j][0], f"{nn(p)} at {ms[j][0]:.3f} s: in the MIDI file, not in the events"))
                j += 1
            else:
                # keep the closer partner when counts differ locally
                if j + 1 < len(ms) and abs(ms[j + 1][0] - es[i].on) < abs(ms[j][0] - es[i].on):
                    items.append((ms[j][0], f"{nn(p)} at {ms[j][0]:.3f} s: in the MIDI file, not in the events"))
                    j += 1
                    continue
                if i + 1 < len(es) and abs(es[i + 1].on - ms[j][0]) < abs(es[i].on - ms[j][0]):
                    items.append((es[i].on, f"{es[i].where()} at {es[i].on:.3f} s: not in the MIDI file"))
                    i += 1
                    continue
                a, b = ms[j][0] - es[i].on, ms[j][1] - es[i].off
                voff += es[i].vel != ms[j][3]
                if abs(a) > tol or abs(b) > tol:
                    late.append((max(abs(a), abs(b)), f"{es[i].where()} at {es[i].on:.3f} s: onset {a * 1e3:+.1f} ms, "
                                                      f"offset {b * 1e3:+.1f} ms"))
                i, j = i + 1, j + 1
    log.check(not items, f"{tag} MIDI file has the notes of the events",
              f"{len(mid['notes'])} notes, events {len(evs)}", [t for _, t in sorted(items)])
    log.check(not late, f"{tag} onsets and offsets within 2 ms",
              f"{len(late)} outside" if late else "", [t for _, t in sorted(late, reverse=True)])
    if voff:
        log.line("WARN", f"{tag} velocities", f"{voff} notes differ between events and MIDI file")
    by = defaultdict(list)
    for e in evs:
        by[e.pitch].append(e)
    over = []
    for es in by.values():
        es.sort(key=lambda e: e.on)
        for a, b in zip(es, es[1:]):
            if b.on < a.off:
                over.append(f"{b.where()} at {b.on:.3f} s: {a.where()} is held until {a.off:.3f} s")
    log.check(not mid["overlap"] and not over, f"{tag} no key struck while it is down", "",
              ["events: " + x for x in over] + ["MIDI: " + x for x in mid["overlap"]])
    zero = [f"{e.where()} length {e.off - e.on:.4f} s" for e in evs if e.off <= e.on]
    log.check(not mid["zero"] and not zero, f"{tag} no zero or negative lengths", "", zero + mid["zero"])
    lens = sorted((e.off - e.on, e.where()) for e in evs if e.off > e.on)
    short = [f"{w}: {d * 1e3:.0f} ms" for d, w in lens if d < 0.03]
    if short:
        log.line("WARN", f"{tag} very short notes", f"{len(short)} under 30 ms", short, 10)
    bad = [f"{e.where()} velocity {e.vel}" for e in evs
           if not isinstance(e.vel, int) or not 1 <= e.vel <= 127]
    log.check(not bad, f"{tag} velocities 1-127",
              f"{min(e.vel for e in evs)}-{max(e.vel for e in evs)}" if evs else "", bad)
    log.check(not mid["hanging"] and not mid["stray"], f"{tag} no hanging notes", "", mid["hanging"] + mid["stray"])
    ped = []
    for cc, name in ((64, "damper"), (66, "sostenuto"), (67, "una corda")):
        if mid["cc"].get(cc) and mid["cc"][cc][-1][1] != 0:
            ped.append(f"CC{cc} ({name}) ends at {mid['cc'][cc][-1][1]} ({mid['cc'][cc][-1][0]:.2f} s)")
    n64 = mid["cc"].get(64, [])
    log.check(not ped, f"{tag} pedals return to 0", f"CC64: {len(n64)} messages" if n64 else "no CC64 at all", ped)
    log.check(mid["tempi"] == [500000], f"{tag} fixed 120 bpm", "" if mid["tempi"] == [500000] else str(mid["tempi"]))
    last = max([n[1] for n in mid["notes"]] + [t for v in mid["cc"].values() for t, _ in v], default=0)
    if length is not None:
        log.check(length >= last - 0.002, f"{tag} length_s covers the music", f"{length:.2f} s, last message {last:.2f} s")


def anchors(evs):
    """(score position, time) of the main notes; a marked roll does not decide if other notes are there"""
    pos = defaultdict(list)
    for e in evs:
        if not e.grace:
            pos[e.abs].append(e)
    out = []
    for p in sorted(pos):
        t = sorted(e.on for e in pos[p] if not e.arp) or sorted(e.on for e in pos[p])
        n = len(t)
        out.append((p, (t[(n - 1) // 2] + t[n // 2]) / 2))
    return pos, out


def time_at(anc, x):
    """time of score position x by interpolation"""
    ps = [p for p, _ in anc]
    i = min(max(bisect_left(ps, x), 1), len(ps) - 1)
    (p0, t0), (p1, t1) = anc[i - 1], anc[i]
    return t0 + float(x - p0) / float(p1 - p0) * (t1 - t0)


def table(title, cells, per=12):
    """cells: list of (label, text), printed in rows"""
    print("      " + title)
    w = max(len(t) for _, t in cells)
    for i in range(0, len(cells), per):
        row = cells[i:i + per]
        print(f"      {row[0][0]:>6} " + " ".join(f"{t:>{w}}" for _, t in row))


def check_time(log, s, evs, changes, a, tables):
    """3: order, chords, tempo"""
    tag = f"mvt {s.mvt} 3"
    pos, anc = anchors(evs)
    keys = sorted(pos)
    worst = []
    for i, p in enumerate(keys):
        for r in keys[i + 1:]:
            if r - p > 6:
                break
            for x in pos[p]:
                for y in pos[r]:
                    d = x.on - y.on
                    if d > 0:
                        tol = a.roll_tol if x.arp else a.staff_tol if x.staff == y.staff else a.hands_tol
                        worst.append((d > tol, d, f"{y.where()} sounds {d * 1e3:.0f} ms before {x.where()}"
                                      + (" (rolled)" if x.arp else "")))
    worst.sort(key=lambda w: w[:2], reverse=True)
    nbad = sum(w[0] for w in worst)
    log.check(not nbad, f"{tag} successive notes keep their order",
              f"{nbad} beyond tolerance (staff {a.staff_tol * 1e3:.0f}, hands {a.hands_tol * 1e3:.0f}, "
              f"roll {a.roll_tol * 1e3:.0f} ms); {len(worst)} swaps in all", [w[2] for w in worst], 25 if nbad else 5)
    spread = []
    for p in keys:
        t = [e for e in pos[p] if not e.arp]
        if len(t) > 1:
            lo, hi = min(t, key=lambda e: e.on), max(t, key=lambda e: e.on)
            if hi.on - lo.on > 0.0005:
                spread.append((hi.on - lo.on, f"{lo.where()} to {nn(hi.pitch)}: {(hi.on - lo.on) * 1e3:.0f} ms"))
    spread.sort(reverse=True)
    nbad = sum(d > a.spread_tol for d, _ in spread)
    log.check(not nbad, f"{tag} notes of one onset together (marked rolls excepted)",
              f"{nbad} wider than {a.spread_tol * 1e3:.0f} ms; widest" if spread else "all exactly together",
              [w for _, w in spread], max(3, min(nbad, MAXLIST)))
    have = dict(anc)
    far = [f"{e.where()}: {(e.on - have[e.abs]) * 1e3:+.0f} ms from its main note" for e in evs
           if e.grace and e.abs in have and not -1.0 <= e.on - have[e.abs] <= 0.3]
    if any(e.grace for e in evs):
        log.check(not far, f"{tag} graces next to their main note", "", far)
    if len(anc) < 3:
        return
    # tempo per bar
    order = s.unroll()
    cells = []
    for bar, v, p in order:
        t0, t1 = time_at(anc, p), time_at(anc, p + s.bars[bar][1])
        cells.append((f"{bar}" + ("'" if v > 1 else ""), f"{60 * float(s.bars[bar][1]) / (t1 - t0):.0f}" if t1 > t0 else "?"))
    if tables:
        table("tempo per bar, quarter = bpm (row label = first bar; ' = second pass)", cells)
    # jumps from beat to beat
    listed = defaultdict(list)
    for b, w in s.marks.items():
        listed[b].append((None, " ".join(w)))
    for c in changes:
        if c.get("mvt") == s.mvt:
            listed[int(c["bar"])].append((F(str(c["beat"])).limit_denominator(960) if c.get("beat") is not None else None,
                                          c.get("why", "")))
    unit = F(1, 2) if s.mvt == 2 else F(1)
    grid = []                                             # beats that carry an onset
    for bar, v, p in order:
        b = F(0)
        while b < s.bars[bar][1]:
            if p + b in have:
                grid.append((p + b, have[p + b], bar, v, b))
            b += unit
    flags, excused = [], 0
    for g0, g1, g2 in zip(grid, grid[1:], grid[2:]):
        if g2[1] <= g1[1] or g1[1] <= g0[1]:
            continue
        t0 = 60 * float(g1[0] - g0[0]) / (g1[1] - g0[1])
        t1 = 60 * float(g2[0] - g1[0]) / (g2[1] - g1[1])
        if max(t0 / t1, t1 / t0) <= 1 + a.jump:
            continue
        bar, b = g1[2], g1[4]
        ok = bar in s.fermata or any(x is None or abs(x - b) <= 1 for x, _ in listed.get(bar, []))
        ok = ok or any(x is not None and x == 0 and s.bars[bar][1] - b <= 1 for x, _ in listed.get(bar + 1, []))
        if ok:
            excused += 1
        else:
            flags.append((max(t0 / t1, t1 / t0), f"bar {bar}{chr(39) if g1[3] > 1 else ''} beat {q(b)}: {t0:.0f} -> {t1:.0f}"))
    flags.sort(reverse=True)
    log.line("WARN" if flags else "PASS", f"{tag} tempo steady from beat to beat",
             f"{len(flags)} jumps over {a.jump * 100:.0f} % ({excused} more at listed changes or fermatas)",
             [w for _, w in flags])
    # single onsets off the line between their neighbours
    out = []
    lab = {p: pos[p][0].where() for p in keys}
    ferm = {p for p in keys if pos[p][0].bar in s.fermata or pos[p][0].bar in listed}
    for (p0, t0), (p1, t1), (p2, t2) in zip(anc, anc[1:], anc[2:]):
        if t2 <= t0 or p1 in ferm or p2 - p0 > 2:
            continue
        d = t1 - (t0 + float(p1 - p0) / float(p2 - p0) * (t2 - t0))
        gap = float(min(p1 - p0, p2 - p1)) / float(p2 - p0) * (t2 - t0)
        if abs(d) > a.jump * gap and abs(d) > 0.05:
            out.append((abs(d) / gap, f"{lab[p1]}: {d * 1e3:+.0f} ms off the line between its neighbours ({abs(d) / gap:.0%} of the gap)"))
    out.sort(reverse=True)
    log.line("WARN" if out else "PASS", f"{tag} single onsets in rhythm", f"{len(out)} outliers", [w for _, w in out], 10)


def check_hands(log, s, evs):
    """4: keys per staff and span, informational"""
    tag = f"mvt {s.mvt} 4"
    many, spans = [], []
    for st in (1, 2):
        es = [e for e in evs if e.staff == st and not e.grace]
        i = 0
        while i < len(es):
            j = i
            while j < len(es) and es[j].on - es[i].on <= 0.020:
                j += 1
            grp = sorted({e.pitch for e in es[i:j]})
            if len(grp) > 5:
                many.append(f"bar {es[i].bar} beat {q(es[i].beat)} staff {st}: {len(grp)} keys {' '.join(map(nn, grp))}")
            if len(grp) > 1:
                spans.append((grp[-1] - grp[0], f"bar {es[i].bar} beat {q(es[i].beat)} staff {st}: {grp[-1] - grp[0]} "
                                                f"semitones {' '.join(map(nn, grp))}"))
            i = j
    log.line("INFO", f"{tag} more than 5 keys at once on a staff", str(len(many) or "none"), many, 10)
    spans.sort(reverse=True)
    wide = [w for d, w in spans if d > 14]
    log.line("INFO", f"{tag} spans struck at once",
             f"{len(wide)} over a ninth (14 semitones), widest {spans[0][0] if spans else 0}", wide, 8)


def bar_velocity(s, evs):
    v = defaultdict(list)
    for e in evs:
        v[e.bar, e.visit].append(e.vel)
    return {(bar, p): sum(v[bar, p]) / len(v[bar, p]) for bar, p, _ in s.unroll() if v[bar, p]}


# ------------------------------------------------------------------ audio
class Audio:
    def __init__(self, path):
        import numpy as np
        import soundfile as sf
        self.path, self.info = path, sf.info(str(path))
        self.sr = self.info.samplerate
        self.x, _ = sf.read(str(path), dtype="float32", always_2d=True)
        self.mono = self.x.mean(axis=1)
        self.dur = len(self.mono) / self.sr
        self.np = np
        self._flux = None

    def true_peak(self):
        np = self.np
        from scipy.signal import resample_poly
        top, n, pad = 0.0, 1 << 20, 256
        for ch in self.x.T:
            for i in range(0, len(ch), n):
                a = max(0, i - pad)
                y = resample_poly(ch[a:i + n + pad].astype("float64"), 4, 1)
                y = y[(i - a) * 4:(i - a + n) * 4]
                if len(y):
                    top = max(top, float(np.abs(y).max()))
        return top

    def loudness(self):
        """integrated LUFS (BS.1770) and loudness range (EBU 3342)"""
        np = self.np
        import pyloudnorm
        from scipy.signal import lfilter
        hop = self.sr // 10
        n = len(self.x) // hop
        e = np.zeros(n)
        for ch in self.x.T:
            y = ch.astype("float64")
            for f in pyloudnorm.Meter(self.sr)._filters.values():
                y = lfilter(f.b, f.a, y)
            e += (y[:n * hop].reshape(n, hop) ** 2).mean(axis=1)

        def lk(p):
            return -0.691 + 10 * np.log10(np.maximum(p, 1e-15))

        def win(k):
            c = np.concatenate([[0], np.cumsum(e)])
            return np.maximum((c[k:] - c[:-k]) / k, 0)
        if n < 4:
            return float("-inf"), 0.0
        b = win(4)
        b = b[lk(b) > -70]
        if not len(b):
            return float("-inf"), 0.0
        b = b[lk(b) > lk(b.mean()) - 10]
        lra = 0.0
        if n >= 30:
            s = win(30)
            s = s[lk(s) > -70]
            if len(s):
                s = lk(s[lk(s) > lk(s.mean()) - 20])
                lra = float(np.percentile(s, 95) - np.percentile(s, 10))
        return float(lk(b.mean())), lra

    def flat_tops(self):
        """runs of 3 or more equal samples at full scale, or at the file's own ceiling"""
        np = self.np
        out = []
        for c, ch in enumerate(self.x.T):
            pk = float(np.abs(ch).max())
            if pk < 0.25:
                continue
            a = np.abs(ch)
            hot = (a >= 0.9995) | ((a >= 0.995 * pk) & (np.abs(np.diff(ch, prepend=0)) < 1e-6))
            d = np.flatnonzero(np.diff(np.concatenate([[0], hot.astype("int8"), [0]])))
            for i, j in zip(d[::2], d[1::2]):
                if j - i >= 3:
                    out.append((i / self.sr, c, j - i))
        return sorted(out)

    def residual(self, ch, order=32, block=4096):
        """what linear prediction cannot explain: the piano's tone goes, clicks stay"""
        np = self.np
        out = np.zeros(len(ch))
        x = np.concatenate([np.zeros(order), ch.astype("float64"), np.zeros(block)])
        w = np.hanning(block)
        lag = np.abs(np.subtract.outer(np.arange(order), np.arange(order)))
        for i in range(0, len(ch), block * 256):
            n = min(256, -(-(len(ch) - i) // block))
            fr = np.lib.stride_tricks.sliding_window_view(x, block + order)[i:i + n * block:block]
            r = np.fft.irfft(np.abs(np.fft.rfft(fr[:, order:] * w, 2 * block, axis=1)) ** 2, axis=1)[:, :order + 1]
            r[:, 0] = r[:, 0] * (1 + 1e-9) + 1e-9
            c = np.linalg.solve(r[:, lag], r[:, 1:, None])[:, :, 0]
            e = fr[:, order:].copy()
            for k in range(1, order + 1):
                e -= c[:, k - 1:k] * fr[:, order - k:order - k + block]
            e = e.ravel()[:len(ch) - i]
            out[i:i + len(e)] = e
        return out

    def clicks(self, onsets):
        """isolated jumps: a burst under 2 ms in the prediction residual, far above its surroundings"""
        np = self.np
        from scipy.ndimage import uniform_filter1d
        out = []
        on = np.sort(np.asarray(onsets))
        core, w = 81, int(self.sr * 0.020) | 1
        for c, ch in enumerate(self.x.T):
            d = self.residual(ch)
            e = d * d
            local = np.maximum(uniform_filter1d(e, w) * w - uniform_filter1d(e, core) * core, 0) / (w - core)
            hit = np.flatnonzero((np.abs(d) > 1e-3) & (e > 15 ** 2 * local))
            for g in np.split(hit, np.flatnonzero(np.diff(hit) > 0.005 * self.sr) + 1) if len(hit) else []:
                i = g[np.argmax(e[g])]
                t = i / self.sr
                k = np.searchsorted(on, t + 0.012)
                masked = k > 0 and t - on[k - 1] < 0.080
                out.append((t, c, float(abs(d[i])), bool(masked)))
        return sorted(out)

    def dropouts(self, t0, t1):
        np = self.np
        z = (np.abs(self.x[int(t0 * self.sr):int(t1 * self.sr)]) == 0).all(axis=1)
        d = np.flatnonzero(np.diff(np.concatenate([[0], z.astype("int8"), [0]])))
        return [(t0 + i / self.sr, (j - i) / self.sr) for i, j in zip(d[::2], d[1::2]) if j - i > 0.02 * self.sr]

    def flux(self, rate=200):
        """onset strength at `rate` frames per second, time = frame centre"""
        if self._flux is None:
            np = self.np
            hop, n = self.sr // rate, 1024
            w = np.hanning(n)
            m = np.concatenate([np.zeros(n // 2, "float32"), self.mono, np.zeros(n, "float32")])
            fr = np.lib.stride_tricks.sliding_window_view(m, n)[::hop]
            env = np.zeros(len(fr))
            prev = None
            for i in range(0, len(fr), 4096):
                sp = np.log1p(1000 * np.abs(np.fft.rfft(fr[i:i + 4096] * w, axis=1)) / n)
                full = sp if prev is None else np.vstack([prev, sp])
                df = np.maximum(np.diff(full, axis=0), 0).sum(axis=1)
                env[i + (prev is None):i + len(sp)] = df
                prev = sp[-1:]
            k = rate // 2
            env -= np.convolve(env, np.ones(k) / k, "same")
            self._flux = (np.maximum(env, 0), self.sr / hop)
        return self._flux

    def align(self, evs, lo, hi):
        """offset (s) to add to event times, and how clear the match is"""
        np = self.np
        env, r = self.flux()
        t = np.zeros(int(max(e.on for e in evs) * r) + 2)
        for e in evs:
            t[int(round(e.on * r))] += e.vel / 127
        n = 1 << int(np.ceil(np.log2(len(env) + len(t))))
        c = np.fft.irfft(np.fft.rfft(env, n) * np.conj(np.fft.rfft(t, n)), n)
        lags = np.arange(int(lo * r), int(hi * r) + 1)
        v = c[lags % n]
        k = int(np.argmax(v))
        far = np.abs(lags - lags[k]) > 0.1 * r
        return lags[k] / r, float(v[k] / max(v[far].max(), 1e-12)) if far.any() else 0.0

    def partial_energy(self, t, width, freqs):
        np = self.np
        i, n = int(t * self.sr), int(width * self.sr)
        if i < 0 or i + n > len(self.mono):
            return None
        y = self.mono[i:i + n] * np.hanning(n)
        k = np.arange(n) / self.sr
        return np.array([abs(np.dot(y, np.exp(-2j * np.pi * f * k))) ** 2 for f in freqs]) / n ** 2


def db(x):
    import math
    return 20 * math.log10(x) if x > 0 else float("-inf")


def onset_test(au, evs, off, count=150):
    """share of loud notes whose fundamental or first partials grow at the onset, with a control"""
    np = au.np
    es = sorted([e for e in evs if not e.grace], key=lambda e: e.on)
    prev, ok = {}, []
    for e in es:
        if e.on - prev.get(e.pitch, -9) > 0.5:
            ok.append(e)
        prev[e.pitch] = e.on
    pick = []
    n = min(count, len(ok))
    for i in range(n):
        part = ok[i * len(ok) // n:(i + 1) * len(ok) // n]
        pick.append(max(part, key=lambda e: e.vel))
    ons = np.array([e.on for e in es])

    def rises(p, t):
        w = 0.2 if p < 55 else 0.1
        f = [440 * 2 ** ((p - 69) / 12) * k for k in (1, 2, 3)]
        a, b = au.partial_energy(t - 0.012 - w, w, f), au.partial_energy(t + 0.008, w, f)
        if a is None or b is None:
            return None
        g = 10 * np.log10((b + 1e-13) / (a + 1e-13))
        return g[0] >= 3 or 10 * np.log10((b.sum() + 1e-13) / (a.sum() + 1e-13)) >= 3

    hit = tot = ch = ct = 0
    lost = []
    for e in pick:
        r = rises(e.pitch, e.on + off)
        if r is None:
            continue
        tot += 1
        hit += bool(r)
        if not r:
            lost.append(f"{e.where()} at {e.on + off:.2f} s, velocity {e.vel}")
        i, j = np.searchsorted(ons, [e.on - 0.25, e.on + 0.25])
        near = {x.pitch + d for x in es[i:j] for d in (0, 12, 19, 24, 28, 31, 34, 36)}
        free = [p for p in range(48, 90) if not any(p + a + b in near for a in (0, 12, 19) for b in (-1, 0, 1))]
        if free:
            r = rises(min(free, key=lambda p: abs(p - e.pitch)), e.on + off)
            if r is not None:
                ct += 1
                ch += bool(r)
    return hit, tot, ch, ct, lost


def check_audio(log, path, which, scores, events, a, tables):
    import numpy as np
    au = Audio(path)
    tag = f"{path.name}"
    print(f"\n-- audio {path} ({'all movements' if which == 'full' else 'mvt ' + str(which)})")
    bits = {"PCM_16": 16, "PCM_24": 24, "PCM_32": 32, "FLOAT": 32, "DOUBLE": 64}.get(au.info.subtype, 0)
    log.check(au.sr >= 44100 and bits >= 24 and au.info.channels == 2, f"{tag} format",
              f"{au.sr} Hz, {au.info.subtype}, {au.info.channels} channels, {au.dur:.2f} s")
    mvts = [m for m in MVTS if m in events] if which == "full" else [which] if which in events else []
    # position of each movement in the file
    off, onsets, floor = {}, [], 0.0
    for m in mvts:
        last = max(e.off for e in events[m])
        first = min(e.on for e in events[m])
        hi = max(au.dur - last + 1.0, floor + 1.0) if which == "full" else 30.0
        o, clear = au.align(events[m], floor - first - 0.5 if which == "full" else -first - 0.5, hi)
        off[m] = o
        onsets += [e.on + o for e in events[m]]
        floor = o + last
        log.line("PASS" if clear > 1.05 else "WARN", f"{tag} mvt {m} found in the audio",
                 f"event time + {o:.3f} s, match {clear:.2f} times the next best")
        log.check(floor <= au.dur + 0.05, f"{tag} mvt {m} not cut off", f"last key up {floor:.2f} s of {au.dur:.2f} s")
    # levels
    pk, tp = float(np.abs(au.x).max()), au.true_peak()
    lufs, lra = au.loudness()
    log.check(pk < 1.0, f"{tag} sample peak below full scale", f"{db(pk):.2f} dBFS")
    log.check(db(tp) <= a.true_peak + 0.05, f"{tag} true peak", f"{db(tp):.2f} dBTP (limit {a.true_peak:.1f})")
    log.line("INFO", f"{tag} loudness", f"{lufs:.1f} LUFS integrated, LRA {lra:.1f} LU")
    side = path.with_suffix(".json")
    if side.exists():
        found = []

        def walk(o, key=""):
            if isinstance(o, dict):
                for k, v in o.items():
                    walk(v, f"{key}.{k}" if key else str(k))
            elif isinstance(o, (int, float)) and not isinstance(o, bool) and \
                    re.search(r"lufs|lra|peak|dbtp|loud", key, re.I):
                found.append(f"{key} = {o:g}")
        try:
            walk(json.loads(side.read_text(encoding="utf-8")))
            log.line("INFO", f"{side.name} states", "; ".join(found[:12]) or "no level values")
        except ValueError as x:
            log.line("WARN", f"{side.name}", f"unreadable: {x}")
    flat = au.flat_tops()
    log.check(not flat, f"{tag} no clipping", f"{len(flat)} runs of 3 or more samples at the ceiling" if flat else "",
              [f"{t:.3f} s channel {c + 1}: {n} samples" for t, c, n in flat], 8)
    cl = au.clicks(onsets)
    free = [c for c in cl if not c[3]]
    log.check(not free, f"{tag} no clicks", f"{len(free)} away from note onsets ({len(cl) - len(free)} sharp attacks at onsets not counted)",
              [f"{t:.3f} s channel {c + 1}: jump {db(j):.0f} dBFS" for t, c, j, _ in free], 12)
    dc = [float(ch.astype("float64").mean()) for ch in au.x.T]
    log.check(max(map(abs, dc)) < 1e-3, f"{tag} no DC offset", ", ".join(f"{d:+.1e}" for d in dc))
    # start and end
    hop = au.sr // 100
    n = len(au.mono) // hop
    lev = np.sqrt((au.x[:n * hop].astype("float64") ** 2).max(axis=1).reshape(n, hop).mean(axis=1))
    loud = np.flatnonzero(lev > 10 ** (-60 / 20))
    if len(loud):
        head, tail = loud[0] / 100, au.dur - (loud[-1] + 1) / 100
        edge = max(db(float(np.abs(au.x[:hop]).max())), db(float(np.abs(au.x[-hop:]).max())))
        log.check(head <= 5 and tail <= 15 and edge < -50, f"{tag} silence at start and end",
                  f"{head:.2f} s before, {tail:.2f} s after (-60 dBFS), first and last 10 ms peak {edge:.0f} dBFS")
    else:
        log.check(False, f"{tag} is not silent")
        return
    if onsets:
        z = []
        for m in mvts:
            es = events[m]
            z += au.dropouts(min(e.on for e in es) + off[m] + 0.05, min(max(e.off for e in es) + off[m], au.dur))
        log.check(not z, f"{tag} no dropouts (digital zero inside the music)", "", [f"{t:.3f} s for {d * 1e3:.0f} ms" for t, d in z], 8)
    # 5: dynamics, and the onset test
    c2 = np.concatenate([[0], np.cumsum((au.x.astype("float64") ** 2).mean(axis=1))])
    for m in mvts:
        s, evs = scores[m], events[m]
        vel = bar_velocity(s, evs)
        _, anc = anchors(evs)
        rms, cells = {}, []
        for bar, v, p in s.unroll():
            t0, t1 = (time_at(anc, x) + off[m] for x in (p, p + s.bars[bar][1]))
            i, j = int(max(t0, 0) * au.sr), int(min(t1, au.dur) * au.sr)
            if j > i:
                rms[bar, v] = 10 * np.log10(max((c2[j] - c2[i]) / (j - i), 1e-12))
                cells.append((f"{bar}" + ("'" if v > 1 else ""), f"{rms[bar, v]:.0f}"))
        if tables:
            table(f"mvt {m} loudness per bar, dB RMS", cells)
        k = [x for x in vel if x in rms]
        r = float(np.corrcoef([vel[x] for x in k], [rms[x] for x in k])[0, 1]) if len(k) > 2 else 0.0
        rk = [np.argsort(np.argsort([d[x] for x in k])) for d in (vel, rms)]
        rs = float(np.corrcoef(*rk)[0, 1]) if len(k) > 2 else 0.0
        log.line("PASS" if r >= 0.6 else "WARN", f"{tag} mvt {m} 5 loudness follows velocity",
                 f"correlation per bar {r:.2f} (rank {rs:.2f}), range {max(rms.values()) - min(rms.values()):.0f} dB")
        hit, tot, ch, ct, lost = onset_test(au, evs, off[m])
        log.line("INFO", f"{tag} mvt {m} 6 onsets heard",
                 f"{hit}/{tot} = {hit / max(tot, 1):.0%} of loud notes rise at their partials; "
                 f"control with unplayed pitches {ch}/{ct} = {ch / max(ct, 1):.0%}", lost, 6)


def which_mvt(name):
    m = re.search(r"(?:mvt|mov|movement|sonatine)[ _-]?([123])(?!\d)", name, re.I)
    if m:
        return int(m[1])
    m = re.search(r"(?:^|[_-])(iii|ii|i|[123])(?=[_.-]|$)", name, re.I)
    return {"i": 1, "ii": 2, "iii": 3}.get(m[1].lower()) or int(m[1]) if m else "full"


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=PIECE)
    ap.add_argument("--score-report", action="store_true", help="only report on the MusicXML")
    ap.add_argument("--raw", action="store_true", help="ignore score_fixes.py (with --score-report)")
    ap.add_argument("--no-audio", action="store_true")
    ap.add_argument("--no-tables", action="store_true")
    ap.add_argument("--wav", action="append", default=[], metavar="[mvtN=|full=]PATH")
    ap.add_argument("--mvt", type=int, choices=MVTS, action="append", help="only this movement (repeatable)")
    ap.add_argument("--staff-tol", type=float, default=0.010, help="order swap allowed inside a staff, s")
    ap.add_argument("--hands-tol", type=float, default=0.040, help="order swap allowed between staves, s")
    ap.add_argument("--roll-tol", type=float, default=0.250, help="order swap allowed after a marked roll, s")
    ap.add_argument("--spread-tol", type=float, default=0.120, help="spread allowed at one onset, s")
    ap.add_argument("--jump", type=float, default=0.25, help="tempo jump that is flagged")
    ap.add_argument("--true-peak", type=float, default=-1.0, help="limit in dBTP")
    a = ap.parse_args()
    root, log = a.root.resolve(), Log()

    def pick(rel):
        return next((r / rel for r in (root, PIECE) if (r / rel).exists()), None)

    src, fx = pick("source/tpc"), pick("scripts/score_fixes.py")
    fixes = [] if a.raw or fx is None else load_literal(fx, "FIXES")
    again = [] if a.raw or fx is None else load_literal(fx, "RESTRUCK", [])
    print(f"root   {root}\nscore  {src}\nfixes  {fx if fixes else 'none'} ({len(fixes)}, restruck {len(again)})")
    scores = {m: Score(src / f"Sonatine{m}.xml", m, fixes, again) for m in a.mvt or MVTS}
    for s in scores.values():
        s.unroll()
    errs = [x for s in scores.values() for x in s.fix_errors]
    errs += [f"mvt {f['mvt']}: no such movement" for f in fixes if f["mvt"] not in MVTS]
    if fixes or again:
        log.check(not errs, "0 every fix applies to the score", f"{len(fixes)} fixes, {len(again)} restruck", errs)
        for x in (x for s in scores.values() for x in s.fix_msgs):
            print("        note: " + x)
    if a.score_report:
        score_report(scores)
        return 1 if log.count["FAIL"] else 0

    tc = root / "midi/tempo_changes.json"
    changes = json.loads(tc.read_text(encoding="utf-8")) if tc.exists() else []
    events = {}
    for m, s in scores.items():
        ej, mf = root / f"midi/mvt{m}.events.json", root / f"midi/jobs/mvt{m}.mid"
        print(f"\n-- mvt {m}")
        if not ej.exists():
            log.check(False, f"mvt {m} events file", f"{ej} is missing")
            continue
        evs, bad = load_events(ej, s)
        check_notes(log, s, evs, bad)
        if not evs:
            continue
        events[m] = evs
        if mf.exists():
            jobs = root / "midi/jobs.json"
            check_midi(log, s, evs, load_midi(mf), job_length(jobs, m) if jobs.exists() else None)
        else:
            log.check(False, f"mvt {m} MIDI file", f"{mf} is missing")
        check_time(log, s, evs, changes, a, not a.no_tables)
        check_hands(log, s, evs)
        if not a.no_tables:
            vel = bar_velocity(s, evs)
            table("5 mean velocity per bar", [(f"{b}" + ("'" if v > 1 else ""), f"{x:.0f}") for (b, v), x in vel.items()])

    if not a.no_audio:
        wavs = []
        for w in a.wav:
            m = re.match(r"(mvt([123])|full)=(.+)", w)
            wavs.append((Path(m[3]), int(m[2]) if m[2] else "full") if m else (Path(w), which_mvt(Path(w).stem)))
        if not wavs and (root / "renders").is_dir():
            wavs = [(p, which_mvt(p.stem)) for p in sorted((root / "renders").glob("*.wav"))]
        if not wavs:
            log.check(False, "audio files", f"none in {root / 'renders'} (use --wav or --no-audio)")
        for p, which in wavs:
            if not p.exists():
                log.check(False, "audio file", f"{p} is missing")
            elif which == "full" or which in scores:
                check_audio(log, p, which, scores, events, a, not a.no_tables)

    n = log.count
    print(f"\n{'FAILED' if n['FAIL'] else 'ALL PASSED'}: {n['PASS']} pass, {n['FAIL']} fail, {n['WARN']} warn, {n['INFO']} info")
    for t in log.failed:
        print("  FAIL " + t)
    return 1 if n["FAIL"] else 0


if __name__ == "__main__":
    sys.exit(main())
