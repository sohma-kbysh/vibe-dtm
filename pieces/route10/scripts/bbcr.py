#!/usr/bin/env python3
"""
bbcr.py -- the strings: BBC Symphony Orchestra Discover through the repository's
dtm/bbc.py (headless state loading, measured attack curves and onset times).

  long presets   (bbc_violin1, bbc_bass, ...): the job's notes in monophonic lanes,
                 so that the inverted attack swell (bbc.attack_gain) of one note
                 does not lift another; CC1 = the note's velocity (the dynamic
                 layer); the audio moved earlier by bbc.advance_ms
  short presets  (*_stacc: spiccato; *_pizz: pizzicato, chosen by articulation index
                 as in pieces/route6): two alternating lanes, velocity = dynamic,
                 each note cut after its written length or at the next note
                 (a short patch plays its whole sample), moved earlier by its
                 measured onset (states/onsets.json, measured here once)

    python bbcr.py onsets     # (re)measure the short presets' onsets
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import mido
import numpy as np

from _paths import ROOT  # also puts dtm/ on sys.path

import bbc

SR = 44100
STATES = ROOT / "states"
ONSETS = STATES / "onsets.json"
EXTRA = {   # preset: (patch, articulation index); Discover strings: Long, Spiccato, Pizzicato, ...
    "bbc_violin1_pizz": ("Strings_Violins_1", 2),
    "bbc_cello_pizz": ("Strings_Celli", 2),
    "bbc_bass_pizz": ("Strings_Basses", 2),
    "bbc_violin2_pizz": ("Strings_Violins_2", 2),
    "bbc_viola_pizz": ("Strings_Violas", 2),
    "bbc_violin1_trem": ("Strings_Violins_1", 3),             # strings: ..., Tremolo
    "bbc_violin2_trem": ("Strings_Violins_2", 3),
    "bbc_viola_trem": ("Strings_Violas", 3),
    "bbc_cello_trem": ("Strings_Celli", 3),
    "bbc_piccolo": ("Woodwinds_Piccolo", 0),                  # Discover woodwinds: Long, Short
    "bbc_piccolo_stacc": ("Woodwinds_Piccolo", 1),
    "bbc_harp": ("Percussion_Harp_and_Celeste", 0),
    "bbc_timpani": ("Percussion_Percussion", 0),
}
HITS = ("bbc_harp", "bbc_timpani")   # struck / plucked: let ring, no gate
KEY_OFFSET = {"bbc_timpani": 12}     # Discover's timpani sound pitch P on key P + 12 (keys 48-: C2-)
GATE = {    # short presets: floor dB after the cut, fade s, shortest sounding s
    "stacc": (-14.0, 0.03, 0.06),
    "pizz": (-22.0, 0.08, 0.22),
    "hit": (0.0, 0.05, 0.0),
}
_tmpl = None


def select_index(xml: str, idx: int) -> str:
    parts = re.split(r"(<ARTIC>)", xml)
    out = [parts[0]]
    for j, k in enumerate(range(1, len(parts), 2)):
        body = re.sub(r'(<SETTING id="a_active" value=")[^"]*(")',
                      rf'\g<1>{2 if j == idx else 0}\g<2>', parts[k + 1], count=1)
        out += [parts[k], body]
    return "".join(out)


def state_path(preset: str) -> Path:
    if preset in bbc.PRESETS:
        return bbc.STATE_DIR / f"{preset}.state"
    p = STATES / f"{preset}.state"
    if not p.exists():
        global _tmpl
        if _tmpl is None:
            _tmpl = bbc._component_template()
        patch, idx = EXTRA[preset]
        STATES.mkdir(parents=True, exist_ok=True)
        p.write_bytes(bbc.build_state(select_index(bbc.patch_xml(patch), idx), _tmpl))
    return p


bbc.state_path = state_path          # bbc.render_midi looks it up at call time


def kind(preset: str) -> str:
    if preset in HITS:
        return "hit"
    return "pizz" if preset.endswith("_pizz") else "stacc" if preset.endswith("_stacc") else "long"


def lane_midi(notes, path: Path, long_: bool, cc1: int) -> None:
    """notes [(on s, off s, pitch, velocity)] -> absolute-time MIDI (120 bpm, 480 tpq)"""
    mf = mido.MidiFile(ticks_per_beat=480)
    tr = mido.MidiTrack()
    mf.tracks.append(tr)
    tr.append(mido.MetaMessage("set_tempo", tempo=500000, time=0))
    ev = [(0, 0, mido.Message("control_change", control=11, value=100)),
          (0, 0, mido.Message("control_change", control=1, value=cc1))]
    for on, off, p, v in notes:
        a = round(on * 960)
        if long_:
            ev.append((max(0, a - 10), 1, mido.Message("control_change", control=1, value=int(np.clip(v, 1, 127)))))
        ev.append((a, 3, mido.Message("note_on", note=p, velocity=int(np.clip(v, 1, 127)))))
        ev.append((round(off * 960), 2, mido.Message("note_off", note=p, velocity=0)))
    now = 0
    for tk, _, m in sorted(ev, key=lambda e: (e[0], e[1])):
        tr.append(m.copy(time=tk - now))
        now = tk
    mf.save(path)


def lanes_of(notes, long_: bool):
    if not long_:
        return [ln for ln in (notes[0::2], notes[1::2]) if ln]
    lanes = []
    for n in notes:
        for ln in lanes:
            if ln[-1][1] <= n[0] + 0.01:
                ln.append(n)
                break
        else:
            lanes.append([n])
    return lanes


def short_onset_ms(preset: str) -> float:
    d = json.loads(ONSETS.read_text()) if ONSETS.exists() else {}
    if preset not in d:
        d[preset] = measure_onset(preset)
        STATES.mkdir(parents=True, exist_ok=True)
        ONSETS.write_text(json.dumps(d, indent=1))
    return d[preset]


def measure_onset(preset: str) -> float:
    """time from note-on to -10 dB of the note's peak, median of five notes"""
    mid = {"violin1": 67, "violin2": 67, "viola": 60, "cello": 50, "bass": 40, "harp": 60,
           "timpani": 57}.get(preset.replace("bbc_", "").split("_")[0], 60)
    STATES.mkdir(parents=True, exist_ok=True)
    tmp = STATES / "_onset.mid"
    notes = [(0.5 + 1.5 * i, 0.5 + 1.5 * i + 0.3, mid + d, 90) for i, d in enumerate((-5, -2, 0, 3, 7))]
    lane_midi(notes, tmp, False, 90)
    x = bbc.render_midi(preset, tmp, 8.5).mean(1)
    env = np.sqrt(np.convolve(x ** 2, np.ones(110) / 110, "same"))
    ts = []
    for on, *_ in notes:
        e = env[int(on * SR):int((on + 1.0) * SR)]
        ts.append(1000 * np.argmax(e > e.max() * 10 ** (-10 / 20)) / SR)
    tmp.unlink(missing_ok=True)
    if preset == "bbc_timpani":                  # which pitch the patch sounds for a key
        f = []
        for on, *_ in notes:                       # strongest spectral peak 40-400 Hz
            seg = x[int((on + 0.08) * SR):int((on + 0.9) * SR)]
            sp = np.abs(np.fft.rfft(seg * np.hanning(len(seg)), 1 << 16))
            fr = np.fft.rfftfreq(1 << 16, 1 / SR)
            k = (fr > 40) & (fr < 400)
            f.append(fr[k][np.argmax(sp[k])])
        print("timpani keys", [n[2] for n in notes], "sound", [round(float(69 + 12 * np.log2(v / 440)), 1) for v in f])
    return round(float(np.median(ts)), 1)


def short_gate(lane, every_on, n: int, adv_s: float, k: str) -> np.ndarray:
    """render-time gain for one lane of a short patch: open from the note-on, held to
    the written end (at least the shortest sounding), never past the next note of the
    whole part, then a fade to the floor"""
    floor_db, fade_s, min_s = GATE[k]
    floor = 10 ** (floor_db / 20)
    g = np.full(n, floor, np.float32)
    fade = int(fade_s * SR)
    ramp = floor + (1 - floor) * 0.5 * (1 + np.cos(np.linspace(0, np.pi, fade)))
    for on, off, p, v in lane:
        nxt = every_on[np.searchsorted(every_on, on + 0.02)] if on + 0.02 < every_on[-1] else None
        end = max(off, on + min_s) + adv_s
        if nxt is not None:
            end = min(end, nxt + adv_s - fade_s * 0.5)
        a, b = max(0, int((on - 0.005) * SR)), min(n, int(max(end, on + adv_s + 0.04) * SR))
        seg = np.concatenate([np.ones(max(0, b - a)), ramp])[:max(0, min(n, b + fade) - a)]
        g[a:a + len(seg)] = np.maximum(g[a:a + len(seg)], seg)
    return g


def render(preset: str, midi: Path, out_wav: Path, seconds: float) -> int:
    """render a job MIDI (absolute time) with one BBC preset; returns the advance in samples
    already applied (0: the WAV is on the beat)"""
    import soundfile as sf
    m = mido.MidiFile(midi)
    notes, t, on = [], 0.0, {}
    for msg in mido.merge_tracks(m.tracks):
        t += mido.tick2second(msg.time, m.ticks_per_beat, 500000)
        if msg.type == "note_on" and msg.velocity > 0:
            on[msg.note] = (t, msg.velocity)
        elif msg.type in ("note_on", "note_off") and msg.note in on:
            s, v = on.pop(msg.note)
            notes.append((s, t, msg.note + KEY_OFFSET.get(preset, 0), v))
    notes.sort()
    k = kind(preset)
    long_ = k == "long"
    adv_s = (bbc.advance_ms(preset) if long_ else short_onset_ms(preset)) / 1000.0
    every_on = np.array(sorted({round(n[0], 4) for n in notes}))
    cc1 = int(np.median([n[3] for n in notes]))
    lanes_dir = out_wav.parent / "lanes"
    lanes_dir.mkdir(exist_ok=True)
    x = None
    for i, ln in enumerate(lanes_of(notes, long_)):
        p = lanes_dir / f"{out_wav.stem}_{i}.mid"
        lane_midi(ln, p, long_, cc1)
        best = None
        for _ in range(3):                     # Discover sometimes drops a note: render again
            y = bbc.render_midi(preset, p, seconds)
            mono = y.mean(1)
            bad = [s for s, e, *_ in ln
                   if np.sqrt(np.mean(mono[int((s + 0.05) * SR):int(min(e, s + 0.4) * SR)] ** 2) + 1e-20) < 1e-4]
            if best is None or len(bad) < len(best[1]):
                best = (y, bad)
            if not bad:
                break
        y = best[0]
        if long_:
            y = y * bbc.attack_gain(preset, [n[0] for n in ln], len(y), [n[2] for n in ln])[:, None]
        else:
            y = y * short_gate(ln, every_on, len(y), adv_s, k)[:, None]
        x = y if x is None else x + y
    adv = int(round(adv_s * SR))
    x = np.concatenate([x[adv:], np.zeros((adv, 2), np.float32)]).astype(np.float32)
    sf.write(out_wav, x, SR, subtype="FLOAT")
    return 0


if __name__ == "__main__":
    if sys.argv[1:] == ["onsets"]:
        ONSETS.unlink(missing_ok=True)
        for pr in ("bbc_bass_pizz", "bbc_cello_pizz", "bbc_violin1_pizz", "bbc_violin1_stacc"):
            print(pr, short_onset_ms(pr), "ms")
