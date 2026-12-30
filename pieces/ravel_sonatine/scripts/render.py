#!/usr/bin/env python3
"""
render.py -- render the movements in midi/jobs.json into _render_cache.nosync/jobs/<name>.wav
(44.1 kHz stereo float, until the last sound has died away).

The piano is piano.py's voiced Salamander, played by sfizz_render.  Each movement is rendered as
GROUPS runs, every GROUPS-th key each, and summed: sfizz has at most 256 voices, and its voices
add up linearly, so this is one piano with GROUPS x 256.  On the way to sfizz the MIDI gets
  - one CC102 / CC103 for each time the pedal goes down / up (piano.py's pedal noise)
  - no key-up for a key struck again under the pedal: each would leave one more copy of the release
    resonance for the moment the pedal comes up (16 strikes: +23 dB)

A movement is rendered again only when its MIDI, the piano or the settings have changed (the hash
is kept next to the WAV); --force renders everything.

    python render.py [--force] [--midi DIR] [mvt1 ...]     DIR holds jobs.json (default: midi/)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import mido
import numpy as np
import soundfile as sf

import piano
from _paths import REPO, ROOT

CACHE = ROOT / "_render_cache.nosync" / "jobs"
SFIZZ = REPO / "_tools.nosync" / "bin" / "sfizz_render"
SR = 44100                  # as every piece here (the samples are 48 kHz)
QUALITY = 7                 # sfizz's resampling: 1 linear ... 3 sinc 8 ... 10 sinc 72 points
VOICES = 256                # sfizz's maximum
GROUPS = 4
PROCESSES = 12


def job_hash(midi: Path, tag: str) -> str:
    h = hashlib.sha1(midi.read_bytes() + Path(__file__).read_bytes())
    h.update(f"{tag} {SFIZZ.stat().st_size} {SFIZZ.stat().st_mtime_ns}".encode())
    return h.hexdigest()


def read(midi: Path):
    """-> (MidiFile, [(tick, order, message)] of notes and CC64)"""
    mf = mido.MidiFile(midi)
    ev = []
    for tr in mf.tracks:
        t = 0
        for m in tr:
            t += m.time
            if m.type in ("note_on", "note_off", "set_tempo") or (m.type == "control_change" and m.control == 64):
                ev.append((t, len(ev), m))
    return mf, sorted(ev, key=lambda e: e[:2])


def split(midi: Path, stem: Path) -> list[Path]:
    """the MIDI of each key group"""
    mf, ev = read(midi)
    ped = [(t, k, m.value) for t, k, m in ev if m.type == "control_change"]
    noise, down = [], False
    for t, k, v in ped:                                 # with some play: a half pedal makes no noise
        if (not down and v >= piano.FREE) or (down and v <= piano.DAMPED):
            down = not down
            for x in (127, 0):
                noise.append((t, k, mido.Message("control_change", control=102 if down else 103, value=x)))
    drop, keys = set(), {}
    pt = np.array([p[0] for p in ped] or [0])
    pv = np.array([p[2] for p in ped] or [0])
    for t, k, m in ev:                                  # key-ups under the pedal before the next strike
        if m.type == "set_tempo" or m.type == "control_change":
            continue
        if m.type == "note_on" and m.velocity:
            if m.note in keys:
                t0, k0 = keys.pop(m.note)
                a = max(0, np.searchsorted(pt, t0, "right") - 1)
                if len(ped) and pt[a] <= t0 and pv[a:np.searchsorted(pt, t, "right")].min() >= piano.LAND:
                    drop.add(k0)
        else:
            keys[m.note] = (t, k)
    out = []
    for g in range(GROUPS):
        mine = [e for e in ev if e[1] not in drop and (e[2].type in ("set_tempo", "control_change") or e[2].note % GROUPS == g)]
        if g == 0:
            mine = sorted(mine + noise, key=lambda e: e[:2])
        tr, last = mido.MidiTrack(), 0
        for t, _, m in mine:
            tr.append(m.copy(time=t - last))
            last = t
        f = mido.MidiFile(ticks_per_beat=mf.ticks_per_beat)
        f.tracks.append(tr)
        out.append(stem.with_name(f"{stem.name}~{g}.mid"))
        f.save(out[-1])
    return out


def sfizz(midi: Path) -> tuple[np.ndarray, int]:
    """-> (audio, voices used at most)"""
    wav, log = midi.with_suffix(".tmp.wav"), midi.with_suffix(".csv")
    r = subprocess.run([str(SFIZZ), "--sfz", str(piano.OUT), "--midi", str(midi), "--wav", str(wav), "--log", str(log),
                        "-s", str(SR), "-q", str(QUALITY), "-p", str(VOICES), "-b", "256"], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"{midi.name}: {r.stderr[-500:]}")
    x, sr = sf.read(wav, dtype="float32", always_2d=True)
    assert sr == SR
    voices = int(np.genfromtxt(log, delimiter=",", names=True)["NumVoices"].max())
    for p in (wav, log, midi):
        p.unlink()
    return x, voices


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--midi", type=Path, default=ROOT / "midi")
    a = ap.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    tag = piano.write()
    todo, t0 = {}, time.time()
    with ThreadPoolExecutor(PROCESSES) as px:
        for name, job in json.loads((a.midi / "jobs.json").read_text()).items():
            if a.names and name not in a.names:
                continue
            h, meta = job_hash(a.midi / job["midi"], tag), CACHE / f"{name}.json"
            if not a.force and meta.exists() and (CACHE / f"{name}.wav").exists() and json.loads(meta.read_text())["hash"] == h:
                print(f"  {name:5s} cached")
                continue
            todo[name] = (h, job, [px.submit(sfizz, m) for m in split(a.midi / job["midi"], CACHE / name)])
        for name, (h, job, runs) in todo.items():
            parts = [r.result() for r in runs]
            x = np.zeros((max(len(p) for p, _ in parts), 2), np.float32)
            for p, _ in parts:
                x[:len(p)] += p
            voices = [v for _, v in parts]
            sf.write(CACHE / f"{name}.wav", x, SR, subtype="FLOAT")
            info = dict(hash=h, length_s=job["length_s"], voices=voices)
            (CACHE / f"{name}.json").write_text(json.dumps(info))
            print(f"  {name:5s} rendered, {len(x) / SR:6.1f} s (last pedal-up {job['length_s']:.1f} s), peak "
                  f"{20 * np.log10(np.abs(x).max() + 1e-12):5.1f} dBFS, voices {max(voices)} of {VOICES} at most"
                  + ("  <- NOTES CUT: raise GROUPS" if max(voices) >= VOICES else ""), flush=True)
    if todo:
        print(f"  {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
