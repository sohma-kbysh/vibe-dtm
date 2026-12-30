#!/usr/bin/env python3
"""
render.py -- render midi/jobs.json into _render_cache.nosync/jobs/<name>.wav
(44.1 kHz stereo float, every job the same length: the end of the fade + TAIL_S).

  engine "sf2"     a SoundFont preset through FluidSynth (reverb and chorus off;
                   the job MIDI selects bank / program, drums on channel 10)
  engine "sfizz"   an SFZ through sfizz_render; a job "release" replaces the SFZ's
                   ampeg_release (a copy with absolute sample paths is written to
                   _render_cache.nosync/<name>.sfz)
  engine "plugin"  a VST2 / VST3 instrument through DawDreamer (dtm/plugin.py)
  engine "sso"     Spitfire Symphony Orchestra Discover (dtm/sso.py); moved earlier
                   by the patch's onset time (sso.advance_ms)
  engine "bbc"     BBC Symphony Orchestra Discover (scripts/bbcr.py: lanes, attack
                   compensation, short-note gate, onset advance)
  engine "synth"   scripts/synth.py

A job is rendered again only when its MIDI, instrument or settings have changed
(the hash is kept next to the WAV); --force renders everything.

    python render.py [--force] [-j N] [job ...]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf

from _paths import REPO, ROOT  # also puts dtm/ on sys.path

# ROUTE10_SET=orig: the game's own version (build_orig.py), jobs and stems apart from the Smash mockup's
SET = os.environ.get("ROUTE10_SET", "")
CACHE = ROOT / "_render_cache.nosync" / (f"jobs_{SET}" if SET else "jobs")
JOBS = ROOT / "midi" / SET / "jobs.json" if SET else ROOT / "midi" / "jobs.json"
SFIZZ = REPO / "_tools.nosync" / "bin" / "sfizz_render"
SR = 44100
TAIL_S = 4.0                 # after the last note-off of the song
FLUID_GAIN = 0.5


def instrument_bytes(job: dict) -> bytes:
    """what the job's sound depends on, besides its MIDI"""
    e = job["engine"]
    if e == "sf2":
        p = REPO / job["sf2"]
        return f"{p} {p.stat().st_size} {p.stat().st_mtime_ns}".encode()
    if e == "sfizz":
        return path_of(job["sfz"]).read_bytes()
    if e == "synth":
        return (ROOT / "scripts" / "synth.py").read_bytes()
    if e == "plugin":
        return str(Path(os.path.expanduser(job["plugin"]))).encode()
    if e == "bbc":
        return (ROOT / "scripts" / "bbcr.py").read_bytes()
    return b""


def path_of(p: str) -> Path:
    q = Path(os.path.expanduser(p))
    return q if q.is_absolute() else REPO / q


def job_hash(job: dict, song_end: float) -> str:
    h = hashlib.sha1((ROOT / job["midi"]).read_bytes())
    h.update(instrument_bytes(job))
    keys = sorted(k for k in job if k not in ("notes", "end"))
    h.update(" ".join(f"{k}={job[k]}" for k in keys).encode())
    h.update(f"{song_end} {TAIL_S} {FLUID_GAIN}".encode())
    return h.hexdigest()


def sfz_copy(job: dict) -> Path:
    """the job's SFZ with absolute sample paths (and its release, if the job sets one)"""
    src = path_of(job["sfz"])
    text = src.read_text(errors="replace")
    if "release" in job:
        text = re.sub(r"ampeg_release=[0-9.]+", f"ampeg_release={job['release']}", text)
    if "default_path=" in text:
        text = re.sub(r"(?m)default_path=(.+?)\s*$",
                      lambda m: "default_path=" + str((src.parent / m.group(1).replace("\\", "/")).resolve()) + "/",
                      text)
        text = re.sub(r"(?m)^(\s*)sample=(.+)$", lambda m: m.group(1) + "sample=" + m.group(2).replace("\\", "/"), text)
    else:
        text = re.sub(r"(?m)^(\s*)sample=(.+)$",
                      lambda m: m.group(1) + "sample=" + str((src.parent / m.group(2).strip().replace("\\", "/")).resolve()),
                      text)
    dst = CACHE.parent / f"{job['name']}{'_' + SET if SET else ''}.sfz"
    dst.write_text(f"// {job['sfz']} (render.py)\n" + text)
    return dst


def expression_gain(events: list, n: int, ramp_s: float = 0.005) -> np.ndarray:
    """a job's expression [(s, CC11 value)] as gain per sample: 40 log10 (v / 127) dB (GS),
    each step reached over ramp_s"""
    g = np.ones(n, np.float32)
    level = 1.0
    for k, (t, v) in enumerate(events):
        a = int(t * SR)
        if a >= n:                                  # after the end of the song
            break
        b = min(n, int(events[k + 1][0] * SR)) if k + 1 < len(events) else n
        new = (v / 127) ** 2
        r = min(int(ramp_s * SR), max(1, b - a))
        g[a:a + r] = np.linspace(level, new, r)
        g[a + r:b] = new
        level = new
    return g


def render(job: dict, song_end: float) -> tuple[str, float]:
    out = CACHE / f"{job['name']}.wav"
    midi = ROOT / job["midi"]
    n = int(round((song_end + TAIL_S) * SR))
    adv = 0
    e = job["engine"]
    if e == "sf2":
        r = subprocess.run(["fluidsynth", "-ni", "-q", "-R", "0", "-C", "0", "-g", str(FLUID_GAIN), "-r", str(SR),
                            "-O", "float", "-T", "wav", "-F", str(out), str(REPO / job["sf2"]), str(midi)],
                           capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"{job['name']}: {r.stderr[-500:]}")
    elif e == "sfizz":
        r = subprocess.run([str(SFIZZ), "--sfz", str(sfz_copy(job)), "--midi", str(midi), "--wav", str(out),
                            "-s", str(SR), "-q", "3", "-p", "256", "-b", "256"], capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"{job['name']}: {r.stderr[-500:]}")
    elif e == "plugin":
        import plugin
        plugin.render_midi(path_of(job["plugin"]), midi, out, song_end, TAIL_S, transpose=job.get("transpose", 0))
    elif e == "sso":
        import sso
        sso.render_job(job["preset"], midi, out, song_end, TAIL_S)
        adv = int(round(sso.advance_ms(job["preset"]) * SR / 1000.0))
    elif e == "bbc":
        import bbcr
        bbcr.render(job["preset"], midi, out, song_end + TAIL_S)
    elif e == "synth":
        import synth
        synth.render(job, midi, out, song_end + TAIL_S)
    else:
        raise ValueError(e)
    x, sr = sf.read(out, dtype="float32", always_2d=True)
    assert sr == SR, (job["name"], sr)
    if x.shape[1] == 1:
        x = np.repeat(x, 2, axis=1)
    x = x[adv:, :2]
    x = np.concatenate([x, np.zeros((max(0, n - len(x)), 2), np.float32)])[:n]
    if "expression" in job:
        x = x * expression_gain(job["expression"], n)[:, None]
    sf.write(out, x, SR, subtype="FLOAT")
    (CACHE / f"{job['name']}.json").write_text(json.dumps(dict(hash=job_hash(job, song_end), advance_samples=adv)))
    return job["name"], float(np.abs(x).max())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("-j", type=int, default=3, help="jobs at once (Kontakt: at most 2)")
    a = ap.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    spec = json.loads(JOBS.read_text())
    jobs = spec["jobs"]
    # the song ends at the end of the fade (mix.py cuts there): a fixed length, so that a change
    # to one part's notes does not make every job render again
    song_end = spec["fade"][1]
    todo = []
    for job in jobs:
        if a.names and job["name"] not in a.names:
            continue
        meta = CACHE / f"{job['name']}.json"
        if not a.force and meta.exists() and json.loads(meta.read_text())["hash"] == job_hash(job, song_end):
            print(f"  {job['name']:12s} cached")
            continue
        todo.append(job)
    with ProcessPoolExecutor(max_workers=a.j) as px:
        for name, peak in px.map(render, todo, [song_end] * len(todo)):
            print(f"  {name:12s} rendered, peak {20 * np.log10(peak + 1e-12):6.1f} dBFS", flush=True)


if __name__ == "__main__":
    main()
