"""Assemble the 14-track performance from the v8 rhythm section and v12 solo/strings."""

from collections import defaultdict
import mido
import numpy as np
import soundfile as sf
from _paths import ROOT
from ssbu_v8 import BAR, END, FADE
from ssbu_mix_v8 import OUT, CACHE, SR

# Use the Cubase reed track and the v12 bowing for the theme and its answer.
# Keep the revoiced interludes and the four-bar climb in the new performance.
SECTIONS = [(40, 47.82), (78, 90), (130, 137.82), (168, 180)]
SWITCHES = [(round((0.271 + t * BAR) * SR), value) for a, b in SECTIONS for t, value in [(a, 0), (b, 1)]]
DURATION = round(END * SR)
REPLACE = {"accordion", "violins", "violins_spicc", "violas"}


def blend_curve():
    w = np.ones(DURATION, dtype=np.float32)
    for sample, value in SWITCHES:
        start = sample - round(0.012 * SR)
        end = sample + round(0.036 * SR)
        w[start:end] = np.linspace(1 - value, value, end - start)
        w[end:] = value
    return w


def stems(parts):
    CACHE.mkdir(parents=True, exist_ok=True)
    w = blend_curve()[:, None]

    def load(p):
        x, sr = sf.read(p, dtype="float32", frames=DURATION)
        assert sr == SR and x.shape == (DURATION, 2) and np.isfinite(x).all()
        return x

    for name in parts:
        filename = name + ".wav"
        x = load(ROOT / "_render_cache.nosync/jobs_v8" / filename)
        if name in REPLACE:
            src = ROOT / "_render_cache.nosync/jobs" / filename
            if name == "accordion":
                src = ROOT / "source/cubase/route10_acc_gm022_v12.wav"
            new = load(src)
            x += (new - x) * w
        x[-512:] *= np.linspace(1, 0, 512)[:, None]
        sf.write(CACHE / filename, x, SR, subtype="FLOAT")


def new_part(name, original, tpq, tempo):
    channel = next(e.channel for e in original if e.type == "note_on")
    src = ROOT / "midi/jobs" / (name + ".mid")
    if name == "accordion":
        src = ROOT / "midi/cubase/accordion_v12.mid"
    ticks_per_second = tpq * 1e6 / tempo
    last_tick = round((END - 0.002) * ticks_per_second)

    def tick(seconds):
        return round(seconds * ticks_per_second)

    def use_new(t):
        return not any(a - 0.02 <= (t - 0.271) / BAR < b - 0.02 for a, b in SECTIONS)

    notes = defaultdict(list)
    events = []
    expression = {0: 127}
    for new, path in [(False, ROOT / "midi/v8" / (name + ".mid")), (True, src)]:
        time = 0
        active = defaultdict(list)
        for msg in mido.MidiFile(path):
            time += msg.time
            if msg.type == "note_on" and msg.velocity:
                active[msg.note].append((time, msg.velocity))
            elif msg.type in ("note_on", "note_off"):
                start, vel = active[msg.note].pop(0)
                if new == use_new(start) and tick(start) < last_tick:
                    notes[msg.note].append((tick(start), min(tick(time), last_tick), vel))
            elif (
                new
                and name == "accordion"
                and msg.type == "control_change"
                and msg.control == 11
                and use_new(time)
            ):
                expression[tick(time)] = msg.value
        assert not any(active.values())
    for pitch, items in notes.items():
        clean = []
        for start, end, v in sorted(items):
            if clean and start - clean[-1][0] < tick(0.012):
                # Coincident same-pitch violin voices share a single held MIDI key.
                old = clean.pop()
                start, end, v = old[0], max(old[1], end), max(old[2], v)
            if clean and clean[-1][1] > start:
                clean[-1][1] = start - 1
            clean.append([start, end, v])
        for start, end, v in clean:
            if end > start:
                events.append((start, mido.Message("note_on", note=pitch, velocity=v, channel=channel)))
                events.append((end, mido.Message("note_off", note=pitch, velocity=0, channel=channel)))
    for msg in original:
        if msg.type == "track_name" or msg.type == "control_change" and msg.control in (7, 10):
            events.append((0, msg))
        if msg.type == "program_change":
            events.append((0, msg.copy(program=21 if name == "accordion" else msg.program)))
    for a, b in SECTIONS:
        expression[tick(0.271 + a * BAR)] = 127
    # Overlay the end fade on any bellows movement already present.
    expr_times = sorted(expression)
    fade_times, db = zip(*FADE)
    previous = None
    for pos in sorted(set(expr_times) | set(range(tick(213.1), last_tick, tick(0.025))) | {last_tick}):
        level = expression[expr_times[np.searchsorted(expr_times, pos, side="right") - 1]]
        value = round(level * 10 ** (np.interp(pos / ticks_per_second, fade_times, db) / 40))
        if pos == last_tick:
            value = 0
        if value != previous:
            events.append((pos, mido.Message("control_change", control=11, value=value, channel=channel)))
            previous = value
    result = mido.MidiTrack()
    last = 0
    for pos, msg in sorted(events, key=lambda e: (e[0], e[1].type == "note_on")):
        result.append(msg.copy(time=pos - last))
        last = pos
    return result


def main():
    midi = mido.MidiFile(ROOT / "midi/v8/Route10_v8.mid")
    midi.tracks[0].name = "Route 10 - SSBU DTM"
    tempo = next(msg.tempo for msg in midi.tracks[0] if msg.type == "set_tempo")
    for i, track in enumerate(midi.tracks):
        if track.name in REPLACE:
            midi.tracks[i] = new_part(track.name, track, midi.ticks_per_beat, tempo)
    stems([tr.name for tr in midi.tracks[1:]])
    midi.save(OUT / "Route10_SSBU.mid")


if __name__ == "__main__":
    main()
