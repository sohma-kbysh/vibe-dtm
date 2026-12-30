"""Build the Smash-specific performance. Run before ROUTE10_SET=v8 render.py."""

import json
import mido
import build as score
from _paths import ROOT

OUT = ROOT / "midi" / "v8"
BAR = score.BAR
END = 224.862063
PICKUP = BAR / 4
# Gain of the third pass relative to the initial loop, measured in dB.
FADE = [
    (0, 0),
    (213.1, 0),
    (215, -0.9),
    (217, -2.1),
    (218, -4.4),
    (219, -7.1),
    (220, -10.6),
    (221, -15),
    (222, -20.6),
    (223, -28.3),
    (223.5, -34),
    (224, -41),
    (224.5, -52),
    (224.86, -86),
]
# Playback defaults for the editable GM file. The audio mix uses its own faders.
LEVEL_PAN = {
    "accordion": (99, 60),
    "reeds": (78, 75),
    "violins": (88, 46),
    "violins_spicc": (84, 46),
    "violas": (69, 74),
    "celli": (72, 81),
    "piano": (80, 47),
    "guitar": (77, 89),
    "bass": (102, 64),
    "bass_arco": (75, 65),
}
PARTS = dict(score.PARTS)
PARTS["shaker"] = dict(engine="sf2", bank=0, prog=0, drums=True)
PARTS["bass"] = dict(engine="sf2", bank=0, prog=33)
PARTS["pulse"] = dict(engine="sf2", bank=0, prog=0, drums=True)
PARTS["brush"] = dict(engine="sf2", bank=0, prog=0, drums=True)
PARTS["reeds"] = dict(engine="sf2", bank=0, prog=21)
song = score.song
add = score.add

# Eighth-note positions, zero-based bars. The second attack on the upper
# tonic and the long notes in the alternate bars recur in both loops.
A = [
    [36, 43, 48, 48, 43],
    [34, 43, 46],
    [32, 39, 44, 44, 39],
    [31, 39, 43],
    [29, 36, 41, 41, 36],
    [36, 43, 48],
    [38, 33, 38, 38, 33],
    [31, 38, 41, 43, 36, 38, 35],
]
B = [
    [29, 36, 41, 41, 36],
    [34, 41, 46],
    [31, 34, 39, 39, 34],
    [32, 39, 44],
    [29, 36, 41, 41, 36],
    [34, 41, 46],
    [27, 34, 39, 39, 34],
    A[-1],
]
TURN = [[29, 36, 41, 41, 36], [34, 41, 46], [32, 39, 44, 44, 39], [34, 41, 44, 46, 32, 34, 29]]
CLIMAX = [
    [29, 36, 41, 41, 36],
    [34, 41, 46],
    [32, 39, 44, 44, 39],
    [37, 44, 49],
    [35, 42, 47, 47, 42],
    [37, 44, 47, 49, 35, 34, 32],
]
OFFSETS = {3: [0, 3, 6], 5: [0, 2, 3, 5, 6], 7: [0, 1, 2, 3, 5, 6, 7]}
SECTIONS = {
    4: "Intro",
    8: "A",
    16: "A - thirds",
    24: "B",
    32: "B - octaves",
    40: "C pedal",
    48: "A - violin",
    56: "A - answer",
    64: "B - tutti",
    76: "Turnaround",
    82: "Eb minor pedal",
    90: "Reprise",
}


def position(t):
    return t if t < 4 else 4 + (t - 4) % 90


def bass_line(start, rows):
    for i, pitches in enumerate(rows):
        bar = start + i
        offsets = OFFSETS[len(pitches)]
        for k, stop, pitch in zip(offsets, offsets[1:] + [8], pitches):
            length = (stop - k) * (0.86 if k == 5 else 0.96)
            if k == 6 and len(pitches) == 5 and pitch in (33, 34, 39, 42):
                length = 1.02
            vel = {0: 103, 2: 84, 3: 96, 5: 81, 6: 92}.get(k, 84)
            add("bass", bar + k / 8, length / 8, pitch, vel)
            if k in (0, 3, 6):
                add("piano", bar + k / 8, 0.155, pitch + 12 if pitch < 40 else pitch, vel - 24)


def opening(start, light=False):
    chords = [(60, 67, 75), (58, 67, 74), (60, 68, 72), (58, 67, 74)]
    for i, chord in enumerate(chords):
        t = start + i
        add("reeds", t, 0.98, 67, 46 if light else 58)
        add("accordion", t, 0.94, chord[-1], 54 if light else 64)
        if i != 1:
            add("bass", t, 0.85, 36, 64 if light else 82)
        for k, v in [(0, 79), (3, 68), (4, 61)]:
            for j, p in enumerate(chord):
                add("piano", t + k / 8, 0.34 if not k else 0.16, p, v - 6 * j)
        for k, p in enumerate([48, 55, 60, 67, chord[-1], 67, chord[0], 67]):
            add("guitar", t + k / 8, 0.285, p, 58 + (9 if k in (0, 3, 4) else -9))
    if not light:
        add("bass", start + 3.75, 0.24, 43, 88)


def interlude(t, root):
    # A sustained tonic with a moving inner line. The second episode is
    # in Eb minor, with Gb and Db prominent over the Eb pedal.
    for k in (0, 2, 4, 6):
        duration = {0: 1.86, 2: 1.86, 4: 1.74, 6: 1.0}[k]
        add("bass", t + k, duration, root if k != 2 else root + 12, 87)
        if k != 6:
            pickup = 1.75 if k == 4 else 1.875
            add("bass", t + k + pickup, 2 - pickup, root + 7, 86)
            if k == 4:
                add("bass", t + k + pickup, 2 - pickup, root - 5, 93)
        if k != 2:
            add("bass_arco", t + k, duration, root, 67)
        add("celli", t + k, duration, root + 12, 74)
        add("violas", t + k, duration, root + 24, 62)
    for k, p, d in [(0, 0, 2), (2, 7, 1), (3, 12, 2), (5, 7, 1), (6, 0, 2)]:
        add("bass", t + 7 + k / 8, d / 8, root + p, 93)
    for cycle in [0, 4]:
        at = t + cycle
        for k, p, d in [
            (0, 15, 3),
            (3, 12, 5),
            (8, 14, 3),
            (11, 12, 3),
            (14, 10, 2),
            (16, 12, 8),
            (24, 12, 6),
            (30, 14, 2),
        ]:
            add("piano", at + k / 8, d / 8, root + 12 + p, 73)
        for k, p, d in [
            (0, 39, 3),
            (3, 36, 5),
            (8, 38, 3),
            (11, 36, 3),
            (14, 34, 2),
            (16, 36, 8),
            (24, 36, 6),
            (30, 38, 2),
        ]:
            add("accordion", at + k / 8, d / 8, root + p, 67)
        for k in range(4):
            add("reeds", at + k, 0.99, root + 36, 68 if k != 1 else 57)
        for k, p in enumerate([0, 7, 12, 15, 19, 15, 12, 7, 0, 7, 14, 19, 12, 7, 10, 7] * 2):
            add("guitar", at + k / 8, 0.31, root + 12 + p, 64 if k % 2 == 0 else 53)
        if root == 39:
            line = [
                (0, 66, 6),
                (8, 65, 3),
                (11, 63, 3),
                (14, 61, 2),
                (16, 70, 8),
                (24, 68, 3),
                (27, 66, 3),
                (30, 65, 2),
            ]
        else:
            line = [
                (0, 75, 3),
                (3, 72, 5),
                (8, 74, 3),
                (11, 72, 3),
                (14, 70, 2),
                (16, 67, 3),
                (19, 68, 3),
                (22, 67, 2),
                (24, 65, 3),
                (27, 63, 5),
            ]
        for k, p, d in line:
            add("violins", at + k / 8, d / 8, p, 74 if k >= 16 else 63)


def revise():
    # The fingered electric bass extends below the orchestral E1.
    score.BASS_LOW = 27
    score.S = score.score_src()
    score.build_song()
    for name in ("bass", "bass_arco", "shaker", "violas", "brush", "reeds", "pulse"):
        song[name] = []
    for name in ("accordion", "violins", "violins_spicc", "celli", "piano", "guitar"):
        revised = []
        for t, d, p, v in song[name]:
            bar = position(t)
            if bar < 7.875 or 40 <= bar < 47.875 or 82 <= bar < 94:
                continue
            if name == "piano" and p < 52:
                continue
            if name == "celli" and bar >= 37 and bar < 40:
                continue
            if 78 <= bar < 82 and name in ("accordion", "violins", "violins_spicc"):
                continue
            if name in ("guitar", "piano") and (37 <= bar < 40 or 78 <= bar < 79):
                continue
            if name == "accordion":
                if 15.875 <= bar < 23.875 or 55.875 <= bar < 63.875:
                    if p >= 75:
                        add("reeds", t, d, p - 12, v - 8)
                        v -= 23
                elif p >= 82 and bar < 78:
                    v -= 13
                if 8 <= bar < 16 or 24 <= bar < 32 or 64 <= bar < 72:
                    add("reeds", t, d, p, v - 16)
                if 48 <= bar < 56:
                    v -= 12
            revised.append((t, d, p, v))
        song[name] = revised
    opening(0, True)
    for base in (0, 90, 180):
        opening(base + 4)
        bass_line(base + 8, A + A + B + B[:4] + TURN)
        interlude(base + 40, 36)
        bass_line(base + 48, A + A + B + B[:4] + CLIMAX)
        interlude(base + 82, 39)
        opening(base + 90)
        for j, chord in [(37, [58, 62, 65]), (38, [56, 60, 63]), (39, [58, 62, 65]), (78, [56, 59, 63, 66])]:
            score.guitar_pattern(base + j, 1, [chord], 86)
            score.piano_comp(base + j, 1, [chord], 84)
        for k, p in [(37, 46), (38, 44), (39, 46)]:
            add("celli", base + k, 0.94, p, 76)
        add("accordion", base + 39.75, 0.25, 82, 101)
        for i, pitches in enumerate([(78, 75, 78, 82), (80, 78, 75, 85), (78, 75, 78, 75), (80, 78, 75, 85)]):
            for k, p in enumerate(pitches):
                add("accordion", base + 78 + i + k / 4, 0.245, p, 99 if k in (0, 3) else 91)
            add("violins", base + 78 + i, 0.98, [75, 73, 75, 73][i], 94)
            add("reeds", base + 78 + i, 0.99, [66, 65, 63, 65][i], 78)
    for bar in range(199):
        j = position(bar)
        for k in range(8):
            v = [84, 54, 79, 64, 77, 56, 80, 56][k]
            if j < 4:
                v = [66, 18, 30, 59, 52, 26, 26, 30][k]
            add("shaker", bar + k / 8, 0.075, 70, v)
            if j >= 4:
                add("brush", bar + k / 8, 0.09, 42, v - 14)
        if 48 <= j < 82 or 90 <= j < 94:
            hits = [0, 6] if j % 2 == 0 else [2, 6]
            if (64 <= j < 76 and j % 2 == 0) or 76 <= j < 81:
                hits = [0, 3, 6]
            for k in hits:
                add("pulse", bar + k / 8, 0.12, 36, 95 if j >= 64 and j < 82 else 83)
    for name in PARTS:
        song[name] = [n for n in song[name] if score.LEAD + n[0] * BAR < END - 0.025]


def performance(name, seed):
    # Left and right hands can land on the same piano key.
    unique = {}
    for start, length, pitch, velocity in song[name]:
        key = (start, pitch)
        if key in unique:
            old = unique[key]
            length = max(length, old[1])
            velocity = max(velocity, old[3])
        unique[key] = (start, length, pitch, velocity)
    notes = score.humanise(list(unique.values()), name, seed)
    shift = dict(
        shaker=0.006,
        brush=0.015,
        pulse=0.016,
        bass=0.018,
        piano=0.012,
        guitar=0.004,
        accordion=0.009,
        reeds=0.015,
    ).get(name, 0.0)
    result = []
    for on, off, p, v in notes:
        off = min(off + shift, END - 0.002)
        on += shift
        if off > on + 0.006:
            result.append((on, off, p, v))
    return [n for n in score.fix_overlaps(result) if n[1] > n[0] + 0.005]


def write():
    OUT.mkdir(exist_ok=True, parents=True)
    merged = mido.MidiFile(ticks_per_beat=score.TPQ)

    def tick(seconds):
        return round(seconds * score.TPQ / PICKUP)

    conductor = mido.MidiTrack(
        [
            mido.MetaMessage("track_name", name="Route 10 - SSBU v8"),
            mido.MetaMessage("set_tempo", tempo=round(1e6 * PICKUP)),
            mido.MetaMessage("key_signature", key="Cm"),
            mido.MetaMessage("time_signature", numerator=1, denominator=4),
            mido.MetaMessage("time_signature", numerator=4, denominator=4, time=score.TPQ),
        ]
    )
    merged.tracks.append(conductor)
    previous = score.TPQ
    for bar in range(199):
        j = position(bar)
        label = "Opening" if bar == 0 else SECTIONS.get(j)
        if label:
            at = score.TPQ * (1 + 4 * bar)
            conductor.append(mido.MetaMessage("marker", text=label, time=at - previous))
            previous = at
    jobs = []
    channels = iter(c for c in range(16) if c != 9)
    for i, (name, spec) in enumerate(PARTS.items()):
        notes = performance(name, i)
        drum = spec.get("drums", False)
        channel = 9 if drum else next(channels)
        job_channel = 9 if drum else 0
        events = []
        if spec["engine"] == "sf2":
            events.append((0, mido.Message("program_change", channel=job_channel, program=spec["prog"])))
        for cc in (7, 11):
            events.append((0, mido.Message("control_change", channel=job_channel, control=cc, value=127)))
        for on, off, p, v in notes:
            events.append((on, mido.Message("note_on", channel=job_channel, note=p, velocity=v)))
            events.append((off, mido.Message("note_off", channel=job_channel, note=p, velocity=0)))
        path = OUT / (name + ".mid")
        score.write_job(path, name, events)
        job = dict(
            name=name,
            engine=spec["engine"],
            midi=str(path.relative_to(ROOT)),
            stem=name,
            notes=len(notes),
            end=round(max(n[1] for n in notes), 3),
        )
        for key in ("sfz", "preset"):
            if key in spec:
                job[key] = spec[key]
        if spec["engine"] == "sf2":
            job.update(sf2=score.SF2, bank=0, prog=spec["prog"])
        jobs.append(job)
        track = mido.MidiTrack([mido.MetaMessage("track_name", name=name)])
        if not drum:
            track.append(mido.Message("program_change", channel=channel, program=spec["prog"]))
        daw = [(t, msg) for t, msg in events if msg.type in ("note_on", "note_off")]
        if not drum or name == "claps":
            volume, pan = LEVEL_PAN.get(name, (88, 64))
            for cc, value in [(7, volume), (10, pan), (11, 127)]:
                daw.append((0, mido.Message("control_change", control=cc, value=value)))
            # GM expression scales approximately with the square of the controller.
            previous_value = 127
            for (a, db0), (b, db1) in zip(FADE[1:], FADE[2:]):
                count = round((b - a) * 30)
                for step in range(1, count + 1):
                    db = db0 + (db1 - db0) * step / count
                    value = 0 if db < -78 else round(127 * 10 ** (db / 40))
                    if value != previous_value:
                        daw.append(
                            (
                                a + (b - a) * step / count,
                                mido.Message("control_change", control=11, value=value),
                            )
                        )
                        previous_value = value
        prev = 0
        for t, msg in sorted(daw, key=lambda item: (item[0], item[1].type == "note_on")):
            now = tick(t)
            track.append(msg.copy(time=now - prev, channel=channel))
            prev = now
        merged.tracks.append(track)
        print(name, len(notes))
    merged.save(OUT / "Route10_v8.mid")
    (OUT / "jobs.json").write_text(
        json.dumps(dict(bpm=score.BPM, lead_s=score.LEAD, bar_s=BAR, fade=[213.1, END], jobs=jobs), indent=2)
    )


if __name__ == "__main__":
    revise()
    write()
