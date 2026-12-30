"""Export the multicolour concert roll and build the Route 10 GPU renderer."""

from collections import defaultdict
from shutil import copyfile
import json
import mido
import soundfile as sf
from _paths import ROOT, REPO
from fallingnotes import midi_notes
from ssbu_assemble import SECTIONS, BAR

OUT = ROOT / "renders/SSBU_DTM"
WORK = ROOT / "_render_cache.nosync/grand/solar"
WORK.mkdir(exist_ok=True)
DURATION = sf.info(OUT / "Grand/Route10_Grand.wav").duration
# Back to front. The violin melody comes forward when the accordion rests.
# Scene.keys uses this same ordering to light each key with the front colour.
PALETTE = {
    "pulse": "ff7242",
    "brush": "91a5d8",
    "shaker": "caf2ff",
    "claps": "ffa7ba",
    "Timpani": "ed4542",
    "bass_arco": "6a78ff",
    "Basses": "9c48ff",
    "Bones": "ff9830",
    "Horns": "ffcc72",
    "Bow": "ee639c",
    "celli": "ff3476",
    "violas": "d871ff",
    "Steel": "4cabff",
    "guitar": "23e6bf",
    "bass": "5254ff",
    "piano": "ffe267",
    "reeds": "9aff58",
    "violins_spicc": "ff936e",
    "violins": "ff333a",
    "accordion": "29ecff",
    "Fuelles": "58ffd6",
}
EDGES = {"pulse": 21, "claps": 24, "brush": 105, "shaker": 108}


def tracks(path):
    mf = mido.MidiFile(path)
    tempo = next(msg.tempo for msg in mf.tracks[0] if msg.type == "set_tempo")
    for track in mf.tracks[1:]:
        held = defaultdict(list)
        tick = 0
        notes = []
        for msg in track:
            tick += msg.time
            t = mido.tick2second(tick, mf.ticks_per_beat, tempo)
            if msg.type == "note_on" and msg.velocity:
                held[msg.note].append((t, msg.velocity))
            elif msg.type in ("note_on", "note_off"):
                start, v = held[msg.note].pop(0)
                notes.append([start, t, msg.note, v])
        assert not any(held.values())
        yield track.name, sorted(notes)


def export():
    parts = dict(tracks(OUT / "Route10_SSBU.mid"))
    parts.update(tracks(OUT / "Grand/Grand_Additions.mid"))
    tone = ROOT / "_scratch.nosync/tone_test"
    parts["accordion"] = [
        note
        for note in parts["accordion"]
        if not any(a - 0.02 <= (note[0] - 0.271) / BAR < b - 0.02 for a, b in SECTIONS)
    ]
    for name, source, advance in [
        ("Steel", "Steel", 0),
        ("reeds", "Support", 0.011),
        ("Fuelles", "Fuelles", 0.012),
    ]:
        parts[name] = [
            [s - advance, min(e - advance, DURATION), p, v]
            for s, e, p, v in midi_notes(tone / (source + ".mid"))
            if s - advance < DURATION
        ]
    assert set(parts) == set(PALETTE)
    exported = []
    for layer, (name, color) in enumerate(PALETTE.items()):
        notes = []
        for s, e, p, v in parts[name]:
            if name in EDGES:
                p = EDGES[name]
                e = min(s + 0.086, DURATION)
            assert 0 <= s < e <= DURATION and 21 <= p <= 108
            note = [round(s, 6), round(e, 6), p, v]
            notes.append(note)
        print(name, len(notes))
        sparks = (
            0.19
            if name in EDGES
            else (
                0.32
                if name in ("Steel", "guitar")
                else 0.83 if name in ("piano", "accordion", "violins") else 0.46
            )
        )
        exported.append(
            dict(
                name=name,
                color=[c / 255 for c in bytes.fromhex(color)],
                layer=layer,
                alpha=0.99,
                sparks=sparks,
                notes=notes,
            )
        )
    print("Total", sum(len(p["notes"]) for p in exported))
    (WORK / "notes.json").write_text(
        json.dumps(dict(parts=exported, length=DURATION, fade=[213.1, DURATION]))
    )


def renderer():
    code = (REPO / "dtm/fallingnotes_gpu.py").read_text()

    def replace(old, new):
        nonlocal code
        assert code.count(old) == 1, old
        code = code.replace(old, new)

    # Full key width for every instrument. Keep glass reflections while
    # occluding the outlines of accompanying notes under a unison.
    opacity = "a * alpha * (0.80 + 0.20 * (1 - nz))"
    assert code.count(opacity) == 2
    code = code.replace(opacity, "a * alpha * (1.0 - 0.02 * nz)")
    replace(
        "self.kid, self.kshade = kid, shade",
        """from solar_stage import Stage
        self.stage = Stage(DEV, W, H, KT, KEYS)
        kid, shade = self.stage.keyboard()
        self.kid, self.kshade = kid, shade""",
    )
    replace(
        "        self.prev = nemit",
        """        self.prev = nemit
        nrgb = self.stage.background(nrgb, light, kb, kemit, self.T[f].float())""",
    )
    (WORK / "concert.py").write_text(code)
    for module in ("concert_stage.py", "ball_stage.py", "solar_stage.py"):
        copyfile(ROOT / "scripts" / module, WORK / module)


if __name__ == "__main__":
    export()
    renderer()
