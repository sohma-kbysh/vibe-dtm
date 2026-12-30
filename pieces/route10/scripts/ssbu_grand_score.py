"""Concert-pitch additions to the Route 10 hall arrangement."""

import random
from concurrent.futures import ProcessPoolExecutor
import mido
import soundfile as sf
from _paths import ROOT
from ssbu_v8 import BAR, END, A, B, TURN, CLIMAX, position
from ssbu_mix_v8 import OUT
import bbcr

WORK = ROOT / "_render_cache.nosync" / "grand"
DEST = OUT / "Grand"
PATCHES = {
    "Bow": ("bbc_cello_stacc", 42),
    "Basses": ("bbc_bass_stacc", 43),
    "Horns": ("bbc_horn", 60),
    "Bones": ("bbc_trombone", 57),
    "Timpani": ("bbc_timpani", 47),
}
# Horn voice and the lower sustained brass voice. Concert pitch.
HA = [55, 53, 56, 55, 56, 55, 57, 55]
HB = [60, 62, 58, 60, 60, 62, 58, 55]
TB = [41, 46, 43, 44, 41, 46, 39 + 12, 43]


def score():
    rng = random.Random(2310)
    parts = {k: [] for k in PATCHES}
    for bar in range(199):
        j = position(bar)
        second = 94 <= bar < 184

        def note(part, k, d, p, v):
            lead = {"Bow": 0.282, "Basses": 0.281, "Timpani": 0.292, "Horns": 0.277, "Bones": 0.277}[part]
            on = lead + (bar + k / 8) * BAR + rng.uniform(-0.004, 0.004)
            off = min(END - 0.002, on + d * BAR / 8)
            if off > on + 0.06:
                parts[part].append((on, off, p, min(120, v + rng.randint(-3, 3))))

        def drum(k, p, v):
            note("Timpani", k, 1.7, 36 + (p - 36) % 12, v)

        if j < 8 or j >= 90:
            i = (j if j < 8 else j - 90) % 4
            level = 50 if j < 4 else 70 if j < 8 else 78
            note("Horns", 0, 7.65, [55, 53, 51, 53][i], level)
            if i in (0, 2):
                note("Basses", 0, 1.65, 36, level + 6)
                if i == 0:
                    drum(0, 36, level + 3)
            for k, p, v in [(0, 48, 9), (3, 55, -3), (6, [51, 50, 48, 50][i], -9)]:
                if j >= 4 or k == 0:
                    note("Bow", k, 1.28, p, level + v)
            if j in (7, 93):
                drum(6, 43, 74)
            continue
        if 40 <= j < 48 or 82 <= j < 90:
            i = j - 40 if j < 48 else j - 82
            root = 36 if j < 48 else 39
            if i == 0:
                drum(0, root, 87 if j == 40 else 98)
            if i >= 4:
                note("Horns", 0, 7.5, root + [19, 17, 15, 19][i - 4], 54 + (i - 4) * 7)
            if i in (4, 6, 7):
                note("Basses", 0, 1.6, root, 74)
                for k, step in [(0, 12), (3, 19), (6, 12)]:
                    if i == 7 or k == 0:
                        note("Bow", k, 1.45, root + step, 74 + 2 * (i - 4))
            if i == 7:
                drum(0, root, 72)
                drum(6, root, 77)
            continue
        local = j if j < 40 else j - 40
        idx = local - 8
        row = (A + A + B + B[:4] + (TURN if j < 40 else CLIMAX))[idx]
        a = local < 24
        intensity = 0 if local < 16 else 7 if a else 12 if local < 32 else 20
        strength = 76 + intensity + 5 * (j >= 48) + 4 * second
        r = row[0]
        # Keep the downbeat low, answer it with shorter lifted bows.
        for k, p, v, d in [
            (0, r, 9, 1.70),
            (3, row[2 if len(row) == 5 else 1], -3, 1.34),
            (6, row[-1], -7, 1.05),
        ]:
            if len(row) == 7:
                p = row[{0: 0, 3: 3, 6: 5}[k]]
            if k == 6 and local in (15, 23, 31, 39, 41):
                continue
            cello = p + 12 if p < 41 else p
            if k == 3 and p == r + 12 and r < 36:
                cello = p + 12
            note("Bow", k, d, cello, strength + v)
            if k == 0 or (k == 3 and (not a or second)) or (k == 6 and local >= 32):
                bp = p if p >= 28 else p + 12
                note("Basses", k, d, bp, strength + v - 3)
        if a:
            if local >= 16 or j >= 48 or second or local >= 12:
                note("Horns", 0, 7.1, HA[idx % 8], strength - 14)
            if local in (8, 16):
                drum(0, r, strength + 4)
            if local == 23:
                drum(3, 43, 73)
                drum(6, 43, 82)
            continue
        i = local - 24
        horn = (HB + HB[:4] + ([56, 58, 60, 62] if j < 40 else [56, 58, 59, 61, 63, 65]))[i]
        bone = (TB + TB[:4] + ([41, 46, 44, 46] if j < 40 else [41, 46, 44, 49, 47, 49]))[i]
        note("Horns", 0, 7.55, horn, strength - 4)
        if j >= 64 or local >= 32 or second or i in (0, 4):
            note("Bones", 0, 6.9 if i % 4 != 3 else 6.15, bone, strength - 10)
        if i % 4 == 0 or (i >= 8 and i % 2 == 0) or i >= 13:
            drum(0, r, strength + 2)
        if i in (7, 15, 17):
            drum(3, row[3] if len(row) == 7 else r, 78)
            drum(6, row[-2] if len(row) == 7 else r, 87)
    return parts


def render(item):
    name, notes = item
    path = WORK / (name + ".mid")
    wav = WORK / (name + ".wav")
    bbcr.lane_midi(notes, path, False, 90)
    bbcr.render(PATCHES[name][0], path, wav, END + 1)
    print(name, len(notes), sf.info(wav).duration, flush=True)


def export(parts):
    midi = mido.MidiFile(OUT / "Route10_SSBU.mid")
    midi.tracks = midi.tracks[:1]
    midi.tracks[0].name = "Route 10 - Grand additions"
    tempo = next(e.tempo for e in midi.tracks[0] if e.type == "set_tempo")
    for ch, (name, notes) in enumerate(parts.items()):
        tr = midi.add_track(name)
        tr.append(mido.Message("program_change", channel=ch, program=PATCHES[name][1]))
        last = 0
        for on, off, p, v in notes:
            for sec, vel in ((on, v), (off, 0)):
                tick = round(mido.second2tick(sec, midi.ticks_per_beat, tempo))
                tr.append(
                    mido.Message(
                        "note_on" if vel else "note_off", channel=ch, note=p, velocity=vel, time=tick - last
                    )
                )
                last = tick
    midi.save(DEST / "Grand_Additions.mid")


if __name__ == "__main__":
    WORK.mkdir(exist_ok=True)
    DEST.mkdir(exist_ok=True)
    parts = score()
    export(parts)
    with ProcessPoolExecutor(max_workers=2) as pool:
        list(pool.map(render, parts.items()))
