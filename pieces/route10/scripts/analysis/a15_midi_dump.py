"""a15_midi_dump.py -- the fan MIDI of the game's original, bar by bar:
the melody (Harmonica) and the bass with positions in 16ths (or triplets)."""
import sys
from pathlib import Path
import mido

ROOT = Path(__file__).resolve().parents[2]
m = mido.MidiFile(ROOT / "source" / "vgmusic" / "PBW-Route-10.mid")
tpb = m.ticks_per_beat
names = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
def nn(p): return f"{names[p % 12]}{p // 12 - 1}"
def notes(tr):
    t = 0; on = {}; out = []
    for x in tr:
        t += x.time
        if x.type == "note_on" and x.velocity > 0:
            on[x.note] = (t, x.velocity)
        elif x.type in ("note_off", "note_on") and x.note in on:
            s, v = on.pop(x.note); out.append((s, t - s, x.note, v))
    return sorted(out)
want = sys.argv[1:] or ["Harmonica", "Bass"]
bar = 4 * tpb
fr = set()
for tr in m.tracks:
    for x in tr:
        if x.is_meta and x.type == "time_signature":
            print("time sig", x)
for tr in m.tracks:
    if tr.name not in want:
        continue
    ns = notes(tr)
    fr |= {s % (tpb // 4) for s, *_ in ns}
    print(f"== {tr.name}")
    nb = max(s for s, *_ in ns) // bar + 1
    for b in range(nb):
        row = [n for n in ns if b * bar <= n[0] < (b + 1) * bar]
        s = " ".join(f"{(n[0] - b*bar) / (tpb/4):g}:{nn(n[2])}/{n[1] / (tpb/4):g}" for n in row)
        print(f"{b:3d} {s}")
print("note starts not on the 16th grid (ticks mod 48):", sorted(fr)[:10])
