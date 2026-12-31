# Native Faith (ネイティブフェイス) — a mockup of ZUN's original

ZUN's theme for Suwako Moriya, the Extra-stage boss of *東方風神録 ~ Mountain of Faith* (Team Shanghai Alice, 2007), rendered from a fan transcription with free sample libraries, aiming at the sound of the game's own BGM: its tempo, its form, its instruments and how they are mixed. Three [arrangements](docs/arrangements.md) add instruments over the mockup: an orchestra, Japanese instruments, and a band with synths.

The music is ZUN's and is copyrighted. This folder publishes only the code and notes; the MIDI and the renders stay local.

## The source

`source/original.mid` (local) is a fan-made GS-format MIDI: no official MIDI of this piece exists. It has piano right hand and left hand, strings, bass, a second piano-range part, a short arpeggio part (bars 60-65), a square lead (bars 2-3 only) and GS drums, 116 bars with one bar of 2/4.

## What follows the original rather than the MIDI

Research from text sources: [docs/original.md](docs/original.md).

- **Tempo 164 bpm**, not the MIDI's 165. The game's loop lasts 167.561 s, which is 458.0 beats at 164 bpm: exactly bars 2-116 of the MIDI.
- **The soundtrack's form**, 6:00:
  - The intro, the loop twice, then a 20 s fade.
  - The game loops from the end of bar 116 back to the opening chords, so the parts play bars 2-116 twice and start a third time.
  - Its loop point, 4.995 s in, is bar 5 here.
- **The original's instruments**, as fans identify them: a hard, bright concert grand, ROM strings, an octave-doubled saw lead, a marimba, an electric bass and a processed acoustic drum kit. There is no trumpet.

## Sounds

How each was chosen, with the measurements: [docs/sounds.md](docs/sounds.md).

| Part (MIDI channel) | Sound |
|---|---|
| Piano: right hand (0), left hand (1), second part (4) | Salamander Grand Piano V3 (a Yamaha C5) through sfizz, with its hammer strikes aligned to the note-on and a per-key brightness fix; from v6 with Keyzone Classic (Bitsonic) layered at the same loudness |
| Strings (2) | GeneralUser GS Strings through FluidSynth, with a chorus and a little air in the mix: ROM strings, like the original's. v1 and v2 had Spitfire SSO Discover sections over the held notes |
| Bass (3) | GeneralUser GS Fingered Bass, with Picked Bass under it, through FluidSynth |
| Marimba (5, bars 60-65) | VSCO 2 CE Marimba through sfizz |
| Saw lead (7, bars 2-3) | `scripts/synth.py`: three detuned saws and an octave above |
| Drums (9) | GeneralUser GS kit sounds as one-shots (`scripts/drumkit.py`) through sfizz, with a real hi-hat choke; Power kit snares, and a snare under the side stick |

## Mix

- **Levels.** Each part starts from the MIDI's own GS mixer (CC7: right hand 127, the rest 100) with a trim on top. The piano leads: in the melody sections the right hand is about 3.5-4.5 dB under the whole mix, and the kick sits about 10 dB under.
- **Stereo.** Hi-hats left and cymbals right, as fans hear ZUN's mixes; the drums go through a bus compressor.
- **Reverb.** A real concert hall, St Paul's Hall in Huddersfield (2.1 s at 1 kHz), from the MAIR library: each part is sent to the hall's response from its own place on the stage ([v4](docs/sounds.md#the-hall-and-the-snares-v4-2026-12-12)). A chorus gives the strings the ROM strings' sheen ([v3](docs/sounds.md#strings-rom-strings-alone-v3-2026-12-11)).
- **Master.** Glue compression, then -14 LUFS (measured up to the fade), a true-peak limit at -1 dBTP, and the 20 s fade-out.

## Reproducing

From the repository root:

```bash
export PATH="$PWD/_tools.nosync/bin:$PATH" PY="$PWD/_env.nosync/venv/bin/python"
```

```bash
$PY dtm/salamander.py && cd pieces/native_faith/scripts && $PY drumkit.py && $PY build.py && $PY render.py && $PY mix.py --out v6 && $PY check.py v6
```

The falling-notes video of every part, over that mix, drawn on a CUDA machine ([docs/video.md](docs/video.md)):

```bash
cd pieces/native_faith/scripts && $PY video.py v6 --export   # then dtm/fallingnotes_gpu.py, as in docs/video.md
```

The second version, in 4K with a ray-traced keyboard and finer smoke, is drawn from the same notes by [`dtm/fallingnotes_glass.py`](../../dtm/fallingnotes_glass.py) ([docs/video.md](docs/video.md#the-second-version-2026-12-31)).

The arrangements (after `build.py`, which clears `midi/jobs/`):

```bash
cd pieces/native_faith/scripts && $PY arrange.py && $PY render.py -j 2 && for s in orchestra wagakki band; do $PY mix.py --arr $s --out arr_${s}_v1; done
```

| Script | |
|---|---|
| [`drumkit.py`](scripts/drumkit.py) | The drum kit: GeneralUser GS drum sounds rendered as one-shots with FluidSynth, mapped in an SFZ with the hi-hat choke (`_kit.nosync/`, local) |
| [`build.py`](scripts/build.py) | Reads the source and writes the parts at 164 bpm in the soundtrack's form (`midi/jobs/*.mid`, `midi/jobs.json`, `midi/arrangement.mid`; local) |
| [`arrange.py`](scripts/arrange.py) | The arrangements' extra parts, written from the source's chords and tune (`midi/jobs/arr_*.mid`, `midi/arr_<style>.json`; local) |
| [`render.py`](scripts/render.py) | Renders each job with its engine: FluidSynth (SF2), sfizz (SFZ), DawDreamer (`dtm/plugin.py`, VST plug-ins), Kontakt (`dtm/sso.py`) or `synth.py`. Only changed jobs are rendered again |
| [`synth.py`](scripts/synth.py) | A small subtractive synth for the saw lead |
| [`mix.py`](scripts/mix.py) | Levels, EQ, panning, reverb, drum bus and master → `renders/Native_Faith_<tag>.wav` (24-bit) and `.mp3` (320 kbps) |
| [`video.py`](scripts/video.py) | Every part's notes, colours and layers for the falling-notes video ([`dtm/fallingnotes_gpu.py`](../../dtm/fallingnotes_gpu.py)); or the piano alone, drawn on the CPU ([`dtm/fallingnotes.py`](../../dtm/fallingnotes.py)) |
| [`check.py`](scripts/check.py) | The measurements used while mixing: each part's level per section, the master's loudness per section and its spectrum |

Needed:

- `source/original.mid`, which is not in the repository.
- FluidSynth (Homebrew), GeneralUser GS (`libraries/GeneralUser_GS/GeneralUser-GS.sf2`) and VSCO 2 CE.
- The Salamander Grand Piano V3 in `libraries/Salamander/pkg/` (see [`dtm/salamander.py`](../../dtm/salamander.py)), then `dtm/salamander.py` run once.
- Keyzone Classic (VST2) in `/Library/Audio/Plug-Ins/VST/`, for the piano from v6.
- The MAIR library in `libraries/MAIR/pkg/` (see the [top README](../../README.md)), for the hall.
- SSO Discover authorised in Native Access, for the orchestra arrangement (and the string sections of v1 and v2, `build.STRINGS = "both"`).

## Credits

- Music: ZUN (Team Shanghai Alice), "ネイティブフェイス" from *東方風神録 ~ Mountain of Faith* (2007). The transcription is by an unknown fan.
- Piano: Salamander Grand Piano V3 by Alexander Holm (CC BY 3.0), in the FLAC / SFZ version from FreePats (freepats.zenvoid.org); from v6 with Keyzone Classic, a free plug-in by Bitsonic.
- GeneralUser GS 2.0.3 by S. Christian Collins: strings, basses and drum kit, and the instruments of the wagakki and band arrangements.
- Marimba (and the orchestra arrangement's timpani and glockenspiel): VSCO 2 Community Edition, Versilian Studios (CC0).
- The orchestra arrangement's horns, flute, trumpets and trombones: Spitfire Audio Symphony Orchestra Discover.
- Hall impulse responses: MAIR library, H. Lee and C. Millns, Applied Psychoacoustics Lab, University of Huddersfield (CC BY 4.0).
- v1 and v2 also had string sections from Spitfire Audio Symphony Orchestra Discover.
- Software: Python (NumPy, SciPy, mido, DawDreamer, Pedalboard, pyloudnorm), FluidSynth, sfizz, FFmpeg, and Kontakt Player 8 (the orchestra arrangement; v1 and v2).
