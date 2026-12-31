# Orchestral music produced in code

Orchestral recordings made without a DAW. A score is transcribed or written as text, turned into performance MIDI, rendered with sample libraries from Python, mixed and mastered in Python, and engraved as a full score that a score video follows.

Each piece has its own folder under `pieces/`. The sound engines, the sample-library data and the research notes are shared.

## Pieces

| Piece | Version | Score | Notes |
|---|---|---|---|
| [**Jerusalem**](pieces/jerusalem/) — C. Hubert H. Parry, the composer's own orchestration (1918) | A26 | [Full score (PDF)](pieces/jerusalem/score/Jerusalem_full_score.pdf) | [Production notes](pieces/jerusalem/docs/production_notes.md) |
| [**Arpeggios in G**](pieces/arpeggios_in_g/) (working title) — a 42-second line of broken chords, for harp and strings | v1 | — | [README](pieces/arpeggios_in_g/README.md) |
| [**Native Faith**](pieces/native_faith/) (ネイティブフェイス) — ZUN, *東方風神録 ~ Mountain of Faith* (2007): a mockup of the game's original, three arrangements over it, and a falling-notes video | v6 | — | [README](pieces/native_faith/README.md), [the original](pieces/native_faith/docs/original.md), [sounds](pieces/native_faith/docs/sounds.md), [video](pieces/native_faith/docs/video.md) |
| [**Route 6**](pieces/route6/) (6番道路) — Shota Kageyama, *Pokémon Black / White* (2010): an orchestral arrangement and a one-hour version | 1h | — | [README](pieces/route6/README.md), [the score's transcription](pieces/route6/scripts/score/REPORT.md), [audio analysis](pieces/route6/analysis/REPORT.md) |
| [**Route 10**](pieces/route10/) (10番道路) — Shota Kageyama, *Pokémon Black / White* (2010): a mockup of the *Super Smash Bros.* tango arrangement, and versions of the game's original | v12 | — | [README](pieces/route10/README.md) |
| [**Sonatine**](pieces/ravel_sonatine/), M. 40 — Maurice Ravel (1905): the three movements for piano, played from the score, and a falling-notes video | v8 | — | [README](pieces/ravel_sonatine/README.md), [the notes checked against the first edition](pieces/ravel_sonatine/docs/score_check.md), [video](pieces/ravel_sonatine/docs/video.md) |
| [**Deux Arabesques**](pieces/debussy_arabesques/) — Claude Debussy (1891): both pieces for piano, played from the score | v1 | — | [README](pieces/debussy_arabesques/README.md), the notes checked against print: [no. 1](pieces/debussy_arabesques/docs/score_check_1.md), [no. 2](pieces/debussy_arabesques/docs/score_check_2.md) |

## Layout

```text
README.md               this page
requirements.lock.txt   the Python packages (pip freeze)
dtm/                    shared engines any piece can import
docs/                   shared notes (library survey)
libraries/              small measured data for the sample libraries (the libraries themselves are local)
research/               investigations: Kontakt / SSO Discover headless, plug-ins on the SSD, a crash check
pieces/<name>/          one folder per piece
  README.md             what it is, how it was made, how to reproduce it, credits
  scripts/              the piece's own pipeline (with _paths.py)
  score/ transcription/ midi/ analysis/ docs/
  source/ renders/ stems/ alt/ _render_cache.nosync/     local only, not published
_env.nosync/ _tools.nosync/    local Python venv and tools (sfizz_render, ffmpeg)
```

## Shared engines (`dtm/`)

| Module | What it does |
|---|---|
| [`bbc.py`](dtm/bbc.py) | Renders Spitfire BBC Symphony Orchestra Discover (VST3) without its GUI, through DawDreamer. Plug-in states are kept in `libraries/BBCSO_states/` |
| [`sso.py`](dtm/sso.py) | Renders Spitfire Symphony Orchestra Discover in Kontakt Player 8, one process per job, using saved Kontakt states (`libraries/SSO_states/`, local) |
| [`plugin.py`](dtm/plugin.py) | Renders a MIDI file through any VST2 / VST3 instrument without its GUI (DawDreamer), e.g. Iowa Piano; a job that clamps at 0 dBFS is rendered again with CC7 lowered and the gain undone |
| [`salamander.py`](dtm/salamander.py) | Writes an SFZ of the Salamander Grand Piano with every hammer strike moved to 2 ms after the note-on (as shipped the samples start 6-56 ms early with key noise) |
| [`organ.py`](dtm/organ.py) | A pipe organ from recorded samples: VCSL (CC0) and the Bureå Church organ (CC BY-SA 2.5) |
| [`hall.py`](dtm/hall.py) | A synthetic concert-hall impulse response for each section's place on the stage (or the MAIR real hall); MAIR responses for a reverb send (Native Faith) |
| [`onsets.py`](dtm/onsets.py) | Where each rendered part's notes are actually heard, so the parts can be aligned |
| [`fallingnotes.py`](dtm/fallingnotes.py) | A falling-notes piano video drawn from the notes (glowing bars onto an 88-key keyboard, lit keys, sparks), in time with a mix and muxed with it |
| [`fallingnotes_gpu.py`](dtm/fallingnotes_gpu.py) | The same on a CUDA GPU (PyTorch), for every part in its own colour: bars shaded as glass (highlights, reflections, refraction, moving caustics), glossy keys, and sparks carried by a 2-D fluid simulation so that they rise in curling threads |
| [`fallingnotes_fluid.py`](dtm/fallingnotes_fluid.py), [`keyboard3d.py`](dtm/keyboard3d.py) | The same with calm, frosted bars, coloured smoke from a finer fluid simulation, and a ray-traced 3-D keyboard whose keys go down |
| [`fallingnotes_bright.py`](dtm/fallingnotes_bright.py) | That one in another look: glossy bars on black, a flash at each strike, bright keys that light up whole, octave and bar lines, all tinted from the hands' colours |
| [`mixing.py`](dtm/mixing.py) | Filters, an EQ board, re-panning a stereo stem, and a look-ahead true-peak limiter |

## Adding a piece

1. Make the folder and copy the path helper:

   ```bash
   mkdir -p pieces/<name>/{scripts,docs,score,midi,source}
   ```

   ```bash
   cp pieces/jerusalem/scripts/_paths.py pieces/<name>/scripts/
   ```

2. In the piece's scripts, `ROOT = Path(__file__).resolve().parents[1]` is the piece folder. `from _paths import REPO` gives the repository root, for `libraries/` and `_tools.nosync/`. It also puts `dtm/` on the import path, so `import bbc`, `import sso` and the rest work.
3. Start from an existing piece and adapt it. `pieces/arpeggios_in_g/scripts/` is a small pipeline: `build.py` → `render.py` (SSO Discover or any SFZ) → `mix.py` → `check.py`. `pieces/native_faith/scripts/` has the same shape with more engines (SF2 through FluidSynth, VST plug-ins, a synth) and a song form with repeats and a fade. Jerusalem's is the full one: `build_midi.py` → `render.py` → `mix.py`, then `arranged_score.py` and `score_video.py`. Each piece's own copy stays unchanged so that it keeps reproducing.
4. Code that a second piece needs unchanged moves to `dtm/`. Anything tuned to one piece stays in that piece. Environment variables carry the piece's name (Jerusalem uses `JERUSALEM_*`).
5. Put source scores and reference recordings in `source/`, and outputs in `renders/`, `stems/` and `alt/`; git ignores them. Everything else in a piece folder is published, so check the licence of anything you add.
6. Write `pieces/<name>/README.md`, with its credits, and add a row to the table above.

## Setting up

All commands run from the repository root.

```bash
python3.13 -m venv _env.nosync/venv && _env.nosync/venv/bin/pip install -r requirements.lock.txt
```

`_tools.nosync/bin/` holds `sfizz_render`, built from source with a float32 WAV patch. FFmpeg and FluidSynth come from Homebrew. Scores are engraved with MuseScore Studio 4. The details are under "Environment" in [Jerusalem's production notes](pieces/jerusalem/docs/production_notes.md).

## Sample libraries and tools

The libraries are not in the repository (size and licences). These are the ones used so far and where the scripts expect them:

| What | Where it goes | Source and licence |
|---|---|---|
| Spitfire BBC Symphony Orchestra Discover | Plug-in and samples | Spitfire Audio (free with registration). `dtm/bbc.py` writes `libraries/BBCSO_states/*.state` |
| Spitfire Symphony Orchestra Discover (Kontakt Player 8) | Plug-in and `libraries/SSO_states/` | Spitfire Audio (free with registration, authorised in Native Access). The states are Kontakt's own encrypted files, tied to the authorisation, so they are not included (how to make them: [`research/kontakt_sso/REPORT.md`](research/kontakt_sso/REPORT.md)) |
| VSCO 2 Community Edition (SFZ, 1.1.0) | `../VSCO-2-CE-1.1.0/` (`libraries/VSCO2CE` links to it) | Versilian Studios (CC0), [github.com/sgossner/VSCO-2-CE](https://github.com/sgossner/VSCO-2-CE). `pieces/jerusalem/scripts/build_vsco.py` builds the wrappers in `libraries/VSCO_custom/` |
| VCSL pipe organ | `libraries/VCSL_PipeOrgan/` | Versilian Studios, VCSL (CC0), `Aerophones/Edge-blown Aerophones/Pipe Organ` |
| Bureå Church organ | `libraries/Burea_Church/pkg/` | Lars Palo, `BureaChurch.orgue` (CC BY-SA 2.5), unpacked |
| Virtual Playing Orchestra 3 | `libraries/VPO3/` | Paul Battersby (free). `pieces/jerusalem/scripts/build_presets.py` builds `Custom-Jerusalem` |
| GeneralUser GS (SF2, and converted to SFZ) | `libraries/GeneralUser_GS/` | S. Christian Collins (free). Play the SF2 with FluidSynth: the SFZ conversion has wrong key ranges and filter cutoffs, and no exclusive classes (measured on the drum kits, [Native Faith's sounds](pieces/native_faith/docs/sounds.md)) |
| Salamander Grand Piano V3 | `libraries/Salamander/pkg/` | Alexander Holm (CC BY 3.0), a Yamaha C5. FreePats, `SalamanderGrandPiano-SFZ+FLAC-V3+20200602.tar.gz` (742 MB), unpacked; then run `dtm/salamander.py` |
| Iowa Piano (VST2) | `~/Library/Audio/Plug-Ins/VST/Iowa Piano.vst` | Free plug-in of the University of Iowa Electronic Music Studios' piano samples. Sounds an octave low (transpose +12); see [`research/ssd_plugins/REPORT.md`](research/ssd_plugins/REPORT.md) |
| Keyzone Classic (VST2) | `/Library/Audio/Plug-Ins/VST/Keyzone Classic.vst` | Free plug-in by Bitsonic, a sampled grand. Layered with Salamander for Native Faith's piano (v6) |
| MAIR (real-hall impulse responses; optional for Jerusalem, needed for Native Faith) | `libraries/MAIR/pkg/` | H. Lee and C. Millns, Applied Psychoacoustics Lab, University of Huddersfield. Zenodo record 2639677, `MAIR-Library-and-Renderer-v1.1.zip` (897 MB, CC BY 4.0). St Paul's Hall, Huddersfield |

A survey of other free orchestral libraries is in [docs/library_survey.md](docs/library_survey.md).

## Credits

- Audio made with the Bureå samples must credit: "Bureå Church organ samples by Lars Palo (CC BY-SA 2.5)".
- Audio made with the MAIR hall must credit: "Hall impulse responses: MAIR library, H. Lee and C. Millns, Applied Psychoacoustics Lab, University of Huddersfield (CC BY 4.0)".
- Each piece's README gives its own credits.
- Software: Python (NumPy, SciPy, DawDreamer, Pedalboard, pyloudnorm, mido), sfizz, FluidSynth, Kontakt Player 8, MuseScore Studio 4, FFmpeg.
