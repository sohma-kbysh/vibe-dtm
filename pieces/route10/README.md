# Route 10 (10番道路) — a mockup of the Super Smash Bros. arrangement

The "Latin" (tango-like) arrangement of "Route 10" from *Pokémon Black / White* (music by Shota Kageyama; arranged by Midiplex Co., Ltd., arrangement supervisor Yoko Shimomura, first in *Super Smash Bros. for Nintendo 3DS / Wii U*, also in *Ultimate*), remade from an analysis of its recording: accordion, strings (BBC Symphony Orchestra Discover), piano, nylon guitar and shaker, 212 bpm, 3:45 with the recording's fade.

The music is copyrighted. This folder publishes the code and the notes; the reference recordings, the purchased transcription, the fan MIDI, the generated MIDI and the renders stay local.

## The game's original (`build_orig.py`)

The original's notes come from a purchased MuseScore transcription of the game's track (screenshots of its score, read into `source/score_b/transcription.txt`, local): 40 bars in 4/4, Eb major, 140 bpm — an intro of 4 bars, then bars 5-40 repeated (A 5-20, B 21-36, the intro again 37-40). Its parts: two string staves (the sustained chords, and the counter-line Eb3-G4), flutes in thirds (8va), the accordion's tune, a guitar (8vb), a bass (8vb), drums, splash cymbal and hand claps.

Where it differs from the fan MIDI: the guitar has three-note chords strummed on the 16ths 0, 2, 3, 4, 6, 10, 12, 14 (the fan MIDI: dyads on 0, 4, 6, 10, 14); the bass walks differently in places (bar 5: C G Eb F G, the fan MIDI's C G C Eb G); bar 11 is D7 with A natural (the fan MIDI: Ab), which the Smash recording confirms (A against Ab in its chroma, 0.84 to 0.44); the second strings sit an octave below the fan MIDI's "Strings - High".

[`build_orig.py`](scripts/build_orig.py) plays it in the score's own instrumentation: the chords on BBC SO violins, the counter-line on violas and cellos, the flutes on BBC SO flutes, the tune on the accordion (GeneralUser GS), the guitar on MF Natural Concert Guitar, the bass on BBC SO basses pizzicato; kick on 0, 6, 10, 14, side stick on 2 and 4, crash and splash at the sections, claps in the intro bars, a reverse cymbal into bars 5 and 21. Form: intro, the loop twice, its first 8 bars fading (2:24).

```bash
PY=../../_env.nosync/venv/bin/python
$PY scripts/build_orig.py
cd scripts && ROUTE10_SET=orig $PY render.py && ROUTE10_SET=orig $PY mix.py --out original_v1 --no-dyn --lufs -14
```

`ROUTE10_SET=orig` keeps its jobs (`midi/orig/`) and stems (`_render_cache.nosync/jobs_orig/`) apart from the Smash mockup's.

## What the analysis found

Scripts: `scripts/analysis/a01`-`a17` (librosa; run with the analysis venv of `pieces/route6`). Figures and numbers in `analysis/` (local).

- **Tempo and grid**: the recording is sequenced, one tempo throughout. The loop is 101.889 s long (onset autocorrelation and the repeat of the whole spectrum), and the note onsets fall on a grid of 1/720 of it: an 8th of 141.51 ms, **212 bpm**. The first downbeat is at 0.306 s.
- **Bars**: harmony and bass change most at one position of 8 8ths, so a bar is 1.132 s. That is the bar of the game's original (140 bpm), played 1.51 times faster: the fan MIDI's melody, bass and harmony line up bar for bar.
- **Form** (bars): a light intro of 4 bars, then a loop of 90 bars, played twice, then the loop's first 15 bars under a fade (3:28-3:45):

  | Bars | Section | |
  |---|---|---|
  | 4 | intro | the original's intro (C pedal, Eb5-D5-C5-D5 over G4) |
  | 16 | A | the original's bars 4-19 |
  | 16 | B | the original's bars 20-35 |
  | 8 | C pedal | new: C held two bars at a time (picked up by G), the intro's chords, a falling line G4 Ab4 G4 F4 Eb4 |
  | 16 | A | the original's bars 40-55; the tune an octave down with vibrato (violin) |
  | 16 | B | the original's bars 56-71, its last 4 bars reharmonised: Fm, Bb, Ab, Db |
  | 2 | | new: Cb (B major), Db |
  | 8 | Eb pedal | new: as the C pedal, on Eb |
  | 4 | intro | |

- **Instruments** (SmashWiki: piano, acoustic guitar, violin, accordion): the tune's long notes have almost no vibrato (accordion), except in the second A, where it sits an octave down with 17 cents of vibrato (violin). 8-14 kHz holds an 8th-note shaker. The percussion is 10-20 dB under the instruments.
- **Rhythm**: the bass keeps the original's pattern (8ths 0, 3, 5, 6, 7); the low band's onsets are strongest there.

## How the mockup is made

- [`build.py`](scripts/build.py): the original's tracks placed in the form above at 212 bpm. By default (v8) from the purchased orchestral score below: its bars 2-41 are the original's 40 bars, with the tune's chromatic grace notes and the guitar's six-string chords from its TAB. Where the three sources disagree, the Smash recording decides, by the chroma of its bass or middle register at all four plays of the bar: the bass takes the transcription's note in 26 8ths (`SMASH_BASS`); the counter-line is the transcription's except bars 20, 24, 28, 32 (the fan MIDI's F-Ab-Eb, as the score's violas); bars 23, 31, 33, 35 keep the original's chords, where the score's arranger changed them (`GUITAR_B`). Against v7, the notes follow the recording better in every section (chroma similarity per 8th: bass 0.77 -> 0.81, middle 0.904 -> 0.913). `--src score` builds from the transcription alone (v7), `--src fan` from the fan MIDI (v6). Accordion: the tune (the original's harmonica) in A and B, the C and Eb pedals' chords, the Cb-Db bars. Strings: the intro's chords (violins on top, violas under), the original's string line, its piccolo line in thirds (high held dyads), and in the second A the tune an octave down. Since v12, from a measurement of the recording at every sustained note ([`a18_who.py`](scripts/analysis/a18_who.py): the pitch wobble of each note's harmonics 1-3 at 4-9 Hz, and how much of each spectral line lies within 15 cents of its peak): the accordion's tune in A is steady and narrow (3.6 cents, 0.71); the intro's chords are wider (0.54-0.64) and the high dyads wobble (6-11 cents, vibrato visible in a spectrogram), as strings; in the second A no steady line plays the tune at its written octave or the counter-line. Piano: tango marcato (a short chord on every beat, 1 and 3 heavier, the root in octaves in the left hand). Guitar and double bass: the original's parts (the score's three-note chords and strum). Shaker on every 8th with 3-3-2 accents; the original's claps in the intros. The new sections are written from the analysis.
- [`render.py`](scripts/render.py) (Native Faith's, with SFZ paths with spaces and backslashes fixed): GeneralUser GS through FluidSynth (Tango Accordion, claps, maracas), sfizz for the Salamander Grand Piano and MF Natural Concert Guitar, and the strings with BBC Symphony Orchestra Discover ([`bbcr.py`](scripts/bbcr.py), on the repository's `dtm/bbc.py`): violins I (long notes long, notes under 0.17 s spiccato), basses pizzicato for the bass line and long for the pedals; in the C and Eb pedal sections violas and cellos hold the chord under the accordion, and in the B sections the cellos hold each bar's root. Long notes go in monophonic lanes with the library's slow swell inverted; short notes are cut at their written end; every patch is moved earlier by its measured onset.
- Sounds of the Smash version since v9-v11: the shaker is VSCO 2's Camo's Shaker (8 real hits, `libraries/VSCO_custom/vsco_shaker.sfz`, picked at random, low-passed at 10 kHz); the accordion is Jörg Bleymehl's Bandoneon V2.5 SoundFont with a bellows swell on CC11 (`bellows()` in `build.py`) and a +8 dB peak at 1.6 kHz (v10). The Smash accordion is a bright free-reed accordion, not a bandoneon: its 3rd-4th harmonics are level with the 2nd, the bandoneon's 11-19 dB under, more than EQ can move. v11 renders the same part (`midi/cubase/accordion.mid`: `midi/jobs/accordion.mid` without its program and bank changes) in Cubase LE AI Elements 9.5 with HALion Sonic SE's "[GM 022] Accordion", exported from bar 1 (time 0) as a WAV, and mixes it with `--swap accordion=WAV@accordion_halion` (a +8 dB shelf above 2.2 kHz): the tune's 3rd-12th harmonics are 4.2 dB from the recording's on average (v10: 8.4), and the 2-4 kHz bands of the A and B sections 0-5 dB under it (v10: 5-8).
- [`mix.py`](scripts/mix.py): EQ, panning, a room reverb (RT60 1.3 s), and the recording's dynamics: the level per bar is moved towards the recording's (at most +-8 dB, smoothed over 2 bars). Master to the recording's loudness (-11.4 LUFS), true peak -1 dBFS, the same fade.
- [`check.py`](scripts/check.py): level per octave band against the recording, per section (the recording is cut above about 15.5 kHz: ignore the top band). v5: within +-3.5 dB from 31 Hz to 8 kHz in the A and B sections; the onsets line up with the recording's (lag 0 ms, correlation 0.8).

```bash
PY=../../_env.nosync/venv/bin/python
$PY scripts/build.py && $PY scripts/render.py && $PY scripts/mix.py --out v8 && $PY scripts/check.py v8
# v12: render midi/cubase/accordion_v12.mid (midi/jobs/accordion.mid without its program and
# bank changes) in Cubase ("[GM 022] Accordion", 44.1 kHz WAV, from bar 1) first
$PY scripts/mix.py --out v12 --swap accordion=source/cubase/route10_acc_gm022_v12.wav@accordion_halion
```

Needed, not in the repository: `source/score_b/transcription.txt` (the purchased transcription, read out; or `source/vgmusic/PBW-Route-10.mid`, a fan sequence of the game's original by TurquoiseStar17, VGMusic, with `--src fan`) and `source/reference/ssbu_route10.wav` (the recording, for the analysis and the mix's dynamics).

## The orchestral version (`build.py --orch`)

The same tango (the Smash version's form and tempo) with an orchestra around it, after a second reference, the *Pokémon Masters EX* version (`scripts/analysis/m01`-`m06`):

- **What the Masters version is**: the game's original form and tempo (140 bpm, one loop = 40 bars = 68.55 s: intro 4, A 16, B 16, 4 more), played by real instruments. Its tune stays at the original octave without vibrato (a reed, as in the game); in B the strings' counter-line moves an octave down with string vibrato (cellos / violas); the lower strings' chords have 24-39 cents of vibrato (bowed); the piccolo's thirds sound an octave lower (flutes). Its spectrum has more 62-250 Hz than the Smash version and less 2 kHz.
- **What `--orch` adds** (BBC SO Discover): in B the counter-line an octave down on cellos and violas, horns on the guitar's dyads, the strings' tango marcato (spiccato chords on the beats: violas, second violins an octave up), timpani on the phrase starts; in A the marcato and the cellos' roots in its second half; the piccolo's line on the flutes, an octave down; the harp's arpeggios under the C and Eb pedals, their falling line doubled by the clarinet (C) and the horns (Eb), the bass trombone holding Eb; in the reharmonised end of the second B the horns on the tune an octave down, trombones' and bass trombone's chords growing into Cb-Db-Eb, timpani on each root; in the intros the chords stabbed 3-3-2 by the strings over horns holding C and G.
- The mix adds a master EQ for it (`ORCH_MASTER_EQ`): the orchestra thickened 250-500 Hz. `orch_v2`: within +-3 dB of the Masters version's long-term spectrum from 62 Hz to 8 kHz.

```bash
$PY scripts/build.py --orch && $PY scripts/render.py && $PY scripts/mix.py --out orch_v2
```

## The purchased orchestral arrangement (`build_arr.py`)

"Unova Route 10" arranged by Gabe Nunag (MuseScore), bought by the user: 121 bars at 140 bpm for accordion, piccolo, flute, oboe, clarinet, bassoon, horn, trumpet, trombone, bass trombone, tuba, strings, piano, acoustic guitar (capo 3, with TAB), acoustic bass (with TAB), drum set, tenor drums, timpani, tambourine, hand claps and reverse cymbal. Its 26 pages (screenshots, `source/score_a`, local) were read into `source/score_a/transcription/pNN.txt` (format: `FORMAT.md` there): a staff/barline finder and a crop tool that labels every line and space with its pitch for that staff's clef, then each page read part by part, every bar checked to add up. The guitar and bass come from their TAB where it has numbers; where the bass TAB and its notation disagree (bars 53, 82-85, 89), the notation, which doubles the cellos, basses and tuba. The tune agrees with the purchased transcription of the original note for note, and its grace notes (F#-G, C#-D, A-Bb) with the fan MIDI.

Form: bars 1-118 (the 1st ending), back to bar 46, then the 2nd ending (119-121): 193 bars; rit. into a ♩=110 piano solo (bars 99-106, the right hand in treble 8va), accel. back to 140 (5:37).

[`build_arr.py`](scripts/build_arr.py) plays it as written: BBC SO Discover for the strings (long; 16ths and staccato notes spiccato; pizz.; tremolo), woodwinds (piccolo added to `bbcr.py`), brass and timpani (rolls as 32nds); Salamander piano, MF Natural Concert Guitar, BBC SO basses pizzicato for the acoustic bass, GeneralUser GS for the accordion and the percussion. Dynamics set velocity and the BBC patches' dynamic layer; hairpins ramp it.

```bash
$PY scripts/build_arr.py
cd scripts && ROUTE10_SET=arr $PY render.py && ROUTE10_SET=arr $PY mix.py --out arr_v1 --no-dyn --lufs -14
```

## Not yet right

- The C and Eb pedal sections are darker than the recording (4-16 kHz 6-9 dB low, 500 Hz-1 kHz 2-6 dB high).
- The accompaniment's exact voicings and the new sections' lines are read by eye from spectrograms, not transcribed note for note.
- The accordion is still a General MIDI patch (HALion Sonic SE's), rendered by hand in Cubase; its 4th harmonic stays 8-12 dB under the recording's. A real accordion library would be closer.
- The Smash recording's bass agrees with neither transcription everywhere (bar 12's D-B is the score's, bar 9's F on beat 3 the fan MIDI's): Midiplex seems to have rewritten it in places; the mockup plays the score's.

## Credits

- Music: Shota Kageyama, "Route 10" from *Pokémon Black / White* (2010). Arrangement: Midiplex Co., Ltd. (Super Smash Bros.). © Pokémon / Nintendo / Creatures Inc. / GAME FREAK inc. This is an unofficial mockup.
- Notes: a purchased MuseScore transcription of the original, and the purchased arrangement "Unova Route 10" by Gabe Nunag (MuseScore), both local only; reference MIDI: TurquoiseStar17 (VGMusic), local only.
- Sounds: GeneralUser GS by S. Christian Collins; VSCO 2 Community Edition, Versilian Studios (CC0); Salamander Grand Piano V3 by Alexander Holm (CC BY 3.0); MF Natural Concert Guitar by Markus Fiedler (terzmagazin.de; CC BY-NC-SA 3.0, modified to allow use in music productions); BBC Symphony Orchestra Discover (Spitfire Audio); Bandoneon V2.5 SoundFont by Jörg Bleymehl (free for any music); HALion Sonic SE 3 (Steinberg, with Cubase LE AI Elements).
