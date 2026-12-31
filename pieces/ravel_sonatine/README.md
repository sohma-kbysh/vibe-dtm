# Ravel: Sonatine, M. 40

Maurice Ravel's Sonatine for piano (1903-1905), all three movements, played from the score by code: *Modéré*, *Mouvement de menuet*, *Animé*. The score is read from an encoding, corrected against the first edition, turned into a performance MIDI (timing, touch, pedal), and rendered on a concert grand in a real hall.

The composer died in 1937 and the edition is from 1905. The encodings of the notes that were used for reading and comparing carry no licence, so they stay local, like the renders; the MIDI here is the performance made from them.

## The notes

A MusicXML encoding of the three movements, checked against the first edition (Durand, Paris 1905): 48 corrections, listed with how they were found in [docs/score_check.md](docs/score_check.md). The first movement's repeat and the menuet's (bars 1-12) are played.

## The performance

[`plan.py`](scripts/plan.py) holds the decisions, as data; [`build.py`](scripts/build.py) carries them out.

- **Tempo.** A curve per movement in quarters per minute: the edition's *Rall.*, *a tempo*, *Animé*, *Plus lent* where it prints them, and on top a small arch for each phrase, breaths and fermatas in seconds, and a slow wandering of about 1 %. The edition has no metronome marks. The speeds follow a recording, Nobuyuki Tsujii's (AVEX, 2015), as far as its public 30-second previews show it: the note onsets were measured in I bars 23-36, II 14-30 and III 38-53, and carried over to the places where that music comes back. In II and III the played onsets stay within about 15 ms of the measured ones (standard deviation), in I within about 30 ms. The rest of each movement follows a second recording in its proportions: Seong-Jin Cho's (Deutsche Grammophon) in the first and the third, Martha Argerich's in the second. Every onset was measured while the published video played, and the lengths of the half beats (in III, of the beats), brought to the pace of the first recording, were carried over; II and III keep the whole length of the first recording. Where the onsets of the fast third movement could not be read clearly, the beats were evened out. No audio of the recordings is used or included.
- **Dynamics.** The printed ones, joined by curves; in the bars measured from the first recording the levels follow it, also where the edition prints another dynamic; elsewhere they lean towards the second one's, near the printed ones: *ff* stays *ff*, and *pp* stays *pp*. A sound level in dB is worked out for every note and turned into a velocity by the measured response of the Salamander piano (kept for the Steinway below).
- **Voicing.** Each note has a role (tune, its octave, a second line, bass, inner voice, running figure) and a level under the tune, adjusted for each movement: the tune stands further out in the first, the bass is lighter in the second, the running figures are fuller in the third. The texture closes up when it gets loud.
- **Touch.** The tune is a few ms ahead of the chord, rolled chords arrive with their top note on the beat, grace notes come before it, repeated keys are let go in time to be struck again.
- **Pedal.** Changed with the harmony, just after the new notes sound: at every bar and new bass, and wherever the ringing notes would clash with the new ones; long pedals where the bass must go on sounding. It stays up long enough for the dampers of the low strings, and the fingers hold what was just struck until the pedal has it.

## The sound

- v8: a New York Steinway D, modelled by Pianoteq 9 (Modartt; the evaluation version). The software and the scripts that drive it are not in this repository.
- The scripts here play the same MIDI on the Salamander Grand Piano V3 (a Yamaha C5) through sfizz, the piano of v1. [`piano.py`](scripts/piano.py) evens out the samples' level, brightness and place from key to key and gives the dampers a half pedal; [`render.py`](scripts/render.py) renders each movement.
- [`mix.py`](scripts/mix.py): no EQ on the piano but a cut below the lowest key; St Paul's Hall (Huddersfield) from the MAIR library, 1 dB under the direct sound in all and with less of its low range, which would blur the running notes; one gain for the whole work so that the movements keep their proportions; and a true-peak limit. `--dry DIR` takes the movements from another piano.

v8: 11:02 in all (3:55, 2:59 and 3:57 of playing), -20.0 LUFS over the whole work, loudness range 19 LU, -1 dBTP. The limiter works for a third of a second in all, by 0.9 dB at most.

## Checks

[`check.py`](scripts/check.py) reads the MusicXML with a reader of its own and checks that the events and the MIDI play exactly the score's notes, that no key is struck while it is down, that notes keep their order and chords stay together, and that the rendered audio follows the MIDI and has no clipping, clicks, gaps or cut-off ends. It shares the list of corrections with the performance, so a wrong correction would not show.

## Reproducing

This gives the present performance on the Salamander piano. From the repository root, with the encodings in `pieces/ravel_sonatine/source/tpc/`:

```bash
export PATH="$PWD/_tools.nosync/bin:$PATH" PY="$PWD/_env.nosync/venv/bin/python"
```

```bash
$PY dtm/salamander.py && cd pieces/ravel_sonatine && $PY scripts/build.py && $PY scripts/render.py && $PY scripts/mix.py salamander && $PY scripts/check.py
```

| Script | |
|---|---|
| [`score.py`](scripts/score.py) | Reads the MusicXML into notes with exact positions, ties joined |
| [`score_fixes.py`](scripts/score_fixes.py) | The corrections to it |
| [`plan.py`](scripts/plan.py) | Tempo, dynamics, phrases, voicing, accents, pedal: data only |
| [`build.py`](scripts/build.py) | The performance: `midi/jobs/mvt1..3.mid`, `midi/jobs.json`, `midi/mvt*.events.json` (local) |
| [`piano.py`](scripts/piano.py), [`render.py`](scripts/render.py) | The piano and its rendering |
| [`mix.py`](scripts/mix.py) | Hall and master → `renders/` (WAV 24-bit, MP3 320 kbps) |
| [`check.py`](scripts/check.py) | The checks |
| [`video.py`](scripts/video.py), [`check_video.py`](scripts/check_video.py) | The notes, titles and sound for the falling-notes video ([docs/video.md](docs/video.md)), and the check of its frames |

## Credits

- Music: Maurice Ravel, *Sonatine pour le piano* (Durand, 1905). Reference scan: [Sibley Music Library](https://sibleydigitalscores.lib.rochester.edu/s/sibley-digital-scores/item/435218), University of Rochester; see also [IMSLP](https://imslp.org/wiki/Sonatine,_M.40_(Ravel,_Maurice)).
- Encodings read and compared (local only): [Tonal-Piano-Corpus](https://github.com/hectorbellmann-art/Tonal-Piano-Corpus); [KernScores](https://github.com/automata/ana-music) and [lilypond-practice](https://github.com/I0lagin/lilypond-practice) for the first movement.
- Pianos: Pianoteq 9 by Modartt (New York Steinway D), evaluation version; Salamander Grand Piano V3 by Alexander Holm (CC BY 3.0), modified as described above.
- Tempo and dynamics measured from: the previews of Nobuyuki Tsujii's Sonatine (AVEX, 2015), and, as published on YouTube, Seong-Jin Cho's first and third movements (Deutsche Grammophon) and Martha Argerich's second.
- Hall impulse response: MAIR library, H. Lee and C. Millns, Applied Psychoacoustics Lab, University of Huddersfield (CC BY 4.0).
