# The notes, checked against the first edition

The notes come from a MusicXML encoding of all three movements ([Tonal-Piano-Corpus](https://github.com/hectorbellmann-art/Tonal-Piano-Corpus)), engraved in Finale by its author. The reference is the first edition (Durand, Paris 1905, D. & F. 6624), in the scan of the [Sibley Music Library](https://sibleydigitalscores.lib.rochester.edu/s/sibley-digital-scores/item/435218).

1. **Bar lengths.** Every voice of every bar adds up to its time signature.
2. **Movement I, three ways.** The MusicXML was compared note by note with two other encodings, the KernScores one (in [ana-music](https://github.com/automata/ana-music)) and a LilyPond one ([lilypond-practice](https://github.com/I0lagin/lilypond-practice)). Each place where they differ was looked up in the scan. Most of the differences are the other two's.
3. **Movements II and III, by eye.** No second encoding was found, so every system was compared with the scan.
4. **The performance.** [`check.py`](../scripts/check.py) reads the MusicXML with a reader of its own and compares every note, and every note of the MIDI, with it.

Reading by eye can miss things: a wrong inner note in II or III is possible, in I it is unlikely.

## Corrections

Bars are numbered as in the MusicXML, which writes the first movement's repeat out: its bars 29-50 are the edition's bars 4-25 again, and from bar 51 on its numbers are 22 higher than the edition's. Beats are quarters from the bar line. The list itself is [`score_fixes.py`](../scripts/score_fixes.py).

| Movement | Bar | Beat | MusicXML | Edition | |
|---|---|---|---|---|---|
| I | 5 | 3/8 | E4 | F♯4 | inner tremolo note |
| I | 30 | 3/8 | E4 | F♯4 | the same bar in the repeat |
| I | 27 | 0 | G♯3 | not struck | tied from bar 26 |
| I | 57 | 1 | F♯4 | not struck | tied from the first beat |
| I | 59 | 1 | F♯6 | not struck | tied from the first beat |
| I | 61 | 1 | F♯6 | not struck | tied from the first beat |
| I | 62 | 3/2 | B4 | B♭4 | flat missing |
| I | 63 | 0 | B4 | B5 | inner voice is under the 8va line |
| I | 63 | 1/2 | A4 | A5 | inner voice is under the 8va line |
| I | 104 | 0 | A♯3 | B3 | as in bar 23 |
| I | 109 | 0 | A♯5 | A♯4 | chord an octave too high |
| I | 109 | 0 | C♯6 | C♯5 | chord an octave too high |
| I | 109 | 0 | G♯6 | G♯5 | chord an octave too high |
| II | 6 | 1 | G♭4 | G4 | natural missing |
| II | 13 | 0 | F6 | not struck | tied from the grace note |
| II | 55 | 0 | D♭6 | not struck | tied from bar 54 |
| II | 61 | 3/4 | C♭5 | C5 | natural missing |
| II | 62 | 0 | F4 | not struck | tied from bar 61 |
| II | 81 | 0 | D♭2 | not struck | tied from the grace note |
| II | 81 | 0 | A♭2 | not struck | tied from the grace note |
| III | 40 | 4 | G♯4 | G4 | natural missing |
| III | 42 | 0 | G♯4 | B2 | chord read in the treble clef |
| III | 42 | 0 | D5 | F♯3 | chord read in the treble clef |
| III | 45 | 19/4 | A4 | A♯4 | sharp missing |
| III | 53 | 0 | G♯7 | G♯6 | melody is not under the 8va line |
| III | 53 | 1 | E7 | not struck | melody is not under the 8va line (E6 is there already) |
| III | 53 | 11/6 | A6 | G♯6 | last note of the sextuplet, as in the first one |
| III | 55 | 2 | — | A3 | missing from the left-hand chord |
| III | 60 | 0 | A1 | A0 | 8a bassa |
| III | 72 | 0 | A6 | not struck | melody is not under the 8va line (A5 is there already) |
| III | 72 | 1 | G6 | not struck | melody is not under the 8va line (G5 is there already) |
| III | 72 | 2 | E6 | not struck | melody is not under the 8va line (E5 is there already) |
| III | 73 | 0 | D♯6 | not struck | melody is not under the 8va line (D♯5 is there already) |
| III | 73 | 1 | C♯6 | not struck | melody is not under the 8va line (C♯5 is there already) |
| III | 73 | 2 | A5 | not struck | melody is not under the 8va line (A♯4 is there already) |
| III | 73 | 2 | A4 | A♯4 | sharp of the chord still holds |
| III | 140 | 0 | A5 | C♯6 | first note of the theme |
| III | 143 | 4 | E♯4 | E4 | as in bars 144-145 |
| III | 146 | 17/4 | D♭4 | F4 | as in bar 148 |
| III | 146 | 9/2 | E♭4 | G4 | as in bar 148 |
| III | 146 | 19/4 | G4 | B♭4 | as in bar 148 |
| III | 156 | 0 | E♯7 | E♯6 | melody is not under the 8va line |
| III | 156 | 1 | C♯7 | not struck | melody is not under the 8va line (C#6 is there already) |
| III | 156 | 11/6 | F♯6 | E♯6 | last note of the sextuplet, as in the first one |
| III | 157 | 3 | E♯4 | E4 | natural still holds |
| III | 160 | 7/3 | E♯3 | F♯3 | as in bars 159 and 161 |
| III | 162 | 7/3 | E♯4 | E4 | natural missing |
| III | 172 | 0 | A♯5 | not struck | tied from the last grace note (the other five are struck again) |
| III | 33 | 0 | B3 | B3, held | the left hand's B lasts the whole bar |
