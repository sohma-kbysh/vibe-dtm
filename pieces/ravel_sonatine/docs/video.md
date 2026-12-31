# The falling-notes video (2026-12-31)

Every note of the performance falls onto an 88-key keyboard, over the v7 mix, 60 frames a second: the first movement in 3840 x 2160, and the older v6 of the whole work in 1920 x 1080.

- Two colours, one for each hand: the right hand is pale rose, the left hand crimson. Everything else on the picture takes its tint from these two: smoke, flash, played keys, the line over the keyboard. (The first version had four colours, with the tune lighter in each. The user: a piano has only a right hand and a left hand. The second had blue and amber, which did not hold together.)
- The upper staff is the right hand's and the lower one the left's, also where one beam runs over both, as in the opening of the third movement. The few exceptions come from the first edition and are listed as `OTHER_HAND` in [`video.py`](../scripts/video.py): the chord marked *m.g.* in the first movement, the runs in bar 53 of the third, the G♯ in its bar 127, and its last chord, where the left hand reaches over the right.
- A bar is as long as its key is held. The pedal is not shown.
- Thin lines stand at every C and F, and fall with the bar lines of the score.
- The sound starts 4 s late, so that the first notes have room to fall. Each movement's title stands in the silence before it.

The renderer of the [Native Faith video](../../native_faith/docs/video.md) was tried first. The user missed the feeling of a fluid in it, and found the notes artificial and the keyboard not real enough. So this video has its own renderer. A version with liquid notes was dropped on the user's word: only the smoke should flow, the notes should just look natural. Then the user asked for the feeling of a Synthesia video, with one family of colours: glossy bars, a white flash, bright keys that light up whole. A painting behind the notes was dropped again; the background is black.

## How it is drawn

[`dtm/fallingnotes_fluid.py`](../../../dtm/fallingnotes_fluid.py) draws the frames in order on a CUDA GPU with PyTorch; [`dtm/keyboard3d.py`](../../../dtm/keyboard3d.py) draws the keyboard; [`dtm/fallingnotes_bright.py`](../../../dtm/fallingnotes_bright.py) paints both in the final look.

**Notes.** Straight bars with rounded corners, almost as wide as their keys. They are white at the tail and take the hand's colour towards the head, with a light rim. (`fallingnotes_fluid.py` alone draws them as frosted glass without gloss.)

**Flash.** Where a note meets its key there is a white-hot core with short, uneven tongues. It is brightest at the strike and stays low while the note is held.

**Smoke.** "Stable fluids" on a half-resolution grid:

- a struck key blows a jet of air and coloured smoke upwards, stronger for louder notes; a held key goes on feeding it a little;
- the smoke itself is what makes the air rise;
- the FFT pressure solve works on the mirrored field, so that the air is exactly divergence-free and slides along the walls and the keyboard instead of leaking through;
- a little viscosity and little vorticity confinement keep the curls large and slow;
- the smoke is carried at full resolution with bicubic sampling, so that it draws out into threads. Bicubic sampling alone sharpens a little every frame, which drew rings like a fingerprint after a second; a third of bilinear sampling cures that.

The smoke is lit from the upper left, with thin haze around it. It passes behind the bars.

**Sparks.** The particles of `fallingnotes_gpu.py`, fewer and softer, carried by this air.

**Keyboard.** The keys are real 3-D bodies, ray traced with 8 rays a pixel: white keys with notches, rounded edges and an overhanging lip, black keys tapered and crowned with a sloping front. A soft lamp stands at the upper left, in a dim room. A struck key goes down 10 mm at its front edge and comes back up. The notes and the smoke above are mirrored in the keys and throw their coloured light on them, with the black keys' shadows. The view keeps every key in its lane, so that the bars land where the keys are. The final look then brightens the white keys, deepens the black ones, and colours the whole of a played key; which pixels show a key's white is found by drawing the keyboard once with its white taken away.

**Light.** Everything is in linear light until the end: bloom at three widths, a film-like curve, gamma, and a dither against banding in the dark.

**Size.** All lengths are in units of a 1920 x 1080 picture. `ZOOM=2` gives each unit 2 x 2 pixels: bars, keys, smoke, flash and titles are drawn at that size, not enlarged. The air's flow is computed on the same grid as before, so the movement is the same; only the smoke it carries is finer. Without `ZOOM` the picture is the same as before, pixel by pixel.

## Making it

```bash
cd pieces/ravel_sonatine && $PY scripts/video.py v7_NYSteinway      # midi/video_notes.json and the sound, renders/..._video.wav
```

`--mvt 1` takes one movement alone (`midi/video_notes_1.json`).

On the CUDA machine, with `fallingnotes_bright.py`, `fallingnotes_fluid.py`, `keyboard3d.py`, `fallingnotes_gpu.py` (the encoder and the sparks), the notes and the sound in one folder:

```bash
python fallingnotes_bright.py video_notes.json out.mp4 --audio Ravel_Sonatine_v7_NYSteinway_video.wav
```

For 3840 x 2160 put `ZOOM=2` before it, and `--encoders 4` after it: about 76 ms a frame on an A800, with 12 GB of its memory.

[`check_video.py`](../scripts/check_video.py) then reads every frame back (a larger one brought down to 1920 x 1080) and checks it against the notes: every bar in sight is lit, the played keys move, and the others keep still. Repeated notes must be seen apart at least once on their way down.
