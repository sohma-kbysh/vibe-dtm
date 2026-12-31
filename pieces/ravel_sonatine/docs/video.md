# The falling-notes video (2026-12-31)

Every note of the performance falls onto an 88-key keyboard, over the v6 mix: 1920 x 1080, 60 frames a second.

- The upper staff is blue, the lower one amber. In both, the tune is lighter than the rest (the roles come from [`plan.py`](../scripts/plan.py)).
- A bar is as long as its key is held. The pedal is not shown.
- The sound starts 4 s late, so that the first notes have room to fall. Each movement's title stands in the silence before it.

The renderer of the [Native Faith video](../../native_faith/docs/video.md) was tried first. The user missed the feeling of a fluid in it, and found the notes artificial and the keyboard not real enough. So this video has its own renderer. A version with liquid notes was dropped on the user's word: only the smoke should flow, the notes should just look natural.

## How it is drawn

[`dtm/fallingnotes_fluid.py`](../../../dtm/fallingnotes_fluid.py) draws the frames in order on a CUDA GPU with PyTorch; [`dtm/keyboard3d.py`](../../../dtm/keyboard3d.py) draws the keyboard.

**Notes.** Straight bars with rounded corners, like frosted glass lit from inside. The light thins out towards the edges and the tail, with a fine grain and no gloss. While a bar sounds, it warms up from its foot.

**Smoke.** "Stable fluids" on a half-resolution grid:

- a struck key blows a jet of air and coloured smoke upwards, stronger for louder notes and for the tune; a held key goes on feeding it a little;
- the smoke itself is what makes the air rise;
- the FFT pressure solve works on the mirrored field, so that the air is exactly divergence-free and slides along the walls and the keyboard instead of leaking through;
- a little viscosity and little vorticity confinement keep the curls large and slow;
- the smoke is carried at full resolution with bicubic sampling, so that it draws out into threads. Bicubic sampling alone sharpens a little every frame, which drew rings like a fingerprint after a second; a third of bilinear sampling cures that.

The smoke is lit from the upper left, with thin haze around it. Part of it passes in front of the bars, at most far enough to leave them readable.

**Sparks.** The particles of `fallingnotes_gpu.py`, fewer and softer, carried by this air.

**Keyboard.** The keys are real 3-D bodies, ray traced with 8 rays a pixel: white keys with notches, rounded edges and an overhanging lip, black keys tapered and crowned with a sloping front. A soft lamp stands at the upper left, in a dim room. A struck key goes down 10 mm at its front edge and comes back up. The notes and the smoke above are mirrored in the keys and throw their coloured light on them, with the black keys' shadows. The view keeps every key in its lane, so that the bars land where the keys are.

**Light.** Everything is in linear light until the end: bloom at three widths, a film-like curve, gamma, and a dither against banding in the dark.

## Making it

```bash
cd pieces/ravel_sonatine && $PY scripts/video.py v6_NYSteinway      # midi/video_notes.json and the sound, renders/..._video.wav
```

On the CUDA machine, with those two files, `fallingnotes_gpu.py` (the encoder and the sparks), the notes and the sound in one folder:

```bash
python fallingnotes_fluid.py video_notes.json out.mp4 --audio Ravel_Sonatine_v6_NYSteinway_video.wav --crf 17 --encoders 4
```

[`check_video.py`](../scripts/check_video.py) then reads every frame back and checks it against the notes: every bar in sight is lit, the played keys move, and the others keep still. Repeated notes must be seen apart at least once on their way down.
