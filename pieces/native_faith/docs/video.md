# The falling-notes video (2026-12-13)

Every part's notes fall onto an 88-key keyboard, over the v6 mix. The look follows the piano-tutorial videos the user pointed to:

- glassy note bars with light moving inside them;
- keys lit in the colour of the part that plays them;
- a bright line along the top of the keyboard;
- sparks that rise from the struck keys in curling threads, like smoke.

After the first preview the user found the bars still cheap-looking, and asked for their reflections to be worked out properly. So each bar is now shaded as a piece of glass (below).

## The parts

| Part | Colour | Layer (front first) |
|---|---|---|
| Piano, right hand (ch 0) | pale gold | 1 |
| Piano, left hand (ch 1) | deep gold | 2 |
| Piano, second part (ch 4) | gold | 3 |
| Saw lead (bars 2-3) | magenta | 4 |
| Marimba | teal | 5 |
| Strings | red | 6 |
| Bass | violet | 7 |
| Drums | grey-blue, dim | 8 |

A key that two parts play at once takes the colour of the one in front, so the piano always wins. The drums have no pitch, so each drum is drawn on a key that no pitched part uses (those use 29-94):

- the kick and toms at the bottom of the keyboard (A0-D#1);
- the hi-hats and cymbals at the top (E7-B7).

Each hit is a short bar, at about half the opacity of the others. [`video.py --export`](../scripts/video.py) writes the notes, colours and layers to `midi/video_notes.json` (local).

## How it is drawn

[`dtm/fallingnotes_gpu.py`](../../../dtm/fallingnotes_gpu.py) draws each frame on the GPU with PyTorch. It runs in time from the start, since the sparks need the flow of the frames before.

**Notes.** Each bar is a rounded rectangle, drawn anti-aliased from its signed distance. The bars are found per key lane, so every pixel looks up only the bar in its own white-key lane and the one in its black-key lane.

Each bar is shaded as a slab of tinted glass whose edges are rounded in a quarter circle (up to 9 px). The normal comes from the distance to the edge, and the shading uses it as follows:

- **Highlights.** A key light at the upper left and a fainter one at the upper right make highlights on the corners. Three long soft-box lights (left, above, right) make thin streaks along the bevels, brightest near the top of each bar.
- **Reflections.** By Fresnel, the edges mirror what is around them: the sparks, the smoke, the line, the keys, and the other bars as they were a frame ago. These are sampled along the reflected ray from a blurred copy of the frame, 90 px out.
- **Refraction.** The middle shows what is behind the bar, bent by its edges (22 px) and tinted with its colour.
- **The keyboard's light.** The glowing line lights the lower and side bevels of the bars near it, falling off over about 150 px. A bar being played is lit from its foot.
- **Caustics.** Inside each bar there is the network of light seen on the bottom of a pool (a well-known iterated sine/cosine pattern). It moves down with the bars and slowly changes.

The keys are glossy: the bars and sparks just above them are mirrored in the tops of the keys, fading over about 40 px, more on the black keys than on the white.

**The fluid.** It is "stable fluids" on a quarter-resolution grid (480 x 270):

- every strike blows a jet of warm, coloured air up from its key;
- the warm air rises (buoyancy), and its heat fades over about a second;
- vorticity confinement keeps the curls;
- a slow, moving stream function stirs the air;
- velocity, heat and smoke are advected semi-Lagrangianly;
- an exact FFT pressure solve makes the flow divergence-free;
- the keyboard is a wall.

**Sparks.** They are particles in a ring buffer of half a million (a frame of this piece starts at most about 2,300):

- A third of a strike's sparks leave at once. The rest stream out over 0.25 s, and a long note keeps a trickle going.
- They leave from near the middle of the bar, upwards in a narrow cone.
- They are dragged into the flow (a time constant of 0.35 s) and rise a little on their own. The flow draws them out into threads.
- A few are glints, four times as bright. All of them twinkle and fade out over 1.1-2.6 s.
- Each is drawn over its path in the frame (5 steps, bilinear), with the coloured smoke faintly under it.

**Light.** Bloom is added at three widths, and a soft shoulder is used instead of clipping.

## Tuning, by looking at the frames

1. The sparks left in a wide, fast fan and the air cooled quickly. They hung over the keys as a flat layer of dust.
2. The heat was made to last about a second, with buoyancy and stronger vorticity confinement. The air then rose in curling plumes, but the sparks filled them as an even grain, like sand.
3. Narrow, even streams with half the sparks, and a few glints, gave threads that curl.
4. The bars were made glass, as above. Streaks on both bevels at the same strength looked like rails, so the right-hand one is a quarter as bright as the left-hand one.

## On a shared GPU

hayate's H100 is shared. When someone else's job took it, the first version went from 54 ms a frame to 375. The cause was that it waited for the GPU dozens of times a frame, for example to count the sparks or to find which notes were in sight. Each wait then also waited for the other job's turn.

Now nothing waits except the finished frame, and that frame is copied off the GPU while the next one is drawn:

- The notes in sight are a fixed-size window of indices, with a mask.
- Every frame writes a fixed block of 3,072 spark slots, the unused ones stillborn.
- All half-million slots are moved and drawn every frame; the dead ones have no weight.

## Making it fast

A profile of one frame showed where the time went. There were 5,843 small GPU kernels, each reading and writing a whole frame, and 73 ms of GPU time. The glass shading of the notes took 79 of the 96 ms: 16 layers (8 parts, white and black keys), each a few hundred whole-frame steps. Now:

- **The glass shading is one hand-written Triton kernel** (`_notes_kernel`). Each pixel shades all 16 layers in registers. A tile of 8 × 32 pixels skips a layer that has no bar in it.
- **The sparks are splatted by a Triton kernel too** (`_splat_kernel`): one thread a spark, with atomic adds.
- **`torch.compile` fuses the rest**: the fluid step, the strikes, the keys, the light, the bloom and the tone map.
  - The blur is now written as sums of shifted copies, so that it fuses. As a grouped convolution it was a slow cuDNN call.
  - The frame's time reaches these functions as a GPU tensor, so a new frame does not mean a new compilation.

A frame now needs 224 kernels and 2.3 ms of GPU time. The first run on a machine spends about two minutes compiling; later runs reuse the compiled kernels and start in 13 s. `--no-compile` runs the plain PyTorch code, and so does a machine without CUDA.

Then x264 was the limit. One x264 process encodes 83-89 frames a second here, however many threads it is given; it used about 6 of hayate's 384 cores. With `--encoders 8`, the video is cut into 5-second chunks, and eight x264 processes of 6 threads each encode them side by side: 342 frames a second in all. The chunks are joined without re-encoding. Each chunk starts with a keyframe. The frames wait in memory for their encoder; the whole render peaked at 3.5 GB.

**What "the same picture" means.** The notes, the glass, the keys and the light match the plain code to 3/255 a pixel; atomic adds sum in any order. The smoke and the sparks do not match frame for frame, because the fluid is chaotic:

- One step of the compiled fluid agrees with the plain one to 2 × 10⁻⁶.
- In three seconds, a difference that small grows into a different swirl.
- The plain code does the same to itself: nudged by one part in 10⁷, its velocities are 60% different after 3 s.

The sparks' number, colour and spread stay the same; only the shapes of the swirls differ.

## Running it

It runs on hayate (an NVIDIA H100), with another user's job on the GPU.

| | a frame | the 6-minute video (21,608 frames) |
|---|---|---|
| plain PyTorch code, one x264 | 61-92 ms | 33 min |
| compiled, one x264 | 12.7 ms (x264's limit) | 6 min 31 s, of which 2 min compiling |
| compiled, `--encoders 8` | 6.2 ms | 2 min 29 s, most kernels already compiled |

It is encoded with x264 at CRF 17: 411 MB, 1080p60, with the mix in AAC 320 kbps. Each finished video was checked:

- All 21,608 frames are there, 1/60 s apart.
- The only repeated frames are the black ones at the very end.
- In the chunked video, each frame around the joins matches its own number in the one-process video (38-40 dB), not a neighbour (20-25 dB).
- Every frame was checked against the notes: every bar in sight is drawn (the dimmest, a drum bar, at 33 grey), the notes area is never dark, and the keys and the line are all there.

The fast path had the same fault as the plain code: a bar coming in at the top could vanish for a few frames. In the first full render this happened in 371 frames. When two bars on one key both had their tops above the picture, either could win the pixel. Now the lower bar wins, in both paths.

```bash
cd pieces/native_faith/scripts && $PY video.py v6 --export
# on a CUDA machine with torch, numpy and imageio-ffmpeg:
python fallingnotes_gpu.py video_notes.json Native_Faith_v6_all.mp4 --audio Native_Faith_v6.wav --crf 17 --encoders 8
python fallingnotes_gpu.py video_notes.json clip.mp4 --audio Native_Faith_v6.wav --start 96 --dur 12   # a preview
python fallingnotes_gpu.py video_notes.json still.png --still 105                                      # one frame
```

The first version, the piano alone with simple sparks, is drawn on the CPU by [`dtm/fallingnotes.py`](../../../dtm/fallingnotes.py) (`video.py v6`).
