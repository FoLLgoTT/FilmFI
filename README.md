<p align="center"><img src="docs/logo.svg" alt="FilmFI: the name next to a large film reel rolling across a curved cinema screen, trailing a strip of film" width="320"></p>

# FilmFI

**Frame interpolation for films in the home cinema: as few artefacts as possible, with adjustable
smoothness.**

FilmFI is a DirectShow video filter for Windows. It sits between the decoder (LAV Video) and the
video renderer and adds intermediate frames, computed on an NVIDIA GPU with a neural motion
network.

Films run at 24 frames per second. On a large screen, camera pans and fast motion judder visibly,
and the larger the picture, the more it shows. Full motion interpolation smooths the judder away,
but turns the picture into the "soap opera" look. TVs and other displays therefore offer their
interpolation in several strengths, so that some of the film's motion character can be kept; in
fast scenes, though, their interpolation smears, tears and adds halos around moving objects.

On the PC, frame interpolation in the player so far meant full smoothness or none: there was no
interpolation whose strength could be set freely. FilmFI closes that gap.

## Features

- **Adjustable smoothness:** any strength from 5% to 100% in steps of 5%. Low strengths keep more of the film's motion
  character and judder, full strength is completely fluid. It is fixed for the whole film, so nothing switches between
  scenes (see [What the strength does](#what-the-strength-does)).
- **Neural motion network:** IFRNet-L handles real footage with grain, motion blur and large motion far better than
  classic block matching. Pairs whose motion it cannot match show a source frame instead of a smeared frame.
- **Fast scenes** are treated on their own: the borders of moving objects are softened, and interpolation can be reduced
  down to showing only film frames (see [Fast scenes](#fast-scenes)).
- **Film grain stays in place:** grain is detected and separated from the picture, so that it neither moves along with
  the objects nor gets weaker in the intermediate frames (see [Film grain](#film-grain)).
- **Cuts and flashes:** cuts are detected and never blended, and lightning is not taken for a cut
  (see [Cuts and flashes](#cuts-and-flashes)).
- **Exact timing:** output frames are placed on the exact grid of the display's refresh rate (23.976 fps → 59.94 Hz is a
  ratio of 2.5), with no uneven cadence. FilmFI even measures how far the clocks of the display and the sound device are
  apart, so that no frame is repeated or dropped because of it
  (see [Video clock and audio clock](#video-clock-and-audio-clock)).
- **The picture stays intact:** HDR10, HDR10+ and Dolby Vision metadata and the colour information pass through to the
  renderer. Output frames that fall on a source frame show it unchanged.

## What the strength does

The strength sets how far each intermediate frame moves away from the earlier source frame. The diagrams show
an object that moves evenly across the picture, one row per output frame, at a strength of 50%.

### 24 fps to 48 Hz

<p align="center"><img src="docs/strength-48hz.svg" alt="Strength 50% from 24 fps to 48 Hz: one intermediate frame lies between two source frames; it shows a moving object at 50% of the way from its position in the earlier source frame to its position at full strength, which lies on a straight line; source frames are unchanged" width="860"></p>

0% would repeat the earlier source frame, 100% is the position of completely fluid motion. At 50% the object takes
steps of 25% and 75% of the way between two source frames instead of two equal ones; the difference is the
judder that remains.

### 24 fps to 60 Hz

<p align="center"><img src="docs/strength-60hz.svg" alt="Strength 50% from 24 fps to 60 Hz: four intermediate frames lie between source frames A and C, none falls on source frame B; each shows the object at 50% of the way from the earlier source frame to its position at full strength" width="860"></p>

The ratio is 2.5, so only every second source frame is shown itself. The steps are 20%, 20%, 70%, 20% and
70% instead of 40% each.

## Fast scenes

Very fast motion is the hardest case for every interpolation. Within one film frame the picture moves by hundreds of
pixels, everything is blurred by the exposure, and behind moving objects new background appears that the other frame
does not show. There the motion network makes mistakes: smears, torn edges, and ghosts beside thin objects. FilmFI
recognises such scenes by the measured motion and has three settings against it:

| Setting | What it does | Price |
|---|---|---|
| [Soften motion borders](#soften-motion-borders) | softens the borders between two motions | a little less sharpness there, a little GPU time |
| [Reduced interpolation](#reduced-interpolation) | shows film frames instead of interpolated ones, or interpolates only partly | more judder in these scenes |
| [Reduced network resolution](#reduced-network-resolution) (not recommended, off by default) | searches the motion at a lower network resolution, which finds large movements more reliably | parts of objects flicker visibly more |

All other scenes stay as they are. "Reduced interpolation" steps in only where most of the picture moves very fast, from about 3% of
the picture's width per film frame at the start of a shot, or 5% within one. The other two begin a little earlier, and "Soften
motion borders" also works when only a part of the picture moves fast, such as a person running past in front of a calm background.

### Soften motion borders

<p align="center"><img src="docs/fast-soft-edges.svg" alt="Soft edges: at the border between an object that stands almost still and a fast background, a pixel is rendered as the mean of several places around it; a wrong border then fades instead of showing as a hard contour" width="860"></p>

Around an object that the camera follows, two motions meet, and the network rarely finds the border exactly. In every
output frame it is wrong in another way, which shows as a flickering contour. FilmFI therefore renders each pixel there
as the mean of several places around it. The mistake stays, but with soft edges it is much less visible. Areas with only
one motion keep their sharpness. When a fast object passes in front of a calm background, only its border is softened, and the
background stays exactly as it is.

### Reduced interpolation

What is not interpolated cannot have interpolation errors. Two sliders set how much is interpolated in very fast scenes. By
default about half of the output frames are made there, as strongly as in all other scenes, and the others are untouched
film frames.

With the relative strength at Off, FilmFI shows only film frames, each for the same time:

<p align="center"><img src="docs/fast-blend.svg" alt="Output frames during two film frames without interpolation: 24 fps to 48 Hz shows each film frame twice; 24 fps to 60 Hz would repeat them unevenly, three times and twice; FilmFI blends the output frame in which the film frame changes, so that each film frame lasts 2.5 output frames" width="860"></p>

- **Whole ratios** such as 24 to 48 or 120 Hz and 25 to 50 Hz need no blend: every film frame is repeated equally often.
- **Other ratios** such as 24 to 60 Hz would give an uneven rhythm. There the output frame in which the film frame changes is
  a blend of both.

The judder is that of the film itself. The two sliders set the balance between this and full interpolation.

**Interpolated frames** sets how many of the output frames are made. The others are untouched film frames:

<p align="center"><img src="docs/fast-levels.svg" alt="Levels of the slider: at 48 Hz 1 of 2 output frames is made; at 60 Hz 2 or 4 of 5; at 72 Hz 1 or 2 of 3; at 120 Hz 1, 2, 3 or 4 of 5; the numbers in the made frames show their place between two film frames in percent" width="860"></p>

The slider only offers levels that fit the film and the display, and keeps its position for each ratio. Fewer made frames mean
fewer frames with artifacts, more of them mean smoother motion. The default is about
the middle: 2 of 5 at 60 and 120 Hz, 1 of 3 at 72 Hz. At twice the film's rate there is only one level.

**Relative strength** sets how far the made frames move, as a share of the strength that applies to all scenes:

<p align="center"><img src="docs/fast-strength.svg" alt="A made frame halfway between film frames A and B at relative strength Off, 50 and 100 percent: at 24 fps to 48 Hz film frame A is moved by nothing, a quarter and half of the way; at 24 fps to 60 Hz both film frames are moved towards each other and blended, until they meet halfway at 100 percent" width="860"></p>

- **Off** moves nothing. Only film frames and their blends are shown, whatever the other slider says.
- **In between** the motion gets smoother step by step, and artifacts come back.
- **100%** (default) is as strong as in all other scenes. With all frames made, the highest level, "Reduced interpolation" then
  changes nothing; at twice the film's rate that is the only level.

With a strength of 60%, a relative strength of 50% gives 30%; the property page shows the result in brackets.

### Reduced network resolution

**Not recommended, and off by default:** parts of objects flicker visibly more, because the small network often
breaks up thin and small details.

The network finds motion only over a limited distance, counted in its own pixels. At a high network resolution very fast
motion can be longer than that, which leaves smears. With this setting FilmFI uses a smaller network for fast pairs, 480 pixels
wide, and returns to the set one when the motion gets slower. If the set network is already that small, the setting changes nothing.

### Which scenes count as fast

To see where FilmFI takes a scene as very fast, switch on "Show the kind of every frame" on the property page: most
frames are then named "fast scene". The exact rules are in the [technical notes](filter/README.md#decisions-per-pair).

## Film grain

Film grain is a new random pattern in every film frame. It does not move with the picture. Interpolation does not know that: it
moves the grain along with the objects and averages the patterns of two film frames. In grainy films the grain then seems to stick
to moving objects, and it is weaker in the intermediate frames than in the film frames.

With "Detect film grain" FilmFI separates the grain from the picture. Only the picture is moved. The grain of both film frames stays
where it is on the screen, and is mixed so that it keeps its strength:

<p align="center"><img src="docs/film-grain.svg" alt="Film grain: film frames A and B are each split into picture and grain; the picture is moved to the middle, the grain of both stays in place, and together they make the intermediate frame with grain as strong as in the film; without the option the grain moves along with the object and gets weaker" width="860"></p>

- **What counts as grain:** FilmFI measures the strength of the grain for every pair of film frames, separately for dark and bright
  parts. Fine structure that moves along with the picture is detail, not grain, and is interpolated as usual.
- **Colour grain** is treated the same way, except where it is very weak or the motion is very fast.
- **Very strong noise** also has coarse blotches. A second round separates those too.
- **Hardly any grain:** the picture is interpolated as without the option.

The option is on by default. It costs a little GPU time. Whether it is at work is shown in the picture by "Show the kind of
every frame" on the property page: "Grain: detected", "detected, coarse" for very strong noise, or "too little". The exact
rules are in the [technical notes](filter/README.md#film-grain).

## Cuts and flashes

At a cut the next source frame shows something else, so there is nothing to interpolate: a blend of both would
be a ghost image. FilmFI has to find every cut, and it needs something to show until the new shot begins.

### What is shown at a cut

<p align="center"><img src="docs/cut-output.svg" alt="Output at a cut from 24 fps to 48 Hz: repeating the last source frame makes a moving ball stop before the cut; FilmFI moves the last source frame on with the motion of the pair before, so the ball keeps moving until the new shot begins" width="860"></p>

Repeating the last source frame of a shot makes every movement stop for a moment before the cut. FilmFI moves
that frame on instead, with the motion between the two source frames before it and at the set strength. The new
shot begins exactly on time with its first source frame.

- The same goes for flashes: over up to three source frames in a row, each one moves on with the last known motion.
- If no motion of the shot is known yet, for example right after another cut, the last source frame is repeated.
- Before a cut to black, the black picture begins up to one source frame early. That is not visible; a
  picture standing still is.

### Cut or flash?

A flash, an explosion or lightning changes the picture as much as a cut, but the shot goes on. Three
questions tell them apart, for every pair of source frames:

<p align="center"><img src="docs/cut-decision.svg" alt="Decision for two source frames: if they do not look like a cut, they belong to the same shot and are interpolated; if they do but the fine structure is kept, only the light changed; if it is not kept but one shift of the whole picture fits clearly best, it is a jump within the shot, which is not blended; otherwise it is a cut" width="860"></p>

The third question helps where the light changes so much that the motion network finds wrong motion.
It does without the network: both pictures are reduced to 80 samples across, local brightness and contrast are
removed, and one is shifted over the other. Within a shot one shift fits clearly better than all others; across a
cut none does.

<p align="center"><img src="docs/cut-shift.svg" alt="Schematic match of two frames over the shift of the whole picture: for lightning a sharp peak at one shift, for a cut a flat line without a peak" width="860"></p>

Drawn animation often jumps from one pose to the next in front of a still background. That passes the third
question as well and is treated the same way.

A few flashes still count as cuts, mainly if one of the frames is almost entirely white or black. The two frames
are then not interpolated, and the last motion goes on, as at a cut.

To see the decisions while a film plays, open the filter's property page: "Show the kind of every frame" names
each output frame in the picture, and "Colour cuts red" tints the last frames before every detected cut. The exact rules and
thresholds are in the [technical notes](filter/README.md#decisions-per-pair).

## Video clock and audio clock

Two clocks run during playback. The display refreshes at its own pace, the video clock. The player usually follows the
sound device, the audio clock. Each has its own quartz, and neither is exact: a display of 60 Hz does not refresh exactly
60 times per second of sound. The deviation is usually around 0.01%, whatever the frame rate of the film and the
refresh rate of the display.

If the output simply follows the nominal refresh rate, the frames slowly drift against the refreshes, until one does not
fit any more. Depending on the direction, a frame is then repeated or dropped, a small stutter every few minutes. The
larger the deviation and the higher the refresh rate, the more often it happens.

<p align="center"><img src="docs/display-clock.svg" alt="Top: at the nominal rate the output frames slowly drift against the refreshes of the display until one frame is repeated; with FilmFI there are as many frames as refreshes, each due in the middle between two of them. Middle: FilmFI measures for 30 seconds only once per display and sound device, every later film is corrected from the start. Bottom, the example of 24 fps to 60 Hz for both directions: if the display runs faster than the sound, the picture slowly gets up to 4.2 ms ahead, then the film runs slightly slower for about 5 seconds until the picture is 4.2 ms behind; if the display runs slower, it is the other way round. This happens about once a minute" width="860"></p>

FilmFI measures the video clock against the audio clock and outputs exactly as many frames as the display shows. The
sound is not touched.

**Measuring: only once.** The first time FilmFI plays on a display with a sound device, it measures both clocks for
30 seconds and does not correct yet. The result is stored. From then on every film is corrected right from the start,
without another measuring phase; the value is only refined during playback. A new measuring phase is needed
only for another display, refresh rate or sound device.

**Correcting: in two alternating phases.** At many ratios output frames fall on source frames again and again, and those
are shown unchanged. If the film simply followed the corrected rate, most of them would be lost. So FilmFI does not
correct the film all the time, but in turns:

1. **Keep the pattern.** The film runs exactly in step with the output frames, so the source frames in the pattern are
   kept. Meanwhile the picture slowly drifts against the sound, by half a step at most (up to about 10 ms, depending on the
   ratio). This phase takes up most of the time.
2. **Adjust.** For some seconds the film runs very slightly slower or faster, until the picture has shifted by one step
   and output frames fall on source frames again. Only in this phase are there hardly any source frames. Then the first
   phase begins again.

The direction depends on the clocks. If the display runs faster than the sound, the picture gets ahead, and the film
is slowed down in the second phase. If the display runs slower, the picture falls behind, and the film is sped up.

At ratios without such a fixed pattern, for example 23.976 fps on exactly 60 Hz, there are no phases: the correction is
spread evenly.

**Example: 24 fps on 60 Hz.** On the PC used for the measurements the clocks were 0.016% apart, and one frame was repeated
every 105 seconds. Eight minutes of film with four repeated frames before had none with FilmFI's correction. Every fifth
output frame is a source frame here. The film keeps the pattern for about 47 seconds and then runs 0.17% slower for
about 5 seconds, which sets the picture back by 8.3 ms against the sound. So 19% of the output frames are source frames
instead of 20%, and picture and sound are at most about 4 ms apart.

With "Show the kind of every frame" the picture shows the measured correction and a small graph like the one above: how far
the picture is ahead of the sound, green while the film keeps the pattern and orange while it runs slower or faster. The
details are in [filter/README.md](filter/README.md#display-clock).

## Status

A working filter, developed and tested with MPC-HC and LAV Filters on an RTX 3060 Ti. Releases are ZIP
files with everything the filter needs; you can also build it and export the network models yourself.

## Requirements

- Windows 10 or 11, x64, and a 64-bit DirectShow player, for example MPC-HC with LAV Filters.
- An NVIDIA RTX GPU (RTX 20 or newer) with driver 580 or newer. The GTX 16 series is untested. Older
  cards such as the GTX 10 series do not work; FilmFI then shows the reason in the picture for the
  first 15 seconds and repeats the source frames. 4K needs a strong GPU, and
  the renderer needs GPU time as well. 1080p uses the same network as 4K by default. If playback is
  not smooth, set a smaller network resolution or switch off "Detect film grain".
- Interpolated formats: P010 and P016 (10-bit, HDR), NV12 (8-bit). Other formats pass through
  with repeated frames.

## How it works

<p align="center"><img src="docs/processing.svg" alt="Processing: every source frame goes into the GPU core and is converted and encoded; every pair gets a motion field, statistics and a camera-motion fit; every output frame is a warped and blended frame, a source frame moved on with the last motion, or a source frame; in fast scenes only some of the frames are interpolated" width="860"></p>

For every pair of source frames FilmFI:

1. takes both frames into the GPU core, as textures from the decoder (D3D11 native) or through memory, and
   converts them to the network's input size (by default 960 pixels wide);
2. runs IFRNet-L through TensorRT for RTX once, at the middle of the pair, giving a motion field and a
   blend mask; the frames at other times reuse it;
3. computes pair statistics (motion, match error, picture change) that detect cuts
   and find [fast scenes](#fast-scenes), and fits the camera motion so that pans stay steady;
4. for every output frame in the pair, warps both source frames to the frame's time, scaled by
   the strength, and blends them, at full resolution, in the source's colour format. At a cut, a flash or where
   the motion is unclear, it moves the earlier source frame on with the last known motion instead
   (see [Cuts and flashes](#cuts-and-flashes)). In fast scenes the borders of moving objects are softened, and
   by default only about half of the frames are interpolated; the others are film frames
   (see [Fast scenes](#fast-scenes)).

The output rate is the display's refresh rate, divided down to the set maximum (60 fps by
default) so that every output frame is shown for the same number of refreshes:

| Display | Output (max 60) | 23.976 fps film |
|---|---|---|
| 47.952 Hz | 47.952 fps | × 2 |
| 59.94 Hz | 59.94 fps | × 2.5 |
| 119.88 Hz | 59.94 fps (÷ 2) | × 2.5 |
| 144 Hz | 48 fps (÷ 3) | × 2 |

If the display is not faster than the source, or playback runs at another speed than 1×, frames
pass through unchanged.

### Input rate, output rate and GPU load

<p align="center"><img src="docs/rates.svg" alt="Schematic bars of the GPU work per second: from 24 fps to 60 fps as the starting point; with the output rate doubled to 120 fps about 20% more; with the input rate doubled to 48 fps about 80% more" width="860"></p>

A higher output rate raises the GPU load far less than a higher input rate:

- **The motion network is the expensive part and depends only on the input rate.** It runs once per
  pair of source frames, however many frames are made from the pair.
- **Warping and blending is cheap and depends only on the output rate.** It is done once per output frame.

The bars are a schematic with a rounded weight for the network, not a measurement. The real ratio depends on
the video size, the network resolution and the GPU.

## Settings

Open the filter's property page in the player (MPC-HC: Play → Filters → FilmFI). Every option has a tooltip that explains it.

| Setting | Choices |
|---|---|
| Strength | Off (film frames, evenly blended), 5% to 95% in steps of 5% (default 60%), Maximum |
| Network resolution | 0.5, 0.4375, 0.375, 0.3125, 0.28125, 0.25 (default), 0.21875, 0.1875: network size relative to the format, UHD or FHD (videos up to 1920x1080 count as FHD, larger ones as UHD). Higher keeps thin objects in front of fast motion intact but costs far more GPU time |
| Double the network size for FHD and smaller | on (default): the same network as for UHD, at 0.25 960 pixels wide / off: half of that, less GPU load |
| Maximum output rate | 60 (default), 120 or 144 fps |
| Stable pans | on (default) / off |
| Detect film grain | on (default) / off. Keeps film grain in place (see [Film grain](#film-grain)); costs a little GPU time |
| Fast scenes: Soften motion borders | on (default) / off. Works with and without "Reduced network resolution" (see [there](#soften-motion-borders)) |
| Fast scenes: Reduced interpolation | on (default) / off (see [there](#reduced-interpolation)) |
| … Interpolated frames | how many of the output frames are made in very fast scenes, for example 2 or 4 of 5 from 24 fps to 60 Hz. The default is about the middle, here 2 of 5. Disabled without a video, where there is only one level, and with the relative strength at Off |
| … Relative strength | Off, 10% to 100% (default) of the strength at the top: how far these frames move |
| Fast scenes: Reduced network resolution | off (default) / on: not recommended, parts of objects flicker visibly more (see [there](#reduced-network-resolution)) |
| D3D11 native: input, output | on (default) / off, each: decoded frames come from LAV Video, and finished frames go to madVR, as textures on the GPU instead of through memory, which costs less time per frame. The input needs LAV's hardware decoder "D3D11" with the device "Automatic (Native)". Where the other side does not support it, the frames go through memory. Counts from the next video on |
| Debugging | show the kind of every frame (also Ctrl+J in the player), colour cuts red: both off by default (see [Cuts and flashes](#cuts-and-flashes)) |
| Log file | `%LOCALAPPDATA%\FilmFI\filmfi.log`, optionally with every frame pair |

"Apply" takes effect at once. The page also shows the live status: source and output rate,
network size, engine state, GPU times and the last error. The settings are stored in
`HKCU\Software\FilmFI`.

## Building

You need:

- Visual Studio 2026 with the C++ workload (CMake is included);
- the CUDA Toolkit 13.5 (13.2 does not work: its `cudafe++` crashes with this compiler);
- [TensorRT for RTX](https://developer.nvidia.com/tensorrt-rtx) 1.8 for Windows, CUDA 13 (zip package).

The CUDA redistributable archives and the TensorRT zip can be unpacked anywhere; no installer or
admin rights are needed. For example:

```powershell
$cmake = "C:\Program Files\Microsoft Visual Studio\18\Enterprise\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe"
& $cmake -S filter -B C:\Build\FilmFI -G "Visual Studio 18 2026" -A x64 -T cuda=C:/SDK/CUDA/v13.5 -DTENSORRT_ROOT=C:/SDK/TensorRT-RTX-1.8
& $cmake --build C:\Build\FilmFI --config Release
```

Keep the build folder on a local disk; on a network share the configure step is extremely slow.
The result is `Release\filmfi.ax` and the test programs.

## Network models

The filter loads IFRNet-L from two ONNX files that serve every video size. Make them once with Python:

1. Create a Python environment with PyTorch (CUDA build), `onnx` and `numpy`.
2. Download the IFRNet-L Vimeo90K checkpoint `IFRNet_L_Vimeo90K.pth` (link in the README of
   [IFRNet](https://github.com/ltkong218/IFRNet)) to `models/ifrnet/`.
3. Run `python python/export_onnx.py`. It writes `models/onnx/ifrnetl_enc.onnx` and
   `ifrnetl_flow.onnx` (44 MB together).

## Installation

1. Unpack the release ZIP into a folder of its own, for example `C:\Program Files\FilmFI`. If you
   built the filter yourself, put into one folder:
   - `filmfi.ax`;
   - a `models` folder with the two ONNX files;
   - from the `bin` folder of TensorRT for RTX: `tensorrt_rtx_1_8.dll` and
     `tensorrt_onnxparser_rtx_1_8.dll`.
2. Add the filter to the player. MPC-HC: Options → External Filters → Add Filter → Browse →
   `filmfi.ax` → Prefer. Alternatively, register it with `regsvr32 filmfi.ax`.
3. Play a video. On the first use of a picture format, TensorRT builds the engines for your GPU. This
   takes a few seconds; meanwhile the video plays without interpolation, with a progress panel in
   the picture. The engines are cached in `%LOCALAPPDATA%\FilmFI\engines`, and later starts take
   a fraction of a second.
   Engines work only with the same GPU generation, TensorRT version and model files, so there is no
   need to pass them on.

If something is missing or fails, FilmFI shows the reason in the picture for 15 seconds, and the
property page keeps it.

`FILMFI_TENSORRT`, `FILMFI_MODELS` and `FILMFI_ENGINES` point the filter to other folders.

## Repository

| Path | Content |
|---|---|
| `filter/` | the DirectShow filter (C++, CUDA, TensorRT) and its test programs |
| `python/filmvfi/` | the Python reference of the real-time pipeline and the decision logic, which the tests compare the filter against |
| `python/export_onnx.py` | ONNX export of IFRNet-L |
| `python/export_core_ref.py`, `python/export_policy_ref.py` | reference data for `filmfi_core_test` and `filmfi_policy_test` (written to `build/`) |
| `python/interpolate_rt.py` | renders a clip with the Python reference, for comparisons |
| `tools/release.ps1` | builds, tests and packs the release ZIP |
| [`filter/README.md`](filter/README.md) | technical notes: settings in detail, output rate, runtime files, tests and design |

## Licence

MIT, see [LICENSE](LICENSE). Third-party components (DirectShow BaseClasses, IFRNet) are listed in
[LICENSES.txt](LICENSES.txt). CUDA and TensorRT for RTX are not part of this repository; they are
subject to NVIDIA's licence terms, also the two TensorRT DLLs in the release ZIP.
