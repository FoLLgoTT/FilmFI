<p align="center"><img src="docs/logo.svg" alt="FilmFI: the name as a film title above a race car speeding away from an explosion on a curved cinema screen" width="320"></p>

# FilmFI

**Frame interpolation for films in the home cinema: as few artefacts as possible, with adjustable
smoothness.**

FilmFI is a DirectShow video filter for Windows. It sits between the decoder (LAV Video) and the
video renderer and adds intermediate frames, computed on an NVIDIA GPU with a neural motion
network.

## Motivation

Films run at 24 frames per second. On a large screen, camera pans and fast motion judder visibly,
and the larger the picture, the more it shows. Full motion interpolation smooths the judder away,
but turns the picture into the "soap opera" look. TVs and other displays therefore offer their
interpolation in several strengths, so that some of the film's motion character can be kept; in
fast scenes, though, their interpolation smears, tears and adds halos around moving objects.

On the PC, frame interpolation in the player so far meant full smoothness or none: there was no
interpolation whose strength could be set freely. FilmFI closes that gap:

- **Adjustable smoothness.** The strength sets how far the intermediate frames move towards full
  smoothness: any value from 5% to 100% in steps of 5%. At
  low strengths more of the film's motion character and judder is kept. At full
  strength motion is completely fluid. The strength is fixed for the whole film,
  so nothing switches between scenes (see [What the strength does](#what-the-strength-does)).
- **As few artefacts as possible.** The motion network is IFRNet-L, which handles real footage
  with grain, motion blur and large motion far better than classic block matching. Around it,
  FilmFI avoids the typical failures:
  - cuts are detected and never blended, and lightning is not taken for a cut
    (see [Cuts and flashes](#cuts-and-flashes));
  - pairs whose motion the network cannot match show a source frame instead of a smeared frame;
  - very fast motion is analysed at a lower network resolution, where large displacements are
    found reliably.
- **Exact timing.** Output frames are placed on the exact grid of the display's refresh rate
  (23.976 fps → 59.94 Hz is a ratio of 2.5), with no uneven cadence. FilmFI even measures how far the
  clocks of the display and the sound device are apart, so that no frame is repeated or dropped because of it
  (see [Video clock and audio clock](#video-clock-and-audio-clock)).
- **The picture stays intact.** HDR10, HDR10+ and Dolby Vision metadata and the colour
  information pass through to the renderer. Output frames that fall on a source frame show it
  unchanged.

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

<p align="center"><img src="docs/display-clock.svg" alt="Top: at the nominal rate the output frames slowly drift against the refreshes of the display until one frame is repeated; with FilmFI there are as many frames as refreshes, each due in the middle between two of them. Middle: FilmFI measures for 30 seconds only once per display and sound device, every later film is corrected from the start. Bottom, the example of 24 fps to 60 Hz: in the hold phase the picture slowly moves ahead of the sound up to 4.2 ms, in the move-on phase the film moves on by 8.3 ms within about 5 seconds, about once a minute" width="860"></p>

FilmFI measures the video clock against the audio clock and outputs exactly as many frames as the display shows. The
sound is not touched.

**Measuring: only once.** The first time FilmFI plays on a display with a sound device, it measures both clocks for
30 seconds and does not correct yet. The result is stored. From then on every film is corrected right from the start,
without another measuring phase; the value is only refined during playback. A new measuring phase is needed
only for another display, refresh rate or sound device.

**Correcting: in two alternating phases.** At many ratios output frames fall on source frames again and again, and those
are shown unchanged. If the film simply followed the corrected rate, most of them would be lost. So FilmFI does not
correct the film all the time, but in turns:

1. **Hold.** The film stays on its source frames. The picture slowly drifts against the sound, by half a step at most
   (up to about 10 ms, depending on the ratio). This phase takes up most of the time.
2. **Move on.** Within some seconds the film moves on gently by one step, until output frames fall on source frames again.
   Only in this phase are there hardly any source frames. Then the next hold begins.

At ratios without such a fixed pattern, for example 23.976 fps on exactly 60 Hz, there are no phases: the correction is
spread evenly.

**Example: 24 fps on 60 Hz.** On the PC used for the measurements the clocks were 0.016% apart, and one frame was repeated
every 105 seconds. Eight minutes of film with four repeated frames before had none with FilmFI's correction. Every fifth
output frame is a source frame here. The film holds for about 47 seconds and then moves on by 8.3 ms in about 5 seconds, so 19%
of the output frames are source frames instead of 20%, and picture and sound are at most about 4 ms apart.

With "Show the kind of every frame" the picture shows the measured correction and when the film moves on. The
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
  not smooth, set a smaller network resolution.
- Interpolated formats: P010 and P016 (10-bit, HDR), NV12 (8-bit). Other formats pass through
  with repeated frames.

## How it works

<p align="center"><img src="docs/processing.svg" alt="Processing: every source frame goes into the GPU core and is converted and encoded; every pair gets a motion field, statistics and a camera-motion fit; every output frame is a warped and blended frame, a source frame moved on with the last motion, an even blend or a source frame" width="860"></p>

For every pair of source frames FilmFI:

1. takes both frames into the GPU core, as textures from the decoder (D3D11 native) or through memory, and
   converts them to the network's input size (by default 960 pixels wide);
2. runs IFRNet-L through TensorRT for RTX once, at the middle of the pair, giving a motion field and a
   blend mask; the frames at other times reuse it;
3. computes pair statistics (motion, match error, picture change) that drive the cut detection,
   the blend of film frames on very fast motion and the choice of network resolution, and fits the
   camera motion so that pans stay steady;
4. for every output frame in the pair, warps both source frames to the frame's time, scaled by
   the strength, and blends them, at full resolution, in the source's colour format. At a cut, a flash or where
   the motion is unclear, it moves the earlier source frame on with the last known motion instead
   (see [Cuts and flashes](#cuts-and-flashes)).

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

Open the filter's property page in the player (MPC-HC: Play → Filters → FilmFI).

| Setting | Choices |
|---|---|
| Strength | Off (film frames, evenly blended), 5% to 95% in steps of 5% (default 60%), Maximum |
| Network resolution | 0.5, 0.375, 0.25 (default), 0.1875: network size relative to the format, UHD or FHD (videos up to 1920x1080 count as FHD, larger ones as UHD). Higher keeps thin objects in front of fast motion intact but costs far more GPU time |
| Double the network size for FHD and smaller | on (default): the same network as for UHD, at 0.25 960 pixels wide / off: half of that, less GPU load |
| Maximum output rate | 60 (default), 120 or 144 fps |
| Stable pans | on (default) / off |
| Fewer smears | on (default) / off |
| No artifacts in fast scenes | on (default) / off |
| D3D11 native: input, output | on (default) / off, each: decoded frames come from LAV Video, and finished frames go to madVR, as textures on the GPU instead of through memory, which costs less time per frame. The input needs LAV's hardware decoder "D3D11" with the device "Automatic (Native)". Where the other side does not support it, the frames go through memory. Counts from the next video on |
| Debugging | show the kind of every frame, colour cuts red: both off by default (see [Cuts and flashes](#cuts-and-flashes)) |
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
   a fraction of a second. "Build engines now" on the property page builds them ahead of time.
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
