# FilmFI: technical notes

For an overview, building and installation see the [README](../README.md). This file describes
the filter in detail: settings, output rate, runtime files, tests and design.

## Settings in detail

| Setting | Registry value | Environment override | Meaning |
|---|---|---|---|
| Strength (slider: Off, Minimum 0%, Low 40%, Medium 65%, High 80%, Maximum 100%) | `Mode`: `off` or `custom` with `CustomStrength` 0–1.00 | `FILMFI_MODE` (`off`, `1`–`5`, `custom`), `FILMFI_CUSTOM` | fixed strength for the whole film, default Maximum; off: film frames, evenly blended (see "Decisions per pair"). The modes 1–5 are short names for 0.20 / 0.40 / 0.60 / 0.80 / 1.00 and also valid in the registry |
| Base rate | `FrameSpacing` (1, 2) | `FILMFI_SPACING` | place of the intermediate frames at ratios that are not whole, below full strength: 1 film rate (default), 2 half output rate, see below |
| Network resolution | `NetworkResolution` | `FILMFI_NETWORK_RES` | 0.5, 0.4375, 0.375, 0.3125, 0.28125, 0.25, 0.21875 (default) or 0.1875: network size relative to the format: network width = setting × 3840 pixels for UHD, setting × 1920 for FHD and smaller, doubled by the next option (on by default); at most the source width. Up to 1920x1080 counts as FHD, everything above (e.g. 2560x1440) as UHD. Pictures taller than 16:9 (4:3, portrait) get the same network area as 16:9 |
| Double the network size for FHD and smaller | `DoubleFhdNetwork` | `FILMFI_DOUBLE_FHD` (`0`/`1`) | on by default: FHD and smaller get the network of UHD at the same setting (0.21875: 840 pixels wide for both), so both share the engines. Off: half of that, for less GPU load |
| Maximum output rate | `MaxFps` | `FILMFI_MAX_FPS` | 60, 120 or 144 (see "Output rate") |
| Stable pans | `CameraFit` | `FILMFI_CAMERA` (`0`/`1`) | see "Camera-motion fit" |
| Detect film grain | `KeepGrain` | `FILMFI_KEEP_GRAIN` (`0`/`1`) | on by default; see "Film grain" |
| Soften motion borders | `SoftEdges` | `FILMFI_SOFT_EDGES` (`0`/`1`) | on by default; see "Fast motion" |
| Dual network | `RepairObjects` | `FILMFI_REPAIR` (`0`/`1`) | on by default; see "Dual network" |
| Reduced interpolation | `FastBlend` | `FILMFI_FAST_BLEND` (`0`/`1`) | off by default; see "Decisions per pair" |
| … Interpolated frames | `BlendShares`, one share per ratio of output to source rate: `2.5=0.4;5=0.6` | `FILMFI_BLEND_SHARE` (for every ratio) | default about the middle (0.45: 2 of 5, 1 of 3, 2 of 4, 3 of 6); only with "Reduced interpolation", see "Decisions per pair" |
| … Relative strength | `BlendMotion` (0–1) | `FILMFI_BLEND_MOTION` | share of the strength, default 1; only with "Reduced interpolation", see "Decisions per pair" |
| D3D11 native: input | `NativeInput` | `FILMFI_NATIVE_INPUT` (`0`/`1`) | on by default, read when the decoder is connected to the filter; see "Input as textures" |
| D3D11 native: output | `NativeOutput` | `FILMFI_NATIVE_OUTPUT` (`0`/`1`) | on by default, read when the filter is connected to the renderer; see "Output as textures" |
| (registry only) | `ClockSync` | `FILMFI_CLOCK_SYNC` (`0`/`1`) | on by default; see "Display clock" |
| Show OSD | `ShowFrameKind` | `FILMFI_SHOW_KIND` (`0`/`1`) | debugging, off by default: at the right of the picture, also with Ctrl+J during playback, see "Kinds of frames" |
| Colour events | `TintCuts` | `FILMFI_TINT_CUTS` (`0`/`1`) | debugging, off by default: the output frames from the earlier film frame of a pair to the later one are tinted red at a cut, yellow at an abrupt change (flash, jump) and blue where the motion is unclear (veto). Very fast scenes (as for the even blend, also without `FastBlend`) have a green border along the picture, inside the black bars. Not where nothing is analysed: output at the film's own rate, or strength off at a whole ratio |
| Log file | `Log`, `LogPairs` | `FILMFI_LOG` (path), `FILMFI_LOG_PAIRS` | `%LOCALAPPDATA%\FilmFI\filmfi.log`, restarted above 20 MB (the old one is kept as `.old`) |

The registry values are in `HKCU\Software\FilmFI`. The page names any environment override that
is set; a player inherits the environment when it starts. "Apply" asks the graph to seek to the
current position; the flush makes the filter read the settings again, and the picture re-syncs
within about half a second.

Strength s places the intermediate frame at t · s instead of t (measured from the earlier source
frame).

At ratios that are not whole (24 → 60) and above twice the film's rate, `FrameSpacing` chooses the place
(`PlaceFrame`, src/policy.cpp), since t · s would leave an uneven rhythm (`Spacing::Steps`, only for the other ratios); r is the output frame's length in film frames (0.4):

- **Film rate** (`Spacing::Swing`): t − a · (sin 2π(t + d) − sin 2πd). The deviation from even motion has only the film's own rate and its multiples, not the
  12 Hz of the steps after 3 and 2 output frames. An output frame step whose middle lies at m on the sine has the length
  r − 2a · sin πr · cos 2πm, so a must not exceed a₀ / cos 2πm for the smallest m, with a₀ = r / (2 · sin πr), or the motion would run
  backwards. a₀ is allowed anywhere on the sine. If the output frames repeat their places after n frames (`PatternLength`, 5 at
  24 → 60), the smallest m can be up to 1 / 2n, and a up to a₀ / cos(π / n).
  - a = (1 − s) · a₀ / cos(π / n) and d = 0, as long as that is not above a₀ (at 24 → 60 from s = 0.19 on).
  - Below that d goes evenly from 0 to −1 / 2n at s = 0, and a = a₀ / cos 2πd. With an odd number of film frames in the pattern
    (25 → 60) m is 1 / 2n without a shift: d stays 0 and a follows s.
  - While the output frames drift away from the pattern (24.000 → 59.94), their own m limits a. Places before the earlier film frame
    come from the pair before, as with "Half output rate".
- **Strength 0** is `kLeastStrength` inside: no motion shows, but the frames are placed as above, other than with the mode off. Very
  fast scenes show the even blend then, as with a relative strength of 0.
- **Half output rate** (`Spacing::Half`): even output frames at t, odd ones at t − (1 − s) · r. This can lie before the earlier film frame; the frame is then made
  from the pair before, which the interpolator keeps for one pair longer. If that pair was not interpolated (cut, jump, very fast scene),
  the film frame is shown. `OutputSlot::odd` counts from the start of the output grid.

An output frame whose place is within 1 % of a film frame shows it, with "Film rate" within 5 % (`kSwingNear`). There the ideal place in the
repeating pattern counts (`PatternPhase`), as times rounded to milliseconds would otherwise change the choice from round to round at the
limit. 5 % gives as many film frames as larger limits up to a strength of 40 % at 24 → 60 and changes the rhythm little: the part at
12 Hz stays below 15 % of that of 3:2 pulldown. At 20 % it would be up to 45 %.

Pairs without usable motion that move on (see "Decisions per pair") are placed the same way. So are very fast scenes with "Reduced
interpolation", but below the level "all" always with "Film rate" and with a limited strength, see there.

### Steps of the strength

The slider and the keys share the steps of `kStrengthSteps`, with the names of `kStrengthNames`. The strength lowers what is left of the judder in proportion, about
1 − strength, while the eye rather judges the ratio of two amounts (Weber–Fechner law). In equal steps of 5 % the lowest would take away
a twentieth of the judder and the one from 90 % to 95 % half of it. Now each step takes away about two fifths of what is left
(40 % to 43 %), and the last one, from 80 % to Maximum, all of it. This follows from the formula, it is not measured with viewers.
40 % is also the highest strength that shows 3 of 5 output frames as film frames from 24 to 60 fps with "Film rate". A stored strength between the steps stays
as it is until the slider is moved or a key is pressed, and the property page shows its own number.

### Keys for the strength

Ctrl+Shift+Page Up / Page Down move the strength to the next of the slider's steps (`kStrengthSteps`), Ctrl+Shift+End switches it off and on again (`PressStrengthKey`).
While it is off, the other two keys switch it on with the last value as well. They come through the keyboard hook of Ctrl+J (see "Kinds of frames") and go on to the player;
MPC-HC does not use them itself. The output thread applies them before the next source frame, without a seek: the state of the shot, the
clock and the held frames stay. From the first key on the core stays loaded in mode off too, so that switching on again takes effect at once.
Every change is saved at the key press (`Settings::SaveStrength`), also while paused, when the picture shows it only after going on. An open property page follows it. Not while `FILMFI_MODE` or `FILMFI_CUSTOM` is set: then it holds until the next seek. For two seconds the picture shows it at the place of
the display below. Without conversion it has no effect, which is shown too.

### Kinds of frames

With `ShowFrameKind` every output frame names what it shows. The second line is the film frame
(counted since the start of the playback) and, for a new picture, how far it is on the way to the next one.
"(repeated)" follows there if the output frame before showed the same film frame.

Ctrl+J switches the display on and off while the player is in front, until the setting is changed or the film is opened
again; the setting itself stays as it is. It takes effect after the frames the renderer has already queued, while paused
with the next frames. The key goes on to the player and the renderer (madVR shows its own statistics with it). FilmFI
watches it with a keyboard hook, because madVR keeps it from everybody else.

The text is at the right edge of the video frame, in the middle of its height. Black bars at both sides that belong to the
video (4:3 in a 16:9 frame) move it into the picture: after a second of film, and up to 10 seconds after a change to wider
bars. What the player cuts off is not known here. Without interpolation nothing is measured, the text stays at the edge.

The lines below these two show the strength, the cadence, the rates, the film grain (only with `KeepGrain`, see "Film grain"), the camera motion, the display clock (see "Display clock") and the load:

| Text | Meaning |
|---|---|
| Strength: Medium (65 %) | the strength in use: from the settings or the keys; Off; between the steps only the number |
| Cadence: O I I I I | what the output frames of the last whole round showed: O film frame, I new picture, B blend. After a round (at most 12 frames; twice as many output frames with "Half output rate" if their number is odd) the output frames stand at the same places between the film frames again. In very fast scenes and while the film time runs slower or faster the letters change with what is shown |
| Cadence: 1 % O, 99 % I | the shares in the last 120 output frames, where a round would be longer |
| FPS: 23.976 → 59.940 (× 2.5) | rate of the film and of the output, and their ratio |
| Network: 0.21875 | the network resolution that is set; "2 × 0.21875" where it is doubled for FHD |
| Grain: detected | the grain is separated and stays in place in the intermediate frames; a film frame shows the text of the last intermediate frame |
| Grain: detected, coarse | the same with the second round for coarse noise |
| Grain: too little | the grain is too weak, the picture is interpolated as without the option |
| Grain: not separated | the frame is a plain blend, or moved on past its pair (cuts); or there is too little video memory (see the log) |
| Grain: measuring | no intermediate frame yet |
| Camera: active, 62 % of the picture | the motion of the camera was found and replaces the network's in this share of the picture (only with `CameraFit`, see "Camera-motion fit"); a film frame shows the text of the last intermediate frame |
| Camera: not active | no camera motion fits the pair, or the frame is a plain blend or moved on past its pair |
| Dual net: active, 12 % of the picture | this share comes from the smaller network (only with `RepairObjects`, see "Dual network") |
| Dual net: not active | the motion is not fast, or the smaller network was nowhere better |
| Clock: +0.0159 %, phase 0.50 | measured correction of the output rate, and where between two refreshes the output frames are due: 0.50 is the middle, near 0 or 1 a frame may miss its refresh |
| Clock: +0.0159 %, measuring | the correction is known and used, the position between two refreshes is not yet: some seconds after a start or a seek |
| A/V sync: 2 min | the graph below it: how far the picture was ahead of the sound because of the correction (below 0: behind) in the last minutes; the dot is the current frame. Green: the film keeps to its grid. Orange: the film time runs slightly slower (line going down) or faster (going up) until it meets the grid again; during these about 5 s hardly any output frame is an original. The time (1 to 5 min) is chosen so that a whole round fits in, if possible; the height is the largest distance while it keeps to the grid, half a step. Where the film follows evenly, the line stays near 0. It starts anew after a seek |
| Clock: measuring | the first 30 s with a display or sound device FilmFI does not know yet |
| Clock: sync off | `ClockSync` 0, or the rate is set by `FILMFI_TARGET_FPS` |
| Load: 20.0 of 41.7 ms (48 %) | time FilmFI works on one film frame with all its output frames, and the time there is; mean of about a second. Work the GPU still has when the output thread has nothing else to do counts, too (`WaitRest`). Towards 100 % the picture begins to stutter. The renderer uses the same GPU: its work makes the time longer |

The first line ("Picture") is one of these:

| Text | Picture |
|---|---|
| Original | film frame |
| Original, first after cut | film frame that begins a shot |
| Interpolated | intermediate frame |
| Held before cut | last film frame of a shot, stands until the cut because no motion of the shot is known, or in a very fast scene at a relative strength of 0 |
| Continued before cut | the same, moved on: the usual case at a cut |
| Held, abrupt change | film frame before an abrupt change within a shot: lightning, a new pose in drawn animation, something large passing close to the camera |
| Black, early at cut | the black picture after a cut, before its time |
| Held, motion unclear | film frame, because the flow explains almost nothing (veto) |
| Continued, abrupt change; Continued, motion unclear | the same two, moved on |
| Original, fast scene; Blend, fast scene | even blend on very fast motion (`FastBlend`): film frame, or two of them blended |
| Interpolated, fast scene | a normal intermediate frame in the same scenes: all frames interpolated at a whole ratio or with `BlendMotion` at 1, or both film frames at the same place |
| Moved a little, fast scene | film frame of the even blend, moved a little (`BlendMotion`) |
| Original, mode off; Blend, mode off | the same with the strength off |
| Original, start; end of the film; format change | film frame without a neighbour |
| Original, not interpolating | engines loading or building, or an error |
| Original, not converted | the output rate is the film's own |
| Original, rendering failed | film frame instead of an intermediate frame that failed |

## Output rate

The filter reads the exact refresh rate of the display that shows the video (`QueryDisplayConfig`,
e.g. 60000/1001) when playback starts, after a seek and after Apply, and once a second during
playback (on a thread of its own, only when the renderer's window identifies the monitor). The
output rate is that rate divided by the smallest whole number that keeps it at or below the
maximum output rate, so every output frame is shown for the same number of refreshes. The filter
only converts if this adds frames (output more than 5 % above the source rate, playback at 1×);
otherwise it passes the source frames through unchanged.

| Refresh rate | Max 60 (default) | Max 120 | Max 144 |
|---|---|---|---|
| 47.952 / 48 Hz | 47.952 / 48 | 47.952 / 48 | 47.952 / 48 |
| 50 Hz | 50 | 50 | 50 |
| 59.94 / 60 Hz | 59.94 / 60 | 59.94 / 60 | 59.94 / 60 |
| 95.904 / 96 Hz | 47.952 / 48 (÷ 2) | 95.904 / 96 | 95.904 / 96 |
| 100 Hz | 50 (÷ 2) | 100 | 100 |
| 119.88 / 120 Hz | 59.94 / 60 (÷ 2) | 119.88 / 120 | 119.88 / 120 |
| 144 Hz | 48 (÷ 3) | 72 (÷ 2) | 144 |
| 165 Hz | 55 (÷ 3) | 82.5 (÷ 2) | 82.5 (÷ 2) |
| 240 Hz | 60 (÷ 4) | 120 (÷ 2) | 120 (÷ 2) |

Output frames lie on an exact integer grid of the output rate, anchored at the first frame after a
start or seek (no drift over hours). The ratio does not have to be whole: 23.976 → 59.94 fps gives
the phases 0, 0.4, 0.8, 0.2, 0.6. Source times rounded to milliseconds (MKV) are allowed for: an output
time within about 1 ms of a source frame shows that frame.

| Source | Typical material | 47.952 / 48 Hz | 50 Hz | 59.94 / 60 Hz |
|---|---|---|---|---|
| 23.976 fps | most films and series | × 2 | × 2.09 | × 2.5 |
| 24.000 fps | some Blu-rays, cinema masters | × 2 | × 2.08 | × 2.5 |
| 25 fps | European TV productions | × 1.92 | × 2 | × 2.4 |
| 29.97 fps | US TV productions, 30p video | × 1.6 | × 1.67 | × 2 |
| 50 / 59.94 fps | live TV and sport | pass-through | pass-through | × 1.2 / pass-through |

### Display clock

The refresh rate from Windows is a nominal value, and the player's clock is usually the sound device. Both are
off by some 0.01 %, so at exactly 60 fps the output missed a refresh about every two minutes and one picture
stood twice as long (measured 26 Dec 2026: sound 0.0127 % slow, display 60.0019 Hz, one repeat every 105 s).
`DisplayClock` (`src/clock_sync.h`) takes four samples a second, a refresh of the renderer's monitor and the
player's clock at that moment, and fits the rate over the last two minutes. The
scheduler spaces the output frames by the measured rate, and slowly moves them to the middle between two
refreshes. A correction above 0.2 % is not used.

The first measurement takes 30 s. Until then the output runs at the nominal rate; picture and sound stay together,
but a repeat is possible. The result is stored in `HKCU\Software\FilmFI\DisplayClock` (in ppm, per monitor, refresh
rate, clock and default sound device) and used from the start of the next playback on. The position between two
refreshes differs at every start and after every seek; with a known rate it is measured within about 3 to 5 s.
A measurement starts anew there and where the clock steps by itself (the sound device's clock takes over some 3 s after
the start), since a step would pass for another rate; so the first one needs 30 s without a break.
A measurement over at least 60 s replaces the stored value; one over 30 s does if they differ by more than 40 ppm,
as with another sound device. To measure anew, delete the key.

The film time the frames show follows in one of two ways:

- Where output times fall on film frames again and again (24.000 → 60 Hz, 23.976 → 59.94 Hz, whole ratios),
  the film time keeps to the grid with the film frames. About once a minute it runs slightly slower (if the picture
  got ahead of the sound) or faster (if it fell behind) until it meets the grid again one step further (24 → 60:
  8.3 ms in about 5 s, 0.17 %). In between it is at most half a step
  away from the sound (4.2 ms; 10.4 ms at 24 → 48). Following evenly, the share of original pictures at
  24 → 60 would drop from 20 % to 5 %; with the steps it is 19 %.
- Otherwise (23.976 → 60 Hz) it follows evenly. The share of original pictures stays at 5 to 6 %.

With the strength off at a whole ratio film frames are only repeated. The film time then jumps by a whole output
frame at once: one film frame stands for one output frame more or less.

It is off when `FILMFI_TARGET_FPS` sets the rate, when the player has no clock, and when the renderer's
monitor is unknown.

## Runtime files

`filmfi.ax` links TensorRT with delay loading, so the filter also loads without TensorRT (it then
repeats frames).

| What | Search order |
|---|---|
| TensorRT DLLs | `FILMFI_TENSORRT`, next to `filmfi.ax`, `<TENSORRT_ROOT>\bin` of the build (not in release builds) |
| Models (ONNX) | `FILMFI_MODELS`, `models\` next to `filmfi.ax`, `models\onnx` of the source tree (not in release builds) |
| Engine cache | `FILMFI_ENGINES`, `%LOCALAPPDATA%\FilmFI\engines` |

Models: `python/export_onnx.py` writes `ifrnetl_enc.onnx` (encoder; IFRNet's four feature levels
packed into one tensor) and `ifrnetl_flow.onnx` (decoder at t = 0.5, returns flows and mask). The
export replaces some operators by equal ones that TensorRT for RTX runs faster: both warps of a level in
one GridSample, ConvTranspose as convolution + pixel shuffle, PReLU as relu(x) - a * relu(-x). Width
and height are open in both. The filter sets them when it builds the engines, so every video size
works and the engines have fixed sizes (same speed and quality as with one model per size; measured
23 Dec 2026).

The engine size is the network size (source size × resolution) rounded up to a multiple of 16, with
the height filled up to 16:9 (black). At the default, UHD and FHD use 848x480, for every video from
16:9 to the widest, so videos with cropped black bars need no engines of their own; they take the
GPU time of 16:9. Against engines of the exact size, the bottom twelfth of the picture lost 0.06 dB
on average at 2.40:1 and 0.18 dB at 2.76:1 (71 frame pairs, middle frame only, 23 Dec 2026). Known
limit: on vertical camera moves the still black area disturbs the motion in the bottom rows
(synthetic pans: 10 to 15 dB lower in the last 8 rows). The width is not filled up: with 4:3 the
right edge got worse. 4:3 and DVD get their own engines, and so do DCI 4K (4096 pixels wide:
896x512) and, from the setting 0.375 on, 1280x720 (the network is at most as wide as the video).

Engines are built by TensorRT for RTX on the user's machine on the first use of a size (a few
seconds). The types are fixed in the ONNX files: fp16, the flows and the warping in fp32. The GPU
code is compiled when an engine is loaded for the first time and kept next to it (`.engine.cache`).
Meanwhile the filter shows the source frames with
a progress panel, and the property page shows the progress in its status.
`filmfi_graphtest prebuild <setting> [<dual network 0|1>] [<double FHD 0|1>]` builds them ahead for UHD and
FHD, 16:9 and wider. Engine file names carry the network size, the TensorRT version, the GPU and a
stamp of the ONNX file, so a new TensorRT, GPU or model gets new engines. After a build, engines of
earlier models are deleted from the cache (about 40 MB per size each). To compare two model folders
(`FILMFI_MODELS`), give each its own `FILMFI_ENGINES`, otherwise they delete each other's engines.
An engine that cannot be loaded is renamed to `.bad` and built again once (not if the load failed
for lack of video memory).

## Tests

```powershell
# Output grid and rate helpers
filmfi_scheduler_test
# Decision logic against python/filmvfi/policy.py (3000 generated pairs per mode setting)
python python/export_policy_ref.py                 # writes build\policy_ref.txt
filmfi_policy_test
# GPU core against the Python reference python/filmvfi/core_ref.py (TensorRT DLLs on PATH)
python python/export_core_ref.py "<video.mkv>"    # writes build\refdata
filmfi_core_test [--ref <dir>] [--onnx <dir>] [--engines <dir>] [--bench n]

# Graph tests: LAV is loaded from its DLLs (--lav <folder>, default the MPC-HC LAV folder),
# FilmFI from filmfi.ax next to the test program; nothing has to be registered.
filmfi_graphtest compare <file>   # pass-through must be identical to the graph without FilmFI
filmfi_graphtest rate <file> [--start s] [--frames n] [--fps 60000/1001] [--mode 5]
filmfi_graphtest speed <file>     # source frames per second with and without FilmFI
filmfi_graphtest half <file> [--start s] [--frames n]   # "Half output rate" at 60 fps against the output at 120 fps (film at 24 or 23.976 fps)
filmfi_graphtest seek <file>      # seeks and stop/run cycles: no hang, output restarts
filmfi_graphtest switch <file>    # output rate changes during playback: every spacing as expected
filmfi_graphtest typeseek <file> --change s [--reject|--lose]  # seeks around a frame size change at s
filmfi_graphtest copytest         # frame copy between formats (no file, no GPU)
filmfi_graphtest soak <file> [--seconds n|0] [--seek-every s] [--fail-after n] [--apply-at s]
filmfi_graphtest play <file> [--seconds n] [--fps display|rate] [--fullscreen]  # plays into FrankyRenderer (madvr: into madVR), prints drawn and dropped frames
                 [--seek-every s] [--shot <bmp>]  # seeks, stop/run and pause in turn; picture at the end
# --renderer <path of MpcVideoRenderer64.ax>: plays into MPC Video Renderer instead; --audio: with sound, on the default device
# --native (all modes but madvr and speed): the test's renderer takes D3D11 textures and reads them
# back, so the same checks cover the output as textures. seek needs a file of more than 10 minutes
```

With `FILMFI_FAST_BLEND=1`, `rate` prints which frame each output frame shows (`==*|=*` is the
even blend at 24 → 60); without it, `rate` turns the blend off.

`rate` checks spacing, duration and side data; output frames on a source frame must show it
exactly, and in mode 5 at least 90 % of the frames between source frames must be interpolated.
`soak` fails on graph errors, 30 s without output, a stop slower than 15 s, more than 512 MB memory
growth or an interpolation error; `--fail-after n` simulates a GPU error after n frames.

Diagnostic variables:

| Variable | Effect |
|---|---|
| `FILMFI_TARGET_FPS` | forces the display rate, e.g. `60000/1001` or `144` (turns the periodic check off) |
| `FILMFI_WAIT_ENGINES` | the output thread waits for the engines instead of repeating frames |
| `FILMFI_LOG_BUILD` | logs TensorRT's build phases |
| `FILMFI_TEST_GPU` | simulates a computer that cannot interpolate: `oldgpu`, `newgpu`, `nogpu`, `olddriver`, `nodriver`, `error` |
| `FILMFI_TEST_KEYS` | presses the keys for the strength at these source frames: `100u,200d,300t` (up, down, off/on) |
| `FILMFI_TEST_FAIL_AFTER` | simulates a GPU error after n source frames |
| `FILMFI_TEST_FAIL_LOAD` | makes the first n attempts to load the engines fail like too little video memory |
| `FILMFI_TEST_FAIL_GRAIN` | set: the memory for the film grain cannot be had |
| `FILMFI_TEST_FAIL_REPAIR` | set: the memory for the repair of torn objects cannot be had |
| `FILMFI_TEST_FAIL_BLEND` | makes the first n even blends fail |
| `FILMFI_TEST_FAIL_TEXTURE` | makes writing the n-th output texture from CUDA fail |
| `FILMFI_TEST_FAIL_INPUT` | makes reading the n-th texture of the decoder into CUDA fail |
| `FILMFI_TEST_FAIL_COPY` | makes the n-th direct copy from a decoder texture into an output texture fail |
| `FILMFI_TEST_MAX_TEXTURES` | lets only n output textures be made after a change of the frame size, as if video memory ran out |
| `GRAPHTEST_DUMP` | `filmfi_graphtest` writes output frames 20–24 as raw files to this folder |

## Design

### Threads and data flow

- `Receive()` only queues the source frame (at most 4 waiting) and returns, so GPU work never
  blocks the decoder. An output thread takes the frames from the queue, drives the GPU core and
  writes the output frames straight into the renderer's buffers.
- A sending thread passes the finished frames on to the renderer. Some renderers (MPC Video Renderer)
  hold `Receive` until the frame is due, and the analysis of a pair can take longer than an output frame
  lasts; on one thread, frames then came too late although the GPU had time left. The filter asks
  for 8 buffers more than the renderer wants (at most 16 in all), so that finished frames can wait.
  Before a format change, a new segment and the end of the stream the output thread waits until all
  frames are sent.
- Another thread polls the display rate.
- Flush (seek): `BeginFlush` empties both queues; `EndFlush` waits until the output thread has
  dropped everything from before the seek.
- A media type change from the decoder travels with its frame and is attached to the first output
  frame that shows it.

### Side data

LAV attaches side data only to samples that implement `IMediaSideData` (`src/media_side_data.h`),
so the input pin offers its own allocator (`side_data.cpp`). It must honour the requested
allocator properties exactly; otherwise LAV switches to its own allocator and the HDR metadata is
lost. Every output frame carries the side data of the source frame it shows (intermediate frames:
the nearer one). The YCbCr matrix comes from LAV's DXVA extended format bits, else from the frame
size and bit depth.

### Input as textures

- The input pin offers `ID3D11DecoderConfiguration`, as a renderer does. LAV Video (hardware decoder
  D3D11, native) then hands over its device, and its samples hold a slice of the decoder's texture
  array. After that the pin offers no allocator any more: LAV would take it before its own, which
  alone has the textures.
- `TextureReader` (`core/texture_reader.h`): the picture is copied into a texture of our own on the
  decoder's device (guarded by the decoder's mutex, and waiting for the decoding), split into a Y
  and a UV texture on a second device (`PlaneDevice`, shared with the output) and copied to CUDA from
  there. In pass-through it goes straight into the output texture.
- Each sample is looked at on its own: without a texture (software decoding, another decoder, setting
  off) it is read from memory as before. If CUDA cannot read the textures, or the direct copy into the
  output textures fails (decoder and renderer on different GPUs), they are read back to memory from
  then on.
- When the frame size changes in the middle of a file, LAV flushes everything behind it to get its
  textures back; about five source frames that wait in the filter are lost each time. Over memory
  they are not, so `compare` on such a file only succeeds with `FILMFI_NATIVE_INPUT=0`.

### Output as textures

- `NativeOutput` (`src/native_output.h`): if the renderer's input pin offers
  `ID3D11DecoderConfiguration` (madVR; the interface LAV Video uses for "D3D11 native"), the output
  pin gives it a D3D11 device and an allocator of its own, whose samples hand out NV12 or P010
  textures instead of memory. The renderer is asked for its number of buffers only after it has the
  device: madVR then wants 16.
- `TextureWriter` (`core/texture_writer.h`): CUDA cannot write P010 textures, so it writes a Y and a
  UV texture, and a pixel shader draws them into the target's planes. This runs on a second D3D11
  device, because madVR draws with the first one and a change to its context stops the playback. The
  sample may only be delivered when the GPU has finished the texture, else the old picture is read. The sending thread
  waits for that (`GpuMark`, a D3D11 fence), while the output thread already hands the next work to the GPU, so that it
  does not run dry between two frames. Without fences (before Windows 10 1703) the output thread waits.
- Pictures that are in memory (pass-through, building the engines, messages) are uploaded into the
  textures.
- Memory is used as before if the setting is off, the renderer does not take textures, it uses
  another GPU, the format is P016 or YV12, or the setup fails; the log names the reason (`output:`).
  If CUDA cannot write the textures during playback, the frames go into them through memory. The
  connection itself cannot be changed during playback: if the D3D11 device is lost (driver reset),
  the video has to be opened again.
- A new frame size replaces all textures; those the renderer still holds are freed when they come back.
- To compare textures and memory on a GPU: `filmfi_graphtest play` with the setting on and off.

### GPU core (`core/`)

- `FilmCore` keeps 5 source frames and 3 pairs on the GPU. The decoder's sample is released right
  after the upload (a copy of its side data is kept).
- Copies: the filter's own input buffers are page-locked at their first use, which makes the upload
  faster. The renderer's buffers are not touched, because it may free them at any time: a finished frame
  goes into a page-locked buffer of the filter in slices, and four threads copy the slices on while
  the next ones arrive (`FrameDownload`). If memory cannot be page-locked, the copies are only slower.
- Per source frame: upload, conversion to network resolution (box average, limited-range YCbCr →
  RGB with the stream's matrix, in the signal domain, i.e. PQ for HDR, zero-padded to the engine
  size) and the encoder. The encoder output is reused for both pairs the frame belongs to (a fixed
  input mean of 0.5 instead of IFRNet's per-pair mean gives the same results).
- Per pair: the flow network once, at t = 0.5, giving flows and a blend mask (IFRNet's residual
  image is not used).
- Per output frame at time t: a fixed-point iteration finds each pixel's position at t = 0.5;
  there the network's own flows are taken and scaled (F_t→0 = 2t · F_0.5→0, F_t→1 = 2(1 − t) ·
  F_0.5→1), which avoids second contours at occlusion edges. Flows and mask are upsampled to the
  luma and chroma grids, both source frames are sampled backwards and blended at full resolution,
  then rounded to the output bit depth. The texture units sample the frames; they weigh in steps of
  1/256 pixel, so that few pixels differ from the reference, by one code value.
- All work runs on one CUDA stream.

### Decisions per pair

The core computes pair statistics on the GPU: mean difference of the two frames, difference after
warping both to t = 0.5 (warp ratio: how much of the difference the flow fails to explain), luma
histogram correlation, structure (is the picture still the same where it changed, whatever the
brightness: correlation in small windows after warping, weighted by their difference), median and
95th percentile of the motion.

- **Cut** (`CutDetector`): warp ratio > 0.6 with a mean difference > 0.12; or histogram
  correlation < 0.6; or warp ratio > 0.6 with a mean difference > 0.04 that is more than 3× the
  median of the previous 6 pairs; or warp ratio > 0.6 with a warped difference > 0.03 that is
  more than 5× its median of the previous 6 pairs (both medians only within the shot); or, whatever the
  difference, structure below 0.25 with a warp ratio > 0.75 and a median motion of at least 3 % of the
  width (cuts between dark shots or out of a fast scene). Between calm dark shots the flow finds less motion: there it is a cut if the
  structure falls from a median of at least 0.5 over the previous pairs of the shot (three to six) to below 0.21, with a warp ratio > 0.7,
  a median motion of at least 1 % and a warped difference above 2× its median (taken as at least 0.004). It is a cut too if the histogram correlation is below 0.8
  and no shift of the picture matches (below 0.03, see the jumps below) although there is structure to compare, with a warp ratio > 0.85 and a warped difference above 2× its
  median: a cut right after something large has passed the camera does not stand out from the pairs before. In similar light it is one if no shift matches either, the structure is below 0.27,
  the warp ratio > 0.7, the median motion at least 3 % and the warped difference above 2× that of the pair before (at least 0.004) and 1.5× its median: cuts
  between pictures blurred by fast motion. The two frames of a cut are never blended.
  A structure of at least 0.43 is never a cut: a flash, an explosion or muzzle fire changes the
  brightness as much as a cut, but not the picture. In 17 excerpts (films, series, animation) real
  cuts reached at most 0.30 and large jumps in drawn animation 0.40; most flashes are at 0.45-0.99.
  Nor is it a cut if the structure is at least 0.25 (0.39 with a warp ratio above 0.9), the histogram correlation below 0.85 and the
  median motion below 2.5 % of the width: a strong flash, or a flame towards the camera. Across a real
  cut the flow finds motion everywhere or the structure is lower; jumps in drawn animation (structure up
  to 0.41) keep the light, with a correlation of at least 0.92.
  Strong noise hides the structure, so that its fade to black would pass for a cut or for motion without a match, pair by pair.
  Therefore the two frames are also compared at 80 samples across, where the noise is averaged out (`SameButLight`): if the
  second is the first times a gain plus an offset (correlation at least 0.93, the rest at most 3 / 255, gain 0.6 to 1.67) and
  the 95th percentile of the motion is below 2 % of the width, and the upper 60 % of the picture alone confirm it (subtitles stay across a cut), the structure counts as kept (1.0). Fades in six excerpts with
  very strong noise: correlation at least 0.96, rest at most 2.4 / 255.
  A pair that looks like a cut by these rules can still be a jump within the shot: lightning, for which the
  network finds wrong motion, or a new pose in drawn animation. Therefore the two frames are also compared
  without motion estimation (`Anchor`: 80 samples wide, without local mean and contrast, for every shift of
  the whole picture up to 10 % of the width; the upper 60 % have to confirm the match, because subtitles in
  the picture stay across a cut; not for pictures narrower than 50 samples). In one shot a single shift stands out, by 0.065 or
  more, or by 0.04 or more if the structure is at least 0.3; of about 450 cuts in 24 excerpts none reached
  0.056, and none with that much structure 0.02. Such a pair (reason "jump") does not begin a new shot. It is not
  interpolated either, as the intermediate frame would be blotchy.
  In a steady fast flight or ride over a rich picture every pair differs as much as a cut. A jump stands out from the pairs before it,
  such a pair does not: with at least three pairs before it in the shot (jumps included), a median motion of at least 3 % of the width, a histogram
  correlation of at least 0.85 and both differences (as they are and after warping) below 1.5× their medians it is a pair like any other.
  A whip pan is too fast for the network and hardly keeps any structure, so that single pairs look like cuts without any match. If the last three pairs
  of the shot had a median motion of at least 2 % of the width, none of the last six was a jump and the pair fulfils the same limits (the differences compared with the pair before it, if
  that one is above the median), the shot simply goes on and the pair is interpolated. At real cuts between shots in similar light the warped
  difference grows to at least twice as much, or the motion begins only there.
  In a shaky hand-held scene such pans begin and end within a few frames, so that the pairs before are no measure. There the two pictures themselves
  decide (`PanMatch`): 80 samples wide and without broad differences in brightness, they are compared at every shift that leaves at least
  45 % of the picture in both. A correlation of at least 0.7, and 0.2 more than at shifts 8 or more samples away, at a shift of at least 5 % of the width
  means that only the camera has moved: neither a cut nor a jump. Below 5 % it does not count, as a subtitle stays in its place across a cut. Of about 560 cuts
  in 42 excerpts none reached 0.66. It is only measured where the flow explains little (warp ratio above 0.6) and the median motion is at least 3 % of the width.
  If the camera follows something, such as a plane in front of racing ground, the ground can change like at a cut, but the plane stays nearly where it
  was. So before a cut or jump counts, such an object is looked for (`FilmCore::Followed`): windows of 9 x 9 samples with texture that the other frame shows
  again, shifted by 2 to 22 steps of 1/960 of the width, and the number of them that share the same shift. At least 0.045 % of the picture is enough if the
  light is the same (histogram correlation at least 0.95) and the median motion is at least 3 % of the width; then the pair is interpolated, even with a warp ratio above 0.9. What does not
  move at all does not count, as subtitles and logos stay over a cut, nor does a shift at the limit or texture in one direction
  only: a straight edge fits everywhere along another one (`kFollowCorner`). In 48 excerpts from 24 films, in which 60 pairs met the other limits, real cuts came to at most 0.03 %,
  false ones that were found to 0.05 to 0.84 %. The search only runs before a cut. An object that is too blurred or too small is still missed.
  Something large and fast that passes close to the camera differs as much as a jump, but over several pairs. If the pair before was neither a cut
  nor a jump, both differences are below 1.75× those of that pair, the histogram correlation is at least 0.85 and the structure at least 0.3,
  it is a pair like any other. Real jumps in the same light grow to at least 6.7× (after warping).
  At a cut the last film frame of the shot moves on until the next one begins, with the motion of the
  pair before and the same strength; at the picture edges and behind moving objects that has to invent
  content. The same goes for every other pair without usable motion (veto, jump), also for up to three in a
  row (`Interpolator::kMaxCarry`): each film frame moves on with the motion of the last interpolated pair.
  For this every point of the film frame takes its own motion along (`LaunchMoveOn`). To look the motion up from the middle of the pair,
  as for the frames between two film frames, missed objects smaller than their way since then and tore them. Where several points arrive,
  those whose motion differs most from the median win (objects in front of the background); where none arrives, the motion comes from
  around, mostly the background's. The black bars stand still. An object much smaller than half of its motion can still be missed. The film
  frame stands still if there is no motion in the shot yet. After very fast motion the flow is often wrong and parts of the picture can be
  distorted, but for one or two output frames that disturbs less than the stop before the cut.
  A flash can pass for a cut into the flash and be followed by another pair without usable motion. Then the
  frame before the flash is compared with the one after it (`AnchorAcross`, by 0.065 as above; 368 detected cuts
  in 29 excerpts: of the six followed by such a pair two reached it, a flash and smoke within one shot; the
  other four stayed below 0.01). If they match, it was no cut: the second pair counts as a jump if it looked like a cut, and the motion
  from before the flash goes on. Before a black picture it is shown
  only once and black starts early: that is not visible, the standing picture is.
- **`ShotPolicy`** decides each pair on its own: cut → source frame; warp ratio > 0.9 with motion
  of at least 0.5 % of the width → source frame, unless most of the picture moves (median motion at least 1 %) and
  the structure is at least 0.3 (water, smoke), or the structure is kept as above (explosions and
  sparks, where single held frames between interpolated ones would stutter) or nearly all is flat; very fast
  motion → even blend (below); otherwise the mode's strength.
- The motion (median and 95th percentile) is measured without black bars: they stand still and would lower it,
  so that both reactions to very fast motion, the even blend and the smaller network, would come too rarely. A bar
  is what stayed black (luma up to 6/255, or a raised black of up to 16/255 that is the same in all four corners of
  the frame) at an edge during the last 10 s (`BarHistory`), so it does not change with
  dark scenes. Each edge counts on its own: nothing is left out that showed a picture or subtitles.
  Pairs with more than a quarter black at an edge are dark pictures and are not used. Black on all four sides is
  text on black, not bars. The difference, histogram and structure values include the bars.
- **Even blend on very fast motion** (`FastBlend`): on when the median motion reaches 3 % of the
  width in the first pair of a shot (or after a seek), or 5 % in two pairs in a row within a
  shot; off after 3 pairs in a row below 2 %, and at a cut. Within a shot the threshold is higher
  because at 3 % scenes the network matches well changed to the blend and back within half a second.
- The even blend shows the film frames themselves. The output frame in which the film frame changes
  is a blend of both, weighted by time, on a grid shifted by a quarter output frame
  (`BlendWeight`): 23.976 → 59.94 fps gives A A (25 % A + 75 % B) B (75 % B + 25 % C), so every film
  frame stands for 2.5 output frames instead of the 3:2 pulldown of repeated frames. The blend is
  computed in linear light (`LaunchBlendYuv`; PQ, HLG or gamma 2.2), because blended code values
  come out too dark. Where every film frame lasts a whole number of output frames (`WholeRatio`:
  24 → 48, 72, 120 or 144, 25 → 50, 29.97 → 59.94 fps), repeating them is even already and nothing
  is blended. The source rate for this is measured from the frame times (`FrameRateMeter`), because
  the header can be wrong (soft telecine: 29.97 fps for film at 23.976); the header's rate only
  counts for the first 24 frames.
- **With a little motion** (slider "Relative strength", `BlendMotion` times the strength, 0 = off): the film frames do not stand still, but
  the pairs are shown like those of every other scene, only with this strength s. Where the next pair has no usable motion (flash
  or jump, veto), the last film frame moves on at this speed, as after interpolated pairs, also before a cut. The frames get the soft
  edges. Not with the strength off. Only at ratios that are not whole and below twice the film's rate (30 → 50) `Spacing` cannot give an
  even rhythm. There both film frames move and the blend covers the rest: at the phase p the earlier frame is shown at s · p and the
  later one at 1 − s · (1 − p), with the weights of the even blend.
- **Only a share of the frames interpolated** (slider "Interpolated frames", `BlendShares`; without effect with `BlendMotion` at 0): the other output frames are untouched
  film frames. `ShareLevels` gives the numbers the measured rates allow, with the same number between every
  two film frames: from one up to all but one per film frame, which is the level "all" described above.
  24 → 48 fps has only that one (1 of 2), 24 → 60 fps 2 and 4 of 5, 24 → 72 fps 1 and 2 of 3, 24 → 96 fps 1 to
  3 of 4, 24 → 120 fps 1 to 4 of 5, 24 → 144 fps 1 to 5 of 6. If the
  pattern does not repeat within two film frames (24 → 50, 25 → 60 fps), there is one level below "all", with
  about one interpolated frame per film frame. `PickShare` rounds the stored share to a level. The setting is kept per
  ratio (`RatioShares`, within 0.5 %, so 23.976 → 59.94 and 24 → 60 fps share one).
  Below "all" at whole ratios, `SharedTime` gives the place x of an interpolated frame between film frames A and B, at even distances:
  24 → 120 fps A A A A ½, A A A ½ ½ or A A ¼ ½ ¾, 24 → 144 fps A A A ½ ½ ½ or A A ⅓ ⅓ ⅔ ⅔. A is moved to s · x. The
  pattern follows the phase in the pair with half a place of tolerance, as film times are often rounded to
  milliseconds. A picture shown several times in a row is computed once.
  At uneven ratios even distances would leave a rhythm at 12 Hz (24 → 60 as A A ½ B ½: 0.17 of the way between two film frames, 3:2 pulldown 0.21).
  There the frames are placed with `Spacing::Swing` whatever `FrameSpacing` says, at the strength nearest to s at which no more than the
  level's share is interpolated (`SharedStrength`): 24 → 60 with 2 of 5 at 9 to 40 %, 25 → 60 with 5 of 12 at up to 11 %. The phase is always
  the nearest one in the pattern (`NearestPhase`), so that the number also holds while the output frames drift away from it.
- **Mode off** never interpolates and shows every pair but cuts with the even blend. The network
  still runs, because it tells cuts from fast motion; only at a whole ratio, where nothing is
  blended, the GPU core is not loaded.
- `src/policy.cpp` is a line-by-line port of `python/filmvfi/policy.py`; `filmfi_policy_test`
  checks that both decide every generated pair the same way.

### Fast motion

IFRNet searches motion over a limited range in network pixels. Very fast motion is partly missed, which leaves smears and wavy contours.
`FastMotionSwitch` (`src/policy.h`) finds such pairs: on when the motion's 95th percentile exceeds 2.5 % of the
width and the median motion is at least 0.2 × that percentile (most of the picture moves); off
after 3 pairs in a row below 1.8 %, and after a cut. The pair that exceeds the limit counts itself, as it is often the first after a cut.

Pairs of very fast motion get soft edges (`LaunchWarpYuv`, `SoftEdges::All`): where two motions meet, for
example around an object the camera follows, the picture would jump from one motion to the other
and show hard, flickering contours. Every pixel is therefore the weighted mean over the flows and
masks at several places around it. Wrong shapes stay, but without hard contours.

The places reach a share of the picture's width, so that the edges look the same at every network
resolution and video size: 0.21 % (8 pixels in 4K) where the motion is even, up to 0.42 % (16 pixels)
where it jumps (range of the flows within 0.42 % around the pixel, from 0.5 to 3 % of the width). They
reach at least 2 network pixels, which with the small network of "Dual network" (240 wide) is 0.83 % everywhere. Nine places do up to
1.25 times the smallest reach; beyond that, luma takes 25, because nine would show as fine multiple edges.

So many places cost much, and in most of the picture they change nothing. `LaunchSoftFlowMask` therefore
tries it first at one luma and one chroma sample per network pixel: the mean of nine places against a
single place with their mean flow and mask. Only where the two differ by more than 4 code values (10 bit),
and one network pixel around that, all places are used; the rest takes the single place. Compared with all places
everywhere, the picture stays the same but for a few code values, and keeps a little more grain.

A fast object in front of a calm picture (95th percentile above 2.5 % of the width, but the median below 0.2 × that) is no very
fast motion by that rule, yet two motions meet around it. A second `FastMotionSwitch` without the condition on the median picks
these pairs, with the same thresholds, and they get the soft edges only at the borders (`SoftEdges::Borders`): the result is mixed
with the picture without soft edges, weighted by the range of the flows within 0.42 % of the width (0 at 0.3 % of the width, 1 from
1.2 % on, averaged over 5 × 5 network pixels). The calm rest is exactly the picture without soft edges. The pair log says
`soft` or `soft borders`.

### Dual network: repair of torn objects

With `RepairObjects` the core also holds a second, smaller network set, if the set one is larger, and uses both for the same pair (`FilmCore::Repair`), for pairs that get soft edges, all or at the borders (see
above), but not for cuts, jumps and pairs without usable motion. The pair keeps the flows of the set network and gets those of the
small one as well, with a weight map (`LaunchRepairMask`), all on the GPU and about 480 samples wide. The small network is 240 pixels
wide (`kSecondNetworkRes`, 0.0625 of UHD), as it only has to find single objects, and encodes only the frames of pairs that need it. The steps:

1. Per sample at t = 0.5: the picture of each network, the difference of the two warped frames (its error) and the speed.
2. Areas where the two pictures differ by more than 0.012 (picture 0 to 1), small gaps closed, are split into connected ones. Below 0.03 % of
   the picture they are left out.
3. An area is taken as a whole if the mean error of the small network is below 0.87 × that of the set one, and that is above 0.03. For
   areas from 3 % of the picture it only has to be lower: torn large objects catch the eye most, and a mean over many samples is more
   reliable. Where more than half of such an area was repaired in the pair before, up to 1.2 × is enough: the error hardly shows wavy
   lines, and the repair would drop out for single pairs. To judge them in parts instead breaks the objects where the parts meet. Holes up to 0.3 % of the picture are filled.
4. Objects that the camera follows stay with the set network. Sure are places where its error, averaged over a few samples, is below half
   that of the small one and its motion slower than 0.35 × the median speed of the areas taken. From there the object is extended to
   everything connected that is as slow and matches no worse, so that tips and edges stay whole too. This holds for objects smaller than
   a quarter of the areas taken; larger ones are a calm background in front of which something passes, and of them only the sure places
   (widened by four samples) are left out. Something small may be missing in the picture of the small network altogether, and the
   background there in its place matches well. So these places are sure as well: the set network matches them well (error below a quarter
   of the difference of the pictures), they are as slow, and in both frames they are darker or brighter by 0.04 than what is on two
   opposite sides of them, six samples away. Areas of them from 0.01 % of the picture count.
5. The map is widened by two samples and the held objects by three, and both are blurred.

For other times than 0.5 the map moves along with both motions, the larger value counts. The held objects move with their own motion and
take precedence (`LaunchMoveRepair`). The warp kernels then render
the frame twice: with the set flows except where the weight is 1, and with the small ones only where it is above 0, mixed over the first.

The small network runs on a CUDA stream of its own, at the same time as the large one if the pair before was fast already (`StartRepair`).
If the engines or buffers of the small network do not fit into the video memory, nothing is repaired and the log says so. The pair log
shows `repaired` with the share of the picture. There is no counterpart in the Python reference; `filmfi_core_test` checks it with made-up
pictures.

### Whip pans

In a whip pan the picture moves by 10 to 45 % of its width between two film frames, several times what the network can follow. If the shift of the
whole picture is known (`PanMatch`, at least 0.7, see [Decisions per pair](#decisions-per-pair)), both network inputs are moved towards each other by half
of it first (`FilmCore::Align`), and the network only has to find the rest. Then the shift is added to the flows.

- **Strips at the edges** are only in one of the two frames. There the flow goes on as at the edge of the shared part, and the mask goes over to the frame that
  shows the strip, softly within 2 % of the width (`LaunchPanMask`). Corners that neither frame shows are mirrored.
- **Statistics** of such a pair only count the shared part.
- **Black bars** stay out of it: the shift applies inside the picture only.
- **Something the camera follows** in front of a moving background would be torn, as only the background matches the shift. So the alignment is kept only if it leaves at most 75 %
  of the warped difference (`kAlignGain`): 17 pans came to at most 60 %, two scenes with a followed object to 98 and 102 %.
  A small object hardly shows in that, but it lowers the structure of the aligned pair: 0.29 to 0.53 in 27 pairs with two small followed objects, 0.58 to 0.94 in 83 of 84 pairs
  of whip pans. So at least 0.57 is needed (`kAlignStructure`), or 0.45 from a shift of 20 % of the width on, where the plain flow is no use either. Something tiny shows in
  neither, but vanishes from the interpolated frames, because both aligned frames show the background in its place. So it is looked for (`PairHeldKernel`): samples that match
  almost without a shift, while the aligned frames differ by half the pan's shift to either side, where one of them shows the object. Two missiles that fill 0.3 % of the
  picture came to 0.0007 and 0.0019 of all samples, 84 pairs of whip pans to at most 0.0004 (`kAlignHeld` 0.0005). After
  a refusal the next 48 pairs of the shot are not aligned at all below that shift (`kAlignWait`), or the object would flicker between both results, and each refusal costs two more runs of the network.
- **Cost:** the first pair of a pan runs through the network twice. After that the shift is looked for first, and each pair runs once, plus the features of
  both moved inputs. That search reaches further: 30 % of the picture in both frames are enough (`kPanOverlap`), and a smaller lead over other shifts, as long as
  the shift stays within 25 % of the width of the last one. A fast pan at an angle leaves only a third. Without a pan before, two of the 560 cuts would pass that way.
  Such a pair gets neither the camera-motion fit nor the repair of torn objects.

The pair log shows `aligned from <warped difference before>` or `aligned at once`. `core_test` checks it with a made-up picture that moves by a quarter of its width.

### Camera-motion fit

The network works on a reduced picture, so its flow is noisy by a few tenths of a pixel, so fine rigid detail
can wobble on slow pans. Per pair (not at cuts) a quadratic motion field (pan, zoom, rotation,
perspective) is fitted to the network's motion with robust weights and refined on the luma
difference at t = 0.5. It replaces the network's flow where its luma error is not larger and it
lies within 3 network pixels; on repeating patterns, where the network can match one period off,
also where its error is small compared with the local texture. Elsewhere (people, water,
parallax) the network's flow stays. The fit is skipped when less than 30 % of the picture follows
it.

### Film grain

With `KeepGrain` both source frames are split into picture and grain once per pair (`LaunchSplitGrain`; reference:
`split_grain` in `python/filmvfi/core_ref.py`). The picture is warped as usual, and the warp kernels add the grain of both
frames at the output pixel itself, with the weights (1 − t) / n and t / n, n = √((1 − t)² + t²): the patterns are independent,
so their mix keeps its strength. Luma, Cb and Cr are split one after the other in the same way:

1. Statistics on blocks of 4 × 4 pixels of the plane in UHD, 2 × 2 in FHD: mean and variance over 5 × 5 blocks. The variance of the
   grain is the 40 % quantile of these variances, at 12 steps of brightness (of the luma, for chroma too); black bars do not count.
   It is measured twice, and the lower value counts: in the frame alone, where a picture full of fine detail passes for grain, and
   in the difference to the other frame along the motion, where detail drops out. The difference holds the grain of both frames
   and is divided accordingly (by 2, or down to 1.25 where the motion ends between pixels, because reading there weakens the grain).
   The 40 % quantile counts up to 1.3 times (standard deviation) the 10 % quantile: grain is alike everywhere, 1.1 to 1.3 times,
   while a brightness that only a few detailed places have reaches 2 to 3 times.
2. A guided filter with the plane as its own guide gives the picture: places with less than 3 times the variance of the grain are
   flat. The rest, limited to 3.25 standard deviations, is the residual.
3. The residual of the other frame is read along the motion (one vector per block). Where the two correlate (0.1 to 0.5 over 9 × 9
   blocks), their mean is detail and goes back into the picture.
4. Where the residual is much stronger than the grain (edges), it stays in the picture. In chroma it also stays there where the
   motion is fast (from 2 % of the width per film frame on, completely from 4 %), because fine colour detail got lost.

Noise with coarse blotches passes the filter as picture and swims with the motion that the network finds in noise. If the grain of
the pair before was at least 6.5 / 255 (grainy films are below), a second round does the same with the block means of the
result, and its grain is taken out bilinearly. When such noise fades out, the second round stays until 1.3 / 255, as long as the pairs
follow each other without a cut.

Many grainy films have hardly any grain in the chroma. If it was weaker than 0.5 / 255 in the pair before (the stronger one of Cb
and Cr; what it reaches in the 5 % of the picture with the strongest, by the steps of brightness, so that grain in a small lit part
counts), only the luma is split, the chroma is interpolated as without the option, and its grain is measured in every fourth pair
only. Once split, it stays so down to 0.375 / 255. The first pair after a cut or a seek is always split completely, and so is noise in
the second round.

If the grain of the last pair measured was weaker than 0.8 / 255 (standard deviation in the luma), the split is left out, and only
every fourth pair is measured, or at once after a cut or a seek. Within a shot the split stays on
down to 0.6 / 255, so that weak grain does not change to and fro. Its memory is taken at the first use; if there is too little
video memory, interpolation goes on without the split. Source frames shown as they are, also those carried on after a cut, are not touched. The pair log says `grain` with
the strength, and `chroma` with that of the chroma and whether it was separated. The maps with the filter and the grain of every
block are 16 bit textures that the texture units interpolate, so that the result differs a little from the reference.

### Robustness

- Before the engines are loaded, `gpu_check.cpp` asks the driver (nvcuda.dll) for the GPU and the
  CUDA version. No NVIDIA GPU, a GPU older than Turing, one without kernels in this build or a driver
  below 580 (CUDA 13) switches interpolation off for good, with the reason in the log, on the property
  page and for 15 s in the picture. The check looks at the first CUDA GPU, the one the core uses.
- Errors that switch interpolation off are shown in the picture for 15 s: missing model files or
  TensorRT DLLs (with the folder), an engine folder that is full (below 100 MB) or not writable
  (checked before a build), too little video memory, and a GPU error during playback. A failed load
  that is tried again shows its message only after the last attempt.
- A GPU error during playback switches interpolation off (source frames are repeated); the core
  is rebuilt at the next start or seek, at most twice per format. If the engines cannot be loaded
  (e.g. too little free video memory), it tries again after 10 s, also during playback. 1000 frames
  without an error restore the retries.
- A new frame size mid-stream is accepted if the renderer accepts it; the held frames are output
  first and the core is rebuilt. Every frame carries the decoder's last media type, so a change is
  not lost with a frame that a seek or stop discards. If the renderer refuses the new format
  when the decoder attaches it, playback ends with an error, as without the filter. If it accepts it
  first and refuses it with the output frame, the source frames are copied into the old format,
  without interpolation.
- A timestamp jump back by more than 1 s re-anchors the output grid once three frames confirm it;
  a gap longer than 10 s re-anchors at once.
- The filter registers with `MERIT_DO_NOT_USE`, so it is never inserted automatically.

## Release

`tools/release.ps1` makes the release ZIP on the development computer. A hosted build is not possible:
the TensorRT for RTX SDK needs an NVIDIA login, and the tests need an RTX GPU. The script

1. builds with `FILMFI_RELEASE=ON` in a build folder of its own (no local paths in `filmfi.ax`);
2. runs the scheduler, policy and core tests;
3. checks the models against `tools/models.sha256` (update it after a new export that is to be released);
4. packs the ZIP, unpacks it into a new folder and runs the graph test with that copy and an empty
   engine folder; only then the ZIP appears in `out\` (with `-SkipTests` as `-untested`);
5. with `-Draft`, creates a draft release on GitHub with the tag `v<version>`. It needs a clean, pushed
   `main`. Nobody else sees the draft until you publish it on GitHub.
   ZIP and PDB are kept in `published\v<version>` of the build folder, for crash reports.

The version is set in `project(FilmFI VERSION ...)` in `CMakeLists.txt`. Test data is not in the
repository (it is made from films): `-TestData` names a folder with the reference sets of
`export_core_ref.py` in `ref\`, `policy_ref.txt` and the clips `uhd.mkv` and `fhd.mkv`.
