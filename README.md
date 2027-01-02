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

- **Adjustable smoothness:** a strength from 0% to 100%, in steps that look about equally large. Low strengths
  keep more of the film's motion character and judder, full strength is completely fluid. It is fixed for the whole film, so nothing switches between
  scenes, apart from very fast ones (see [Adjustable interpolation](#adjustable-interpolation)).
- **No 3:2 pulldown, even at reduced strength:** from 24 fps to 60 Hz, a reduced strength alone would leave a part of the uneven
  3:2 rhythm in the motion. FilmFI places the intermediate frames so that the remaining judder is even
  (see [24 fps to 60 Hz](#24-fps-to-60-hz)).
- **Neural motion network:** IFRNet-L handles real footage with grain, motion blur and large motion far better than
  classic block matching. Where it cannot match the motion of two film frames, the last
  known motion goes on instead of a smeared frame.
- **Stable pans:** FilmFI finds the motion of the camera and lets the background follow it exactly, so that slow pans stay steady
  (see [Stable pans](#stable-pans)).
- **Fast scenes** are treated on their own: the borders of moving objects are softened, torn objects can be replaced with the help of a second
  network, and interpolation can be reduced down to showing only film frames (see [Fast scenes](#optimisation-for-fast-scenes)).
- **Film grain stays in place:** grain is detected and separated from the picture, so that it neither moves along with
  the objects nor gets weaker in the intermediate frames (see [Film grain](#film-grain)).
- **Cuts and flashes:** cuts are detected and never blended, and lightning is not taken for a cut
  (see [Cuts and flashes](#cuts-and-flashes)).
- **Exact timing:** output frames are placed on the exact grid of the display's refresh rate (23.976 fps → 59.94 Hz is a
  ratio of 2.5), with no uneven cadence. FilmFI even measures how far the clocks of the display and the sound device are
  apart, so that no frame is repeated or dropped because of it
  (see [Video clock and audio clock](#video-clock-and-audio-clock)).
- **The picture stays intact:** HDR10, HDR10+ and Dolby Vision metadata and the colour information pass through to the
  renderer. Output frames that fall on a film frame show it unchanged.

## Requirements

- Windows 10 or 11, x64, and a 64-bit DirectShow player, for example MPC-HC with LAV Filters.
- An NVIDIA RTX GPU (RTX 20 or newer) with driver 580 or newer. The GTX 16 series is untested. Older
  cards such as the GTX 10 series do not work; FilmFI then shows the reason in the picture for the
  first 15 seconds and repeats the film frames. 4K needs a strong GPU, and
  the renderer needs GPU time as well. 1080p uses the same network as 4K by default. If playback is
  not smooth, set a smaller network resolution, or switch off "Dual network" or "Detect film grain".
- Interpolated formats: P010 and P016 (10-bit, HDR), NV12 (8-bit). Other formats pass through
  with repeated frames.

## Installation

1. Unpack the ZIP of the latest [release](https://github.com/FoLLgoTT/FilmFI/releases/latest) into a
   folder of its own, for example `C:\Program Files\FilmFI`. If you [built the filter yourself](#building), put into one folder:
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

## Adjustable interpolation

The strength sets how far the motion goes from that of the film (0%) to completely fluid motion (100%). The diagrams show
an object that moves evenly across the picture, one row per output frame, at a strength of 50%.

### The levels of the strength

<p align="center"><img src="docs/strength-levels.svg" alt="How smooth the motion looks over the strength: the curve rises slowly at first and ever more steeply towards 100%. The levels Minimum 0%, Low 40%, Medium 65% and High 80% are about equal steps for the eye on it; Maximum, 100%, has no judder" width="560"></p>

The eye judges a change in relation to what was there before (Weber–Fechner law). So every level takes away about the same share of the
judder that is left, about two fifths, and Maximum the rest. The levels should then look about equally far apart (calculated, not measured with viewers). Low lies
at 40% because this is the highest strength that still shows [3 of 5 output frames as film frames](#film-frames-instead-of-nearly-the-same-ones) from 24 fps to 60 Hz.

### 24 fps to 48 Hz

<p align="center"><img src="docs/strength-48hz.svg" alt="Strength 50% from 24 fps to 48 Hz: one intermediate frame lies between two film frames; it shows a moving object at 50% of the way from its position in the earlier film frame to its position at full strength, which lies on a straight line; film frames are unchanged" width="860"></p>

0% would repeat the earlier film frame, 100% is the position of completely fluid motion. At 50% the object takes
steps of 25% and 75% of the way between two film frames instead of two equal ones; the difference is the
judder that remains.

### 24 fps to 60 Hz

The ratio is 2.5, so only every second film frame is shown itself. With the same rule as at 48 Hz the steps would be 20%, 20%, 70%, 20%
and 70%, because a film frame lasts 3 and 2 output frames in turn. This rest of the 3:2 pulldown would show as a stutter. FilmFI therefore
places the frames differently at such ratios. The setting "Base rate" offers two ways, both in an even rhythm and always at the full output rate:

| Setting | Steps at 50% | Character |
|---|---|---|
| [Film rate](#film-rate) (default) | 32, 60, 15, 60, 32% | with the motion of film: slow around every film frame, fast between them |
| [Half output rate](#half-output-rate) | 20, 60, 20, 60% | smoother, like motion at 30 fps |

0% is not the same as Off here: Off shows only film frames, each for the same time, and blends the output frame in which they
change.

At whole ratios such as 24 to 48 or 120 Hz, at Off and at Maximum the setting has no effect. Nor at output rates
below twice the film rate, such as 30 fps to 50 Hz: they have too few output frames for an even rhythm at a reduced strength.

#### Film rate

The object moves slowly around every film frame and fast between them:

<p align="center"><img src="docs/strength-60hz-film.svg" alt="Base rate Film rate at strength 50% from 24 fps to 60 Hz: the object moves slowly around every film frame and fast between them; the intermediate frames lie closer to the film frames than on the straight line of fluid motion" width="860"></p>

**The idea behind it:** judder is the distance from completely even motion. A film frame stands still and then jumps to the next one, so
this distance has the shape of a sawtooth. It repeats 24 times per second, but its sharp corners also contain the multiples of that: 48 Hz,
72 Hz and so on. An output with 60 Hz can only show frequencies up to 30 Hz. Everything above is mirrored back, and 48 Hz turns into
60 − 48 = 12 Hz. This is the uneven rhythm of 3:2 pulldown. A reduced strength alone makes the sawtooth smaller, but the 12 Hz stay in it.

<p align="center"><img src="docs/film-rate-idea.svg" alt="Distance from even motion over four film frames at strength 50% from 24 fps to 60 Hz, and the frequencies in it: with reduced strength alone it is a sawtooth, whose part at 48 Hz shows up as 12 Hz, the 3:2 pulldown; with the base rate Film rate it is a sine wave with 24 Hz only" width="860"></p>

"Film rate" keeps only the 24 Hz. The distance from even motion is then a plain sine wave, which 60 Hz can show as it is:

> x(t) = t − a · sin(2πt)

t is the time in film frames, x the place that is shown. At every film frame the sine is zero, so film frames stay where they are. The
strength sets the height a of the wave: 0 at 100%, 0.13 at 50%, and at 0% the largest height at which the motion does not run backwards.
In audio the same idea is called an anti-aliasing filter: what the output cannot show is taken out before.

**What the strength does:** above 40%, the higher the strength, the more even the motion.
From 20% to 40% it hardly changes: the picture stands still for a moment at every second film frame, because intermediate frames close
to a film frame [show the film frame](#film-frames-instead-of-nearly-the-same-ones). That is about the most judder this motion can have without running
backwards. Below 20% the wave is also shifted, so that the slow parts gradually move away from the film frames, until at 0% the picture
stands still twice in two film frames. This allows about a quarter more judder, but the steps are less regular:

| Strength | Steps with "Film rate" |
|---|---|
| 75% | 36, 50, 28, 50, 36% |
| 50% | 32, 60, 15, 60, 32% |
| 40% | 31, 69, 0, 69, 31% |
| 20% | 28, 72, 0, 72, 28% |
| 10% | 16, 84, 0, 61, 39% |
| 0% | 0, 89, 0, 55, 55% |

At other ratios this lowest range is much smaller: below 3% from 25 fps to 60 Hz, below 1% from 24 fps to 50 Hz.

##### Film frames instead of nearly the same ones

An intermediate frame that lies within 5% of a film frame shows the untouched film frame. This gives as many film
frames as possible without disturbing the even rhythm much. From 24 fps to 60 Hz these are 3 of 5 output frames at strengths from
10% to 40%, instead of 1 of 5 above that. At 0% they are 2 of 5. With "Half output rate" and at whole ratios the limit is 1%.

#### Half output rate

Every second output frame is fully interpolated, which alone would be even motion at 30 fps. The strength sets how far
the frames between them move; at 0% every picture is shown twice, which is plain 30 fps. Only 1 of 10 output frames
is an unchanged film frame, or 1 of 5 at 0% and 50%. With "Film rate" it is at least 1 of 5.

<p align="center"><img src="docs/strength-60hz-half.svg" alt="Base rate Half output rate at strength 50% from 24 fps to 60 Hz: output frames 1, 3 and 5 lie on the straight line of fluid motion; the frames between them lie halfway from the frame before to the straight line" width="860"></p>

**The idea behind it** is the same as with "Film rate": only one frequency is left in the judder, one that 60 Hz can show, so no 12 Hz
appear. Here it is not that of the film but half that of the output. The film is first converted to even motion at 30 fps, like a change of
the sample rate in audio. 30 fits into 60 exactly twice, so no uneven rhythm can arise. Every second frame then lies on the even motion,
and each one between them stays behind by the same amount:

> x(t) = t − (1 − s) · r

s is the strength and r the length of an output frame in film frames, here 0.4. The distance from even motion changes between zero and this
amount, which is a plain wave with 30 Hz. The strength only sets its height:

<p align="center"><img src="docs/half-rate-idea.svg" alt="Distance from even motion over four film frames from 24 fps to 60 Hz with the base rate Half output rate, at strength 50% and 0%, and the frequencies in it: every second output frame lies on the even motion, the others stay behind by a fixed amount; the only frequency is 30 Hz, twice as strong at 0%" width="860"></p>

It looks smoother than "Film rate" because its judder is faster and a little smaller. "Film rate" keeps the 24 Hz of the film and, from
about 20% on, the places of the film frames.

## Optimisation for fast scenes

Very fast motion is the hardest case for every interpolation. Within one film frame the picture moves by hundreds of
pixels, everything is blurred by the exposure, and behind moving objects new background appears that the other frame
does not show. There the motion network makes mistakes: smears, torn edges, and ghosts beside thin objects. FilmFI
recognises such scenes by the measured motion and has three settings against it:

| Setting | What it does | Price |
|---|---|---|
| [Soften motion borders](#soften-motion-borders) | softens the borders between two motions | a little less sharpness there, a little GPU time |
| [Dual network](#dual-network) | takes objects that move too far for the network from a second, smaller one | clearly more GPU time in fast scenes |
| [Reduced interpolation](#reduced-interpolation) (off by default) | shows film frames instead of interpolated ones, or interpolates only partly | more judder in these scenes |

Whip pans need no setting: when the whole picture shifts by more than the network can follow, FilmFI moves both film frames towards each other first,
so that only a small rest is left to find.

All other scenes stay as they are. "Reduced interpolation" steps in only where most of the picture moves very fast, from about 3% of
the picture's width per film frame at the start of a shot, or 5% within one. The others begin a little earlier, and "Soften
motion borders" and "Dual network" also work when only a part of the picture moves fast, such as a person running past in front of a calm background.

To see where FilmFI takes a scene as very fast, switch on "Show OSD" on the property page: most
frames are then named "fast scene". The exact rules are in the [technical notes](filter/README.md#decisions-per-pair).

### Soften motion borders

<p align="center"><img src="docs/fast-soft-edges.svg" alt="Soft edges: at the border between an object that stands almost still and a fast background, a pixel is rendered as the mean of several places around it; a wrong border then fades instead of showing as a hard contour" width="860"></p>

Around an object that the camera follows, two motions meet, and the network rarely finds the border exactly. In every
output frame it is wrong in another way, which shows as a flickering contour. FilmFI therefore renders each pixel there
as the mean of several places around it. The mistake stays, but with soft edges it is much less visible. Areas with only
one motion keep their sharpness. When a fast object passes in front of a calm background, only its border is softened, and the
background stays exactly as it is.

### Dual network

<p align="center"><img src="docs/dual-network.svg" alt="Dual network: the set network keeps a thin fence whole but tears a motorbike that races past; the small network shows the whole motorbike but breaks up the fence; the interpolated frame takes the fence from the set network and the motorbike from the small one" width="860"></p>

The network finds motion only over a limited distance, counted in its own pixels. An object that moves further between two film
frames, such as a motorbike racing past, is torn into pieces or half transparent in the interpolated frames. A smaller network sees the same
picture with fewer pixels and so finds larger movements, but it breaks up thin and small details.

With this setting both look at fast scenes. The set network stays the basis. Only where the two results differ and the smaller one
matches both film frames clearly better (for large areas, better at all is enough, or about as good if the area came from it just before), FilmFI takes its result, always for a whole connected area, so that no object is put
together from both. Objects that the camera follows, such as an aircraft in front of racing ground, stay with the set network.

It does not help everywhere: where both networks fail, for example with something that fills half of the picture, turns
quickly or leaves the picture, the mistakes stay.

The second network costs clearly more GPU time in fast scenes, and some video memory, but is **on by default**. If playback is not
smooth there, switch it off or choose the next smaller [network resolution](#settings). "Show OSD" shows how much of the picture comes from the second network, for
example "Dual net: active, 12 % of the picture".

### Reduced interpolation

What is not interpolated cannot have interpolation errors. This setting is **off by default**. With it, two sliders set how much is interpolated in
very fast scenes. At their defaults about half of the output frames are interpolated there, and the others are untouched film frames. The interpolated ones
move as strongly as in all other scenes, at ratios such as 24 to 60 Hz up to a limit (see below).

With the relative strength at Off, FilmFI shows only film frames, each for the same time:

<p align="center"><img src="docs/fast-blend.svg" alt="Output frames during two film frames without interpolation: 24 fps to 48 Hz shows each film frame twice; 24 fps to 60 Hz would repeat them unevenly, three times and twice; FilmFI blends the output frame in which the film frame changes, so that each film frame lasts 2.5 output frames" width="860"></p>

- **Whole ratios** such as 24 to 48 or 120 Hz and 25 to 50 Hz need no blend: every film frame is repeated equally often.
- **Other ratios** such as 24 to 60 Hz would give an uneven rhythm. There the output frame in which the film frame changes is
  a blend of both.

The judder is that of the film itself. The two sliders set the balance between this and full interpolation.

**Interpolated frames** sets how many of the output frames are interpolated. The others are untouched film frames:

<p align="center"><img src="docs/fast-levels.svg" alt="Levels of the slider: at 48 Hz 1 of 2 output frames is interpolated; at 60 Hz 2 or 4 of 5; at 72 Hz 1 or 2 of 3; at 120 Hz 1, 2, 3 or 4 of 5; the numbers in the interpolated frames show their place between two film frames in percent" width="860"></p>

The slider only offers levels that fit the film and the display, and keeps its position for each ratio. Fewer interpolated frames mean
fewer frames with artefacts, more of them mean smoother motion. The default is about
the middle: 2 of 5 at 60 and 120 Hz, 1 of 3 at 72 Hz. At twice the film's rate there is only one level.

At ratios that are not whole, such as 24 to 60 Hz, the frames below the highest level are always placed as with
the base rate ["Film rate"](#film-rate), so that very fast scenes have an even rhythm too. Only strengths up to a limit leave so many film frames
untouched: for 2 of 5 it is 40%. A higher strength counts as this limit in very fast scenes. The interpolated frames are then 31% and 69% of the
way between two film frames.

**Relative strength** sets how far the interpolated frames move, as a share of the [strength](#adjustable-interpolation) that applies to
all scenes:

- **Off** moves nothing. Only film frames and their blends are shown, whatever the other slider says.
- **In between** the motion gets smoother step by step, and artefacts come back.
- **100%** (default) is as strong as in all other scenes, up to the limit above. With all frames interpolated, the highest level, "Reduced
  interpolation" then changes nothing; at twice the film's rate that is the only level.

With a strength of 60%, a relative strength of 50% gives 30%; the property page shows the result in brackets, during playback also with
the limit.

## Stable pans

The motion network works on a reduced picture. Its motion is therefore off by a few tenths of a pixel, a little differently at every
place and in every pair of film frames. In most scenes nobody sees that. On a slow pan across a house front or a fence,
though, fine lines that should glide evenly begin to wobble.

A camera moves the whole picture in a simple way: a pan, a zoom, a rotation or a change of perspective. "Stable pans" uses this:

<p align="center"><img src="docs/stable-pans.svg" alt="A slow pan with a person walking through the picture, in three steps: the network finds the motion of every place, but the arrows waver a little; one smooth camera motion is fitted to them; in the result the background follows the camera motion and the person keeps the motion of the network" width="860"></p>

1. The network finds the motion of every place in the picture.
2. FilmFI fits one smooth camera motion to it. Places that move differently, such as people, hardly count. The fit is then refined on the picture
   itself.
3. Wherever the camera motion matches the picture at least as well as that of the network and the two are close together, it takes over. People, water and
   objects at another distance keep the motion of the network.

This also helps with repeating patterns such as railings or windows, where the network can be off by a whole bar or window.

If less than about a third of the picture follows a common motion, the network's motion is used everywhere. The option is on by default.
"Show OSD" on the property page shows how much of the picture follows the camera, for example
"Camera: active, 62 % of the picture". The exact rules are in the [technical notes](filter/README.md#camera-motion-fit).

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

The option is on by default. It costs a little GPU time. Whether it is at work is shown in the picture by "Show
OSD" on the property page: "Grain: detected", "detected, coarse" for very strong noise, or "too little". The exact
rules are in the [technical notes](filter/README.md#film-grain).

## Cuts and flashes

At a cut the next film frame shows something else, so there is nothing to interpolate: a blend of both would
be a ghost image. FilmFI has to find every cut, and it needs something to show until the new shot begins.

### What is shown at a cut

<p align="center"><img src="docs/cut-output.svg" alt="Output at a cut from 24 fps to 48 Hz: repeating the last film frame makes a moving ball stop before the cut; FilmFI moves the last film frame on with the motion of the pair before, so the ball keeps moving until the new shot begins" width="860"></p>

Repeating the last film frame of a shot makes every movement stop for a moment before the cut. FilmFI moves
that frame on instead, with the motion between the two film frames before it and at the set strength. The new
shot begins exactly on time with its first film frame.

- The same goes for flashes: over up to three film frames in a row, each one moves on with the last known motion.
- If no motion of the shot is known yet, for example right after another cut, the last film frame is repeated.
- In [very fast scenes](#optimisation-for-fast-scenes) the last film frame moves on at the relative strength. The motion found there is
  often inaccurate, so parts of the picture can be distorted for a moment.
- Before a cut to black, the black picture begins up to one film frame early. That is not visible; a
  picture standing still is.

### Cut or flash?

A flash, an explosion or lightning changes the picture as much as a cut, but the shot goes on. Three
questions tell them apart, for every pair of film frames:

<p align="center"><img src="docs/cut-decision.svg" alt="Decision for two film frames: if they do not look like a cut, they belong to the same shot and are interpolated; if they do but the fine structure is kept, only the light changed; if it is not kept but one shift of the whole picture fits clearly best, it is a jump within the shot, which is not blended; otherwise it is a cut" width="860"></p>

The third question helps where the light changes so much that the motion network finds wrong motion.
It does without the network: both pictures are reduced to 80 samples across, local brightness and contrast are
removed, and one is shifted over the other. Within a shot one shift fits clearly better than all others; across a
cut none does.

<p align="center"><img src="docs/cut-shift.svg" alt="Schematic match of two frames over the shift of the whole picture: for lightning a sharp peak at one shift, for a cut a flat line without a peak" width="860"></p>

Drawn animation often jumps from one pose to the next in front of a still background. That passes the third
question as well and is treated the same way.

A few flashes still count as cuts, mainly if one of the frames is almost entirely white or black. The two frames
are then not interpolated, and the last motion goes on, as at a cut.

To see the decisions while a film plays, open the filter's property page: "Show OSD" names
each output frame in the picture, and "Colour events" colours them: red before a cut, yellow at a flash or jump, blue where the motion is unclear.
[Very fast scenes](#optimisation-for-fast-scenes) get a green border. The exact rules and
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

**Correcting: in two alternating phases.** At many ratios output frames fall on film frames again and again, and those
are shown unchanged. If the film simply followed the corrected rate, most of them would be lost. So FilmFI does not
correct the film all the time, but in turns:

1. **Keep the pattern.** The film runs exactly in step with the output frames, so the film frames in the pattern are
   kept. Meanwhile the picture slowly drifts against the sound, by half a step at most (up to about 10 ms, depending on the
   ratio). This phase takes up most of the time.
2. **Adjust.** For some seconds the film runs very slightly slower or faster, until the picture has shifted by one step
   and output frames fall on film frames again. Only in this phase are there hardly any film frames. Then the first
   phase begins again.

The direction depends on the clocks. If the display runs faster than the sound, the picture gets ahead, and the film
is slowed down in the second phase. If the display runs slower, the picture falls behind, and the film is sped up.

At ratios without such a fixed pattern, for example 23.976 fps on exactly 60 Hz, there are no phases: the correction is
spread evenly.

**Example: 24 fps on 60 Hz.** On the PC used for the measurements the clocks were 0.016% apart, and one frame was repeated
every 105 seconds. Eight minutes of film with four repeated frames before had none with FilmFI's correction. Every fifth
output frame is a film frame here (with the base rate "Film rate" at strengths above 40%). The film keeps the pattern for about 47 seconds and then runs 0.17% slower for
about 5 seconds, which sets the picture back by 8.3 ms against the sound. So 19% of the output frames are film frames
instead of 20%, and picture and sound are at most about 4 ms apart.

With "Show OSD" the picture shows the measured correction and a small graph like the one above: how far
the picture is ahead of the sound, green while the film keeps the pattern and orange while it runs slower or faster. The
details are in [filter/README.md](filter/README.md#display-clock).

## How it works

<p align="center"><img src="docs/processing.svg" alt="Processing: every film frame goes into the GPU core and is converted and encoded; every pair gets a motion field, statistics and a camera-motion fit; every output frame is a warped and blended frame, a film frame moved on with the last motion, or a film frame; in fast scenes, if switched on, only some of the frames are interpolated" width="860"></p>

For every pair of film frames FilmFI:

1. takes both frames into the GPU core, as textures from the decoder (D3D11 native) or through memory, and
   converts them to the network's input size (by default 840 pixels wide);
2. runs IFRNet-L through TensorRT for RTX once, at the middle of the pair, giving a motion field and a
   blend mask; the frames at other times reuse it;
3. computes pair statistics (motion, match error, picture change) that detect cuts
   and find [fast scenes](#optimisation-for-fast-scenes), and fits the [camera motion](#stable-pans) so that pans stay steady;
4. for every output frame in the pair, warps both film frames to the place that the strength and
   the base rate give, and blends them, at full resolution, in the source's colour format. At a cut, a flash or where
   the motion is unclear, it moves the earlier film frame on with the last known motion instead
   (see [Cuts and flashes](#cuts-and-flashes)). In fast scenes the borders of moving objects are softened, and
   torn objects come from a second, smaller network. On request only some of the frames are interpolated there; the others are film frames
   (see [Fast scenes](#optimisation-for-fast-scenes)).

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
  pair of film frames, however many frames are interpolated from the pair.
- **Warping and blending is cheap and depends only on the output rate.** It is done once per output frame.

The bars are a schematic with a rounded weight for the network, not a measurement. The real ratio depends on
the video size, the network resolution and the GPU.

## Settings

Open the filter's property page in the player (MPC-HC: Play → Filters → FilmFI). Every option has a tooltip that explains it.

| Setting | Choices |
|---|---|
| Strength | Off (film frames, evenly blended), Minimum (0%), Low (40%), Medium (65%), High (80%), Maximum (100%, default). See [why these levels](#the-levels-of-the-strength). [Keys](#keys-in-the-player) change it during playback |
| Base rate | Film rate (default), Half output rate: how the frames are placed where the output rate is no whole multiple of the film rate, such as 24 to 60 (see [24 fps to 60 Hz](#24-fps-to-60-hz)) |
| Network resolution | 0.5, 0.4375, 0.375, 0.3125, 0.28125, 0.25, 0.21875 (default), 0.1875: network size relative to the format, UHD or FHD (videos up to 1920x1080 count as FHD, larger ones as UHD). Higher keeps thin objects in front of fast motion intact but costs far more GPU time |
| Double the network size for FHD and smaller | on (default): the same network as for UHD, at 0.21875 840 pixels wide / off: half of that, less GPU load |
| Maximum output rate | 60 (default), 120 or 144 fps |
| Stable pans | on (default) / off. Lets the background follow the motion of the camera exactly (see [there](#stable-pans)) |
| Detect film grain | on (default) / off. Keeps film grain in place (see [Film grain](#film-grain)); costs a little GPU time |
| Fast scenes: Soften motion borders | on (default) / off (see [there](#soften-motion-borders)) |
| Fast scenes: Dual network | on (default) / off. Needs a second network in fast scenes, so clearly more GPU time there (see [there](#dual-network)) |
| Fast scenes: Reduced interpolation | off (default) / on (see [there](#reduced-interpolation)) |
| … Interpolated frames | how many of the output frames are interpolated in very fast scenes, for example 2 or 4 of 5 from 24 fps to 60 Hz. The default is about the middle, here 2 of 5. Disabled without a video, where there is only one level, and with the relative strength at Off |
| … Relative strength | Off, 10% to 100% (default) of the strength at the top: how far these frames move |
| D3D11 native: input, output | on (default) / off, each: decoded frames come from LAV Video, and finished frames go to madVR, as textures on the GPU instead of through memory, which costs less time per frame. The input needs LAV's hardware decoder "D3D11" with the device "Automatic (Native)". Where the other side does not support it, the frames go through memory. Counts from the next video on |
| Debugging | show OSD: what every output frame is, drawn into the picture (also Ctrl+J in the player), colour events: cuts, flashes and jumps, unclear motion and very fast scenes; both off by default (see [Cuts and flashes](#cuts-and-flashes)) |
| Log file | `%LOCALAPPDATA%\FilmFI\filmfi.log`, optionally with every frame pair |

### Keys in the player

| Key | Effect |
|---|---|
| Ctrl+Shift+Page Up / Page Down | strength one step higher / lower |
| Ctrl+Shift+End | strength off, and on again with the last value, to compare directly |
| Ctrl+J | show or hide the OSD |

The keys work while the player is in front. The picture shows the new strength for two seconds. While
paused, it does so after going on. The strength is saved at once, like a change on the property page; also "off". Ctrl+J holds only until the film is opened again.

### Property page

"Apply" takes effect at once. The page also shows the live status: source and output rate,
network size, engine state, load and the last error. The settings are stored in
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
