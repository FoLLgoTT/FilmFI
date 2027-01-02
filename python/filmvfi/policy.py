"""Interpolation modes and per-pair decisions (reference for the C++ ShotPolicy).

Every mode places the intermediate frame at t * strength instead of t, with one fixed strength for
the whole film: levels 1-5 0.2 / 0.4 / 0.6 / 0.8 / 1.0, custom its own value (0.05..1). Residual judder
stays the same in every shot, so nothing switches visibly. Only two cases show the source frame
instead (strength 0):
  - a cut (CutDetector): the two frames belong to different shots and are never blended,
  - a single pair where the flow explains almost nothing (warp ratio > veto_ratio with motion of at
    least min_motion; below that grain dominates the difference and the ratio means nothing),
    unless the local structure is kept (flashes, explosions, sparks) or nearly all is flat.
A cut to a black picture shows the earlier frame once and then already the black one (Decision.black).
With `fast` (setting "No artifacts in fast scenes", 22 Dec 2026) scenes where most of the picture
moves very fast (motion_p50 >= FAST_ON) are not interpolated (reason "fast"). They show the film
frames evenly (blend_weight): every film frame stands equally long and the output frame in which it
changes is a blend of both, instead of an uneven 3:2 repeat. The state starts with the first pair
of a shot or, within a shot, the second pair in a row of at least FAST_MID, and ends after FAST_HOLD
calm pairs or a cut. A decision only needs its own pair and the ones before, so there is no
look-ahead; `lookahead` only delays when decisions are released (the filter's pipeline).
Mode off never interpolates: every pair but cuts shows the film frames evenly in the same way.
"""
from __future__ import annotations

from dataclasses import dataclass

# Fixed strength per mode; None = no interpolation.
# Levels 1-5 since 21 Dec 2026 (before low 0.4, medium 0.6, high 1.0), these values since 22 Dec 2026
# (before 0.4 / 0.55 / 0.7 / 0.85 / 1.0).
MODES: dict[str, float | None] = {"off": None, "1": 0.2, "2": 0.4, "3": 0.6, "4": 0.8, "5": 1.0}
CUSTOM_MIN, CUSTOM_MAX = 0.05, 1.0
VETO_RATIO = 0.9    # single pair: flow explains almost nothing -> show the source frame
MIN_MOTION = 0.005  # below 0.5 % of the width per frame the warp ratio is not meaningful
SAME_STRUCTURE = 0.43  # the light changed, not the picture (flash, explosion, sparks, muzzle fire)
# Strong flash: only part of the structure is left, but the light changes and the picture hardly moves.
# More has to be left if the flow explains almost nothing (warp ratio > VETO_RATIO).
FLASH_STRUCTURE, FLASH_STRUCTURE_VETO, FLASH_HIST, FLASH_MOTION = 0.25, 0.39, 0.85, 0.025
# Jump within a shot (lightning, new pose in drawn animation): looks like a cut, but one shift of the whole picture
# matches clearly better than others (realtime.anchor). Not interpolated either.
# No cut in 24 excerpts reached 0.056, and none with a structure of at least 0.3 reached 0.02.
JUMP_ANCHOR, JUMP_ANCHOR_KEPT, JUMP_STRUCTURE = 0.065, 0.04, 0.3
# No jump either if the pair is like the ones before it: a steady fast flight or ride (see filter/src/policy.h).
STEADY_FACTOR, STEADY_MOTION, STEADY_HIST, STEADY_PAIRS = 1.5, 0.03, 0.85, 3
# No cut either if a very fast shot simply goes on (whip pan).
GOES_ON_MOTION = 0.02
# Neither a cut nor a jump if the whole picture matches at one large shift (realtime.pan_match): the camera has only swung on.
PAN = 0.7
# Nor if the camera follows something that both frames show (share of the picture, FilmCore::Followed; only measured in the filter).
FOLLOWED, FOLLOWED_HIST, FOLLOWED_MOTION = 0.00045, 0.95, 0.03
# No jump if the pair before already differed almost as much: something large passes close to the camera.
PASSING_FACTOR = 1.75
# Another shot whatever the difference: hardly any structure left, motion everywhere, badly explained.
CUT_STRUCTURE, CUT_RATIO, CUT_MOTION = 0.25, 0.75, 0.03
# The same between two calm dark shots: the structure falls and the warped difference grows.
DROP_STRUCTURE, DROP_FROM, DROP_RATIO, DROP_MOTION, DROP_FACTOR = 0.21, 0.5, 0.7, 0.01, 2.0
# Another shot too if the light changes and no shift of the picture matches.
OTHER_ANCHOR, OTHER_HIST, OTHER_RATIO = 0.03, 0.8, 0.85
# The same in similar light, between blurred pictures: little structure left, motion everywhere, a leap from the pair before.
BLURRED_STRUCTURE, BLURRED_RATIO = 0.27, 0.7
# Not held (veto) from this structure on if most of the picture moves (water, smoke).
MOVING_STRUCTURE, MOVING_MOTION = 0.3, 0.01
BLACK = 0.995       # share of darkest pixels in a black picture
FAST_ON = 0.03      # fast: median motion of at least 3 % of the width per frame in a shot's first pair,
FAST_MID = 0.05     # or 5 % in two pairs in a row within a shot (no short switches in well matched scenes) ...
FAST_OFF = 0.02     # ... until it stays below 2 % ...
FAST_HOLD = 3       # ... for 3 pairs


def blend_weight(phase: float, step: float, whole: bool = False) -> float:
    """Share of the later film frame in an output frame at `phase` (0..1) of a pair, `step` = output
    frame duration / film frame duration: the part of the output frame's time after the change of the
    film frame. The grid is shifted by a quarter output frame, so 24 -> 60 gives A A 75%B B 25%C. whole: every film
    frame lasts a whole number of output frames (24 -> 120); repeating is even already, no blend."""
    if whole:
        return 0.0
    return min(1.0, max(0.0, (phase + 1.25 * step - 1.0) / step))


def mode_strength(mode: str, custom: float = 0.6) -> float | None:
    """Strength of a mode; custom is clamped to CUSTOM_MIN..CUSTOM_MAX."""
    if mode == "custom":
        return min(CUSTOM_MAX, max(CUSTOM_MIN, custom))
    return MODES[mode]


@dataclass
class Decision:
    level: float     # 0 = show the source frame, 1 = interpolate (times strength)
    strength: float  # effective factor applied to t
    reason: str      # cut, veto, jump (abrupt change within a shot), off and fast (film frames, evenly blended), on
    black: bool = False  # cut to a black picture


class ShotPolicy:
    def __init__(self, mode: str = "3", lookahead: int = 0, custom: float = 0.6, fast: bool = False):
        self.strength = mode_strength(mode, custom)
        self.lookahead = lookahead
        self.fast = fast
        self._first, self._fast_on, self._high, self._calm = True, False, 0, 0
        self.stats: list = []
        self.decisions: list[Decision] = []

    def push(self, st) -> None:
        """Add the statistics of the next pair (in order)."""
        self.stats.append(st)

    def ready(self, final: bool = False) -> int:
        """Number of pairs that can be decided now (all of them once the stream has ended)."""
        n = len(self.stats) if final else max(0, len(self.stats) - self.lookahead)
        while len(self.decisions) < n:
            self.decisions.append(self._decide(self.stats[len(self.decisions)]))
        return len(self.decisions)

    def _fast(self, st) -> bool:
        """State of the fast rule after this pair."""
        if st.cut:
            self._first, self._fast_on, self._high, self._calm = True, False, 0, 0
            return False
        if st.jump:
            return self._fast_on
        if self._fast_on:
            self._calm = self._calm + 1 if st.motion_p50 < FAST_OFF else 0
            if self._calm >= FAST_HOLD:
                self._fast_on, self._high = False, 0
        else:
            self._high = self._high + 1 if st.motion_p50 >= FAST_MID else 0
            if self._high >= 2 or (self._first and st.motion_p50 >= FAST_ON):
                self._fast_on, self._calm = True, 0
        self._first = False
        return self._fast_on

    def _decide(self, st) -> Decision:
        fast = self._fast(st)
        if st.cut:
            return Decision(0.0, 0.0, "cut", st.black_b >= BLACK)
        if self.strength is None:
            return Decision(0.0, 0.0, "off")
        if st.jump:
            return Decision(0.0, 0.0, "jump")
        moving = st.structure >= MOVING_STRUCTURE and st.motion_p50 >= MOVING_MOTION
        if (st.warp_ratio > VETO_RATIO and st.motion_p95 >= MIN_MOTION and st.structure >= 0
                and not same_picture(st) and not moving):
            return Decision(0.0, 0.0, "veto")
        if self.fast and fast:
            return Decision(0.0, 0.0, "fast")
        return Decision(1.0, self.strength, "on")


def same_picture(st) -> bool:
    """The same picture in other light: neither a cut nor held (veto)."""
    if st.structure >= SAME_STRUCTURE:
        return True
    need = FLASH_STRUCTURE_VETO if st.warp_ratio > VETO_RATIO else FLASH_STRUCTURE
    return st.hist_corr < FLASH_HIST and st.motion_p50 < FLASH_MOTION and st.structure >= need


class CutDetector:
    """Cut rule over a sequence of pairs (identical to CutDetector in filter/src/policy.h).

    A pair is a cut if the flow explains it badly and the frames differ strongly
    (warp_ratio > 0.6 and raw_err > 0.12), or the luma histograms differ (hist_corr < 0.6), or -
    for HDR material and shots that look alike, where the mean difference stays small - the flow
    explains it badly and its difference jumps: raw_err > 0.04 and more than 3 times the median of
    the previous 6 pairs (at least 0.004), or the warped difference jumps: warp_err > 0.03 and more
    than 5 times the median warp_err of the previous 6 pairs (at least 0.004). The medians only
    cover the current shot. Or hardly any structure is left in a picture that moves everywhere
    (CUT_...). Never a cut: pairs
    whose local structure is kept (structure >= SAME_STRUCTURE), as with a flash or an explosion,
    or partly kept while the light changes and the picture hardly moves (FLASH_...).
    """

    def __init__(self, warp_ratio=0.6, raw_err=0.12, hist=0.6, jump_raw=0.04, jump_factor=3.0, history=6,
                 jump_warp=0.03, warp_factor=5.0):
        self.warp_ratio, self.raw_err, self.hist = warp_ratio, raw_err, hist
        self.jump_raw, self.jump_factor, self.history = jump_raw, jump_factor, history
        self.jump_warp, self.warp_factor = jump_warp, warp_factor
        self.prev: list[float] = []
        self.prev_warp: list[float] = []
        self.shot: list[float] = []       # both with the jumps, for the steady scene
        self.shot_warp: list[float] = []
        self.shot_motion: list[float] = []  # motion_p50
        self.shot_structure: list[float] = []
        self.since_jump = history  # pairs since the last jump of the shot, at most `history`
        self.jump = False   # the last pair would have been a cut, but is a jump within the shot

    def reset(self):
        self.prev = []
        self.prev_warp = []
        self.shot = []
        self.shot_warp = []
        self.shot_motion = []
        self.shot_structure = []
        self.since_jump = self.history

    def _fast_shot_goes_on(self, st) -> bool:
        if self.since_jump < self.history or len(self.shot_motion) < STEADY_PAIRS or min(self.shot_motion) < GOES_ON_MOTION:
            return False
        return (st.motion_p50 >= STEADY_MOTION and st.hist_corr >= STEADY_HIST
                and st.raw_err < STEADY_FACTOR * max(self._median(self.shot), self.shot[-1])
                and st.warp_err < STEADY_FACTOR * max(self._median(self.shot_warp), self.shot_warp[-1]))

    def _structure_drops(self, st) -> bool:
        return (len(self.shot_structure) >= STEADY_PAIRS and 0 <= st.structure < DROP_STRUCTURE and st.warp_ratio > DROP_RATIO
                and st.motion_p50 >= DROP_MOTION and self._median(self.shot_structure) >= DROP_FROM
                and st.warp_err > DROP_FACTOR * max(self._median(self.shot_warp), 0.004))

    def _other_picture(self, st) -> bool:
        return (bool(self.shot_warp) and st.structure >= 0 and 0 <= st.anchor < OTHER_ANCHOR and st.hist_corr < OTHER_HIST and st.warp_ratio > OTHER_RATIO
                and st.warp_err > DROP_FACTOR * self._median(self.shot_warp))

    def _blurred_cut(self, st) -> bool:
        return (bool(self.shot_warp) and 0 <= st.structure < BLURRED_STRUCTURE and 0 <= st.anchor < OTHER_ANCHOR and st.warp_ratio > BLURRED_RATIO
                and st.motion_p50 >= CUT_MOTION and st.warp_err > DROP_FACTOR * max(self.shot_warp[-1], 0.004)
                and st.warp_err > STEADY_FACTOR * self._median(self.shot_warp))

    def _still_passing(self, st) -> bool:
        return (self.since_jump > 0 and bool(self.shot) and st.hist_corr >= STEADY_HIST and st.structure >= JUMP_STRUCTURE
                and st.raw_err < PASSING_FACTOR * self.shot[-1] and st.warp_err < PASSING_FACTOR * self.shot_warp[-1])

    @staticmethod
    def _median(values):
        v = sorted(values)
        n = len(v)
        return v[n // 2] if n % 2 else 0.5 * (v[n // 2 - 1] + v[n // 2])

    def push(self, st, followed: float = 0.0) -> bool:
        cut = (st.warp_ratio > self.warp_ratio and st.raw_err > self.raw_err) or st.hist_corr < self.hist
        if not cut and st.warp_ratio > self.warp_ratio and st.raw_err > self.jump_raw and self.prev:
            cut = st.raw_err > self.jump_factor * max(self._median(self.prev), 0.004)
        if not cut and st.warp_ratio > self.warp_ratio and st.warp_err > self.jump_warp and self.prev_warp:
            cut = st.warp_err > self.warp_factor * max(self._median(self.prev_warp), 0.004)
        if 0 <= st.structure < CUT_STRUCTURE and st.warp_ratio > CUT_RATIO and st.motion_p50 >= CUT_MOTION:
            cut = True
        if self._structure_drops(st) or self._other_picture(st) or self._blurred_cut(st):
            cut = True
        if same_picture(st):
            cut = False
        self.jump = cut and st.anchor >= (JUMP_ANCHOR_KEPT if st.structure >= JUMP_STRUCTURE else JUMP_ANCHOR)
        if (self.jump and len(self.shot) >= STEADY_PAIRS and st.motion_p50 >= STEADY_MOTION and st.hist_corr >= STEADY_HIST
                and st.raw_err < STEADY_FACTOR * self._median(self.shot)
                and st.warp_err < STEADY_FACTOR * self._median(self.shot_warp)):
            cut = self.jump = False
        if self.jump and self._still_passing(st):
            cut = self.jump = False
        if cut and not self.jump and self._fast_shot_goes_on(st):
            cut = False
        if st.pan >= PAN:
            cut = self.jump = False
        if cut and followed >= FOLLOWED and st.hist_corr >= FOLLOWED_HIST and st.motion_p50 >= FOLLOWED_MOTION:
            cut = self.jump = False
        if cut and not self.jump:
            self.shot, self.shot_warp, self.shot_motion, self.shot_structure = [], [], [], []
            self.since_jump = self.history
        else:
            self.since_jump = 0 if self.jump else min(self.since_jump + 1, self.history)
            self.shot_motion = (self.shot_motion + [st.motion_p50])[-STEADY_PAIRS:]
            self.shot = (self.shot + [st.raw_err])[-self.history:]
            self.shot_warp = (self.shot_warp + [st.warp_err])[-self.history:]
            self.shot_structure = (self.shot_structure + [st.structure])[-self.history:]
        if cut:  # the pairs before belong to another shot, or say nothing about the ones after the jump
            self.prev, self.prev_warp = [], []
            return not self.jump
        self.prev.append(st.raw_err)
        self.prev_warp.append(st.warp_err)
        if len(self.prev) > self.history:
            self.prev.pop(0)
        if len(self.prev_warp) > self.history:
            self.prev_warp.pop(0)
        return cut

