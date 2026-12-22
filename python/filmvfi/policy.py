"""Interpolation modes and per-pair decisions (reference for the C++ ShotPolicy).

Every mode places the intermediate frame at t * strength instead of t, with one fixed strength for
the whole film: levels 1-5 0.2 / 0.4 / 0.6 / 0.8 / 1.0, custom its own value (0.05..1). Residual judder
stays the same in every shot, so nothing switches visibly. Only two cases show the source frame
instead (strength 0):
  - a cut (CutDetector): the two frames belong to different shots and are never blended,
  - a single pair where the flow explains almost nothing (warp ratio > veto_ratio with motion of at
    least min_motion; below that grain dominates the difference and the ratio means nothing).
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
    reason: str      # cut, veto, off and fast (film frames, evenly blended), on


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
            return Decision(0.0, 0.0, "cut")
        if self.strength is None:
            return Decision(0.0, 0.0, "off")
        if st.warp_ratio > VETO_RATIO and st.motion_p95 >= MIN_MOTION:
            return Decision(0.0, 0.0, "veto")
        if self.fast and fast:
            return Decision(0.0, 0.0, "fast")
        return Decision(1.0, self.strength, "on")


class CutDetector:
    """Cut rule over a sequence of pairs (identical to CutDetector in filter/src/policy.h).

    A pair is a cut if the flow explains it badly and the frames differ strongly
    (warp_ratio > 0.6 and raw_err > 0.12), or the luma histograms differ (hist_corr < 0.6), or -
    for HDR material and shots that look alike, where the mean difference stays small - the flow
    explains it badly and its difference jumps: raw_err > 0.04 and more than 3 times the median of
    the previous 6 pairs (at least 0.004), or the warped difference jumps: warp_err > 0.03 and more
    than 5 times the median warp_err of the previous 6 pairs (at least 0.004).
    """

    def __init__(self, warp_ratio=0.6, raw_err=0.12, hist=0.6, jump_raw=0.04, jump_factor=3.0, history=6,
                 jump_warp=0.03, warp_factor=5.0):
        self.warp_ratio, self.raw_err, self.hist = warp_ratio, raw_err, hist
        self.jump_raw, self.jump_factor, self.history = jump_raw, jump_factor, history
        self.jump_warp, self.warp_factor = jump_warp, warp_factor
        self.prev: list[float] = []
        self.prev_warp: list[float] = []

    def reset(self):
        self.prev = []
        self.prev_warp = []

    @staticmethod
    def _median(values):
        v = sorted(values)
        n = len(v)
        return v[n // 2] if n % 2 else 0.5 * (v[n // 2 - 1] + v[n // 2])

    def push(self, st) -> bool:
        cut = (st.warp_ratio > self.warp_ratio and st.raw_err > self.raw_err) or st.hist_corr < self.hist
        if not cut and st.warp_ratio > self.warp_ratio and st.raw_err > self.jump_raw and self.prev:
            cut = st.raw_err > self.jump_factor * max(self._median(self.prev), 0.004)
        if not cut and st.warp_ratio > self.warp_ratio and st.warp_err > self.jump_warp and self.prev_warp:
            cut = st.warp_err > self.warp_factor * max(self._median(self.prev_warp), 0.004)
        self.prev.append(st.raw_err)
        self.prev_warp.append(st.warp_err)
        if len(self.prev) > self.history:
            self.prev.pop(0)
        if len(self.prev_warp) > self.history:
            self.prev_warp.pop(0)
        return cut

