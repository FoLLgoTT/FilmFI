// Interpolation modes and the per-pair decision; port of filmvfi/policy.py (ShotPolicy, CutDetector).
// No DirectShow or CUDA dependency.
//
// Every mode places the intermediate frame at phase t of a pair at t * strength, with one fixed
// strength for the whole film: levels 1-5 = 0.4, 0.55, 0.7, 0.85, 1.0, Custom its own value (0.25..1). The
// residual judder is the same in every shot, so nothing switches visibly. Only two cases show the
// source frame instead: a cut (CutDetector, from the GPU core's pair statistics) and a single pair
// where the flow explains almost nothing (warp ratio > kVetoRatio with motion of at least
// kMinMotion). With `unsure` (setting "Fallback on unsure fast motion") a pair where most of the
// picture moves very fast (motion_p50 >= kUnsureMotion) and the flow explains it badly (warp_ratio >=
// kUnsureRatio) shows the nearer source frame instead of a smeared intermediate frame
// (Sternwanderer 1:22:12, Top Gun 1:36:05); fast scenes the network matches (Adar 16:14, Top Gun
// 1:36:01: ratio 0.14-0.49) are not affected. A decision needs only its own pair; `lookahead`
// only delays when it is released.
#pragma once

#include <cstdint>
#include <deque>
#include <string>

#include "film_core.h"  // PairStats

namespace filmfi {

enum class Mode { Off, Level1, Level2, Level3, Level4, Level5, Custom };
constexpr int kModeCount = 7;
constexpr double kLevelStrengths[5] = {0.4, 0.55, 0.7, 0.85, 1.0};
const char* ModeName(Mode m);
// "off", "1".."5", "custom"; also the names before 21 Dec 2026: "low" -> 1, "high" -> 5, "medium" ->
// Custom (*legacy_medium = true: the caller sets the custom strength to 0.6).
bool ParseMode(const std::wstring& s, Mode* m, bool* legacy_medium = nullptr);

constexpr double kCustomMin = 0.25, kCustomMax = 1.0;
constexpr double kVetoRatio = 0.9;   // single pair: flow explains almost nothing -> show the source frame
constexpr double kMinMotion = 0.005; // below 0.5 % of the width per frame the warp ratio is not meaningful
constexpr double kUnsureMotion = 0.03;  // unsure: median motion of at least 3 % of the width per frame ...
constexpr double kUnsureRatio = 0.5;    // ... and at least half of the difference left after warping
// Strength of a mode (Custom: `custom`, clamped to kCustomMin..kCustomMax); 0 for Off.
double ModeStrength(Mode m, double custom);

// Cut rule over a sequence of pairs (identical to filmvfi.policy.CutDetector). A pair is a cut if
// the flow explains it badly and the frames differ strongly (warp_ratio > 0.6, raw_err > 0.12), or
// the luma histograms differ (hist_corr < 0.6), or - for HDR material and shots that look alike,
// where the mean difference stays small - the flow explains it badly and its difference jumps:
// raw_err > 0.04 and more than 3 times the median of the previous 6 pairs (at least 0.004), or
// the warped difference jumps: warp_err > 0.03 and more than 5 times the median warp_err of the
// previous 6 pairs (at least 0.004). Within a shot the warped difference stays small even with fast
// camera motion, so this catches cuts between shots of similar brightness that both move.
class CutDetector {
public:
    bool Push(const PairStats& s);
    void Reset() { prev_.clear(); prev_warp_.clear(); }

    double warp_ratio = 0.6;  // 0.8 until 19 Dec 2026; IFRNet explains cuts with 0.77-0.80
    double raw_err = 0.12;
    double hist = 0.6;
    double jump_raw = 0.04;
    double jump_factor = 3.0;
    double jump_warp = 0.03;
    double warp_factor = 5.0;
    size_t history = 6;

private:
    std::deque<double> prev_;       // raw_err of the previous pairs
    std::deque<double> prev_warp_;  // warp_err of the previous pairs
};

// Motion-adaptive network resolution (identical to filmvfi.realtime.AdaptiveVFI): which network
// set analyses the next pair. Very fast motion is matched better at a low network resolution (the
// network's search range in network pixels is limited; Top Gun 1:36:01 and Adar 16:19 show smears
// and contours at 0.5 that are gone at 0.125). Calm scenes keep the set resolution for sharp edges.
// From the motion_p95 of the pair just analysed (fraction of the image width, the same unit at
// both resolutions): at the base resolution switch to the fast one above `up` (low, because the
// base network underestimates very fast motion); back below `down` for `hold` pairs in a row; a cut
// returns to the base resolution. The pair that exceeds `up` is itself analysed again at the fast
// resolution (Retry), so the first pair of a fast motion, often right after a cut, does not smear.
// Measured at 0.5 (IFRNet-L): gratings, slow pans and the Hobbit
// tower stay below 0.016, fast scenes have a median of 0.026-0.042.
class ResolutionSwitch {
public:
    // Statistics of a pair analysed at the base resolution: true = switch now and analyse this pair
    // again with the fast set (then Push() its new statistics).
    bool Retry(const PairStats& st, bool cut);
    // Statistics of the pair just analysed; returns whether the next pair uses the fast set.
    bool Push(const PairStats& st, bool cut);
    bool fast() const { return fast_; }
    void Reset() { fast_ = false; calm_ = 0; }

    double up = 0.025;
    double down = 0.018;
    int hold = 3;
    // Motion only counts as very fast when most of the picture moves: motion_p50 >= share *
    // motion_p95. With a large still foreground in front of racing terrain (Top Gun 1:36:05, wing
    // and missile, ratio about 0.07) the fast network loses the thin still parts; where it helps
    // the whole picture races (trees, Adar 16:19, about 0.75-0.85).
    double share = 0.2;

private:
    // motion_p95, 0 if most of the picture stands still (see `share`)
    double Motion(const PairStats& st) const { return st.motion_p50 >= share * st.motion_p95 ? st.motion_p95 : 0.0; }
    bool fast_ = false;
    int calm_ = 0;
};

struct Decision {
    double level = 0;     // 0 = show the source frame, 1 = interpolate (times strength)
    double strength = 0;  // effective factor applied to t
    const char* reason = "";  // off, cut, veto, unsure, on
    bool nearest = false;     // unsure: show the nearer source frame (else strength 0 shows the earlier one)
};

class ShotPolicy {
public:
    ShotPolicy(Mode mode = Mode::Level3, double custom = 0.6, int lookahead = 0, bool unsure = false);
    void Reset();

    int lookahead() const { return lookahead_; }
    // Statistics of the next pair (in order); `cut` from the cut rule.
    void Push(const PairStats& st, bool cut);
    // Number of pairs that can be decided now (all of them at the end of the stream).
    // Decisions are numbered from the first pair after the last Reset.
    int64_t Ready(bool final = false);
    const Decision& At(int64_t i) const { return decisions_.at(static_cast<size_t>(i - base_)); }
    // Forgets decisions before pair i.
    void Trim(int64_t i);

private:
    struct Entry {
        PairStats st;
        bool cut;
    };
    Decision Decide(const Entry& e) const;

    bool active_ = false;  // not Off
    double strength_ = 0;
    bool unsure_ = false;
    int lookahead_;
    std::deque<Entry> pending_;  // pushed, not yet decided
    std::deque<Decision> decisions_;
    int64_t base_ = 0;     // index of decisions_.front()
    int64_t decided_ = 0;  // number of decisions made
};

}  // namespace filmfi
