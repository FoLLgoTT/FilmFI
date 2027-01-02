// Interpolation modes and the per-pair decision; port of filmvfi/policy.py (ShotPolicy, CutDetector).
// No DirectShow or CUDA dependency.
//
// Every mode places the intermediate frame at phase t of a pair at t * strength, with one fixed
// strength for the whole film: levels 1-5 = 0.2, 0.4, 0.6, 0.8, 1.0, Custom its own value (0..1). The
// residual judder is the same in every shot, so nothing switches visibly. Only two cases show the
// source frame instead: a cut (CutDetector, from the GPU core's pair statistics) and a single pair
// where the flow explains almost nothing (warp ratio > kVetoRatio with motion of at least
// kMinMotion), unless enough of the picture's structure is kept (SamePicture; less is enough if the
// whole picture moves, see kMovingStructure) or nearly all is flat.
// With `fast` (setting "Reduced interpolation") scenes where most of the picture
// moves very fast (motion_p50 >= kFastOn) are not interpolated at all: from the first pair of a shot,
// or within a shot the second pair in a row >= kFastMid, until kFastHold pairs in a row are below
// kFastOff, or a cut. They show the film frames evenly (BlendWeight): every film frame stands equally
// long, and the output frame in which it changes is a blend of both. A decision needs only its own
// pair and the ones before; `lookahead` only delays when it is released.
// Mode Off never interpolates: every pair but cuts shows the film frames evenly in the same way.
#pragma once

#include <array>
#include <cstdint>
#include <deque>
#include <functional>
#include <string>
#include <vector>

#include "film_core.h"  // PairStats

namespace filmfi {

enum class Mode { Off, Level1, Level2, Level3, Level4, Level5, Custom };
constexpr int kModeCount = 7;
constexpr double kLevelStrengths[5] = {0.2, 0.4, 0.6, 0.8, 1.0};
const char* ModeName(Mode m);
// "off", "1".."5", "custom"; also the names before 21 Dec 2026: "low" (0.4) -> 2, "high" -> 5, "medium" ->
// Custom (*legacy_medium = true: the caller sets the custom strength to 0.6).
bool ParseMode(const std::wstring& s, Mode* m, bool* legacy_medium = nullptr);

constexpr double kCustomMin = 0.0, kCustomMax = 1.0;
// Strength 0 of Custom: no motion that shows, but the frames are placed as at every other strength (PlaceFrame), other than with mode
// Off and with a pair that is not interpolated (Decision::strength 0).
constexpr double kLeastStrength = 1e-6;
constexpr double kVetoRatio = 0.9;   // single pair: flow explains almost nothing -> show the source frame
constexpr double kSameStructure = 0.43; // the light changed, not the picture (flash, explosion, sparks, muzzle fire)
// Strong flash, or a flame towards the camera: only part of the structure is left, but the light changes and the
// flow finds a mostly still picture. Across a cut it finds motion everywhere; a jump in drawn animation keeps
// the light. If the flow explains almost nothing (warp ratio > kVetoRatio), more has to be left: at 0.29 and
// 0.38 the intermediate frames fell apart.
constexpr double kFlashStructure = 0.25, kFlashStructureVeto = 0.39, kFlashHist = 0.85, kFlashMotion = 0.025;
// Jump within a shot: lightning, or a new pose in drawn animation. The pair looks like a cut, but both frames match
// clearly better at one shift of the whole picture than at others (Anchor()). It is not interpolated either: the
// network finds wrong motion and the intermediate frame gets blotchy.
// No cut in 24 excerpts reached 0.056, and none with a structure of at least 0.3 reached 0.02.
constexpr double kJumpAnchor = 0.065, kJumpAnchorKept = 0.04, kJumpStructure = 0.3;
// No jump either if the pair is like the ones before it: a steady fast flight or ride over a rich picture differs as much
// from frame to frame as a cut, all the time. At least kSteadyPairs before it in the shot (jumps count, too, or a scene
// that begins like this would consist of jumps only), the median motion at least
// kSteadyMotion, the light the same, and both differences below kSteadyFactor times their median (up to 1.42 in such a scene;
// a real jump measured 15).
constexpr double kSteadyFactor = 1.5, kSteadyMotion = 0.03, kSteadyHist = 0.85;
constexpr int kSteadyPairs = 3;
// No cut either if a very fast shot simply goes on: motion too large for the network, as in a whip pan, looks like a cut from pair
// to pair. The kSteadyPairs pairs before it moved already, with a median of at least kGoesOnMotion, and motion, light and
// differences are as for the steady scene, but compared with the pair before it if that one differed more than the median: the
// motion may grow. Not with a jump among the last pairs (CutDetector::history): often only the first of several new poses in a
// row is found as one, and their large differences are no measure. In 27 excerpts (228 detected cuts) all six pairs like this were within a shot. At the real cuts in similar
// light out of a shot that moved as much, the warped difference grew to at least twice as much.
constexpr double kGoesOnMotion = 0.02;
// Neither a cut nor a jump if the whole picture matches at one large shift (PanMatch()): the camera has only swung on. In 42 excerpts
// with about 560 cuts none reached 0.66; 18 of the 25 pairs found as cuts or jumps in a shaky hand-held scene had 0.7 or more.
constexpr double kPan = 0.7;
// Nor if the camera follows something that both frames show in nearly the same place (FilmCore::Followed), in the same light, while the rest
// moves too fast for the network. Measured in the false cuts: 0.0005 to 0.0084 of the picture.
constexpr double kFollowed = 0.00045, kFollowedHist = 0.95, kFollowedMotion = 0.03;
// The pair of a whip pan is aligned (FilmCore::Align) only if that leaves at most this share of the warped difference: up to 0.60
// in 17 pans, 0.98 and 1.02 where the camera follows something in front of a moving background, which would be torn.
// Something small that the camera follows hardly shows in that, as the background fills the picture: two jets in front of racing terrain
// came to 0.1 to 0.4. But the structure of the aligned pair is lower where they are torn: 0.29 to 0.53 in 27 such pairs, 0.58 to 0.94 in 83 of 84 pairs of whip
// pans. The other one (0.50) moves by 45 % of the width, where the plain flow is no use either: from kAlignFar on, less is enough.
// After a refusal the next kAlignWait pairs of the shot are not aligned at all below kAlignFar: it does not go back and forth, and the
// network runs twice more only once in a while.
constexpr double kAlignGain = 0.75, kAlignStructure = 0.57, kAlignStructureFar = 0.45, kAlignFar = 0.2;
// Something tiny does not show there either, but vanishes from the interpolated frames: two missiles that the camera follows, 0.3 % of the picture.
// PairStats::held finds them: 0.0007 and 0.0019 in the first pair of such shots, at most 0.0004 in 84 pairs of whip pans.
constexpr double kAlignHeld = 0.0005;
constexpr int kAlignWait = 48;
// While a whip pan goes on, 30 % of the picture in both frames are enough, and a lead of 0.07 over other shifts, if the shift is within
// 25 % of the width of the last one: a fast pan at an angle leaves only a third. Two of the 560 cuts would get to 0.7 that way without
// a pan before.
constexpr double kPanOverlap = 0.3, kPanLead = 10.0, kPanNear = 0.25;
// No jump if the pair before, itself neither a cut nor a jump, already differed almost as much, in the same light and with the
// structure kept (kSteadyHist, kJumpStructure): something large and fast passes close to the camera over several pairs. Measured
// 1.5 times the pair before; real jumps in the same light with as much structure at least 6.7 times (warped).
constexpr double kPassingFactor = 1.75;
// kSameStructure or the flash rule: the same picture in other light. Neither a cut nor held (veto).
bool SamePicture(const PairStats& s);
// Another shot whatever the difference: hardly any structure is left, and the flow finds motion everywhere but
// explains little. Catches cuts between dark shots, or out of a fast scene, whose difference does not stand out.
constexpr double kCutStructure = 0.25, kCutRatio = 0.75, kCutMotion = 0.03;
// The same between two calm dark shots, where the flow finds less motion: the structure falls from kDropFrom (median of the
// shot, at least kSteadyPairs pairs) below kDropStructure, and the warped difference is above kDropFactor times its median.
// Measured at eleven such cuts in 10 dark excerpts: from 0.57-0.93 to at most 0.2, 2.1 to 6.9 times, warp ratio at least 0.71.
constexpr double kDropStructure = 0.21, kDropFrom = 0.5, kDropRatio = 0.7, kDropMotion = 0.01, kDropFactor = 2.0;
// Another shot too if the light changes and no shift of the picture matches (a flash or jump has an anchor: measured from 0.09
// on in such light), and the warped difference is above kDropFactor times its median in the shot. For cuts right after
// something large has passed, whose difference hides them from the comparison with the pairs before. Not without a structure: in a plain picture no shift can match.
constexpr double kOtherAnchor = 0.03, kOtherHist = 0.8, kOtherRatio = 0.85;
// The same in similar light, between pictures blurred by fast motion: little structure is left, the flow finds motion everywhere
// (kCutMotion), no shift matches (kOtherAnchor), and the warped difference is above kDropFactor times that of the pair before
// and kSteadyFactor times its median in the shot (one calmer pair in a fast shot does not make the next one a cut).
// Measured at four such cuts: structure 0.251 to 0.258, warp ratio 0.75 to 0.92, 2.4 to 5.2 times the pair before (others at most 1.3)
// and 1.56 to 4.9 times the median.
constexpr double kBlurredStructure = 0.27, kBlurredRatio = 0.7;
// Not held (veto) from this structure on if most of the picture moves (water, smoke filling the picture): the
// intermediate frames are usable. With a small motion (wiper in front of a face) they fall apart.
constexpr double kMovingStructure = 0.3, kMovingMotion = 0.01;
constexpr double kBlackShare = 0.995;     // share of darkest pixels in a black picture
constexpr double kMinMotion = 0.005; // below 0.5 % of the width per frame the warp ratio is not meaningful
// Fast: median motion as a fraction of the width per frame. Within a shot the threshold is higher: at
// 0.03 well matched scenes changed to the blend and back within half a second.
constexpr double kFastOn = 0.03, kFastMid = 0.05, kFastOff = 0.02;
constexpr int kFastHold = 3;
// Share of the later film frame in an output frame at `phase` (0..1) of a pair; step = output frame
// duration / film frame duration. It is the part of the output frame's time after the film frame
// changes, on a grid shifted by a quarter output frame: 24 -> 60 gives A A 75%B B 25%C, so every
// change is blended alike (madVR's Smooth Motion blends the same way with a drifting grid).
// whole (see WholeRatio): 0, as repeating the film frames is even already and a blend would only add
// double contours.
double BlendWeight(double phase, double step, bool whole);
// Very fast scenes in which only some of the output frames are made (Settings::blend_shares), the others are untouched
// film frames. The numbers depend on the rates: from one between every two film frames (24 -> 60: 2 of 5, 24 -> 120: 1 of 5)
// up to all but one per film frame. The last level is that one, "all", at the output frames' own times; at twice the
// film's rate it is the only one.
struct ShareLevel {
    double share = 1.0;    // made share of the output frames; 1: the level "all"
    int made = 0, of = 0;  // the same as numbers, 0 if the pattern does not repeat within two film frames (24 -> 50)
};
std::vector<ShareLevel> ShareLevels(double step);  // step: from the mean rates
ShareLevel PickShare(double share, double step);  // "all" from kShareAll on, else the nearest of the others, if there are any
constexpr double kShareAll = 0.95;
constexpr double kShareDefault = 0.45;  // about the middle: 2 of 5, 1 of 3, 2 of 4, 3 of 6; at twice the film's rate the only level
// The share set for each ratio of output to source rate (24 -> 60 and 23.976 -> 59.94 are the same one). Unset: kShareDefault.
class RatioShares {
public:
    double Get(double step) const;  // step: source rate / output rate
    void Set(double step, double share);
    std::wstring Text() const;      // "2.5=0.4;5=0.6"
    static RatioShares Parse(const std::wstring& text);  // skips what is not valid

private:
    static constexpr size_t kMost = 24;  // the ones set longest ago are dropped
    struct Entry { double ratio, share; };
    std::vector<Entry> entries_;
};
// Time in the pair that the output frame at `phase` shows at a level other than "all": 0 the earlier film frame, 1 the
// later one, else a frame between them. The made frames stand at even distances for about as long as the film frames:
// 24 -> 60 gives 0 0 1/2 | 0 1/2, 24 -> 120 gives 0 0 0 1/2 1/2.
double SharedTime(double phase, const ShareLevel& level);
// True if every film frame lasts a whole number of output frames (24 -> 48 or 120, 29.97 -> 59.94, also
// 24.000 -> 47.952). From the mean rates: single frame times are often rounded to milliseconds,
// which would make 24 -> 50 (2.08) look whole for some pairs.
bool WholeRatio(double source_fps, double output_fps);
// Source rate from the frame times: the header's rate can be wrong (film with soft telecine: 29.97 in the
// header, frames 1/23.976 s apart). Mean spacing of the last kWindow frames, so that times rounded to
// milliseconds average out; spacings far from the median (gaps) are left out.
class FrameRateMeter {
public:
    void Push(int64_t start);         // start time of the next frame, 100 ns
    void Seek() { have_last_ = false; }  // the next frame does not follow the last one
    void Reset();
    double fps() const { return fps_; }  // 0 until kWindow spacings are known
    // Mean over a longer time, exact enough to tell 23.976 from 24, as the standard rate it belongs to,
    // else as the header's rate if that fits; 0 until kExact spacings are known.
    double exact_fps(double header = 0) const;

private:
    static constexpr size_t kWindow = 24;
    std::deque<int64_t> spacings_;
    int64_t last_ = 0;
    bool have_last_ = false;
    double fps_ = 0;
    static constexpr int64_t kExact = 120, kMost = 4000;
    int64_t long_sum_ = 0, long_n_ = 0;
};
// The usual film or video rate within 0.04 % of fps, else the header's rate (0: unknown) if it is, else fps itself.
// Times rounded to milliseconds leave the mean of some hundred frames that far off, too far for Scheduler::AlignStep.
double StandardRate(double fps, double header = 0);
// Where the intermediate frames of a pair stand if the film frames do not last a whole number of output frames (24 -> 60;
// at whole ratios always Steps). The numbers are for 24 -> 60 at 50 %.
enum class Spacing {
    Steps,  // no choice of the user, as it leaves the uneven rhythm; for whole ratios and below twice the film's rate.
            // phase * strength: the rest of the way comes with the next film frame, after 3 and 2 output frames in turn
            // (steps 20 20 70 20 70 %): what is left of the 3:2 rhythm
    Swing,  // slow around every film frame, fast between them, as a sine of the film's rate (32 60 15 60 32): the judder of
            // the film without the part at 12 Hz. At 19 % it stands still over every second film frame (28 72 0 72 28). Below
            // that the sine shifts against the film frames, which allows a quarter more judder, up to standing still twice
            // in two film frames (0 89 0 55 55)
    Half,   // every second output frame (30 fps) as at full strength, the ones between them at the strength (20 60 20 60)
};
constexpr int kSpacingCount = 3;  // Settings::spacing: from Swing on
// Place in the pair (0: earlier film frame, 1: later one) of the output frame at `phase`; step: output frame / film frame,
// for Swing from the mean rates. Output frames can lie in the pair before (below 0): with Half the odd ones, at least -step, with
// Swing any at the lowest strengths. Below twice the film's rate always Steps.
double PlaceFrame(Spacing spacing, double phase, double step, double strength, bool odd);
// The phase without the rounding of the film's times to milliseconds, where the output frames repeat a pattern that begins on a film
// frame (24 -> 60: multiples of 1/5), else as it is. For choices at a limit, which would change from round to round.
double PatternPhase(double phase, double step);  // step: from the mean rates
// Always the nearest place in the pattern (1: the later film frame), so that the output frames repeat it even while they drift away from
// it; `phase` if there is none.
double NearestPhase(double phase, double step);
// With Spacing::Swing an output frame whose place is this close to a film frame shows it. That gives as many film frames as possible
// (24 -> 60: 3 of 5 from 9 % to 40 %) and changes the even rhythm little; larger values would bring back a part of the 3:2 rhythm.
constexpr double kSwingNear = 0.05 + 2e-3;  // with a margin for places right on the limit
// Very fast scenes at uneven ratios are placed with Spacing::Swing as well. The strength nearest to `strength` at which no more than
// `share` of the output frames are made, the others being film frames (24 -> 60, 0.4: 9 % to 40 %).
double SharedStrength(double strength, double share, double step);
// Strength of a mode (Custom: `custom`, clamped to kLeastStrength..kCustomMax); 0 for Off.
double ModeStrength(Mode m, double custom);

// The keys for the strength in the player: Off is only reached and left by Toggle, the others switch it on again first.
enum class StrengthKey { Up, Down, Toggle };
// The choices of the keys and of the slider. The strength lowers what is left of the judder evenly, but the eye sees rather the
// ratio of two amounts: so each step takes away about two fifths of what is left, and the last one all of it.
// 0.4 is the highest strength with 3 of 5 film frames from 24 to 60 fps (Spacing::Swing).
constexpr std::array<double, 5> kStrengthSteps = {0.0, 0.4, 0.65, 0.8, 1.0};
constexpr std::array<const wchar_t*, kStrengthSteps.size()> kStrengthNames = {L"Minimum", L"Low", L"Medium", L"High", L"Maximum"};
// "Off", "Medium (65%)", or only "55%" between the steps. percent: "%" or " %".
std::wstring StrengthLabel(Mode m, double custom, const wchar_t* percent);
// custom: the strength, kept while the mode is Off.
void PressStrengthKey(StrengthKey key, Mode* mode, double* custom);

// Cut rule over a sequence of pairs (identical to filmvfi.policy.CutDetector). A pair is a cut if
// the flow explains it badly and the frames differ strongly (warp_ratio > 0.6, raw_err > 0.12), or
// the luma histograms differ (hist_corr < 0.6), or - for HDR material and shots that look alike,
// where the mean difference stays small - the flow explains it badly and its difference jumps:
// raw_err > 0.04 and more than 3 times the median of the previous 6 pairs (at least 0.004), or
// the warped difference jumps: warp_err > 0.03 and more than 5 times the median warp_err of the
// previous 6 pairs (at least 0.004). Within a shot the warped difference stays small even with fast
// camera motion, so this catches cuts between shots of similar brightness that both move.
// The medians only cover the current shot. Or hardly any structure is left in a picture that moves
// everywhere (kCut...).
// None of them counts if the local structure is kept (structure >= kSameStructure): a flash,
// explosion or muzzle fire changes the brightness as much as a cut, but not the picture. Nor if part
// of it is kept, the light changes and the picture hardly moves (kFlash...). A jump (kJumpAnchor) is no cut either,
// and in a steady fast scene (kSteady...) the pair is not even a jump.
// Nor is it a cut if a very fast shot simply goes on (kGoesOnMotion), if the picture has only moved far (kPan), or if the
// camera follows something that both frames show (kFollowed).
class CutDetector {
public:
    // followed: measures FilmCore::Followed, only asked for if the pair would be a cut or a jump otherwise.
    bool Push(const PairStats& s, const std::function<double()>& followed = {});
    bool followed() const { return followed_; }  // the last pair is neither because of that
    bool jump() const { return jump_; }  // the last pair would have been a cut, but is a jump within the shot
    void Reset() { prev_.clear(); prev_warp_.clear(); shot_.clear(); shot_warp_.clear(); shot_motion_.clear(); shot_structure_.clear(); since_jump_ = history; jump_ = false; }

    double warp_ratio = 0.6;  // 0.8 until 19 Dec 2026; IFRNet explains cuts with 0.77-0.80
    double raw_err = 0.12;
    double hist = 0.6;
    double jump_raw = 0.04;
    double jump_factor = 3.0;
    double jump_warp = 0.03;
    double warp_factor = 5.0;
    size_t history = 6;

private:
    bool FastShotGoesOn(const PairStats& s) const;
    bool StillPassing(const PairStats& s) const;
    bool StructureDrops(const PairStats& s) const;
    bool OtherPicture(const PairStats& s) const;
    bool BlurredCut(const PairStats& s) const;

    std::deque<double> prev_;       // raw_err of the previous pairs
    std::deque<double> prev_warp_;  // warp_err of the previous pairs
    std::deque<double> shot_, shot_warp_;  // both with the jumps, for the steady scene
    std::deque<double> shot_motion_;       // the same for motion_p50
    std::deque<double> shot_structure_;    // and for structure
    size_t since_jump_ = 6;                // pairs since the last jump of the shot, at most `history`
    bool jump_ = false, followed_ = false;
};

// Does the picture move very fast? Decides on the soft edges and on the second network. The rule is that of
// filmvfi.realtime.AdaptiveVFI, which also chooses the network resolution by it.
// From the motion_p95 of the pair just analysed (fraction of the image width): on above `up` (low, because the network
// underestimates very fast motion); off below `down` for `hold` pairs in a row, and at a cut. The pair that exceeds `up` counts
// itself (Starts), as it is often the first one after a cut.
// Measured at 0.5 (IFRNet-L): gratings, slow pans and the Hobbit
// tower stay below 0.016, fast scenes have a median of 0.026-0.042.
class FastMotionSwitch {
public:
    explicit FastMotionSwitch(double share = 0.2) : share(share) {}
    // Statistics of the pair just analysed, before Push: true = fast motion begins with it.
    bool Starts(const PairStats& st, bool cut);
    // Returns whether the next pair counts as fast.
    bool Push(const PairStats& st, bool cut);
    bool fast() const { return fast_; }
    void Reset() { fast_ = false; calm_ = 0; }

    double up = 0.025;
    double down = 0.018;
    int hold = 3;
    // Motion only counts as very fast when most of the picture moves: motion_p50 >= share *
    // motion_p95. With a large still foreground in front of racing terrain (Top Gun 1:36:05, wing
    // and missile, ratio about 0.07) that part is no very fast motion; in such a scene
    // the whole picture races (trees, Adar 16:19, about 0.75-0.85).
    // 0: also fast objects in front of a calm picture (their soft edges).
    double share;

private:
    // motion_p95, 0 if most of the picture stands still (see `share`)
    double Motion(const PairStats& st) const { return st.motion_p50 >= share * st.motion_p95 ? st.motion_p95 : 0.0; }
    bool fast_ = false;
    int calm_ = 0;
};

struct Decision {
    double level = 0;     // 0 = show the source frame, 1 = interpolate (times strength)
    double strength = 0;  // effective factor applied to t
    const char* reason = "";  // off, cut, veto, jump, fast, on
    bool cut = false;         // the frames belong to different shots
    bool jump = false;        // abrupt change within a shot
    bool black = false;       // cut to a black picture: the earlier frame once, then already the black one
    bool back = false;        // the cut one pair before was a flash: the picture from before it is back (Interpolator)
    bool veto = false;        // the flow explains almost nothing: no usable motion
    bool very_fast = false;   // very fast motion, whatever the mode (also at the cut that ends it)
    bool blend = false;       // fast, off: film frames by BlendWeight (else strength 0 shows the earlier one)
};

class ShotPolicy {
public:
    ShotPolicy(Mode mode = Mode::Level3, double custom = 0.6, int lookahead = 0, bool fast = false);
    void Reset();
    // Another strength from the next decision on; the state of the shot stays.
    void SetStrength(Mode mode, double custom);

    int lookahead() const { return lookahead_; }
    // Statistics of the next pair (in order); `cut` and `jump` from the cut rule.
    void Push(const PairStats& st, bool cut, bool jump = false);
    // Number of pairs that can be decided now (all of them at the end of the stream).
    // Decisions are numbered from the first pair after the last Reset.
    int64_t Ready(bool final = false);
    const Decision& At(int64_t i) const { return decisions_.at(static_cast<size_t>(i - base_)); }
    // Forgets decisions before pair i.
    void Trim(int64_t i);

private:
    struct Entry {
        PairStats st;
        bool cut, jump;
    };
    Decision Decide(const Entry& e);
    bool FastState(const Entry& e);  // state of the fast rule after this pair

    bool active_ = false;  // not Off
    double strength_ = 0;
    bool fast_ = false;
    bool first_ = true, fast_on_ = false;  // first pair of a shot; fast rule active
    int high_ = 0, calm_ = 0;
    int lookahead_;
    std::deque<Entry> pending_;  // pushed, not yet decided
    std::deque<Decision> decisions_;
    int64_t base_ = 0;     // index of decisions_.front()
    int64_t decided_ = 0;  // number of decisions made
};

}  // namespace filmfi
