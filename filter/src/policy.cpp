#include "policy.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cwchar>
#include <cstdlib>
#include <cwctype>
#include <vector>

namespace filmfi {

const char* ModeName(Mode m) {
    switch (m) {
        case Mode::Off: return "off";
        case Mode::Level1: return "1";
        case Mode::Level2: return "2";
        case Mode::Level3: return "3";
        case Mode::Level4: return "4";
        case Mode::Level5: return "5";
        case Mode::Custom: return "custom";
    }
    return "?";
}

bool ParseMode(const std::wstring& s, Mode* m, bool* legacy_medium) {
    std::wstring l(s);
    std::transform(l.begin(), l.end(), l.begin(), [](wchar_t c) { return static_cast<wchar_t>(std::towlower(c)); });
    if (legacy_medium) *legacy_medium = false;
    if (l == L"off") *m = Mode::Off;
    else if (l.size() == 1 && l[0] >= L'1' && l[0] <= L'5') *m = static_cast<Mode>(l[0] - L'0');
    else if (l == L"custom") *m = Mode::Custom;
    else if (l == L"low") *m = Mode::Level2;
    else if (l == L"high") *m = Mode::Level5;
    else if (l == L"medium") {
        *m = Mode::Custom;
        if (legacy_medium) *legacy_medium = true;
    } else return false;
    return true;
}

double ModeStrength(Mode m, double custom) {
    if (m == Mode::Custom) return std::min(kCustomMax, std::max(kLeastStrength, custom));
    if (m >= Mode::Level1 && m <= Mode::Level5) return kLevelStrengths[static_cast<int>(m) - 1];
    return 0.0;
}

std::wstring StrengthLabel(Mode m, double custom, const wchar_t* percent) {
    if (m == Mode::Off) return L"Off";
    const double strength = ModeStrength(m, custom);
    const std::wstring number = std::to_wstring(std::lround(strength * 100)) + percent;
    for (size_t i = 0; i < kStrengthSteps.size(); ++i)
        if (std::fabs(strength - kStrengthSteps[i]) < 1e-4) return std::wstring(kStrengthNames[i]) + L" (" + number + L")";
    return number;
}

void PressStrengthKey(StrengthKey key, Mode* mode, double* custom) {
    if (*mode == Mode::Off) {
        *mode = Mode::Custom;
        return;
    }
    if (*mode != Mode::Custom) *custom = ModeStrength(*mode, *custom);
    *mode = key == StrengthKey::Toggle ? Mode::Off : Mode::Custom;
    if (key == StrengthKey::Toggle) return;
    // To the next choice, also from a value between them.
    constexpr double kSame = 1e-6;
    double to = key == StrengthKey::Up ? kStrengthSteps.back() : kStrengthSteps.front();
    for (const double s : kStrengthSteps)
        if (key == StrengthKey::Up ? s > *custom + kSame : s < *custom - kSame) to = key == StrengthKey::Up ? std::min(to, s) : std::max(to, s);
    *custom = to;
}

bool WholeRatio(double source_fps, double output_fps) {
    if (!(source_fps > 0) || !(output_fps > 0)) return false;
    const double ratio = output_fps / source_fps, n = std::round(ratio);
    return n >= 1 && std::fabs(ratio - n) < 0.005 * n;
}

void FrameRateMeter::Reset() {
    spacings_.clear();
    have_last_ = false;
    fps_ = 0;
    long_sum_ = long_n_ = 0;
}

double FrameRateMeter::exact_fps(double header) const {
    return long_n_ >= kExact ? StandardRate(1e7 * static_cast<double>(long_n_) / static_cast<double>(long_sum_), header) : 0;
}

double StandardRate(double fps, double header) {
    for (const double r : {12000.0 / 1001, 12.0, 12.5, 15000.0 / 1001, 15.0, 20.0, 24000.0 / 1001, 24.0, 25.0,
                           30000.0 / 1001, 30.0, 48000.0 / 1001, 48.0, 50.0, 60000.0 / 1001, 60.0})
        if (std::fabs(fps / r - 1) < 4e-4) return r;
    return header > 0 && std::fabs(fps / header - 1) < 4e-4 ? header : fps;
}

void FrameRateMeter::Push(int64_t start) {
    const int64_t d = start - last_;
    const bool follows = have_last_ && d > 0;
    last_ = start;
    have_last_ = true;
    if (!follows) return;
    spacings_.push_back(d);
    if (spacings_.size() > kWindow) spacings_.pop_front();
    if (spacings_.size() < kWindow) return;
    std::vector<int64_t> v(spacings_.begin(), spacings_.end());
    std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
    const int64_t median = v[v.size() / 2];
    int64_t sum = 0, n = 0;
    for (int64_t s : v)
        if (std::abs(s - median) <= median / 8) {
            sum += s;
            ++n;
        }
    fps_ = 1e7 * static_cast<double>(n) / static_cast<double>(sum);
    if (long_n_ >= static_cast<int64_t>(kWindow) && std::fabs(fps_ * static_cast<double>(long_sum_) / (1e7 * static_cast<double>(long_n_)) - 1) > 0.005)
        long_sum_ = long_n_ = 0;  // the rate has changed within the file
    if (std::abs(d - median) <= median / 8) {
        long_sum_ += d;
        if (++long_n_ >= kMost) {
            long_sum_ /= 2;
            long_n_ /= 2;
        }
    }
}

double BlendWeight(double phase, double step, bool whole) {
    return step > 0 && !whole ? std::min(1.0, std::max(0.0, (phase + 1.25 * step - 1.0) / step)) : 0.0;
}

std::vector<ShareLevel> ShareLevels(double step) {
    if (!(step > 0) || step >= 1) return {{}};
    for (int films = 1; films <= 2; ++films) {
        const double n = std::round(films / step);
        if (n <= films || std::fabs(films / step - n) >= 0.005 * n) continue;
        // The same number between every two film frames.
        const int of = static_cast<int>(n), most = (of - 1) / films;
        std::vector<ShareLevel> levels;
        for (int made = 1; made < most; ++made) levels.push_back({static_cast<double>(made * films) / of, made * films, of});
        levels.push_back({1.0, most * films, of});
        return levels;
    }
    // Without a pattern: at least one between every two film frames, which needs more than twice the rate.
    if (step >= 0.5) return {{}};
    return {{std::max(0.4, step), 0, 0}, {}};
}

ShareLevel PickShare(double share, double step) {
    const std::vector<ShareLevel> levels = ShareLevels(step);
    if (share >= kShareAll || levels.size() < 2) return levels.back();
    return *std::min_element(levels.begin(), levels.end() - 1, [&](const ShareLevel& a, const ShareLevel& b) {
        return std::fabs(a.share - share) < std::fabs(b.share - share);
    });
}

// Number of output frames after which their places between the film frames repeat (24 -> 60: 5 in 2 film frames), 0: none up to 30.
static int PatternLength(double step, int* films) {
    if (!(step > 0)) return 0;
    for (*films = 1; *films <= 12; ++*films) {
        const double n = std::round(*films / step);
        if (n > 30) break;
        if (n > *films && std::fabs(*films / step / n - 1) <= 2e-3) return static_cast<int>(n);
    }
    return 0;
}

double PatternPhase(double phase, double step) {
    int films = 0;
    const int n = PatternLength(step, &films);
    if (!n) return phase;
    const double place = std::round(phase * n);
    return place < n && std::fabs(phase - place / n) < std::min(0.4 / n, 0.025) ? place / n : phase;
}

constexpr double kPi = 3.14159265358979323846;

// The swing phase - a * (sin(2 pi (phase + shift)) - sin(2 pi shift)) takes steps of step - 2 a sin(pi step) cos(2 pi m), m: the middle of
// the step on the sine. None may be below 0, which limits a to `least` / cos(2 pi m) at the smallest m. Up to `least` any place on the
// sine will do. With n places in the pattern the smallest m can be up to 1 / 2n, and a larger accordingly: strength 0 is the largest
// possible a. Where the strength asks for more than `least`, the sine shifts evenly with it, with the largest a for the shift. While the output frames drift away from the pattern,
// their own m limits a.
static double PlaceSwing(double phase, double step, double strength) {
    int films = 0;
    const int n = PatternLength(step, &films);
    if (n) step = static_cast<double>(films) / n;
    const double least = step / (2.0 * std::sin(kPi * step)), gap = n ? 1.0 / n : 0.0;
    double a = (1.0 - strength) * least / std::cos(kPi * gap), shift = 0;
    if (a > least) {
        phase = PatternPhase(phase, step);
        // With an odd number of film frames in the pattern the middles lie at 1 / 2n without a shift.
        if (films % 2 == 0) {
            shift = -0.5 * gap * (1.0 - strength / (1.0 - std::cos(kPi * gap)));
            a = least / std::cos(2.0 * kPi * shift);
        }
        double m = phase + 0.5 * step + shift;
        m -= gap * std::round(m / gap);
        a = std::min(a, least / std::cos(2.0 * kPi * m));
    }
    return std::min(1.0, phase - a * (std::sin(2.0 * kPi * (phase + shift)) - std::sin(2.0 * kPi * shift)));
}

double PlaceFrame(Spacing spacing, double phase, double step, double strength, bool odd) {
    if (strength <= 0) return 0.0;
    if (spacing == Spacing::Steps || !(step > 0) || step > 0.5) return phase * strength;
    return spacing == Spacing::Half ? (odd ? phase - (1.0 - strength) * step : phase) : PlaceSwing(phase, step, strength);
}

double NearestPhase(double phase, double step) {
    int films = 0;
    const int n = PatternLength(step, &films);
    return n ? std::clamp(std::round(phase * n) / n, 0.0, 1.0) : phase;
}

double SharedStrength(double strength, double share, double step) {
    int films = 0;
    const int n = PatternLength(step, &films), places = n ? n : 100;
    constexpr int kSteps = 100;
    std::array<int, kSteps + 1> made{};  // at each strength, of `places`
    for (int s = 0; s <= kSteps; ++s)
        for (int i = 0; i < places; ++i) {
            const double x = PlaceFrame(Spacing::Swing, static_cast<double>(i) / places, step, std::max(kLeastStrength, static_cast<double>(s) / kSteps), false);
            made[s] += std::fabs(x - std::round(x)) > kSwingNear;
        }
    // If no strength has so few: the ones with the fewest.
    const int most = std::max(static_cast<int>(share * places + 0.5), *std::min_element(made.begin(), made.end()));
    int high = kSteps;
    while (made[high] > most) --high;
    int low = high;
    while (low > 0 && made[low - 1] <= most) --low;
    return std::clamp(strength, std::max(kLeastStrength, static_cast<double>(low) / kSteps), static_cast<double>(high) / kSteps);
}

static bool SameRatio(double a, double b) { return std::fabs(a - b) < 0.005 * b; }

double RatioShares::Get(double step) const {
    for (const Entry& e : entries_)
        if (step > 0 && SameRatio(e.ratio, 1 / step)) return e.share;
    return kShareDefault;
}

void RatioShares::Set(double step, double share) {
    if (!(step > 0) || !(share > 0) || share > 1) return;
    entries_.erase(std::remove_if(entries_.begin(), entries_.end(), [&](const Entry& e) { return SameRatio(e.ratio, 1 / step); }), entries_.end());
    entries_.push_back({1 / step, share});
    if (entries_.size() > kMost) entries_.erase(entries_.begin());
}

std::wstring RatioShares::Text() const {
    std::wstring text;
    for (const Entry& e : entries_) {
        wchar_t buf[48];
        swprintf(buf, 48, L"%ls%.5g=%.4g", text.empty() ? L"" : L";", e.ratio, e.share);
        text += buf;
    }
    return text;
}

RatioShares RatioShares::Parse(const std::wstring& text) {
    RatioShares r;
    for (size_t at = 0; at < text.size();) {
        const size_t end = std::min(text.find(L';', at), text.size());
        double ratio = 0, share = 0;
        if (swscanf_s(text.substr(at, end - at).c_str(), L"%lf=%lf", &ratio, &share) == 2 && ratio > 0) r.Set(1 / ratio, share);
        at = end + 1;
    }
    return r;
}

double SharedTime(double phase, const ShareLevel& level) {
    // Phases of a repeating pattern are multiples of 1 / of, give or take the rounding of the film's times.
    const bool repeats = level.of > 0;
    const int place = repeats ? static_cast<int>(std::floor(phase * level.of + 0.5)) : 0, film = level.of - level.made;
    if (repeats && place >= level.of) return 1.0;
    // Without a pattern the made frames take the last part of the time. With the margin for the rounded times none is
    // missed where one lies exactly at the start (25 -> 60, every fifth film frame).
    constexpr double kMargin = 0.025;
    const double hold = 1.0 - level.share;
    if (repeats ? place < film : phase < hold - kMargin) return 0.0;
    if (!repeats || level.made <= film) return 0.5;
    // More of them than film frames: each place as long as a film frame if that fits, else one after the other.
    const int places = level.made % film ? level.made : level.made / film;
    const int each = level.made / places;
    return static_cast<double>((place - film) / each + 1) / (places + 1);
}

ShotPolicy::ShotPolicy(Mode mode, double custom, int lookahead, bool fast)
    : active_(mode != Mode::Off), strength_(ModeStrength(mode, custom)), fast_(fast), lookahead_(lookahead) {}

void ShotPolicy::SetStrength(Mode mode, double custom) {
    active_ = mode != Mode::Off;
    strength_ = ModeStrength(mode, custom);
}

void ShotPolicy::Reset() {
    pending_.clear();
    decisions_.clear();
    base_ = decided_ = 0;
    first_ = true;
    fast_on_ = false;
    high_ = calm_ = 0;
}

void ShotPolicy::Push(const PairStats& st, bool cut, bool jump) { pending_.push_back({st, cut, jump}); }

int64_t ShotPolicy::Ready(bool final) {
    const size_t keep = final ? 0 : static_cast<size_t>(std::max(0, lookahead_));
    while (pending_.size() > keep) {
        decisions_.push_back(Decide(pending_.front()));
        pending_.pop_front();
        ++decided_;
    }
    return decided_;
}

void ShotPolicy::Trim(int64_t i) {
    while (base_ < i && !decisions_.empty()) {
        decisions_.pop_front();
        ++base_;
    }
}

bool ShotPolicy::FastState(const Entry& e) {
    if (e.cut) {
        first_ = true;
        fast_on_ = false;
        high_ = calm_ = 0;
        return false;
    }
    if (e.jump) return fast_on_;  // its motion means nothing
    if (fast_on_) {
        calm_ = e.st.motion_p50 < kFastOff ? calm_ + 1 : 0;
        if (calm_ >= kFastHold) {
            fast_on_ = false;
            high_ = 0;
        }
    } else {
        high_ = e.st.motion_p50 >= kFastMid ? high_ + 1 : 0;
        if (high_ >= 2 || (first_ && e.st.motion_p50 >= kFastOn)) {
            fast_on_ = true;
            calm_ = 0;
        }
    }
    first_ = false;
    return fast_on_;
}

Decision ShotPolicy::Decide(const Entry& e) {
    const bool before = fast_on_, fast = FastState(e);
    Decision d;
    d.very_fast = fast || (e.cut && before);
    if (e.cut) {
        d.reason = "cut";
        d.cut = true;
        d.black = e.st.black_b >= kBlackShare;
    } else if (!active_) {
        d.reason = "off";
        d.blend = true;
    } else if (e.jump) {
        d.reason = "jump";
        d.jump = true;
    } else if (e.st.warp_ratio > kVetoRatio && e.st.motion_p95 >= kMinMotion && e.st.structure >= 0 && !SamePicture(e.st) && !e.st.followed &&
               !(e.st.structure >= kMovingStructure && e.st.motion_p50 >= kMovingMotion)) {
        d.reason = "veto";
        d.veto = true;
    } else if (fast_ && fast) {
        d.reason = "fast";
        d.blend = true;
    } else {
        d.level = 1.0;
        d.strength = strength_;
        d.reason = "on";
    }
    return d;
}

static double Median(const std::deque<double>& d) {
    std::vector<double> v(d.begin(), d.end());
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

bool FastMotionSwitch::Starts(const PairStats& st, bool cut) {
    if (fast_ || cut || !(Motion(st) > up)) return false;
    fast_ = true;
    calm_ = 0;
    return true;
}

bool FastMotionSwitch::Push(const PairStats& st, bool cut) {
    const double m = Motion(st);
    if (cut) {
        fast_ = false;
        calm_ = 0;
    } else if (!fast_) {
        if (m > up) {
            fast_ = true;
            calm_ = 0;
        }
    } else {
        calm_ = m < down ? calm_ + 1 : 0;
        if (calm_ >= hold) {
            fast_ = false;
            calm_ = 0;
        }
    }
    return fast_;
}

bool SamePicture(const PairStats& s) {
    if (s.structure >= kSameStructure) return true;
    return s.hist_corr < kFlashHist && s.motion_p50 < kFlashMotion &&
           s.structure >= (s.warp_ratio > kVetoRatio ? kFlashStructureVeto : kFlashStructure);
}

bool CutDetector::FastShotGoesOn(const PairStats& s) const {
    if (since_jump_ < history) return false;
    if (shot_motion_.size() < kSteadyPairs || *std::min_element(shot_motion_.begin(), shot_motion_.end()) < kGoesOnMotion) return false;
    return s.motion_p50 >= kSteadyMotion && s.hist_corr >= kSteadyHist &&
           s.raw_err < kSteadyFactor * std::max(Median(shot_), shot_.back()) &&
           s.warp_err < kSteadyFactor * std::max(Median(shot_warp_), shot_warp_.back());
}

bool CutDetector::StillPassing(const PairStats& s) const {
    return since_jump_ > 0 && !shot_.empty() && s.hist_corr >= kSteadyHist && s.structure >= kJumpStructure &&
           s.raw_err < kPassingFactor * shot_.back() && s.warp_err < kPassingFactor * shot_warp_.back();
}

bool CutDetector::StructureDrops(const PairStats& s) const {
    return shot_structure_.size() >= kSteadyPairs && s.structure >= 0 && s.structure < kDropStructure && s.warp_ratio > kDropRatio &&
           s.motion_p50 >= kDropMotion && Median(shot_structure_) >= kDropFrom &&
           s.warp_err > kDropFactor * std::max(Median(shot_warp_), 0.004);
}

bool CutDetector::OtherPicture(const PairStats& s) const {
    return !shot_warp_.empty() && s.structure >= 0 && s.anchor >= 0 && s.anchor < kOtherAnchor && s.hist_corr < kOtherHist && s.warp_ratio > kOtherRatio &&
           s.warp_err > kDropFactor * Median(shot_warp_);
}

bool CutDetector::BlurredCut(const PairStats& s) const {
    return !shot_warp_.empty() && s.structure >= 0 && s.structure < kBlurredStructure && s.anchor >= 0 && s.anchor < kOtherAnchor &&
           s.warp_ratio > kBlurredRatio && s.motion_p50 >= kCutMotion && s.warp_err > kDropFactor * std::max(shot_warp_.back(), 0.004) &&
           s.warp_err > kSteadyFactor * Median(shot_warp_);
}

bool CutDetector::Push(const PairStats& s, const std::function<double()>& followed) {
    bool cut = (s.warp_ratio > warp_ratio && s.raw_err > raw_err) || s.hist_corr < hist;
    if (!cut && s.warp_ratio > warp_ratio && s.raw_err > jump_raw && !prev_.empty())
        cut = s.raw_err > jump_factor * std::max(Median(prev_), 0.004);
    if (!cut && s.warp_ratio > warp_ratio && s.warp_err > jump_warp && !prev_warp_.empty())
        cut = s.warp_err > warp_factor * std::max(Median(prev_warp_), 0.004);
    if (s.structure >= 0 && s.structure < kCutStructure && s.warp_ratio > kCutRatio && s.motion_p50 >= kCutMotion) cut = true;
    if (StructureDrops(s) || OtherPicture(s) || BlurredCut(s)) cut = true;
    if (SamePicture(s)) cut = false;
    jump_ = cut && s.anchor >= (s.structure >= kJumpStructure ? kJumpAnchorKept : kJumpAnchor);
    if (jump_ && shot_.size() >= kSteadyPairs && s.motion_p50 >= kSteadyMotion && s.hist_corr >= kSteadyHist &&
        s.raw_err < kSteadyFactor * Median(shot_) && s.warp_err < kSteadyFactor * Median(shot_warp_))
        cut = jump_ = false;
    if (jump_ && StillPassing(s)) cut = jump_ = false;
    if (cut && !jump_ && FastShotGoesOn(s)) cut = false;
    if (s.pan >= kPan) cut = jump_ = false;
    followed_ = cut && followed && s.hist_corr >= kFollowedHist && s.motion_p50 >= kFollowedMotion && followed() >= kFollowed;
    if (followed_) cut = jump_ = false;
    if (cut && !jump_) {
        shot_.clear();
        shot_warp_.clear();
        shot_motion_.clear();
        shot_structure_.clear();
        since_jump_ = history;
    } else {
        since_jump_ = jump_ ? 0 : std::min(since_jump_ + 1, history);
        shot_motion_.push_back(s.motion_p50);
        if (shot_motion_.size() > kSteadyPairs) shot_motion_.pop_front();
        shot_.push_back(s.raw_err);
        shot_warp_.push_back(s.warp_err);
        shot_structure_.push_back(s.structure);
        if (shot_structure_.size() > history) shot_structure_.pop_front();
        if (shot_.size() > history) shot_.pop_front();
        if (shot_warp_.size() > history) shot_warp_.pop_front();
    }
    if (cut) {  // the pairs before belong to another shot, or say nothing about the ones after the jump
        prev_.clear();
        prev_warp_.clear();
        return !jump_;
    }
    prev_.push_back(s.raw_err);
    prev_warp_.push_back(s.warp_err);
    if (prev_.size() > history) prev_.pop_front();
    if (prev_warp_.size() > history) prev_warp_.pop_front();
    return false;
}

}  // namespace filmfi
