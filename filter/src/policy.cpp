#include "policy.h"

#include <algorithm>
#include <cmath>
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
    if (m == Mode::Custom) return std::min(kCustomMax, std::max(kCustomMin, custom));
    if (m >= Mode::Level1 && m <= Mode::Level5) return kLevelStrengths[static_cast<int>(m) - 1];
    return 0.0;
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

ShotPolicy::ShotPolicy(Mode mode, double custom, int lookahead, bool fast)
    : active_(mode != Mode::Off), strength_(ModeStrength(mode, custom)), fast_(fast), lookahead_(lookahead) {}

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
    const bool fast = FastState(e);
    Decision d;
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
    } else if (e.st.warp_ratio > kVetoRatio && e.st.motion_p95 >= kMinMotion && e.st.structure >= 0 && !SamePicture(e.st) &&
               !(e.st.structure >= kMovingStructure && e.st.motion_p50 >= kMovingMotion)) {
        d.reason = "veto";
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

bool ResolutionSwitch::Retry(const PairStats& st, bool cut) {
    if (fast_ || cut || !(Motion(st) > up)) return false;
    fast_ = true;
    calm_ = 0;
    return true;
}

bool ResolutionSwitch::Push(const PairStats& st, bool cut) {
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

bool CutDetector::Push(const PairStats& s) {
    bool cut = (s.warp_ratio > warp_ratio && s.raw_err > raw_err) || s.hist_corr < hist;
    if (!cut && s.warp_ratio > warp_ratio && s.raw_err > jump_raw && !prev_.empty())
        cut = s.raw_err > jump_factor * std::max(Median(prev_), 0.004);
    if (!cut && s.warp_ratio > warp_ratio && s.warp_err > jump_warp && !prev_warp_.empty())
        cut = s.warp_err > warp_factor * std::max(Median(prev_warp_), 0.004);
    if (s.structure >= 0 && s.structure < kCutStructure && s.warp_ratio > kCutRatio && s.motion_p50 >= kCutMotion) cut = true;
    if (SamePicture(s)) cut = false;
    jump_ = cut && s.anchor >= (s.structure >= kJumpStructure ? kJumpAnchorKept : kJumpAnchor);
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
