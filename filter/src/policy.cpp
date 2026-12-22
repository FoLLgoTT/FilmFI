#include "policy.h"

#include <algorithm>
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
    else if (l == L"low") *m = Mode::Level1;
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

ShotPolicy::ShotPolicy(Mode mode, double custom, int lookahead, bool unsure)
    : active_(mode != Mode::Off), strength_(ModeStrength(mode, custom)), unsure_(unsure), lookahead_(lookahead) {}

void ShotPolicy::Reset() {
    pending_.clear();
    decisions_.clear();
    base_ = decided_ = 0;
}

void ShotPolicy::Push(const PairStats& st, bool cut) { pending_.push_back({st, cut}); }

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

Decision ShotPolicy::Decide(const Entry& e) const {
    Decision d;
    if (!active_) {
        d.reason = "off";
    } else if (e.cut) {
        d.reason = "cut";
    } else if (e.st.warp_ratio > kVetoRatio && e.st.motion_p95 >= kMinMotion) {
        d.reason = "veto";
    } else if (unsure_ && e.st.motion_p50 >= kUnsureMotion && e.st.warp_ratio >= kUnsureRatio) {
        d.reason = "unsure";
        d.nearest = true;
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

bool CutDetector::Push(const PairStats& s) {
    bool cut = (s.warp_ratio > warp_ratio && s.raw_err > raw_err) || s.hist_corr < hist;
    if (!cut && s.warp_ratio > warp_ratio && s.raw_err > jump_raw && !prev_.empty())
        cut = s.raw_err > jump_factor * std::max(Median(prev_), 0.004);
    if (!cut && s.warp_ratio > warp_ratio && s.warp_err > jump_warp && !prev_warp_.empty())
        cut = s.warp_err > warp_factor * std::max(Median(prev_warp_), 0.004);
    prev_.push_back(s.raw_err);
    prev_warp_.push_back(s.warp_err);
    if (prev_.size() > history) prev_.pop_front();
    if (prev_warp_.size() > history) prev_warp_.pop_front();
    return cut;
}

}  // namespace filmfi
