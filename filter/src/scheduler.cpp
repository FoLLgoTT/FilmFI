#include "scheduler.h"

#include <intrin.h>

#include <algorithm>

namespace filmfi {

namespace {
constexpr int64_t kUnitsPerSecond = 10'000'000;
// A gap longer than this between two source frames re-anchors the output grid instead of
// filling it with repeats (broken timestamps, long stills are still shown at the new frame).
constexpr int64_t kMaxGap = 10 * kUnitsPerSecond;
// A jump back by more than this without a new segment (timestamps restarted, e.g. a transport
// stream discontinuity) re-anchors the grid once kBackConfirm frames in a row continue the new
// timeline; before, every frame was dropped until the times passed the old value, a frozen
// picture (review 21 Dec 2026). A single bad timestamp is only dropped: re-anchoring on it made
// the next good frame fill seconds of output (second review, 21 Dec 2026).
constexpr int64_t kMaxBackJump = kUnitsPerSecond;
constexpr int kBackConfirm = 3;
// Source times rounded to milliseconds are off by up to 0.5 ms, and so is the grid's anchor.
// Without the tolerance an output due on frame n fell just before it, at phase 0.99 of the pair
// before, and showed frame n - 1 + strength instead of n (fourth review, 22 Dec 2026).
constexpr int64_t kSnap = 11'000;
}  // namespace

void Scheduler::Configure(Rational out_rate, bool pass_through) {
    if (out_rate.valid()) rate_ = out_rate.reduced();
    pass_through_ = pass_through;
}

void Scheduler::Reset() {
    have_prev_ = false;
    back_count_ = 0;
    first_out_ = true;
    k_ = 0;
}

void Scheduler::Reanchor(Rational out_rate, bool pass_through) {
    // Next slot of the old grid (>= prev_t_ - Snap()): starting there keeps a full period to the last output.
    // From pass-through there is no grid; the last frame itself is not output yet and starts it.
    const int64_t next = have_prev_ && !pass_through_ ? Grid(k_) : prev_t_;
    Configure(out_rate, pass_through);
    if (!have_prev_) return;
    t0_ = next;
    k_ = 0;
}

int64_t Scheduler::Grid(int64_t k) const {
    // Exact integer grid without drift over hours. k * 1e7 * den in 128 bits: with a denominator
    // of 10^6 (some drivers report rates so) a 64-bit product overflowed after about 4 hours at
    // 60 fps (review 21 Dec 2026). k >= 0 (it only counts up from a reset).
    uint64_t hi = 0;
    const uint64_t lo = _umul128(static_cast<uint64_t>(k), static_cast<uint64_t>(kUnitsPerSecond) * rate_.den, &hi);
    uint64_t rem = 0;
    return t0_ + static_cast<int64_t>(_udiv128(hi, lo, rate_.num, &rem));
}

int64_t Scheduler::Snap() const { return std::min<int64_t>(kSnap, period() / 4); }

int64_t Scheduler::period() const { return kUnitsPerSecond * rate_.den / rate_.num; }

bool Scheduler::Push(int64_t t, std::vector<OutputSlot>& out) {
    if (!have_prev_) {
        have_prev_ = true;
        prev_t_ = t;
        t0_ = t;
        k_ = 0;
        return true;
    }
    if (t <= prev_t_) {
        if (prev_t_ - t <= kMaxBackJump) return false;
        // Candidate new timeline: counts frames that continue it (increasing, no long gap).
        if (back_count_ > 0 && t > back_t_ && t - back_t_ <= kMaxGap) {
            ++back_count_;
        } else {
            back_count_ = 1;
        }
        back_t_ = t;
        if (back_count_ < kBackConfirm) return false;
        back_count_ = 0;
        t0_ = t;
        k_ = 0;
        prev_t_ = t;
        first_out_ = true;  // the next output starts a new timeline
        return true;
    }
    back_count_ = 0;  // back on the old timeline: the earlier frames were bad timestamps

    if (pass_through_) {
        out.push_back({prev_t_, t, 0.0, first_out_});
        first_out_ = false;
        prev_t_ = t;
        return true;
    }
    if (t - prev_t_ > kMaxGap) {
        // Show the previous frame once, then restart the grid at the new frame.
        out.push_back({Grid(k_), Grid(k_ + 1), 0.0, first_out_});
        first_out_ = false;
        t0_ = t;
        k_ = 0;
        prev_t_ = t;
        return true;
    }
    const int64_t snap = Snap();
    for (int64_t tau = Grid(k_); tau < t - snap; tau = Grid(++k_)) {
        const double phase = tau <= prev_t_ + snap ? 0.0 : static_cast<double>(tau - prev_t_) / static_cast<double>(t - prev_t_);
        out.push_back({tau, Grid(k_ + 1), phase, first_out_});
        first_out_ = false;
    }
    prev_t_ = t;
    return true;
}

void Scheduler::Finish(int64_t end, std::vector<OutputSlot>& out) {
    if (!have_prev_) return;
    if (end <= prev_t_) end = prev_t_ + 1;
    if (pass_through_) {
        out.push_back({prev_t_, end, 0.0, first_out_});
    } else {
        for (int64_t tau = Grid(k_); tau < end; tau = Grid(++k_)) {
            out.push_back({tau, Grid(k_ + 1), 0.0, first_out_});
            first_out_ = false;
        }
    }
    first_out_ = false;
    have_prev_ = false;
}

}  // namespace filmfi
