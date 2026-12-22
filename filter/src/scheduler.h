// Maps source frames to output frames on a fixed grid of the output rate.
//
// Source frames arrive with their start times t_0, t_1, ... (100 ns units). Output frames lie
// on the grid tau_k = T0 + k / rate, anchored at the first frame after a reset (start of
// playback, seek). Every output frame between two source frames n and n+1 gets the phase
// (tau - t_n) / (t_{n+1} - t_n) in [0, 1): 0 shows frame n, later phases are intermediate
// frames between n and n+1. Source times are often rounded to milliseconds (MKV): an output time
// within about 1 ms of a source frame, before or after, counts as that frame's time (phase 0).
#pragma once

#include <cstdint>
#include <vector>

#include "display_rate.h"

namespace filmfi {

struct OutputSlot {
    int64_t start = 0;          // output timestamp
    int64_t stop = 0;
    double phase = 0.0;         // position between the previous and the current source frame
    bool discontinuity = false; // first output after a reset
};

class Scheduler {
public:
    // pass_through: one output per source frame with the source timestamps.
    void Configure(Rational out_rate, bool pass_through);
    void Reset();
    // New rate from the last source frame on (display mode switched during playback): the new grid
    // starts at the next output time of the old one, outputs before it stay as they were.
    void Reanchor(Rational out_rate, bool pass_through);
    Rational rate() const { return rate_; }

    // Next source frame with start time t. Fills the output frames between the previous
    // source frame and this one (they all refer to the pair previous/current). Returns false
    // if the frame is not later than the previous one (up to 1 s back); it must then be
    // dropped. A jump back by more re-anchors the grid like a reset (no output) at the third
    // frame in a row on the new timeline; the first two are dropped, and a single stray frame
    // never re-anchors.
    bool Push(int64_t t, std::vector<OutputSlot>& out);

    // End of stream: output frames from the last source frame up to `end` (its stop time).
    void Finish(int64_t end, std::vector<OutputSlot>& out);

    bool pass_through() const { return pass_through_; }
    int64_t period() const;  // output frame duration in 100 ns units (rounded)

private:
    int64_t Grid(int64_t k) const;
    // Output times this close to a source frame show that frame (100 ns units).
    int64_t Snap() const;

    Rational rate_{60, 1};
    bool pass_through_ = false;
    bool have_prev_ = false;
    bool first_out_ = true;
    int64_t prev_t_ = 0;
    int64_t t0_ = 0;
    int64_t k_ = 0;
    int back_count_ = 0;   // frames in a row on a timeline more than 1 s before prev_t_
    int64_t back_t_ = 0;   // the last of them
};

}  // namespace filmfi
