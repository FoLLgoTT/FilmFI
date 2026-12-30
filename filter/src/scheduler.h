// Maps source frames to output frames on a fixed grid of the output rate.
//
// Source frames arrive with their start times t_0, t_1, ... (100 ns units). Output frames lie
// on the grid tau_k = T0 + k / rate, anchored at the first frame after a reset (start of
// playback, seek). Every output frame between two source frames n and n+1 gets the phase
// (tau - t_n) / (t_{n+1} - t_n) in [0, 1): 0 shows frame n, later phases are intermediate
// frames between n and n+1. Source times are often rounded to milliseconds (MKV): an output time
// within about 1 ms of a source frame, before or after, counts as that frame's time (phase 0).
//
// SetCorrection() moves the output times to the display's measured rate (see clock_sync.h). The film time
// an output frame shows follows them, evenly or, where the ratio lets output times fall on film frames
// again and again (24 -> 60: every fifth), in gentle steps: following evenly, the output times would lie
// between the film frames most of the time, and three quarters of the original pictures would be lost
// (24 -> 60 at 0.016 %: 5 % instead of 20 % of the output). So the film time keeps to the grid with the
// film frames and moves on to the next such grid (8.3 ms further at 24 -> 60) at kGlide.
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
    double film_offset = 0;     // film time shown minus output time (100 ns units), see SetCorrection
    bool odd = false;           // every second output frame since the grid began (Spacing::Half)
    double step = -1;           // progress 0..1 of the step to the next grid with the film frames, -1: none under way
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

    // Output rate relative to the nominal one, minus 1 (0.0001: 0.01 % more output frames), from the next output
    // frame on. source_fps: the film's rate, 0 if unknown (the film time then follows evenly).
    // steer: added for a while to move the output times against the refreshes; it does not decide how the film follows.
    // repeating: the output only repeats film frames (mode off at a whole ratio). The film then moves on by a whole
    // step at once: gliding past the times of the film frames, rounded to milliseconds, they would stand unevenly.
    void SetCorrection(double correction, double source_fps, double steer = 0, bool repeating = false);
    double correction() const { return correction_; }
    int64_t next_due() const { return Due(k_, shift_); }  // output time of the next output frame
    // How far the film time of the next output frame is ahead of its output time (100 ns units).
    double film_offset() const { return shift_ - film_shift_; }
    // Step in which the film time moves on, 0: it follows evenly.
    double align_step() const { return align_; }
    // Distance of the grids that hold the same share of film frames (100 ns units), 0 if there are none.
    static double AlignStep(Rational out_rate, double source_fps);
    static constexpr double kGlide = 1.0 / 600;  // mean change of the film's speed while it moves on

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
    int64_t Due(int64_t k, double shift) const;  // output time of frame k
    void Advance();                              // to the next output frame
    void ClearShift();
    double Step() const { return gliding_ ? glide_pos_ : -1; }
    // Output times this close to a source frame show that frame (100 ns units).
    int64_t Snap() const;

    Rational rate_{60, 1};
    bool pass_through_ = false;
    bool have_prev_ = false;
    bool first_out_ = true;
    int64_t prev_t_ = 0;
    int64_t t0_ = 0;
    int64_t k_ = 0;
    // Output frame k_ is due at Grid(k_) - shift_ and shows the film at Grid(k_) - film_shift_.
    double correction_ = 0, align_ = 0;
    double shift_ = 0, film_shift_ = 0;
    bool gliding_ = false, repeating_ = false;
    double glide_from_ = 0, glide_to_ = 0, glide_pos_ = 0;  // glide_pos_: 0..1
    int back_count_ = 0;   // frames in a row on a timeline more than 1 s before prev_t_
    int64_t back_t_ = 0;   // the last of them
};

}  // namespace filmfi
