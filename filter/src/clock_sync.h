// Keeps the output frames in step with the display.
//
// Windows gives the refresh rate as a nominal value, and the player's clock is usually the sound device.
// Both quartzes are off by some 0.01 %: at 60 Hz the output frames then miss a refresh about every two
// minutes, and one picture stays twice as long (measured 26 Dec 2026: every 105 s, 4 in 8 minutes).
//
// ClockFit fits the display's refreshes over the player's clock; DisplayClock takes the samples (one
// refresh and the clock at that moment). The scheduler then spaces the output frames by the measured
// rate instead of the nominal one (Scheduler::SetCorrection).
#pragma once

#include <windows.h>
#include <dxgi.h>
#include <strmif.h>
#include <wrl/client.h>

#include <deque>
#include <mutex>
#include <string>

namespace filmfi {

class ClockFit {
public:
    // A refresh at `qpc` (seconds of the performance counter), the player's clock (seconds) at that moment.
    // False if the sample does not fit; several of those in a row start the fit again. After a smaller step of the
    // clock only the samples from there on are kept.
    bool Add(double qpc, double clock, double nominal_hz);
    void Reset();
    // The rate is usable: within some 0.001 % from about 30 s on.
    bool Valid() const { return span() >= kMinSpan && samples_.size() >= 60; }
    double span() const { return samples_.empty() ? 0 : samples_.back().clock - samples_.front().clock; }
    double rate() const { return rate_; }                          // refreshes per second of the player's clock
    double Refresh(double clock) const { return Refresh(clock, rate_); }  // position on the refreshes
    double Refresh(double clock, double rate) const { return mean_n_ + rate * (clock - mean_c_); }  // at a known rate
    size_t samples() const { return samples_.size(); }
    // The last sample is so far off the fit that the clock may just have stepped: the rate is not to be used now.
    bool Unsure() const;

    static constexpr double kMinSpan = 30, kWindow = 120;  // seconds

private:
    struct Sample {
        double qpc, clock;
        double n;  // refreshes since the start of the fit
    };
    void Fit();
    size_t Step() const;  // first sample after a step of the clock, 0: none
    std::deque<Sample> samples_;
    double last_n_ = 0;
    double hz_ = 0;  // nominal
    double rate_ = 0, mean_c_ = 0, mean_n_ = 0;
    int misses_ = 0;
};

class DisplayClock {
public:
    struct Result {
        double correction;  // display's refresh rate, seen from the player's clock, relative to the nominal one, minus 1
        double steer;       // to add for now: moves output frames to the middle between two refreshes, where late or
                            // early delivery matters least
        double phase;       // where between two refreshes they are due now, 0..1; -1: not measured yet (steer is 0)
    };
    // For output frames due at `due` (player's clock, seconds). False if the rate is unknown.
    bool Measure(double nominal_hz, double due, Result* r);

    // The deviation belongs to the devices and hardly changes, so it is stored per display, refresh rate and
    // sound device (HKCU\Software\FilmFI\DisplayClock) and used from the start of the next film on; only the
    // phase has to be measured then, which takes some 3 s.
    // At a start of the playback, while no sampling thread runs.
    void Start(IReferenceClock* clock);
    // The clock may go on with a small step (after a pause or a seek), which would pass for another rate: the fit starts
    // again. The known correction stays. Any thread.
    void Restart();
    // Sampling thread: the monitor showing the video.
    void SetDisplay(HMONITOR monitor, double nominal_hz);
    // Sampling thread: waits for the next refresh of the monitor (at most one refresh) and takes a sample.
    void Sample(IReferenceClock* clock);

    // The parts without devices, for the tests as well.
    void SetKnown(double nominal_hz, double correction);  // a stored value
    // true: there is a new value to store. restarts: restarts() before the clock was read; a sample from before a
    // restart is dropped.
    bool AddSample(double qpc, double clock, unsigned restarts);
    bool AddSample(double qpc, double clock) { return AddSample(qpc, clock, restarts()); }
    unsigned restarts();
    double known() const { return known_; }

    static constexpr double kMaxCorrection = 0.002;   // more is no quartz, but a wrong rate or monitor
    static constexpr double kPhaseSeconds = 20, kMaxPhaseCorrection = 0.0002;
    static constexpr double kGoodSpan = 60;           // seconds; from here on a measurement replaces a stored value
    static constexpr double kOtherDevice = 40e-6;     // from ClockFit::kMinSpan on if it is that far off
    static constexpr size_t kPhaseSamples = 12;

private:
    std::mutex mu_;
    ClockFit fit_;             // under mu_
    unsigned restarts_ = 0;    // under mu_
    double hz_ = 0;            // under mu_; nominal
    bool has_known_ = false;   // under mu_
    double known_ = 0;         // under mu_; Result::correction
    double known_span_ = 0;    // under mu_; seconds it was measured over, at most kGoodSpan
    // Sampling thread
    HMONITOR monitor_ = nullptr;
    std::wstring clock_name_, key_;
    ULONGLONG retry_ = 0, stored_ = 0;
    Microsoft::WRL::ComPtr<IDXGIOutput> output_;
};

}  // namespace filmfi
