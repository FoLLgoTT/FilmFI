// Unit tests for the scheduler and rate helpers (no DirectShow needed).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#include "../src/clock_sync.h"
#include "../src/display_rate.h"
#include "../src/scheduler.h"

using namespace filmfi;

static int failures = 0;
#define EXPECT(cond, ...)                                  \
    do {                                                   \
        if (!(cond)) {                                     \
            ++failures;                                    \
            printf("FAIL %s:%d: %s  ", __FILE__, __LINE__, #cond); \
            printf(__VA_ARGS__);                           \
            printf("\n");                                  \
        }                                                  \
    } while (0)

static std::vector<OutputSlot> Run(Rational src, Rational out, int frames, bool pass = false, int64_t offset = 0) {
    Scheduler s;
    s.Configure(out, pass);
    s.Reset();
    std::vector<OutputSlot> slots;
    for (int n = 0; n < frames; ++n) s.Push(offset + n * 10'000'000LL * src.den / src.num, slots);
    s.Finish(offset + frames * 10'000'000LL * src.den / src.num, slots);
    return slots;
}

int main() {
    // 23.976 -> 59.94: exactly 2.5 output frames per source frame, phases 0, .4, .8, .2, .6
    {
        auto slots = Run({24000, 1001}, {60000, 1001}, 240);
        EXPECT(slots.size() == 600, "got %zu", slots.size());
        const double expected[5] = {0.0, 0.4, 0.8, 0.2, 0.6};
        for (int i = 0; i < 20; ++i)
            EXPECT(std::fabs(slots[i].phase - expected[i % 5]) < 1e-5, "slot %d phase %f", i, slots[i].phase);
        for (size_t i = 0; i < slots.size(); ++i) EXPECT(slots[i].odd == (i % 2 == 1), "slot %zu odd %d", i, slots[i].odd);
        EXPECT(slots[0].discontinuity && !slots[1].discontinuity, "discontinuity flags");
        for (size_t i = 1; i < slots.size(); ++i) {
            const int64_t d = slots[i].start - slots[i - 1].start;
            EXPECT(d == 166833 || d == 166834, "spacing %lld at %zu", static_cast<long long>(d), i);
            EXPECT(slots[i - 1].stop == slots[i].start, "stop/start mismatch at %zu", i);
        }
    }
    // 24.000 -> 59.94: phase drifts slowly; count matches duration, no gaps
    {
        auto slots = Run({24, 1}, {60000, 1001}, 24 * 60);
        const double expected = 60.0 * 60000.0 / 1001.0;
        EXPECT(std::fabs(slots.size() - expected) <= 1.0, "count %zu vs %.1f", slots.size(), expected);
        for (auto& s : slots) EXPECT(s.phase >= 0.0 && s.phase < 1.0, "phase %f", s.phase);
    }
    // 24 -> 60 with an offset start time (after a seek)
    {
        auto slots = Run({24, 1}, {60, 1}, 48, false, 123'456'789);
        EXPECT(slots.size() == 120, "got %zu", slots.size());
        EXPECT(slots[0].start == 123'456'789, "first output at the first source frame");
    }
    // Pass-through: one output per source frame with source times
    {
        auto slots = Run({24000, 1001}, {24000, 1001}, 10, true);
        EXPECT(slots.size() == 10, "got %zu", slots.size());
        EXPECT(slots[3].start == 3 * 10'000'000LL * 1001 / 24000, "source time kept");
    }
    // Non-increasing timestamps are rejected
    {
        Scheduler s;
        s.Configure({60, 1}, false);
        std::vector<OutputSlot> o;
        s.Push(0, o);
        EXPECT(!s.Push(0, o), "duplicate time must be rejected");
        EXPECT(s.Push(416667, o), "next frame accepted");
        // timestamps restart (jump back by more than 1 s): re-anchored instead of dropping
        o.clear();
        EXPECT(s.Push(50'000'000, o), "frame at 5 s");
        o.clear();
        // a single stray timestamp 4 s back is dropped and changes nothing
        EXPECT(!s.Push(10'000'000, o), "stray frame dropped");
        EXPECT(s.Push(50'416'667, o), "old timeline continues");
        EXPECT(o.size() >= 1 && o.size() <= 3 && !o[0].discontinuity, "no fill after a stray frame: %zu", o.size());
        o.clear();
        EXPECT(!s.Push(1'000'000, o), "jump back, first frame");
        EXPECT(!s.Push(1'416'667, o), "jump back, second frame");
        EXPECT(s.Push(1'833'333, o), "third frame re-anchors");
        EXPECT(o.empty(), "no output for the re-anchoring frame");
        EXPECT(s.Push(2'250'000, o), "next frame after the jump");
        EXPECT(!o.empty() && o[0].start == 1'833'333 && o[0].discontinuity, "grid restarts at the new frame");
    }
    // Long playback with a driver rate of unreduced or large terms: no overflow (review 21 Dec 2026)
    {
        for (Rational out : {Rational{148500000, 2475000}, Rational{59940059, 1000000}}) {
            Scheduler s;
            s.Configure(out, false);
            std::vector<OutputSlot> o;
            const int frames = 24 * 3600 * 6;  // 6 hours at 24 fps
            int64_t last = -1, count = 0;
            bool ok = true;
            for (int n = 0; n <= frames; ++n) {
                o.clear();
                s.Push(n * 10'000'000LL / 24, o);
                for (auto& x : o) {
                    if (x.start <= last || x.phase < 0 || x.phase >= 1) ok = false;
                    last = x.start;
                    ++count;
                }
            }
            const double expect = 6 * 3600 * out.value();
            EXPECT(ok, "%u/%u: outputs not increasing", out.num, out.den);
            EXPECT(std::fabs(count - expect) <= 2, "%u/%u: %lld outputs vs %.0f", out.num, out.den, static_cast<long long>(count), expect);
        }
        Rational r = Rational{148500000, 2475000}.reduced();
        EXPECT(r.num == 60 && r.den == 1, "reduced %u/%u", r.num, r.den);
    }
    // Source times rounded to milliseconds: an output due on a source frame shows it exactly, none
    // falls just before it (fourth review). Every start frame of a cycle, so that the grid's anchor
    // is rounded as well.
    {
        const struct { Rational src, out; int every; } cases[] = {
            {{24000, 1001}, {48000, 1001}, 2}, {{24000, 1001}, {60000, 1001}, 5}, {{24, 1}, {60, 1}, 5},
            {{24000, 1001}, {120000, 1001}, 5}, {{30000, 1001}, {60000, 1001}, 2}};
        for (const auto& c : cases) {
            const auto ms = [&](int64_t n) { return (n * 1000 * c.src.den + c.src.num / 2) / c.src.num * 10'000; };
            for (int first = 0; first < 60; ++first) {
                Scheduler s;
                s.Configure(c.out, false);
                std::vector<OutputSlot> o;
                for (int n = 0; n < 24 * 60; ++n) s.Push(ms(first + n), o);
                size_t wrong = 0;
                for (size_t i = 0; i < o.size(); ++i) {
                    if ((i % c.every == 0) != (o[i].phase == 0.0) || o[i].phase > 0.97) ++wrong;
                    if (i && o[i].start != o[i - 1].stop) ++wrong;
                }
                EXPECT(wrong == 0, "%u/%u -> %u/%u from frame %d: %zu of %zu slots", c.src.num, c.src.den, c.out.num, c.out.den, first, wrong, o.size());
            }
        }
    }
    // Rate changes during playback: outputs increase, at least the shorter period apart between
    // two grids; from and to pass-through no source frame is lost or doubled (third review)
    {
        Scheduler s;
        s.Configure({60000, 1001}, false);
        std::vector<OutputSlot> o;
        const int64_t src = 10'000'000LL / 24;
        int64_t last = -1;
        for (int n = 0; n < 400; ++n) {
            o.clear();
            s.Push(n * src, o);
            for (auto& x : o) {
                EXPECT(x.start > last, "rate change, frame %d: %lld after %lld", n, static_cast<long long>(x.start), static_cast<long long>(last));
                if (last >= 0 && n != 102 && n != 301 && !s.pass_through())  // there the old spacing
                    EXPECT(x.start - last >= s.period() - 1, "rate change, frame %d: only %lld apart", n, static_cast<long long>(x.start - last));
                EXPECT(x.start - last <= src + 1 || last < 0, "rate change, frame %d: gap %lld", n, static_cast<long long>(x.start - last));
                EXPECT(x.phase >= 0 && x.phase < 1, "phase %f", x.phase);
                last = x.start;
            }
            if (s.pass_through()) EXPECT(o.size() == 1 && o[0].start == (n - 1) * src, "pass-through frame %d", n);
            if (n == 101) {
                const int64_t before = last, old = s.period();
                s.Reanchor({50, 1}, false);
                o.clear();
                Scheduler t = s;
                t.Push((n + 1) * src, o);
                EXPECT(!o.empty() && std::llabs(o[0].start - before - old) <= 1, "old period kept at the change");
            }
            if (n == 200) s.Reanchor({24, 1}, true);
            if (n == 300) s.Reanchor({60, 1}, false);
        }
    }
    // Output times at the display's measured rate (26 Dec 2026): even spacing, as many frames as the display has
    // refreshes, and the film frames that fall on the grid are kept where the ratio has any.
    {
        const struct { Rational src, out; double correction, originals; } cases[] = {
            {{24, 1}, {60, 1}, 1.6e-4, 0.185}, {{24, 1}, {60, 1}, -1.6e-4, 0.185}, {{24000, 1001}, {60, 1}, 1.6e-4, 0.045},
            {{24000, 1001}, {48000, 1001}, 1.6e-4, 0.45}, {{25, 1}, {60, 1}, 1.6e-4, 0.07}, {{24, 1}, {60, 1}, 0, 0.1999},
            {{24, 1}, {60, 1}, 1.9e-3, 0.03}};
        for (const auto& c : cases) {
            Scheduler s;
            s.Configure(c.out, false);
            std::vector<OutputSlot> o;
            double ahead = 0;
            const int frames = 1200 * c.src.num / c.src.den;  // 20 minutes
            for (int n = 0; n < frames; ++n) {
                s.SetCorrection(c.correction, c.src.value());
                s.Push((n * 1000LL * c.src.den + c.src.num / 2) / c.src.num * 10'000, o);
                ahead = std::max(ahead, std::fabs(s.film_offset()));
            }
            const double period = 1e7 / c.out.value() / (1 + c.correction);
            size_t wrong = 0, originals = 0;
            for (size_t i = 0; i < o.size(); ++i) {
                if (o[i].phase == 0) ++originals;
                if (o[i].phase < 0 || o[i].phase >= 1) ++wrong;
                if (i && (o[i].start != o[i - 1].stop || std::fabs(o[i].start - o[i - 1].start - period) > 2)) ++wrong;
            }
            const double want = 1200 * c.out.value() * (1 + c.correction), share = static_cast<double>(originals) / o.size();
            EXPECT(wrong == 0, "%.3f -> %.3f %+g: %zu slots wrong", c.src.value(), c.out.value(), c.correction, wrong);
            EXPECT(std::fabs(o.size() - want) <= 4, "%.3f -> %.3f %+g: %zu outputs, want %.0f", c.src.value(), c.out.value(), c.correction, o.size(), want);
            EXPECT(share >= c.originals, "%.3f -> %.3f %+g: only %.4f originals", c.src.value(), c.out.value(), c.correction, share);
            EXPECT(ahead <= 1.2e5, "%.3f -> %.3f %+g: film %.1f ms from the sound", c.src.value(), c.out.value(), c.correction, ahead / 1e4);
            printf("  %.3f -> %.3f fps %+.3f %%: %4.1f %% originals, film time at most %.1f ms off\n", c.src.value(), c.out.value(),
                   c.correction * 100, share * 100, ahead / 1e4);
        }
        EXPECT(std::fabs(Scheduler::AlignStep({60, 1}, 24) - 1e7 / 120) < 1, "24 -> 60");
        EXPECT(Scheduler::AlignStep({60, 1}, 24000.0 / 1001) == 0, "23.976 -> 60 has no fixed grid");
        EXPECT(std::fabs(Scheduler::AlignStep({60000, 1001}, 1e7 / 417083) - 1e7 * 1001 / 120000) < 1, "23.976 -> 59.94");
    }
    // Film time during a step: a gentle change of speed, never back
    {
        Scheduler s;
        s.Configure({60, 1}, false);
        std::vector<OutputSlot> o;
        double last = -1, min_step = 1e9, max_step = 0;
        for (int n = 0; n < 24 * 300; ++n) {
            o.clear();
            s.SetCorrection(1.6e-4, 24);
            const int64_t a = (n - 1) * 10'000'000LL / 24, b = n * 10'000'000LL / 24;
            s.Push(b, o);
            for (auto& x : o) {
                const double at = a + x.phase * (b - a);
                if (last >= 0) { min_step = std::min(min_step, at - last); max_step = std::max(max_step, at - last); }
                last = at;
            }
        }
        // 0.25 % at the fastest point; phases within 1.1 ms of a film frame count as that frame
        EXPECT(min_step > 1e7 / 60 * 0.997 - 11'000 && max_step < 1e7 / 60 * 1.003 + 11'000, "film steps %.0f..%.0f", min_step, max_step);
    }
    // Display clock: refreshes of 60.0019 Hz, a clock 0.0127 % slow and unsteady by 0.5 ms, late wake-ups, a jump
    {
        ClockFit f;
        std::mt19937 rng(1);
        std::normal_distribution<double> noise(0, 0.0005);
        const double hz = 60.0019, slow = 1 - 1.27e-4, want = hz / slow;
        long long n = 0;
        double worst = 0;
        for (int i = 0; i < 1200; ++i) {  // 5 minutes
            n += 15 + (i % 7 == 0);
            const double t = 1000 + n / hz + (i % 50 == 13 ? 0.009 : 0.00005);
            f.Add(t, 500 + (t - 1000) * slow + noise(rng), 60);
            if (f.span() < ClockFit::kMinSpan) EXPECT(!f.Valid(), "too early");
            if (f.Valid()) worst = std::max(worst, std::fabs(f.rate() / want - 1));
        }
        EXPECT(f.Valid() && worst < 3e-5, "rate off by %.1f ppm at worst", worst * 1e6);
        EXPECT(std::fabs(f.rate() / want - 1) < 5e-6, "rate %.6f, want %.6f", f.rate(), want);
        const double at = f.Refresh(500 + (n / hz) * slow);
        EXPECT(std::fabs(at - std::round(at)) < 0.05, "refresh position %.3f", at);
        for (int i = 0; i < 12; ++i) {  // the clock jumps by 10 s: starts again
            n += 15;
            f.Add(1000 + n / hz, 510 + (n / hz) * slow, 60);
        }
        EXPECT(!f.Valid() && f.span() < 5, "still valid after a jump, span %.1f", f.span());
    }
    // Stored correction: used at once, phase after some seconds, also after a jump of the clock (seek); a wrong one is
    // replaced after 30 s
    {
        std::mt19937 rng(2);
        std::normal_distribution<double> noise(0, 0.0005);
        const double hz = 60.0019, slow = 1 - 1.27e-4, want = hz / slow / 60 - 1;
        long long n = 0;
        double jump = 0;
        DisplayClock d;
        DisplayClock::Result r{};
        auto clock_at = [&](long long k) { return 500 + jump + k / hz * slow; };
        auto run = [&](double seconds) {
            for (int i = 0; i < seconds * 4; ++i) { n += 15; d.AddSample(1000 + n / hz, clock_at(n) + noise(rng)); }
        };
        auto phase_error = [&] {  // frames due 0.3 of a refresh after a refresh, half a second ahead
            const bool ok = d.Measure(60, clock_at(n + 30) + 0.3 / 60, &r);
            return ok && r.phase >= 0 ? std::fabs(r.phase - 0.3) : 1.0;
        };
        d.SetKnown(60, 1);  // nothing stored
        run(20);
        EXPECT(!d.Measure(60, clock_at(n), &r), "a rate after 20 s");
        run(12);
        EXPECT(phase_error() < 0.05 && std::fabs(r.correction - want) < 3e-5, "first measurement: %.1f ppm, phase %.2f", r.correction * 1e6, r.phase);
        jump = 100;
        DisplayClock e;
        e.SetKnown(60, want);
        EXPECT(e.Measure(60, 0, &r) && r.phase < 0 && r.steer == 0 && std::fabs(r.correction - want) < 1e-9, "stored value at once");
        EXPECT(!e.Measure(50, 0, &r), "value of another refresh rate");
        run(90);
        EXPECT(std::fabs(d.known() - want) < 1e-5, "after 90 s %.1f ppm, want %.1f", d.known() * 1e6, want * 1e6);
        jump = 200;
        run(4.5);
        EXPECT(phase_error() < 0.05 && std::fabs(r.correction - want) < 1e-5, "4.5 s after a seek: %.1f ppm, phase %.2f", r.correction * 1e6, r.phase);
        d.SetKnown(60, want + 2e-4);  // other devices
        jump = 300;
        run(33);
        EXPECT(std::fabs(d.known() - want) < 3e-5, "wrong stored value stays: %.1f ppm", d.known() * 1e6);
    }
    // The clock goes on with a small step after a pause: with a restart of the fit the rate stays right
    for (const double step : {0.005, -0.007}) {
        std::mt19937 rng(4);
        std::normal_distribution<double> noise(0, 0.0005);
        const double hz = 60.0019, slow = 1 - 1.27e-4, want = hz / slow / 60 - 1;
        long long n = 0;
        double jump = 0, worst = 0;
        DisplayClock d;
        d.SetKnown(60, want);
        for (int i = 0; i < 4 * 240; ++i) {
            n += 15;
            if (i == 4 * 40 || i == 4 * 130) {
                const unsigned old = d.restarts();
                d.Restart();
                jump += step;
                EXPECT(!d.AddSample(1000 + n / hz, 500 + n / hz * slow, old), "sample from before the restart");
            }
            d.AddSample(1000 + n / hz, 500 + jump + n / hz * slow + noise(rng));
            worst = std::max(worst, std::fabs(d.known() - want));
        }
        EXPECT(worst < 1.5e-5, "step of %.0f ms: %.1f ppm off", step * 1e3, worst * 1e6);
    }
    // The clock steps by itself, soon after the start or later: less than half a refresh, which Add() does not notice
    for (const double step : {0.008, -0.008, 0.005, -0.003}) {
        for (const int at : {5, 40, 118, 180, 500}) {
            std::mt19937 rng(5);
            std::normal_distribution<double> noise(0, 0.0005);
            const double hz = 60.0019, slow = 1 - 1.27e-4, want = hz / slow / 60 - 1;
            DisplayClock d, first;
            d.SetKnown(60, want);
            first.SetKnown(60, 1);  // nothing stored
            double worst = 0;
            for (int i = 0; i < 4 * 200; ++i) {
                const double t = i * 15 / hz, clock = 500 + (i >= at ? step : 0) + t * slow + noise(rng);
                d.AddSample(1000 + t, clock);
                first.AddSample(1000 + t, clock);
                worst = std::max(worst, std::fabs(d.known() - want));
                if (first.known() != 0) worst = std::max(worst, std::fabs(first.known() - want) - 1.5e-5);
            }
            EXPECT(worst < 2.5e-5 && first.known() != 0, "step of %.0f ms at sample %d: %.1f ppm off", step * 1e3, at, worst * 1e6);
        }
    }
    // Mode off at a whole ratio: every film frame stands equally long, but one at each move
    for (const double correction : {1.6e-4, -1.6e-4, 8e-4}) {
        for (const Rational out : {Rational{48, 1}, Rational{120, 1}}) {
            Scheduler s;
            s.Configure(out, false);
            std::vector<OutputSlot> o;
            const int each = out.num / 24, frames = 24 * 600;
            int uneven = 0, wrong = 0;
            for (int n = 0; n < frames; ++n) {
                o.clear();
                s.SetCorrection(correction, 24, 0, true);
                s.Push((n * 1000LL + 12) / 24 * 10'000, o);
                if (n < 2) continue;
                const int shown = static_cast<int>(o.size());
                uneven += shown != each;
                wrong += std::abs(shown - each) > 1;
            }
            const double moves = 600.0 * out.num * std::fabs(correction);
            EXPECT(wrong == 0 && std::fabs(uneven - moves) <= 1.5, "24 -> %u %+g: %d uneven, want %.1f", out.num, correction, uneven, moves);
        }
    }
    // Steering after a start or seek does not take the film off its source frames; after a time without a known
    // film rate it moves back onto them at once
    for (const bool unknown : {false, true}) {
        Scheduler s;
        s.Configure({60, 1}, false);
        std::vector<OutputSlot> o;
        size_t before = 0, original = 0;
        for (int n = 0; n < 24 * 30; ++n) {
            const double sec = n / 24.0;
            s.SetCorrection(unknown ? 1.6e-4 : 3e-4, unknown && sec < 8 ? 0 : 24, sec < 8 ? 2e-4 : 0);
            if (n == 24 * (unknown ? 11 : 0)) before = o.size();
            if (sec < (unknown ? 15 : 7)) s.Push(n * 10'000'000LL / 24, o);
        }
        for (size_t i = before; i < o.size(); ++i) original += o[i].phase == 0;
        const double share = static_cast<double>(original) / (o.size() - before);
        EXPECT(share > 0.19, "%s: %.3f originals", unknown ? "film rate known late" : "while steering", share);
    }
    // High refresh rates: the first measurement gets done in spite of samples that are missing now and then
    for (const double nominal : {120.0, 144.0, 240.0, 360.0, 480.0}) {
        for (const double off : {3e-5, -1e-3}) {
            ClockFit f;
            std::mt19937 rng(3);
            std::normal_distribution<double> noise(0, 0.0005);
            const double hz = nominal * (1 + off), slow = 1 - 1.27e-4, want = hz / slow;
            for (int i = 0; i < 180; ++i) {  // 45 s
                if (i % 13 == 5 || i % 40 == 21 || i % 40 == 22) continue;
                const double t = std::ceil((i * 0.255) * hz) / hz + 0.00005;
                f.Add(1000 + t, 500 + t * slow + noise(rng), nominal);
            }
            EXPECT(f.Valid() && std::fabs(f.rate() / want - 1) < 2e-5, "%.0f Hz %+g: span %.1f s, %.1f ppm off", nominal, off, f.span(),
                   (f.rate() / want - 1) * 1e6);
        }
    }
    // Rate helpers
    {
        Rational r = CapRate({120000, 1001}, 60);
        EXPECT(r.num == 60000 && r.den == 1001, "119.88 -> 59.94: %u/%u", r.num, r.den);
        r = CapRate({144, 1}, 60);
        EXPECT(std::fabs(r.value() - 48.0) < 1e-9, "144 -> 48: %f", r.value());
        r = CapRate({60000, 1001}, 60);
        EXPECT(r.den == 1001, "59.94 unchanged");
        r = CapRate({60, 1}, 60);
        EXPECT(r.den == 1, "60 unchanged");
        // README table "Output rate"
        const struct { double hz, cap, out; } table[] = {
            {50, 60, 50},   {96, 60, 48},   {100, 60, 50},  {144, 120, 72}, {165, 60, 55},
            {240, 60, 60},  {240, 144, 120}, {96, 120, 96}, {144, 144, 144}, {120, 144, 120}};
        for (const auto& c : table) {
            r = CapRate({static_cast<uint32_t>(c.hz * 1000), 1000}, c.cap);
            EXPECT(std::fabs(r.value() - c.out) < 1e-9, "%.0f Hz, max %.0f -> %f", c.hz, c.cap, r.value());
        }
        r = ParseRate(L"59.94");
        EXPECT(r.num == 60000 && r.den == 1001, "59.94 -> %u/%u", r.num, r.den);
        r = ParseRate(L"60000/1001");
        EXPECT(r.num == 60000 && r.den == 1001, "fraction");
        r = ParseRate(L"50");
        EXPECT(std::fabs(r.value() - 50.0) < 1e-9, "50");
    }
    printf(failures ? "%d FAILURES\n" : "all scheduler tests passed\n", failures);
    return failures ? 1 : 0;
}
