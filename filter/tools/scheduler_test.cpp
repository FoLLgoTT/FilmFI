// Unit tests for the scheduler and rate helpers (no DirectShow needed).
#include <cmath>
#include <cstdio>
#include <vector>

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
