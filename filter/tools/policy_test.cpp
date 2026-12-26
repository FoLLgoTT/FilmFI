// Compares ShotPolicy (src/policy.cpp) with the Python reference filmvfi/policy.py, using the
// sequences written by export_policy_ref.py. Statistics are fed one pair at a time, decisions are
// read as soon as they are ready and trimmed afterwards, like the filter does.
//
//   filmfi_policy_test [build/policy_ref.txt below the source folder]
#include "policy.h"

#include <cmath>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

using namespace filmfi;

int main(int argc, char** argv) {
    const std::string path = argc > 1 ? argv[1] : FILMFI_SOURCE_ROOT "/build/policy_ref.txt";
    std::ifstream in(path);
    if (!in) {
        std::fprintf(stderr, "cannot open %s (run export_policy_ref.py)\n", path.c_str());
        return 2;
    }
    struct Row {
        PairStats st;
        int cut, black;
        double level, strength;
        std::string reason;
    };
    int runs = 0, failed = 0;
    std::string mode_name;
    int lookahead = 0, n = 0;
    while (in >> mode_name >> lookahead >> n) {
        std::vector<Row> rows(n);
        for (Row& r : rows)
            in >> r.st.raw_err >> r.st.warp_err >> r.st.warp_ratio >> r.st.hist_corr >> r.st.structure >> r.st.anchor >> r.st.black_b >> r.st.motion_p50 >>
                r.st.motion_p95 >> r.cut >> r.level >> r.strength >> r.reason >> r.black;
        // "custom:<strength>": custom mode; "+fast": even blend
        Mode mode = Mode::Off;
        double custom = 0.6;
        std::string base = mode_name;
        bool fast = false;
        if (const size_t plus = base.find("+fast"); plus != std::string::npos) {
            fast = true;
            base = base.substr(0, plus);
        }
        if (base.rfind("custom:", 0) == 0) {
            sscanf_s(base.c_str() + 7, "%lf", &custom);
            base = "custom";
        }
        ParseMode(std::wstring(base.begin(), base.end()), &mode);
        ShotPolicy pol(mode, custom, lookahead, fast);
        CutDetector cuts;
        int mismatches = 0, cut_mismatches = 0;
        int64_t next = 0;
        auto check = [&](int64_t upto) {
            for (; next < upto; ++next) {
                const Decision& d = pol.At(next);
                const Row& r = rows[static_cast<size_t>(next)];
                const std::string reason = d.reason;
                const bool blend = r.reason == "fast" || r.reason == "off";
                const bool same = d.blend == blend && d.black == (r.black != 0) && std::fabs(d.level - r.level) < 1e-9 && std::fabs(d.strength - r.strength) < 1e-9 &&
                                  reason == r.reason;
                if (!same && mismatches++ < 5)
                    std::printf("  pair %lld: C++ level %.4f strength %.4f %s, Python %.4f %.4f %s\n",
                                static_cast<long long>(next), d.level, d.strength, reason.c_str(), r.level,
                                r.strength, r.reason.c_str());
            }
            pol.Trim(next);
        };
        for (int i = 0; i < n; ++i) {
            const bool cut = cuts.Push(rows[i].st);
            cut_mismatches += cut != (rows[i].cut != 0);
            pol.Push(rows[i].st, cut, cuts.jump());
            check(pol.Ready(false));
        }
        check(pol.Ready(true));
        const bool ok = mismatches == 0 && cut_mismatches == 0 && next == n;
        failed += ok ? 0 : 1;
        ++runs;
        std::printf("%-12s lookahead %d: %d pairs, %d decisions differ, %d cut flags differ  %s\n",
                    mode_name.c_str(), lookahead, n, mismatches, cut_mismatches, ok ? "ok" : "FAIL");
    }
    {
        // ResolutionSwitch (filmvfi.realtime.AdaptiveVFI): motion_p95, motion_p50 / motion_p95 and
        // cut per pair, expected level of the next pair (0 base, 1 fast). A mostly still picture
        // (ratio below 0.2) neither switches up nor keeps the fast set.
        struct Step { double m; double ratio; bool cut; int next; };
        const Step steps[] = {{0.010, 0.8, false, 0}, {0.026, 0.8, false, 1}, {0.010, 0.8, false, 1},
                              {0.030, 0.8, false, 1}, {0.017, 0.8, false, 1}, {0.017, 0.8, false, 1},
                              {0.017, 0.8, false, 0}, {0.024, 0.8, false, 0}, {0.040, 0.8, false, 1},
                              {0.040, 0.8, true, 0},  {0.050, 0.8, false, 1}, {0.010, 0.8, false, 1},
                              {0.080, 0.07, true, 0}, {0.080, 0.07, false, 0}, {0.080, 0.1, false, 0},
                              {0.060, 0.5, false, 1}, {0.080, 0.07, false, 1}, {0.080, 0.07, false, 1},
                              {0.080, 0.07, false, 0}};
        ResolutionSwitch sw;
        int bad = 0;
        for (const Step& s : steps) {
            PairStats st;
            st.motion_p95 = s.m;
            st.motion_p50 = s.m * s.ratio;
            bad += sw.Push(st, s.cut) != (s.next == 1);
        }
        failed += bad ? 1 : 0;
        ++runs;
        std::printf("resolution switch: %zu steps, %d differ  %s\n", sizeof(steps) / sizeof(steps[0]), bad,
                    bad ? "FAIL" : "ok");
    }
    {
        // As the filter uses it: Retry() on the base statistics, then Push() of the statistics in
        // force (`again`: motion_p95 of the second analysis). Expected: retried, fast afterwards.
        struct Step { double m; double ratio; bool cut; double again; bool retry; bool fast; };
        const Step steps[] = {{0.010, 0.8, false, 0, false, false}, {0.040, 0.8, false, 0.050, true, true},
                              {0.050, 0.8, false, 0, false, true},  {0.050, 0.8, true, 0, false, false},
                              {0.050, 0.8, true, 0, false, false},  {0.080, 0.07, false, 0, false, false},
                              {0.026, 0.8, false, 0.024, true, true},  // the second analysis finds less: stays
                              {0.017, 0.8, false, 0, false, true},  {0.017, 0.8, false, 0, false, true},
                              {0.017, 0.8, false, 0, false, false}, {0.030, 0.8, false, 0.017, true, true},
                              {0.017, 0.8, false, 0, false, true},  {0.017, 0.8, false, 0, false, false}};
        ResolutionSwitch sw;
        int bad = 0;
        for (const Step& s : steps) {
            PairStats st;
            st.motion_p95 = s.m;
            st.motion_p50 = s.m * s.ratio;
            const bool retry = sw.Retry(st, s.cut);
            if (retry) {
                st.motion_p95 = s.again;
                st.motion_p50 = s.again * s.ratio;
            }
            sw.Push(st, s.cut);
            bad += retry != s.retry || sw.fast() != s.fast;
        }
        failed += bad ? 1 : 0;
        ++runs;
        std::printf("resolution switch at once: %zu steps, %d differ  %s\n", sizeof(steps) / sizeof(steps[0]), bad,
                    bad ? "FAIL" : "ok");
    }
    {
        // Cadence of the blend: 24 -> 60 is A A 75%B | B 25%C; whole ratios repeat the film frames.
        struct Case { double source, output; std::vector<double> phases, want; };
        const Case cases[] = {{24, 60, {0.0, 0.4, 0.8, 0.2, 0.6}, {0, 0, 0.75, 0, 0.25}},
                              {25, 60, {0.0, 5 / 12.0, 10 / 12.0, 0.25, 8 / 12.0}, {0, 0, 0.85, 0, 0.45}},
                              {24, 120, {0.0, 0.2, 0.4, 0.6, 0.8}, {0, 0, 0, 0, 0}},
                              {24, 48, {0.0, 0.5}, {0, 0}}};
        struct Ratio { double source, output; bool whole; };
        const Ratio ratios[] = {{23.976, 47.952, true}, {24, 47.952, true}, {23.976, 119.88, true}, {24, 144, true},
                                {25, 50, true}, {29.97, 59.94, true}, {23.976, 59.94, false}, {23.976, 50, false},
                                {25, 59.94, false}, {25, 119.88, false}, {25, 48, false}, {50, 59.94, false}, {0, 60, false}};
        int bad = 0;
        for (const Case& c : cases)
            for (size_t i = 0; i < c.phases.size(); ++i)
                bad += std::fabs(BlendWeight(c.phases[i], c.source / c.output, WholeRatio(c.source, c.output)) - c.want[i]) > 1e-9;
        for (const Ratio& r : ratios) bad += WholeRatio(r.source, r.output) != r.whole;
        // The meter: times rounded to milliseconds, a gap, a seek; output rate, whole or not.
        struct Meter { double fps, output; bool whole; };
        for (const Meter& m : {Meter{23.976, 59.94, false}, Meter{23.976, 47.952, true}, Meter{23.976, 119.88, true},
                               Meter{25, 50, true}, Meter{23.976, 50, false}, Meter{29.97, 59.94, true}, Meter{50, 59.94, false}}) {
            FrameRateMeter meter;
            for (int i = 0; i < 100; ++i) {
                if (i == 60) meter.Seek();
                const double t = i / m.fps + (i >= 40 ? 0.5 : 0.0) + (i >= 60 ? 100.0 : 0.0);
                meter.Push(static_cast<int64_t>(std::floor(t * 1000 + 0.5)) * 10'000);
                if (i >= 24) bad += WholeRatio(meter.fps(), m.output) != m.whole;
                else bad += meter.fps() != 0;
            }
        }
        // The exact rate, times rounded to milliseconds: 23.976 and 24 apart; a seek; a change of the rate.
        const double film = 24000.0 / 1001, video = 30000.0 / 1001;
        for (const double want : {12.0, 12.5, 15000.0 / 1001, 15.0, 20.0, film, 24.0, 25.0, video, 30.0, 50.0, 60000.0 / 1001}) {
            FrameRateMeter meter;
            for (int i = 0; i < 6000; ++i) {
                if (i == 700) meter.Seek();
                const double t = i / want + (i >= 700 ? 100.0 : 0.0);
                meter.Push(static_cast<int64_t>(std::floor(t * 1000 + 0.5)) * 10'000);
                bad += meter.exact_fps() != (i < 143 ? 0 : want);
            }
        }
        // An unusual rate: the header's one if the times agree with it, else the measured one
        for (const double header : {18.0, 24.0, 0.0}) {
            FrameRateMeter meter;
            for (int i = 0; i < 6000; ++i) {
                meter.Push(static_cast<int64_t>(std::floor(i / 18.0 * 1000 + 0.5)) * 10'000);
                const double fps = meter.exact_fps(header);
                if (i >= 143) bad += header == 18.0 ? fps != 18.0 : std::fabs(fps / 18.0 - 1) > 4e-4;
            }
        }
        FrameRateMeter meter;
        double t = 0;
        for (int i = 0; i < 1000; ++i, t += 1 / (i < 500 ? film : video)) meter.Push(static_cast<int64_t>(std::floor(t * 1000 + 0.5)) * 10'000);
        bad += meter.exact_fps() != video;
        failed += bad ? 1 : 0;
        ++runs;
        std::printf("blend weights: %d differ  %s\n", bad, bad ? "FAIL" : "ok");
    }
    std::printf("%s (%d runs)\n", failed || !runs ? "FAIL" : "PASS", runs);
    return failed || !runs ? 1 : 0;
}
