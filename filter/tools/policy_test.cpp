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
        int cut;
        double level, strength;
        std::string reason;
    };
    int runs = 0, failed = 0;
    std::string mode_name;
    int lookahead = 0, n = 0;
    while (in >> mode_name >> lookahead >> n) {
        std::vector<Row> rows(n);
        for (Row& r : rows)
            in >> r.st.raw_err >> r.st.warp_err >> r.st.warp_ratio >> r.st.hist_corr >> r.st.motion_p50 >>
                r.st.motion_p95 >> r.cut >> r.level >> r.strength >> r.reason;
        // "custom:<strength>": custom mode; "+unsure": fallback on unsure fast motion
        Mode mode = Mode::Off;
        double custom = 0.6;
        std::string base = mode_name;
        bool unsure = false;
        if (const size_t plus = base.find("+unsure"); plus != std::string::npos) {
            unsure = true;
            base = base.substr(0, plus);
        }
        if (base.rfind("custom:", 0) == 0) {
            sscanf_s(base.c_str() + 7, "%lf", &custom);
            base = "custom";
        }
        ParseMode(std::wstring(base.begin(), base.end()), &mode);
        ShotPolicy pol(mode, custom, lookahead, unsure);
        CutDetector cuts;
        int mismatches = 0, cut_mismatches = 0;
        int64_t next = 0;
        auto check = [&](int64_t upto) {
            for (; next < upto; ++next) {
                const Decision& d = pol.At(next);
                const Row& r = rows[static_cast<size_t>(next)];
                const std::string reason = d.reason;
                const bool same = std::fabs(d.level - r.level) < 1e-9 && std::fabs(d.strength - r.strength) < 1e-9 &&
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
            pol.Push(rows[i].st, cut);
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
    std::printf("%s (%d runs)\n", failed || !runs ? "FAIL" : "PASS", runs);
    return failed || !runs ? 1 : 0;
}
