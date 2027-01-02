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
            in >> r.st.raw_err >> r.st.warp_err >> r.st.warp_ratio >> r.st.hist_corr >> r.st.structure >> r.st.anchor >> r.st.pan >> r.st.black_b >> r.st.motion_p50 >>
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
        // A steady fast flight, measured: raw_err, warp_err, hist_corr, motion_p50; no pair is a jump. Then the same pair
        // standing out, with other light and with little motion: a jump each time, but not the pair after it. Then a
        // new shot that is as fast from its first pair (or a seek into it): jumps only until three pairs are known.
        struct Step { double raw, warp, hist, p50; bool jump; };
        const Step steps[] = {{0.0888, 0.0577, 0.99, 0.054, false}, {0.1014, 0.0618, 0.99, 0.046, false}, {0.1138, 0.0756, 0.98, 0.050, false},
                              {0.1187, 0.0805, 0.99, 0.058, false}, {0.1271, 0.0847, 0.97, 0.062, false}, {0.1312, 0.0794, 0.99, 0.055, false},
                              {0.1239, 0.0753, 0.99, 0.061, false}, {0.1469, 0.0893, 0.99, 0.083, false}, {0.2500, 0.1700, 0.99, 0.060, true},
                              {0.1300, 0.0800, 0.99, 0.060, false}, {0.1000, 0.0650, 0.99, 0.050, false}, {0.1050, 0.0680, 0.99, 0.050, false},
                              {0.1300, 0.0800, 0.99, 0.060, false}, {0.1100, 0.0700, 0.99, 0.050, false}, {0.1100, 0.0700, 0.99, 0.050, false},
                              {0.1100, 0.0700, 0.99, 0.050, false}, {0.1300, 0.0800, 0.80, 0.060, true},  {0.1100, 0.0700, 0.99, 0.050, false},
                              {0.1100, 0.0700, 0.99, 0.050, false}, {0.0700, 0.0450, 0.99, 0.050, false}, {0.1300, 0.0800, 0.99, 0.020, true},
                              {0, 0, 0, 0, false},                  {0.2000, 0.1300, 0.99, 0.060, true},  {0.2100, 0.1350, 0.99, 0.060, true},
                              {0.1900, 0.1250, 0.99, 0.060, true},  {0.2200, 0.1400, 0.99, 0.060, false}, {0.2000, 0.1300, 0.99, 0.060, false}};
        CutDetector cuts;
        int bad = 0;
        for (const Step& s : steps) {
            if (s.raw == 0) {
                cuts.Reset();
                continue;
            }
            PairStats st;
            st.raw_err = s.raw;
            st.warp_err = s.warp;
            st.warp_ratio = s.warp / s.raw;
            st.hist_corr = s.hist;
            st.structure = 0.35;
            st.anchor = 0.25;
            st.motion_p50 = s.p50;
            st.motion_p95 = 0.1;
            bad += cuts.Push(st) || cuts.jump() != s.jump;
        }
        failed += bad ? 1 : 0;
        ++runs;
        std::printf("steady fast scene: %zu pairs, %d differ  %s\n", sizeof(steps) / sizeof(steps[0]), bad, bad ? "FAIL" : "ok");
    }
    {
        // A whip pan, measured: raw_err, warp_err, hist_corr, structure, motion_p50. The motion is beyond the network and every
        // pair looks like a cut, but only the one with other light is one. Then the same pair standing out, and after a
        // still picture: a cut each time. At last a cut right after one, two and four new poses in
        // a row (only the first is found as a jump): their large differences are no measure.
        struct Step { double raw, warp, hist, structure, p50; bool cut, jump = false; };
        const Step steps[] = {{0.0714, 0.0341, 0.98, 0.378, 0.082, false}, {0.0723, 0.0409, 0.99, 0.326, 0.081, false}, {0.0666, 0.0427, 1.00, 0.273, 0.082, false},
                              {0.0492, 0.0376, 0.99, 0.233, 0.072, false}, {0.0274, 0.0258, 1.00, 0.187, 0.073, false}, {0.0201, 0.0173, 1.00, 0.210, 0.066, false},
                              {0.0700, 0.0633, 0.38, 0.153, 0.074, true},  {0.0507, 0.0354, 0.98, 0.421, 0.048, false}, {0.0403, 0.0344, 0.94, 0.350, 0.043, false},
                              {0.0431, 0.0356, 1.00, 0.359, 0.040, false}, {0.0850, 0.0700, 0.99, 0.200, 0.060, true},  {0.0050, 0.0010, 1.00, 0.900, 0.001, false},
                              {0.0500, 0.0250, 0.99, 0.300, 0.050, false}, {0.0500, 0.0350, 0.99, 0.300, 0.050, false}, {0.0500, 0.0400, 0.99, 0.200, 0.050, true},
                              {0.0409, 0.0067, 1.00, 0.884, 0.024, false}, {0.0445, 0.0079, 1.00, 0.850, 0.030, false}, {0.0450, 0.0080, 1.00, 0.850, 0.027, false},
                              {0.0728, 0.0442, 0.98, 0.233, 0.027, false, true}, {0.0850, 0.0650, 0.95, 0.200, 0.040, true},
                              {0.0409, 0.0067, 1.00, 0.884, 0.024, false}, {0.0445, 0.0079, 1.00, 0.850, 0.030, false}, {0.0450, 0.0080, 1.00, 0.850, 0.027, false},
                              {0.0728, 0.0442, 0.98, 0.233, 0.027, false, true}, {0.0728, 0.0442, 0.98, 0.233, 0.027, false}, {0.0850, 0.0650, 0.95, 0.200, 0.040, true},
                              {0.0409, 0.0067, 1.00, 0.884, 0.024, false}, {0.0445, 0.0079, 1.00, 0.850, 0.030, false}, {0.0450, 0.0080, 1.00, 0.850, 0.027, false},
                              {0.0728, 0.0442, 0.98, 0.233, 0.027, false, true}, {0.0728, 0.0442, 0.98, 0.233, 0.027, false}, {0.0728, 0.0442, 0.98, 0.233, 0.027, false}, {0.0728, 0.0442, 0.98, 0.233, 0.027, false},
                              {0.0850, 0.0650, 0.95, 0.200, 0.040, true}};
        CutDetector cuts;
        int bad = 0;
        for (const Step& s : steps) {
            PairStats st;
            st.raw_err = s.raw;
            st.warp_err = s.warp;
            st.warp_ratio = s.warp / s.raw;
            st.hist_corr = s.hist;
            st.structure = s.structure;
            st.anchor = s.jump ? 0.1 : 0.004;
            st.motion_p50 = s.p50;
            st.motion_p95 = 0.11;
            bad += cuts.Push(st) != s.cut || cuts.jump() != s.jump;
        }
        failed += bad ? 1 : 0;
        ++runs;
        std::printf("whip pan: %zu pairs, %d differ  %s\n", sizeof(steps) / sizeof(steps[0]), bad, bad ? "FAIL" : "ok");
    }
    {
        // A shaky hand-held scene, measured: every pair looks like a cut or jump, but the whole picture matches at a large shift. Without such a
        // match each is one.
        struct Step { double raw, warp, hist, structure, anchor, p50, pan; };
        const Step steps[] = {{0.0507, 0.0420, 0.992, 0.212, 0.023, 0.0527, 0.88}, {0.0566, 0.0493, 0.868, 0.178, 0.006, 0.0546, 0.86},
                              {0.0823, 0.0782, 0.534, 0.244, 0.012, 0.0445, 0.79}, {0.0714, 0.0602, 0.919, 0.207, 0.079, 0.0397, 0.93}};
        int bad = 0;
        for (const Step& s : steps)
            for (const double pan : {s.pan, 0.69, -1.0}) {
                CutDetector cuts;
                PairStats st;
                st.raw_err = s.raw;
                st.warp_err = s.warp;
                st.warp_ratio = s.warp / s.raw;
                st.hist_corr = s.hist;
                st.structure = s.structure;
                st.anchor = s.anchor;
                st.pan = pan;
                st.motion_p50 = s.p50;
                st.motion_p95 = 0.1;
                bad += (cuts.Push(st) || cuts.jump()) != (pan != s.pan);
            }
        failed += bad ? 1 : 0;
        ++runs;
        std::printf("whip pan matched as a whole: %d differ  %s\n", bad, bad ? "FAIL" : "ok");
    }
    {
        // The camera follows two missiles over racing ground, measured: a bright field comes into view and looks like a cut. It is one if nothing
        // is followed, in other light or with less motion, and nothing is searched in a pair that is no cut anyway.
        struct Step { double raw, warp, hist, structure, anchor, pan, p50; };
        const Step before[] = {{0.0209, 0.0181, 0.960, 0.321, -1, -1, 0.0308}, {0.0189, 0.0167, 0.978, 0.293, -1, -1, 0.0284}, {0.0291, 0.0210, 0.993, 0.198, -1, -1, 0.0367}};
        struct Case { double share, raw, hist, p50; bool cut; };
        const Case cases[] = {{0.0017, 0.0537, 0.973, 0.0338, false}, {0.0005, 0.0537, 0.973, 0.0338, false}, {0.0004, 0.0537, 0.973, 0.0338, true},
                              {0.0017, 0.0537, 0.94, 0.0338, true}, {0.0017, 0.13, 0.973, 0.0338, false}, {0.0017, 0.13, 0.973, 0.029, true}};
        int bad = 0;
        for (const Case& c : cases) {
            CutDetector cuts;
            int asked = 0;
            const auto push = [&](const Step& s) {
                PairStats st;
                st.raw_err = s.raw, st.warp_err = s.warp, st.warp_ratio = s.warp / s.raw, st.hist_corr = s.hist, st.structure = s.structure;
                st.anchor = s.anchor, st.pan = s.pan, st.motion_p50 = s.p50, st.motion_p95 = 0.088;
                return cuts.Push(st, [&] { ++asked; return c.share; }) || cuts.jump();
            };
            for (const Step& s : before) bad += push(s) || cuts.followed();
            bad += asked != 0;
            bad += push({c.raw, 1.067 * c.raw, c.hist, 0.209, 0.034, 0.393, c.p50}) != c.cut || cuts.followed() == c.cut;
        }
        failed += bad ? 1 : 0;
        ++runs;
        std::printf("something followed by the camera: %d differ  %s\n", bad, bad ? "FAIL" : "ok");
    }
    {
        // Cuts between calm dark shots, measured: raw_err, warp_err, structure, motion_p50. No cut: the same pair with less motion, with
        // more structure, after pairs without structure (noise), after two pairs only, and a tiny change after a still picture.
        struct Step { double raw, warp, structure, p50; bool cut; };
        const Step calm{0.0072, 0.0045, 0.93, 0.0012, false}, noise{0.0072, 0.0045, 0.4, 0.0012, false}, frozen{0.0002, 0.0001, 0.97, 0.0002, false}, tiny{0.0025, 0.0020, 0.1, 0.0133, false};
        const Step a{0.0223, 0.0189, 0.085, 0.0226, true}, b{0.0259, 0.0227, 0.092, 0.0240, true}, c{0.0159, 0.0125, 0.105, 0.0169, true};
        Step still = c, kept = c, plain = c;
        still.p50 = 0.008;
        kept.structure = 0.23;
        still.cut = kept.cut = plain.cut = false;
        const std::vector<Step> runs_of[] = {{calm, calm, calm, a, calm, calm, calm, b, calm, calm, calm, c}, {calm, calm, calm, still}, {calm, calm, calm, kept},
                                             {noise, noise, noise, plain}, {calm, calm, plain}, {frozen, frozen, frozen, frozen, tiny}};
        int bad = 0;
        for (const auto& steps : runs_of) {
            CutDetector cuts;
            for (const Step& s : steps) {
                PairStats st;
                st.raw_err = s.raw;
                st.warp_err = s.warp;
                st.warp_ratio = s.warp / s.raw;
                st.hist_corr = 0.999;
                st.structure = s.structure;
                st.motion_p50 = s.p50;
                st.motion_p95 = 0.06;
                bad += cuts.Push(st) != s.cut || cuts.jump();
            }
        }
        failed += bad ? 1 : 0;
        ++runs;
        std::printf("cuts between dark shots: %d differ  %s\n", bad, bad ? "FAIL" : "ok");
    }
    {
        // A cut right after something large has passed, measured: raw_err, warp_err, hist_corr, structure, anchor, motion_p50. No cut
        // with an anchor (a flash), in the same light, in a fade to a plain picture (structure unknown), or if the pairs before differed as much.
        struct Step { double raw, warp, hist, structure, anchor, p50; bool cut; };
        const std::vector<Step> before{{0.0118, 0.0083, 1.00, 0.652, -1, 0.0040, false}, {0.0141, 0.0092, 1.00, 0.653, -1, 0.0052, false},
                                       {0.0192, 0.0119, 0.999, 0.619, -1, 0.0059, false}, {0.0395, 0.0319, 0.957, 0.428, 0.154, 0.0104, false},
                                       {0.0575, 0.0455, 0.973, 0.399, 0.137, 0.0102, false}, {0.0375, 0.0274, 0.921, 0.542, -1, 0.0041, false}};
        const Step cut{0.0817, 0.0744, 0.741, 0.346, 0.001, 0.0253, true};
        Step flash = cut, light = cut, fade = cut, again = cut;
        flash.anchor = 0.1;
        light.hist = 0.85;
        fade.structure = -1;
        flash.cut = light.cut = fade.cut = again.cut = false;
        const Step large{0.0700, 0.0500, 0.95, 0.500, -1, 0.0200, false};
        int bad = 0;
        for (const auto& [last, fast] : {std::pair{cut, false}, {flash, false}, {light, false}, {fade, false}, {again, true}}) {
            std::vector<Step> steps = fast ? std::vector<Step>(4, large) : before;
            steps.push_back(last);
            CutDetector cuts;
            for (const Step& s : steps) {
                PairStats st;
                st.raw_err = s.raw;
                st.warp_err = s.warp;
                st.warp_ratio = s.warp / s.raw;
                st.hist_corr = s.hist;
                st.structure = s.structure;
                st.anchor = s.anchor;
                st.motion_p50 = s.p50;
                st.motion_p95 = 0.08;
                bad += cuts.Push(st) != s.cut;
            }
        }
        failed += bad ? 1 : 0;
        ++runs;
        std::printf("cut after something large: %d differ  %s\n", bad, bad ? "FAIL" : "ok");
    }
    {
        // The keys for the strength, and a change in the middle of a shot: only the strength differs, very fast motion goes on.
        Mode mode = Mode::Level3;
        double custom = 1.0;
        int bad = 0;
        const auto press = [&](StrengthKey key, Mode m, double s) {
            PressStrengthKey(key, &mode, &custom);
            bad += mode != m || std::fabs(custom - s) > 1e-9;
        };
        press(StrengthKey::Up, Mode::Custom, 0.65);
        press(StrengthKey::Down, Mode::Custom, 0.4);
        press(StrengthKey::Toggle, Mode::Off, 0.4);
        press(StrengthKey::Up, Mode::Custom, 0.4);
        press(StrengthKey::Toggle, Mode::Off, 0.4);
        press(StrengthKey::Toggle, Mode::Custom, 0.4);
        custom = 0.62;
        press(StrengthKey::Down, Mode::Custom, 0.4);
        custom = 0.35;
        press(StrengthKey::Up, Mode::Custom, 0.4);
        for (int i = 0; i < 30; ++i) PressStrengthKey(StrengthKey::Down, &mode, &custom);
        press(StrengthKey::Down, Mode::Custom, 0.0);
        for (const double s : {0.4, 0.65, 0.8, 1.0}) press(StrengthKey::Up, Mode::Custom, s);
        press(StrengthKey::Up, Mode::Custom, 1.0);
        bad += StrengthLabel(Mode::Off, 0.65, L"%") != L"Off" || StrengthLabel(Mode::Custom, 0.0, L"%") != L"Minimum (0%)";
        bad += StrengthLabel(Mode::Custom, 0.65, L" %") != L"Medium (65 %)" || StrengthLabel(Mode::Custom, 0.55, L"%") != L"55%";
        bad += StrengthLabel(Mode::Level5, 0.0, L"%") != L"Maximum (100%)" || StrengthLabel(Mode::Custom, 0.999, L"%") != L"100%";
        ShotPolicy pol(Mode::Custom, 0.6, 0, true);
        PairStats st;
        st.motion_p50 = 0.1;
        const auto next = [&](int64_t i) {
            pol.Push(st, false);
            pol.Ready();
            return pol.At(i);
        };
        bad += next(0).reason != std::string("fast");
        pol.SetStrength(Mode::Off, 0.6);
        bad += next(1).reason != std::string("off");
        pol.SetStrength(Mode::Custom, 0.8);
        st.motion_p50 = kFastOff * 1.01;  // would not begin very fast motion
        bad += next(2).reason != std::string("fast");
        st.motion_p50 = 0;
        for (int i = 3; i < 3 + kFastHold; ++i) next(i);
        bad += std::fabs(next(3 + kFastHold).strength - 0.8) > 1e-9;
        failed += bad ? 1 : 0;
        ++runs;
        std::printf("keys for the strength: %d differ  %s\n", bad, bad ? "FAIL" : "ok");
    }
    {
        // Cuts between pictures blurred by fast motion, measured: raw_err, warp_err, hist_corr, structure, anchor, motion_p50. No cut with an
        // anchor, with more structure, with less motion, or if the pair before or most pairs of the shot differed as much.
        struct Step { double raw, warp, hist, structure, anchor, p50; bool cut; };
        const std::vector<Step> one{{0.0436, 0.0164, 0.997, 0.634, -1, 0.0231, false}, {0.0447, 0.0166, 0.998, 0.614, -1, 0.0187, false},
                                    {0.0631, 0.0324, 0.989, 0.399, 0.266, 0.0144, false}},
            two{{0.0798, 0.0591, 0.960, 0.331, 0.160, 0.0411, false}, {0.0885, 0.0595, 0.933, 0.372, 0.111, 0.0266, false},
                {0.0757, 0.0382, 0.984, 0.448, -1, 0.0495, false}};
        const Step a{0.1056, 0.0788, 0.960, 0.251, 0.002, 0.0704, true}, b{0.1029, 0.0925, 0.869, 0.258, 0.014, 0.0517, true};
        Step shift = a, kept = a, slow = a, again = a;
        shift.anchor = 0.05;
        kept.structure = 0.28;
        slow.p50 = 0.025;
        shift.cut = kept.cut = slow.cut = again.cut = false;
        const Step blurred{0.0800, 0.0500, 0.960, 0.400, -1, 0.0400, false};
        const Step fast{0.0950, 0.0700, 0.950, 0.262, 0.010, 0.0500, false}, calmer{0.0600, 0.0300, 0.980, 0.420, 0.100, 0.0150, false};
        const std::vector<Step> unsteady{fast, fast, fast, calmer};
        int bad = 0;
        for (const auto& [before, last] : {std::pair{one, a}, {two, b}, {one, shift}, {one, kept}, {one, slow}, {std::vector<Step>(4, blurred), again}, {unsteady, fast}}) {
            std::vector<Step> steps = before;
            steps.push_back(last);
            CutDetector cuts;
            for (const Step& s : steps) {
                PairStats st;
                st.raw_err = s.raw;
                st.warp_err = s.warp;
                st.warp_ratio = s.warp / s.raw;
                st.hist_corr = s.hist;
                st.structure = s.structure;
                st.anchor = s.anchor;
                st.motion_p50 = s.p50;
                st.motion_p95 = 0.1;
                bad += cuts.Push(st) != s.cut || cuts.jump();
            }
        }
        failed += bad ? 1 : 0;
        ++runs;
        std::printf("cuts between blurred pictures: %d differ  %s\n", bad, bad ? "FAIL" : "ok");
    }
    {
        // Something large passes close to the camera, measured: raw_err, warp_err, hist_corr, structure, anchor. Its second pair is no
        // jump. The same pair is one after a calm pair, in other light and with less structure.
        struct Step { double raw, warp, hist, structure, anchor; bool jump; double p50 = 0.0102; };
        const Step calm{0.0141, 0.0092, 1.00, 0.653, -1, false}, first{0.0395, 0.0319, 0.957, 0.428, 0.154, false}, big{0.0575, 0.0455, 0.973, 0.399, 0.137, true};
        Step second = big, light = big, blurred = big;
        second.jump = false;
        light.hist = 0.8;
        light.p50 = 0.03;  // else a flash (SamePicture)
        blurred.structure = 0.28;
        const std::vector<Step> runs_of[] = {{calm, calm, calm, first, second}, {calm, calm, calm, big}, {calm, calm, calm, first, light}, {calm, calm, calm, first, blurred}};
        int bad = 0;
        for (const auto& steps : runs_of) {
            CutDetector cuts;
            for (const Step& s : steps) {
                PairStats st;
                st.raw_err = s.raw;
                st.warp_err = s.warp;
                st.warp_ratio = s.warp / s.raw;
                st.hist_corr = s.hist;
                st.structure = s.structure;
                st.anchor = s.anchor;
                st.motion_p50 = s.p50;
                st.motion_p95 = 0.083;
                bad += cuts.Push(st) || cuts.jump() != s.jump;
            }
        }
        failed += bad ? 1 : 0;
        ++runs;
        std::printf("passing close to the camera: %d differ  %s\n", bad, bad ? "FAIL" : "ok");
    }
    {
        // Decision::very_fast, also at the cut that ends it, with and without the even blend. Median motion per pair, 0: cut.
        const double motion[] = {0.01, 0.06, 0, 0.01, 0.06, 0.06, 0, 0, 0.04, 0, 0.04, 0.01, 0.01, 0.01, 0};
        const bool fast[] = {false, false, false, false, false, true, true, false, true, true, true, true, true, false, false};
        int bad = 0;
        for (bool blend : {false, true}) {
            ShotPolicy pol(Mode::Level3, 0.6, 0, blend);
            for (size_t i = 0; i < std::size(motion); ++i) {
                PairStats st;
                st.motion_p50 = motion[i];
                st.motion_p95 = 0.1;
                pol.Push(st, motion[i] == 0, false);
                pol.Ready(true);
                const Decision& d = pol.At(static_cast<int64_t>(i));
                bad += d.very_fast != fast[i];
            }
        }
        failed += bad ? 1 : 0;
        ++runs;
        std::printf("very fast motion and cuts: %d differ  %s\n", bad, bad ? "FAIL" : "ok");
    }
    {
        // FastMotionSwitch (filmvfi.realtime.AdaptiveVFI): motion_p95, motion_p50 / motion_p95 and
        // cut per pair, whether the next pair counts as fast. A mostly still picture
        // (ratio below 0.2) neither switches on nor stays on.
        struct Step { double m; double ratio; bool cut; int next; };
        const Step steps[] = {{0.010, 0.8, false, 0}, {0.026, 0.8, false, 1}, {0.010, 0.8, false, 1},
                              {0.030, 0.8, false, 1}, {0.017, 0.8, false, 1}, {0.017, 0.8, false, 1},
                              {0.017, 0.8, false, 0}, {0.024, 0.8, false, 0}, {0.040, 0.8, false, 1},
                              {0.040, 0.8, true, 0},  {0.050, 0.8, false, 1}, {0.010, 0.8, false, 1},
                              {0.080, 0.07, true, 0}, {0.080, 0.07, false, 0}, {0.080, 0.1, false, 0},
                              {0.060, 0.5, false, 1}, {0.080, 0.07, false, 1}, {0.080, 0.07, false, 1},
                              {0.080, 0.07, false, 0}};
        FastMotionSwitch sw;
        int bad = 0;
        for (const Step& s : steps) {
            PairStats st;
            st.motion_p95 = s.m;
            st.motion_p50 = s.m * s.ratio;
            bad += sw.Push(st, s.cut) != (s.next == 1);
        }
        failed += bad ? 1 : 0;
        ++runs;
        std::printf("fast motion switch: %zu steps, %d differ  %s\n", sizeof(steps) / sizeof(steps[0]), bad,
                    bad ? "FAIL" : "ok");
    }
    {
        // As the filter uses it: Starts(), then Push(); `again`: another motion_p95 for the latter. Expected: starts, fast afterwards.
        struct Step { double m; double ratio; bool cut; double again; bool starts; bool fast; };
        const Step steps[] = {{0.010, 0.8, false, 0, false, false}, {0.040, 0.8, false, 0.050, true, true},
                              {0.050, 0.8, false, 0, false, true},  {0.050, 0.8, true, 0, false, false},
                              {0.050, 0.8, true, 0, false, false},  {0.080, 0.07, false, 0, false, false},
                              {0.026, 0.8, false, 0.024, true, true},  // less the second time: stays
                              {0.017, 0.8, false, 0, false, true},  {0.017, 0.8, false, 0, false, true},
                              {0.017, 0.8, false, 0, false, false}, {0.030, 0.8, false, 0.017, true, true},
                              {0.017, 0.8, false, 0, false, true},  {0.017, 0.8, false, 0, false, false}};
        FastMotionSwitch sw;
        int bad = 0;
        for (const Step& s : steps) {
            PairStats st;
            st.motion_p95 = s.m;
            st.motion_p50 = s.m * s.ratio;
            const bool starts = sw.Starts(st, s.cut);
            if (starts) {
                st.motion_p95 = s.again;
                st.motion_p50 = s.again * s.ratio;
            }
            sw.Push(st, s.cut);
            bad += starts != s.starts || sw.fast() != s.fast;
        }
        failed += bad ? 1 : 0;
        ++runs;
        std::printf("fast motion switch at once: %zu steps, %d differ  %s\n", sizeof(steps) / sizeof(steps[0]), bad,
                    bad ? "FAIL" : "ok");
    }
    {
        // Soft edges where two motions meet (share 0): a fast object counts however little of the picture moves.
        struct Step { double m; double ratio; bool cut; bool soft; };
        const Step steps[] = {{0.020, 0.07, false, false}, {0.080, 0.02, false, true}, {0.017, 0.07, false, true},
                              {0.017, 0.07, false, true},  {0.017, 0.07, false, true}, {0.017, 0.07, false, false},
                              {0.040, 0.0, true, false},   {0.040, 0.0, false, true},  {0.040, 0.8, false, true}};
        FastMotionSwitch sw(0.0);
        int bad = 0;
        for (const Step& s : steps) {
            PairStats st;
            st.motion_p95 = s.m;
            st.motion_p50 = s.m * s.ratio;
            bool soft = sw.fast();
            soft |= sw.Starts(st, s.cut);
            sw.Push(st, s.cut);
            bad += soft != s.soft;
        }
        failed += bad ? 1 : 0;
        ++runs;
        std::printf("soft edges of fast objects: %zu steps, %d differ  %s\n", sizeof(steps) / sizeof(steps[0]), bad,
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
        // Levels of the made frames for the rates; the last one is "all".
        struct Levels { double source, output; int of; std::vector<int> made; };
        for (const Levels& c : {Levels{25, 50, 2, {1}}, Levels{24, 47.952, 2, {1}}, Levels{24, 60, 5, {2, 4}}, Levels{23.976, 59.94, 5, {2, 4}},
                                Levels{24, 72, 3, {1, 2}}, Levels{24, 96, 4, {1, 2, 3}}, Levels{24, 120, 5, {1, 2, 3, 4}}, Levels{24, 144, 6, {1, 2, 3, 4, 5}},
                                Levels{40, 60, 3, {2}}, Levels{25, 60, 0, {0, 0}}, Levels{24, 50, 0, {0, 0}}, Levels{50, 60, 0, {0}}, Levels{60, 60, 0, {0}}}) {
            const std::vector<ShareLevel> levels = ShareLevels(c.source / c.output);
            bad += levels.size() != c.made.size() || levels.back().share != 1.0;
            for (size_t i = 0; i < levels.size() && i < c.made.size(); ++i) {
                bad += levels[i].made != c.made[i] || levels[i].of != c.of;
                bad += PickShare(levels[i].share, c.source / c.output).share != levels[i].share;
            }
        }
        // One setting per ratio of the rates, kept as text.
        {
            RatioShares s;
            s.Set(24 / 60.0, 0.4);
            s.Set(24 / 120.0, 0.6);
            s.Set(23.976 / 59.94, 1.0);  // the same ratio as the first
            s.Set(25 / 60.0, 0.42);
            for (const RatioShares& r : {s, RatioShares::Parse(s.Text())})
                bad += r.Get(0.4) != 1.0 || r.Get(23.976 / 119.88) != 0.6 || r.Get(25 / 59.94) != 0.42 || r.Get(24 / 48.0) != kShareDefault || r.Get(0) != kShareDefault;
            const RatioShares broken = RatioShares::Parse(L"x;2.5=0.4;;3=7;=1;-1=0.5;5=0.6/2");
            bad += broken.Text() != L"2.5=0.4;5=0.6" || !RatioShares::Parse(L"").Text().empty();
            for (int i = 0; i < 100; ++i) s.Set(1 / (2 + i * 0.1), 0.5);
            bad += s.Text().size() > 500 || s.Get(1 / 11.9) != 0.5;
        }
        // Which time of the pair each output frame shows (phases in the order of the output).
        struct Shared { double source, output; double share; int made; std::vector<double> want; };
        struct Default { double source, output; int made, of; };
        for (const Default& c : {Default{24, 48, 1, 2}, Default{25, 50, 1, 2}, Default{23.976, 59.94, 2, 5}, Default{24, 72, 1, 3},
                                 Default{24, 96, 2, 4}, Default{24, 120, 2, 5}, Default{24, 144, 3, 6}}) {
            const double step = c.source / c.output;
            const ShareLevel level = PickShare(RatioShares().Get(step), step);
            bad += level.made != c.made || level.of != c.of;
        }
        const double third = 1 / 3.0, two = 2 / 3.0;
        const Shared shared[] = {{24, 60, 0.2, 2, {0, 0, 0.5, 0, 0.5}}, {23.976, 59.94, 0.8, 2, {0, 0, 0.5, 0, 0.5}},
                                 {24, 72, 0.4, 1, {0, 0, 0.5}}, {24, 96, 0.5, 2, {0, 0, 0.5, 0.5}}, {24, 120, 0.4, 2, {0, 0, 0, 0.5, 0.5}},
                                 {24, 120, 0.2, 1, {0, 0, 0, 0, 0.5}}, {24, 144, 0.333, 2, {0, 0, 0, 0, 0.5, 0.5}},
                                 {24, 120, 0.6, 3, {0, 0, 0.25, 0.5, 0.75}}, {24, 144, 0.5, 3, {0, 0, 0, 0.5, 0.5, 0.5}},
                                 {24, 144, 0.7, 4, {0, 0, third, third, two, two}}};
        for (const Shared& c : shared) {
            const double step = c.source / c.output;
            const ShareLevel level = PickShare(c.share, step);
            bad += level.made != c.made;
            for (size_t i = 0; i < c.want.size(); ++i) {
                double phase = std::fmod(static_cast<double>(i) * (c.output < 70 ? 0.4 : 1.0 / level.of), 1.0);
                if (phase > 0.999) phase = 0;
                for (const double off : {0.0, 0.02, -0.02})  // times rounded to milliseconds
                    bad += std::fabs(phase + off < 0 ? SharedTime(1 + phase + off, level) - 1.0 : SharedTime(phase + off, level) - c.want[i]) > 1e-9;
            }
        }
        // Rates without a pattern: a made frame between every two film frames, also with rounded times.
        for (const Ratio& r : {Ratio{25, 60, false}, Ratio{25, 59.94, false}, Ratio{24, 50, false}, Ratio{23.976, 50, false}, Ratio{25, 72, false}}) {
            const double step = r.source / r.output;
            std::vector<int> made(400);
            for (int i = 0; i < 390 / step; ++i) {
                const double film = std::floor(i * step + 1e-9), phase = std::max(0.0, i * step - film);
                for (const double off : {0.0, 0.0125, -0.0125}) {
                    const double x = SharedTime(std::clamp(phase + off, 0.0, 1.0), PickShare(0.4, step));
                    if (x > 0.05 && x < 0.95) made[static_cast<size_t>(film)] |= off == 0 ? 1 : off > 0 ? 2 : 4;
                }
            }
            for (int i = 0; i < 380; ++i) bad += made[i] != 7;
        }
        // Uneven ratios: Swing with no more made frames than the level says, at the strength if possible.
        struct Swing { double source, output, strength, share, want; int made, of; };
        for (const Swing& c : {Swing{24, 60, 1.0, 0.4, 0.40, 2, 5}, Swing{24, 60, 0.6, 0.4, 0.40, 2, 5}, Swing{24, 60, 0.2, 0.4, 0.2, 2, 5},
                               Swing{24, 60, 0.05, 0.4, 0.09, 2, 5}, Swing{23.976, 59.94, 1.0, 0.4, 0.40, 2, 5}, Swing{25, 60, 1.0, 25 / 60.0, 0.11, 5, 12}}) {
            const double step = c.source / c.output, s = SharedStrength(c.strength, c.share, step);
            int made = 0;
            for (int i = 0; i < c.of; ++i) {
                const double x = PlaceFrame(Spacing::Swing, NearestPhase((i + (i % 2 ? 0.02 : -0.02)) / c.of + (i ? 0 : 0.01), step), step, s, false);
                made += std::fabs(x - std::round(x)) > kSwingNear;
            }
            if (std::fabs(s - c.want) > 1e-9 || made != c.made) std::printf("  %g -> %g at %g: strength %.2f, %d made\n", c.source, c.output, c.strength, s, made), ++bad;
        }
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
    // Places of the intermediate frames (PlaceFrame).
    {
        int bad = 0;
        // Steps between the output frames over four film frames, in film frames.
        const auto steps = [](Spacing spacing, double step, double strength, double off = 0) {
            std::vector<double> d;
            double last = 0;
            for (int k = 0; k * step < 4 - 1e-9; ++k) {
                const double at = k * step + off, film = std::floor(at + 1e-9), x = film + PlaceFrame(spacing, std::max(0.0, at - film), step, strength, k & 1);
                if (k) d.push_back(x - last);
                last = x;
            }
            return d;
        };
        const auto differs = [&](Spacing spacing, const std::vector<double>& want, double strength = 0.5) {
            const std::vector<double> d = steps(spacing, 0.4, strength);
            int n = 0;
            for (size_t i = 0; i < want.size(); ++i) n += std::fabs(d[i] - want[i]) > 0.005;
            return n;
        };
        bad += differs(Spacing::Steps, {0.2, 0.2, 0.7, 0.2, 0.7});
        bad += differs(Spacing::Swing, {0.3236, 0.6, 0.1528, 0.6, 0.3236});
        bad += differs(Spacing::Half, {0.2, 0.6, 0.2, 0.6});
        // Strength 0 of the slider.
        const double least = ModeStrength(Mode::Custom, 0.0);
        bad += !(least > 0) + (ModeStrength(Mode::Off, 0.5) != 0.0);
        bad += differs(Spacing::Steps, {0.0, 0.0, 1.0, 0.0, 1.0}, least);
        bad += differs(Spacing::Swing, {0.2764, 0.7236, 0.0, 0.7236, 0.2764}, 1 - std::cos(0.2 * 3.14159265358979));  // the most without a shift
        bad += differs(Spacing::Swing, {0.0, 0.8944, 0.0, 0.5528, 0.5528}, least);
        bad += differs(Spacing::Half, {0.0, 0.8, 0.0, 0.8}, least);
        // Not backwards either while the output frames drift away from the pattern (beside the limit of PatternPhase).
        for (const double r : {0.4, 25 / 60.0, 24 / 50.0, 24 / 144.5})
            for (int s = 0; s <= 20; ++s)
                for (int i = 0; i < 200; ++i)
                    for (const double d : steps(Spacing::Swing, r, ModeStrength(Mode::Custom, s / 20.0), i / 200.0 + 0.0013)) bad += d < -1e-3;
        // No jump from one strength to the next, nor between two times.
        for (const double r : {0.4, 25 / 60.0, 24 / 50.0})
            for (int s = 0; s < 1000; ++s)
                for (int i = 0; i < 60; ++i)
                    bad += std::fabs(PlaceFrame(Spacing::Swing, i / 60.0, r, s / 1000.0 + 1e-6, false) - PlaceFrame(Spacing::Swing, i / 60.0, r, (s + 1) / 1000.0, false)) > 0.045;  // 0.02 of it from PatternPhase
        for (const double step : {0.4, 24 / 50.0, 25 / 60.0, 24 / 144.5, 24 / 100.0}) {
            for (int s = 0; s <= 20; ++s) {
                const double strength = ModeStrength(Mode::Custom, s / 20.0);
                for (const Spacing spacing : {Spacing::Steps, Spacing::Swing, Spacing::Half}) {
                    for (const double d : steps(spacing, step, strength)) bad += d < -1e-9;  // never backwards
                    for (int i = 0; i < 100; ++i) {
                        const double phase = i / 100.0;
                        for (const bool odd : {false, true}) {
                            const double x = PlaceFrame(spacing, phase, step, strength, odd);
                            bad += x > 1.0 || x < (spacing == Spacing::Half && odd ? -step : spacing == Spacing::Swing ? (s < 4 ? -0.12 : -0.03) : 0.0);
                            if (s == 20) bad += std::fabs(x - phase) > 1e-9;  // full strength: all the same
                        }
                    }
                }
            }
        }
        for (const Spacing spacing : {Spacing::Steps, Spacing::Swing, Spacing::Half}) bad += PlaceFrame(spacing, 0.4, 0.4, 0.0, true) != 0.0;
        // The phase in the pattern: with times rounded to milliseconds, and as it is where there is none.
        for (const auto& [step, n] : {std::pair{0.4, 5}, {0.2, 5}, {0.5, 2}, {25 / 60.0, 12}, {24 / 50.0, 25}, {23.976 / 59.94, 5}})
            for (int i = 0; i < n; ++i)
                for (const double off : {-0.012, 0.0, 0.012})
                    if (i + off >= 0) bad += std::fabs(PatternPhase(static_cast<double>(i) / n + off, step) - static_cast<double>(i) / n) > 1e-9;
        bad += PatternPhase(0.31, 0.4) != 0.31 || PatternPhase(0.99, 0.4) != 0.99 || PatternPhase(0.3, 24 / 144.5) != 0.3;
        if (bad) ++failed;
        std::printf("places of the intermediate frames: %d differ  %s\n", bad, bad ? "FAIL" : "ok");
    }
    std::printf("%s (%d runs)\n", failed || !runs ? "FAIL" : "PASS", runs);
    return failed || !runs ? 1 : 0;
}
