// Phase 3 test: compares the GPU core with the Python reference (filmvfi/core_ref.py, data written
// by export_core_ref.py) and measures the time per source frame.
//
//   filmfi_core_test [--ref build/refdata] [--onnx <dir with the ONNX files, default models/onnx>]
//                    [--engines build/engines] [--opt 0..5] [--bench 30] [--cam-bench 20]
//
// Checks per pair:
//   convert  network input vs net_a.f32                      max |diff| < 1e-4
//   warp     derive + warp with the reference flows (fm05.f32) PSNR >= 60 dB (same arithmetic)
//   full     TensorRT encoder + flow net + derive + warp         PSNR >= 45 dB (acceptance of phase 3)
//   stats    pair statistics from the reference flows vs. filmvfi.realtime.pair_stats
//            (errors relative 1e-3, histogram correlation 1e-4, motion quantiles 1 bin)
//   repair   made-up pictures: what the network misses comes from the smaller one, the rest is unchanged
//   whippan  a made-up picture that moves by a quarter of its width, with black bars and without, is aligned first
//   moveon   past the pair (before a cut) a small object keeps its shape, and the background goes on around it
//   frame    DownloadFrame returns the uploaded frame unchanged
#include "film_core.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <random>
#include <regex>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

namespace fs = std::filesystem;
using namespace filmfi;

namespace {

std::string ReadText(const fs::path& p) {
    std::ifstream f(p, std::ios::binary);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

template <typename T>
std::vector<T> ReadBin(const fs::path& p, size_t count) {
    std::vector<T> v(count);
    std::ifstream f(p, std::ios::binary);
    f.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(count * sizeof(T)));
    if (!f) throw CoreError("cannot read " + p.string());
    return v;
}

std::string JsonValue(const std::string& json, const std::string& key) {
    std::smatch m;
    const std::regex re("\"" + key + "\"\\s*:\\s*\"?([^\",}\\n]+)\"?");
    if (!std::regex_search(json, m, re)) throw CoreError("meta.json: missing " + key);
    return m[1].str();
}

struct Compare {
    double psnr_y, psnr_uv, psnr;  // 10-bit code values, peak 1023
    int max_diff;
    double differing;              // share of samples that differ
};

double Psnr(double sse, size_t n) {
    return sse == 0 ? 999.0 : 10.0 * std::log10(1023.0 * 1023.0 / (sse / static_cast<double>(n)));
}

Compare ComparePlanes(const std::vector<uint16_t>& got, const std::vector<uint16_t>& want, size_t luma) {
    double sse_y = 0, sse_c = 0;
    size_t diff = 0;
    int maxd = 0;
    for (size_t i = 0; i < want.size(); ++i) {
        const int d = std::abs(static_cast<int>(got[i] >> 6) - static_cast<int>(want[i] >> 6));
        (i < luma ? sse_y : sse_c) += static_cast<double>(d) * d;
        if (d) ++diff;
        if (d > maxd) maxd = d;
    }
    const size_t chroma = want.size() - luma;
    return {Psnr(sse_y, luma), Psnr(sse_c, chroma), Psnr(sse_y + sse_c, want.size()), maxd,
            static_cast<double>(diff) / static_cast<double>(want.size())};
}

using Clock = std::chrono::steady_clock;
double Ms(Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); }

}  // namespace

// (1 - w) * a + w * b in linear light, 10-bit code values (LaunchBlendYuv). Only every 32nd row of 2 x 2
// blocks; all other samples are 0xffff.
static std::vector<uint16_t> BlendRef(const std::vector<uint16_t>& a, const std::vector<uint16_t>& b, int W, int H, double w,
                                      YuvCoeffs c, Curve curve) {
    auto lin = [&](double v) {
        const double x = std::min(std::fabs(v), 1.5);
        double l;
        if (curve == Curve::PQ) {
            const double p = std::pow(x, 32.0 / 2523);
            l = std::pow(std::max(p - 3424.0 / 4096, 0.0) / (2413.0 / 128 - 2392.0 / 128 * p), 16384.0 / 2610);
        } else if (curve == Curve::HLG) {
            l = x <= 0.5 ? x * x / 3 : (std::exp((x - 0.55991073) / 0.17883277) + 0.28466892) / 12;
            l = std::pow(l, 1.2);
        } else {
            l = std::pow(x, 2.2);
        }
        return v < 0 ? -l : l;
    };
    auto enc = [&](double v) {
        double l = std::fabs(v), x;
        if (curve == Curve::PQ) {
            const double p = std::pow(l, 2610.0 / 16384);
            x = std::pow((3424.0 / 4096 + 2413.0 / 128 * p) / (1 + 2392.0 / 128 * p), 2523.0 / 32);
        } else if (curve == Curve::HLG) {
            l = std::pow(l, 1 / 1.2);
            x = l <= 1.0 / 12 ? std::sqrt(3 * l) : 0.17883277 * std::log(12 * l - 0.28466892) + 0.55991073;
        } else {
            x = std::pow(l, 1 / 2.2);
        }
        return v < 0 ? -x : x;
    };
    const size_t luma = static_cast<size_t>(W) * H;
    std::vector<uint16_t> out(a.size(), 0xffff);
    auto store = [](double v) { return static_cast<uint16_t>(std::clamp(std::floor(v + 0.5), 0.0, 1023.0)); };
    const double kr = 1 - 0.5 * c.a, kb = 1 - 0.5 * c.d;
    for (int y = 0; y < H / 2; y += 32)
        for (int x = 0; x < W / 2; ++x) {
            const size_t iu = luma + static_cast<size_t>(y) * W + 2 * x;
            double scb = 0, scr = 0;
            for (int i = 0; i < 4; ++i) {
                const size_t iy = static_cast<size_t>(2 * y + i / 2) * W + 2 * x + i % 2;
                double m[3] = {};
                for (int k = 0; k < 2; ++k) {
                    const auto& f = k ? b : a;
                    const double l = ((f[iy] >> 6) - 64.0) / 876, cb = ((f[iu] >> 6) - 512.0) / 896, cr = ((f[iu + 1] >> 6) - 512.0) / 896;
                    const double wk = k ? w : 1 - w;
                    m[0] += wk * lin(l + c.a * cr);
                    m[1] += wk * lin(l - c.b * cb - c.c * cr);
                    m[2] += wk * lin(l + c.d * cb);
                }
                for (double& v : m) v = enc(v);
                const double l = kr * m[0] + (1 - kr - kb) * m[1] + kb * m[2];
                out[iy] = store(l * 876 + 64);
                scb += (m[2] - l) / c.d / 4;
                scr += (m[0] - l) / c.a / 4;
            }
            out[iu] = store(scb * 896 + 512);
            out[iu + 1] = store(scr * 896 + 512);
        }
    return out;
}

// SameButLight on made up pictures: a fade, the same with noise, another picture, a dark one.
static bool TestSameButLight() {
    constexpr int w = 80, h = 45;
    std::vector<float> a(w * h), fade(w * h), noisy(w * h), other(w * h), strong(w * h), dark(w * h);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            const int i = y * w + x;
            const bool in = x > 25 && x < 55 && y > 15 && y < 30;
            a[i] = in ? 0.6f : 0.4f;
            fade[i] = 0.85f * a[i] - 0.03f;
            noisy[i] = fade[i] + ((x * 7 + y * 13) % 5 - 2) * 0.005f;
            other[i] = x < 40 ? 0.6f : 0.4f;
            strong[i] = 0.4f * a[i];
            dark[i] = 0.05f * a[i];
        }
    const auto same = [&](const std::vector<float>& b) { return SameButLight(a.data(), b.data(), w, h); };
    // Two dark pictures with the same subtitle: a cut.
    std::vector<float> cut_a(w * h), cut_b(w * h);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            const int i = y * w + x;
            const bool text = x >= 14 && x < 66 && y >= 36 && y < 42;
            cut_a[i] = text ? 0.45f + 0.04f * ((x * 7 + y * 13) % 5) : x < 40 ? 0.06f : 0.02f;
            cut_b[i] = text ? cut_a[i] : y < 20 ? 0.05f : 0.01f;
        }
    const bool ok = !SameButLight(cut_a.data(), cut_b.data(), w, h) && same(a) && same(fade) && same(noisy) && !same(other) && !same(strong) && !same(dark) &&
                    !SameButLight(dark.data(), dark.data(), w, h);
    std::printf("same picture in other light  %s\n", ok ? "ok" : "FAIL");
    return ok;
}

// Repair of torn objects: a picture that jumps 60 pixels, with flows for the large network that see no motion, must come from the
// small network and be closer to the true picture halfway; a picture that stands still must not change at all.
// A small object that moves further than its own size from the middle of the pair to the frame shown, over a moving background.
static bool TestMoveOn() {
    NetGeometry g;
    g.width = g.nw = g.pw = 480;
    g.height = g.nh = g.ph = 272;
    const size_t plane = static_cast<size_t>(g.pw) * g.ph;
    const float object[2] = {30.0f, 12.0f}, back[2] = {-9.0f, 3.0f};
    const int cx = 200, cy = 120, half = 20, halo = 16;  // at t = 0.5; the network's motion reaches a little over the object's edge
    std::vector<float> fm(5 * plane, 0.5f), v(2 * plane), flow(5 * plane);
    for (int y = 0; y < g.ph; ++y)
        for (int x = 0; x < g.pw; ++x) {
            const float* const m = std::abs(x - cx) <= half + halo && std::abs(y - cy) <= half + halo ? object : back;
            const size_t i = static_cast<size_t>(y) * g.pw + x;
            for (int c = 0; c < 2; ++c) fm[i + c * plane] = -0.5f * m[c], fm[i + (c + 2) * plane] = 0.5f * m[c];
        }
    DeviceBuffer<float> dfm, dv, scratch, last;
    DeviceBuffer<MoveOnStats> stats;
    dfm.Alloc(fm.size()), dv.Alloc(v.size()), scratch.Alloc(12 * plane), last.Alloc(5 * plane), stats.Alloc(1);
    bool ok = true;
    PictureArea area{0, g.nw, 24, g.nh - 24};  // with black bars
    for (const double t : {1.2, 1.8, 2.8}) {  // the last one: a frame after the pair's second one (from = 2)
        const double from = t > 2.0 ? 2.0 : 1.0;
        FILMFI_CUDA(cudaMemcpy(dfm.get(), fm.data(), fm.size() * sizeof(float), cudaMemcpyHostToDevice));
        LaunchMotion(dfm.get(), g, dv.get(), nullptr);
        LaunchMoveOn(dfm.get(), dv.get(), g, area, t, 2, scratch.get(), last.get(), stats.get(), nullptr);
        LaunchMoveOnFlowMask(dv.get(), g, area, t, from, last.get(), nullptr);
        FILMFI_CUDA(cudaMemcpy(v.data(), dv.get(), v.size() * sizeof(float), cudaMemcpyDeviceToHost));
        FILMFI_CUDA(cudaMemcpy(flow.data(), last.get(), flow.size() * sizeof(float), cudaMemcpyDeviceToHost));
        const double ox = cx + (t - 0.5) * object[0], oy = cy + (t - 0.5) * object[1];
        double in_object = 0.0, flows = 0.0;
        int around = 0, wrong = 0;
        for (int y = 0; y < g.ph; ++y)
            for (int x = 0; x < g.pw; ++x) {
                const size_t i = static_cast<size_t>(y) * g.pw + x;
                const double dist = std::max(std::fabs(x - ox), std::fabs(y - oy));
                bool is_back = true;
                for (int c = 0; c < 2; ++c) {
                    if (dist <= half - 1) in_object = std::max(in_object, std::fabs(static_cast<double>(v[i + c * plane]) - object[c]));
                    is_back &= std::fabs(v[i + c * plane] - back[c]) < 0.1f;
                    const int at = c ? y : x, lo = c ? area.top : area.left, hi = (c ? area.bottom : area.right) - 1;
                    const bool bar = y < area.top || y >= area.bottom;
                    const double want = bar ? at : std::clamp(at - (t - from) * v[i + c * plane], static_cast<double>(lo), static_cast<double>(hi));
                    flows = std::max(flows, std::fabs(at + flow[i + (c + 2) * plane] - want));
                }
                flows = std::max(flows, std::fabs(static_cast<double>(flow[i + 4 * plane])));
                // Away from the object, also where nothing arrives: behind it and at the edges that the picture leaves. The lookup
                // in the last frame leaves a narrow strip with the object's motion behind it; to drop it made real objects fray.
                if (dist > half + halo + 2) ++around, wrong += !is_back;
            }
        const bool good = in_object < 0.05 && wrong < 0.05 * around && flows < 1e-3;
        std::printf("moveon   t %.1f: motion wrong by %.3f px in the object, at %.2f %% of the places around it, flows %.5f  %s\n", t, in_object, 100.0 * wrong / around, flows,
                    good ? "ok" : "FAIL");
        ok &= good;
    }
    return ok;
}

static bool TestRepair(const CoreConfig& base) {
    constexpr int W = 1920, H = 1080, kMove = 60;
    CoreConfig cfg = base;
    cfg.width = W;
    cfg.height = H;
    cfg.res = 0.5;
    cfg.second_res = 0.125;
    cfg.nv12 = false;
    cfg.slots = 3;
    cfg.pairs = 2;
    FilmCore core;
    core.Init(cfg, [](const std::string& m) { std::printf("  %s\n", m.c_str()); });
    const size_t luma = static_cast<size_t>(W) * H, frame = luma + luma / 2, pitch = W * sizeof(uint16_t);
    // Soft blobs of different sizes, grey, moved to the right by dx.
    const auto picture = [&](double dx) {
        std::vector<uint16_t> v(frame, 512 << 6);
        for (int y = 0; y < H; ++y)
            for (int x = 0; x < W; ++x) {
                const double u = x - dx;
                const double l = 0.5 + 0.16 * std::sin(u * 0.021 + 1.3 * std::sin(y * 0.013)) + 0.14 * std::sin(u * 0.0083 - y * 0.017) +
                                 0.12 * std::sin(u * 0.047 + y * 0.031) * std::sin(y * 0.023 - u * 0.0051);
                v[static_cast<size_t>(y) * W + x] = static_cast<uint16_t>(std::lround(64 + 876 * l) << 6);
            }
        return v;
    };
    const auto a = picture(0), b = picture(kMove), half = picture(kMove / 2);
    core.Upload(0, a.data(), pitch, a.data() + luma, pitch);
    core.Upload(1, b.data(), pitch, b.data() + luma, pitch);
    core.Upload(2, b.data(), pitch, b.data() + luma, pitch);
    for (int i = 0; i < 3; ++i) core.Prepare(i);
    const NetGeometry& g = core.geometry();
    const size_t plane = static_cast<size_t>(g.pw) * g.ph;
    std::vector<float> still(5 * plane, 0.0f);
    std::fill(still.begin() + 4 * plane, still.end(), 0.5f);
    const auto render = [&](int pair, double t) {
        std::vector<uint16_t> out(frame);
        core.Synthesize(pair, t, -1, 0, SoftEdges::All);
        core.Download(out.data(), pitch, out.data() + luma, pitch);
        return out;
    };
    core.SetPairFlow(0, 1, still.data(), 0);
    const auto torn = render(0, 0.5);
    core.Repair(0);
    const double taken = core.Repaired(0);
    const auto repaired = render(0, 0.5);
    // Started ahead: the same picture.
    core.StartRepair(0, 1, 0);
    core.SetPairFlow(0, 1, still.data(), 0);
    core.Repair(0);
    const bool same = render(0, 0.5) == repaired;
    // Started ahead for other frames in the same slots, and not used (a cut, for example): nothing of it is left.
    core.Upload(1, a.data(), pitch, a.data() + luma, pitch);
    core.Prepare(1);
    core.StartRepair(0, 1, 0);
    core.Upload(0, a.data(), pitch, a.data() + luma, pitch);
    core.Upload(1, b.data(), pitch, b.data() + luma, pitch);
    for (int i = 0; i < 3; ++i) core.Prepare(i);  // only the last ones are kept
    core.SetPairFlow(0, 1, still.data(), 0);
    core.Repair(0);
    const bool fresh = render(0, 0.5) == repaired;
    const double before = ComparePlanes(torn, half, luma).psnr_y, after = ComparePlanes(repaired, half, luma).psnr_y;
    // At other times the weight is moved along.
    const auto quarter = picture(kMove * 0.25);
    const double at_quarter = ComparePlanes(render(0, 0.25), quarter, luma).psnr_y;
    core.SetPairFlow(1, 2, still.data(), 1);
    const auto calm = render(1, 0.4);
    core.Repair(1);
    const bool untouched = core.Repaired(1) == 0.0 && render(1, 0.4) == calm;
    // Something the camera follows in front of it, bright and dark, stays whole at every time: exactly the picture of the large network.
    constexpr int kSize = 200, kLeft = 860, kTop = 440;
    auto fa = a, fb = b;
    for (int y = kTop; y < kTop + kSize; ++y)
        for (int x = kLeft; x < kLeft + kSize; ++x)
            fa[static_cast<size_t>(y) * W + x] = fb[static_cast<size_t>(y) * W + x] = static_cast<uint16_t>(((x / 20 + y / 20) % 2 ? 200 : 850) << 6);
    core.Upload(0, fa.data(), pitch, fa.data() + luma, pitch);
    core.Upload(1, fb.data(), pitch, fb.data() + luma, pitch);
    core.Prepare(0);
    core.Prepare(1);
    core.SetPairFlow(0, 1, still.data(), 0);
    core.Repair(0);
    size_t bitten = 0;
    for (const double t : {0.1, 0.5, 0.9}) {
        const auto out = render(0, t);
        for (int y = kTop; y < kTop + kSize; ++y)
            for (int x = kLeft; x < kLeft + kSize; ++x) {
                const size_t i = static_cast<size_t>(y) * W + x;
                bitten += std::abs((out[i] >> 6) - (fa[i] >> 6)) > 8 && x > kLeft + 8 && x < kLeft + kSize - 8 && y > kTop + 8 && y < kTop + kSize - 8 &&
                          x % 20 > 7 && x % 20 < 13 && y % 20 > 7 && y % 20 < 13;  // not where the soft edges reach
            }
    }
    const double around = core.Repaired(0);
    // Brighter in the second frame, so that the small network matches only a little better: a large area is taken all the same, one of
    // less than 3 % of the picture is not.
    constexpr int kBrighter = 150;
    double slight[2];
    for (const bool large : {true, false}) {
        auto pa = a, pb = b;
        for (int y = 0; y < H; ++y)
            for (int x = 0; x < W; ++x) {
                const size_t i = static_cast<size_t>(y) * W + x;
                const bool in = large || (x >= 800 && x < 1040 && y >= 420 && y < 580);
                pa[i] = static_cast<uint16_t>((in ? 64 + ((a[i] >> 6) - 64) * 6 / 10 : 300) << 6);
                pb[i] = static_cast<uint16_t>((in ? 64 + ((b[i] >> 6) - 64) * 6 / 10 + kBrighter : 300) << 6);
            }
        core.Upload(0, pa.data(), pitch, pa.data() + luma, pitch);
        core.Upload(1, pb.data(), pitch, pb.data() + luma, pitch);
        core.Prepare(0);
        core.Prepare(1);
        core.SetPairFlow(0, 1, still.data(), 0);
        core.Repair(0);
        slight[large] = core.Repaired(0);
    }
    // The set network matches a little better, but its picture is shifted: a large area is only taken if it was in the pair before.
    const auto c = picture(2 * kMove);
    auto blocks = c;  // some of them brighter, which no motion explains
    std::mt19937 rng(3);
    std::vector<int> light((W / 24) * (H / 24 + 1));
    for (int& l : light) l = rng() % 2 ? 160 : 0;
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
            const size_t i = static_cast<size_t>(y) * W + x;
            blocks[i] = static_cast<uint16_t>(std::min(940, (c[i] >> 6) + light[(y / 24) * (W / 24) + x / 24]) << 6);
        }
    std::vector<float> shifted(5 * plane, 0.0f);
    const float to_net = static_cast<float>(g.nw) / W;
    std::fill(shifted.begin(), shifted.begin() + plane, (-kMove / 2 + 12) * to_net);
    std::fill(shifted.begin() + 2 * plane, shifted.begin() + 3 * plane, (kMove / 2 + 12) * to_net);
    std::fill(shifted.begin() + 4 * plane, shifted.end(), 0.5f);
    const std::vector<uint16_t>* const three[3] = {&a, &b, &blocks};
    for (int i = 0; i < 3; ++i) core.Upload(i, three[i]->data(), pitch, three[i]->data() + luma, pitch);
    for (int i = 0; i < 3; ++i) core.Prepare(i);
    double kept[2];
    for (const bool repaired_before : {false, true}) {
        core.SetPairFlow(0, 1, still.data(), 0);
        if (repaired_before) core.Repair(0);
        core.SetPairFlow(1, 2, shifted.data(), 1);
        core.Repair(1);
        kept[repaired_before] = core.Repaired(1);
    }
    const bool ok = kept[0] < 0.05 && kept[1] > 0.4 && taken > 0.8 && after > before + 10.0 && at_quarter > before + 6.0 && same && fresh && untouched && !bitten && around > 0.7 && slight[1] > 0.4 && slight[0] == 0.0;
    std::printf("repair   %.0f %% from the small network, PSNR %.1f dB -> %.1f dB (at 0.25: %.1f dB), started ahead %s, for other frames %s, still picture %s, held object %s (%.0f %% around it), slightly better %.0f %% taken of a large and %.0f %% of a small area, slightly worse %.0f %%, after a repaired pair %.0f %%  %s\n",
                100 * taken, before, after, at_quarter, same ? "the same" : "DIFFERENT", fresh ? "not used" : "USED", untouched ? "unchanged" : "CHANGED", bitten ? "TORN" : "whole", 100 * around, 100 * slight[1], 100 * slight[0], 100 * kept[0], 100 * kept[1], ok ? "ok" : "FAIL");
    return ok;
}

// Whip pan: a picture that moves by a quarter of its width is found by PanMatch, and with Align the frames between are close to the true
// ones, also where only one of the two frames shows the picture. Black bars stay black.
static bool TestWhipPan(const CoreConfig& base) {
    constexpr int W = 1920, H = 1080, kDown = 48;
    CoreConfig cfg = base;
    cfg.width = W;
    cfg.height = H;
    cfg.res = 0.5;
    cfg.second_res = 0;
    cfg.nv12 = false;
    cfg.slots = 2;
    cfg.pairs = 1;
    const size_t luma = static_cast<size_t>(W) * H, frame = luma + luma / 2, pitch = W * sizeof(uint16_t);
    // Soft noise of three sizes, which repeats nowhere.
    std::mt19937 rng(5);
    std::vector<float> noise(256 * 256);
    for (float& n : noise) n = std::uniform_real_distribution<float>(-1.0f, 1.0f)(rng);
    const auto smooth = [&](double u, double v) {
        const int x = static_cast<int>(std::floor(u)), y = static_cast<int>(std::floor(v));
        const double fx = 0.5 - 0.5 * std::cos((u - x) * 3.14159265), fy = 0.5 - 0.5 * std::cos((v - y) * 3.14159265);
        const auto at = [&](int i, int j) { return static_cast<double>(noise[((y + j) & 255) * 256 + ((x + i) & 255)]); };
        return (at(0, 0) * (1 - fx) + at(1, 0) * fx) * (1 - fy) + (at(0, 1) * (1 - fx) + at(1, 1) * fx) * fy;
    };
    bool ok = true;
    for (const int bar : {0, 140}) {
        FilmCore core;  // a new one, as the bars come from the pairs before
        core.Init(cfg, [](const std::string& m) { std::printf("  %s\n", m.c_str()); });
        for (const int move : {480, -480}) {
            const auto picture = [&](double t) {
                std::vector<uint16_t> v(frame, 512 << 6);
                std::fill(v.begin(), v.begin() + luma, static_cast<uint16_t>(64 << 6));
                for (int y = bar; y < H - bar; ++y)
                    for (int x = 0; x < W; ++x) {
                        const double a = x + 4000 - t * move, b = y + 1000 - t * kDown;
                        const double l = 0.5 + 0.2 * smooth(a / 200, b / 200) + 0.14 * smooth(a / 70 + 40, b / 70) + 0.08 * smooth(a / 25 + 90, b / 25);
                        v[static_cast<size_t>(y) * W + x] = static_cast<uint16_t>(std::lround(64 + 876 * l) << 6);
                    }
                return v;
            };
            const auto a = picture(0), b = picture(1);
            core.Upload(0, a.data(), pitch, a.data() + luma, pitch);
            core.Upload(1, b.data(), pitch, b.data() + luma, pitch);
            core.WaitUpload(0);
            core.WaitUpload(1);
            core.Prepare(0);
            core.Prepare(1);
            core.Analyze(0, 1, 0);
            const PairStats st = core.Stats(0);
            std::vector<uint16_t> out(frame);
            double before[3], after[3];
            size_t lit = 0;
            const double times[3] = {0.5, 0.2, 0.8};
            for (const bool aligned : {false, true}) {
                if (aligned && !core.Align(0, 1, 0, st.pan_x, st.pan_y)) ok = false;
                for (int i = 0; i < 3; ++i) {
                    core.Synthesize(0, times[i], -1, 0, SoftEdges::All);
                    core.Download(out.data(), pitch, out.data() + luma, pitch);
                    (aligned ? after : before)[i] = ComparePlanes(out, picture(times[i]), luma).psnr_y;
                    for (int y = 0; aligned && y < bar - 16; ++y)
                        for (int x = 0; x < W; ++x) lit += (out[static_cast<size_t>(y) * W + x] >> 6) > 68 || (out[static_cast<size_t>(H - 1 - y) * W + x] >> 6) > 68;
                }
            }
            const PairStats st2 = core.Stats(0), ahead = core.FindPan(0, 1);
            ok &= ahead.pan == st.pan && ahead.pan_x == st.pan_x && ahead.pan_y == st.pan_y;
            // Something the camera follows: 240 x 24 pixels with texture that hardly move.
            double held = 0, followed = 0;
            const double alone = core.Followed(0, 1);
            {
                auto fa = a, fb = b;
                for (int y = 0; y < 24; ++y)
                    for (int x = 0; x < 240; ++x) {
                        const auto v = static_cast<uint16_t>((x / 20 + y / 12) % 2 ? 900 << 6 : 100 << 6);
                        fa[static_cast<size_t>(y + 500) * W + x + 800] = fb[static_cast<size_t>(y + 502) * W + x + 806] = v;
                    }
                core.Upload(0, fa.data(), pitch, fa.data() + luma, pitch);
                core.Upload(1, fb.data(), pitch, fb.data() + luma, pitch);
                core.WaitUpload(0);
                core.WaitUpload(1);
                core.Prepare(0);
                core.Prepare(1);
                ok &= core.Align(0, 1, 0, st.pan_x, st.pan_y);
                held = core.Stats(0).held;
                followed = core.Followed(0, 1);
            }
            const bool good = followed >= 0.0008 && alone < 0.00045 && held >= 0.001 && st2.held < 0.0001 && st.pan >= 0.7 && std::fabs(st.pan_x * W + move) < 30 && std::fabs(st.pan_y * W + kDown) < 30 && !lit &&
                              *std::min_element(after, after + 3) > 30.0 && after[0] > before[0] + 8.0 && st2.warp_err < 0.5 * st.warp_err;
            ok &= good;
            std::printf("whippan  %+d px, bars %d: pan %.2f shift %.0f,%.0f, PSNR %.1f/%.1f/%.1f -> %.1f/%.1f/%.1f dB, warped difference %.4f -> %.4f, held %.4f/%.4f, followed %.4f/%.4f, bars %s  %s\n", move, bar,
                        st.pan, st.pan_x * W, st.pan_y * W, before[0], before[1], before[2], after[0], after[1], after[2], st.warp_err, st2.warp_err, st2.held, held, alone, followed, lit ? "LIT" : "black", good ? "ok" : "FAIL");
        }
    }
    return ok;
}

int main(int argc, char** argv) {
    fs::path ref = FILMFI_SOURCE_ROOT "/build/refdata";  // export_core_ref.py writes there
    fs::path onnx_dir = FILMFI_SOURCE_ROOT "/models/onnx";
    fs::path engines = FILMFI_SOURCE_ROOT "/build/engines";
    int bench = 30;
    int cam_bench = 0;
    int opt = 3;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--ref" && i + 1 < argc) ref = argv[++i];
        else if (a == "--onnx" && i + 1 < argc) onnx_dir = argv[++i];
        else if (a == "--engines" && i + 1 < argc) engines = argv[++i];
        else if (a == "--opt" && i + 1 < argc) opt = std::stoi(argv[++i]);
        else if (a == "--bench" && i + 1 < argc) bench = std::stoi(argv[++i]);
        else if (a == "--cam-bench" && i + 1 < argc) cam_bench = std::stoi(argv[++i]);
        else {
            std::fprintf(stderr, "unknown argument %s\n", a.c_str());
            return 2;
        }
    }

    {
        // Engine sizes at 0.25, FHD and smaller at 0.5: the same network for UHD and FHD.
        const struct { int w, h, nw, nh; } sizes[] = {
            {3840, 2160, 960, 544}, {3840, 1600, 960, 544}, {4096, 2160, 1024, 576}, {1920, 1080, 960, 544},
            {1920, 1088, 960, 544}, {1920, 804, 960, 544}, {1280, 720, 960, 544}, {1440, 1080, 832, 624},
            {720, 576, 720, 576}, {1080, 1920, 544, 960}, {2160, 3840, 544, 960}, {7680, 4320, 960, 544}, {320, 240, 320, 240},
            {3840, 1604, 960, 544}, {1920, 832, 960, 544}, {1280, 536, 960, 544}, {1920, 696, 960, 544}, {1920, 872, 960, 544},
            {1920, 1040, 960, 544}, {1920, 960, 960, 544}, {1904, 1072, 960, 544}, {1920, 400, 960, 544}, {2560, 1440, 960, 544}, {1920, 1200, 912, 576}};
        for (const auto& s : sizes) {
            const double r = FrameNetworkRes(s.w, s.h, s.w <= 1920 && s.h <= 1088 ? 0.5 : 0.25, false);
            const NetSize e = EngineSize(s.w, s.h, r);
            if (e.w != s.nw || e.h != s.nh) {
                std::printf("FAIL network size for %dx%d: %dx%d instead of %dx%d\n", s.w, s.h, e.w, e.h, s.nw, s.nh);
                return 1;
            }
        }
        const NetSize half = EngineSize(1920, 1080, FrameNetworkRes(1920, 1080, 0.25, false));
        const NetSize twice = EngineSize(1920, 1080, FrameNetworkRes(1920, 1080, 0.25, true));
        const NetSize uhd = EngineSize(3840, 2160, FrameNetworkRes(3840, 2160, 0.25, true));
        if (half.w != 480 || half.h != 272 || twice.w != 960 || twice.h != 544 || uhd.w != 960 || uhd.h != 544) {
            std::printf("FAIL network size at 0.25: FHD %dx%d, doubled %dx%d, UHD %dx%d\n", half.w, half.h, twice.w,
                        twice.h, uhd.w, uhd.h);
            return 1;
        }
    }
    try {
        const std::string meta = ReadText(ref / "meta.json");
        const int W = std::stoi(JsonValue(meta, "width")), H = std::stoi(JsonValue(meta, "height"));
        // Network resolution: "res" (newer exports) or 1/"k".
        double res = 0;
        try {
            res = std::stod(JsonValue(meta, "res"));
        } catch (const CoreError&) {
            res = 1.0 / std::stoi(JsonValue(meta, "k"));
        }
        const std::string matrix = JsonValue(meta, "matrix");

        CoreConfig cfg;
        cfg.width = W;
        cfg.height = H;
        cfg.res = res;
        cfg.build.optimization_level = opt;
        cfg.matrix = matrix == "bt709" ? Matrix::BT709 : Matrix::BT2020;
        if (JsonValue(meta, "version") != "ifrnet-l")
            throw CoreError("reference data for IFRNet-L expected (export_core_ref.py)");
        cfg.enc_onnx = PathToUtf8(onnx_dir / "ifrnetl_enc.onnx");
        cfg.flow_onnx = PathToUtf8(onnx_dir / "ifrnetl_flow.onnx");
        cfg.engine_dir = PathToUtf8(engines);

        FilmCore core;
        const auto t0 = Clock::now();
        core.Init(cfg, [](const std::string& m) { std::printf("  %s\n", m.c_str()); });
        const NetGeometry& g = core.geometry();
        std::printf("core ready in %.1f s: %dx%d, network %dx%d (padded %dx%d)\n", Ms(t0, Clock::now()) / 1000, W,
                    H, g.nw, g.nh, g.pw, g.ph);

        const size_t luma = static_cast<size_t>(W) * H, frame = luma + luma / 2;
        const size_t plane = static_cast<size_t>(g.pw) * g.ph;
        const size_t pitch = W * sizeof(uint16_t);
        std::vector<uint16_t> out(frame);
        bool ok = TestSameButLight();
        ok &= TestMoveOn();
        ok &= TestRepair(cfg);
        ok &= TestWhipPan(cfg);
        double worst_full = 999;

        std::vector<fs::path> pairs;
        for (const auto& e : fs::directory_iterator(ref))
            if (e.is_directory() && e.path().filename().string().rfind("pair_", 0) == 0) pairs.push_back(e.path());
        std::sort(pairs.begin(), pairs.end());

        for (const fs::path& dir : pairs) {
            std::printf("%s\n", dir.filename().string().c_str());
            auto a = ReadBin<uint16_t>(dir / "a.p010", frame);
            auto b = ReadBin<uint16_t>(dir / "b.p010", frame);
            core.Upload(0, a.data(), pitch, a.data() + luma, pitch);
            core.Upload(1, b.data(), pitch, b.data() + luma, pitch);
            core.Prepare(0);
            core.Prepare(1);

            // 1. conversion
            auto net_ref = ReadBin<float>(dir / "net_a.f32", 3 * plane);
            std::vector<float> net(3 * plane);
            FILMFI_CUDA(cudaMemcpyAsync(net.data(), core.net_input(0), net.size() * sizeof(float),
                                        cudaMemcpyDeviceToHost, core.stream()));
            core.Sync();
            double maxd = 0;
            for (size_t i = 0; i < net.size(); ++i) maxd = std::max(maxd, static_cast<double>(std::fabs(net[i] - net_ref[i])));
            const bool conv_ok = maxd < 1e-4;
            ok &= conv_ok;
            std::printf("  convert  max |diff| %.2e  %s\n", maxd, conv_ok ? "ok" : "FAIL");

            std::map<double, fs::path> outs;
            for (const auto& e : fs::directory_iterator(dir)) {
                const std::string n = e.path().filename().string();
                if (n.rfind("out_t", 0) == 0) outs[std::stod(n.substr(5, n.size() - 10))] = e.path();
            }

            // 2. derive + warp with the reference flows
            auto fm_ref = ReadBin<float>(dir / "fm05.f32", 5 * plane);
            core.SetPairFlow(0, 1, fm_ref.data());
            {
                // Reference statistics of this case in meta.json.
                const std::string name = dir.filename().string();
                const size_t at = meta.find("\"" + name + "\"");
                const std::string cs = at == std::string::npos ? std::string() : meta.substr(at, meta.find('}', meta.find("\"stats\"", at)) - at);
                const PairStats st = core.Stats(0);
                if (cs.find("\"stats\"") == std::string::npos) {
                    std::printf("  stats    no reference (old export)\n");
                } else {
                    auto ref_of = [&](const char* k) { return std::stod(JsonValue(cs, k)); };
                    auto rel = [](double a, double b) { return std::fabs(a - b) / std::max(std::fabs(b), 1e-6); };
                    const double bin = kMotionMax / kMotionBins;
                    const bool pass = rel(st.raw_err, ref_of("raw_err")) < 1e-3 && rel(st.warp_err, ref_of("warp_err")) < 1e-3 &&
                                      std::fabs(st.hist_corr - ref_of("hist_corr")) < 1e-4 &&
                                      std::fabs(st.motion_p50 - ref_of("motion_p50")) <= bin &&
                                      std::fabs(st.motion_p95 - ref_of("motion_p95")) <= bin;
                    ok &= pass;
                    std::printf("  stats    raw %.5f/%.5f warp %.5f/%.5f hist %.5f/%.5f p50 %.5f/%.5f p95 %.5f/%.5f  %s\n",
                                st.raw_err, ref_of("raw_err"), st.warp_err, ref_of("warp_err"), st.hist_corr,
                                ref_of("hist_corr"), st.motion_p50, ref_of("motion_p50"), st.motion_p95,
                                ref_of("motion_p95"), pass ? "ok" : "FAIL");
                }
                core.DownloadFrame(1, out.data(), pitch, out.data() + luma, pitch);
                const bool same = out == b;
                ok &= same;
                std::printf("  frame    DownloadFrame %s\n", same ? "identical ok" : "differs FAIL");
            }
            for (const auto& [t, path] : outs) {
                core.Synthesize(0, t);
                core.Download(out.data(), pitch, out.data() + luma, pitch);
                const Compare c = ComparePlanes(out, ReadBin<uint16_t>(path, frame), luma);
                const bool pass = c.psnr >= 60.0;
                ok &= pass;
                std::printf("  warp     t=%.2f  Y %6.1f dB  UV %6.1f dB  max diff %d  differing %.4f%%  %s\n", t,
                            c.psnr_y, c.psnr_uv, c.max_diff, 100 * c.differing, pass ? "ok" : "FAIL");
                for (const SoftEdges edges : {SoftEdges::All, SoftEdges::Borders}) {
                    const char* kind = edges == SoftEdges::All ? "soft" : "borders";
                    const fs::path soft = dir / (kind + path.filename().string().substr(3));
                    if (!fs::exists(soft)) continue;  // old export
                    core.Synthesize(0, t, -1, 0, edges);
                    core.Download(out.data(), pitch, out.data() + luma, pitch);
                    const Compare e = ComparePlanes(out, ReadBin<uint16_t>(soft, frame), luma);
                    const bool soft_ok = e.psnr >= 60.0;
                    ok &= soft_ok;
                    std::printf("  %-8s t=%.2f  Y %6.1f dB  UV %6.1f dB  max diff %d  differing %.4f%%  %s\n", kind, t,
                                e.psnr_y, e.psnr_uv, e.max_diff, 100 * e.differing, soft_ok ? "ok" : "FAIL");
                }
            }

            // Film grain kept in place: always, with the second round for coarse noise, and with the grain of a film without any.
            for (const auto& [t, path] : outs)
                for (const bool coarse : {false, true}) {
                    const fs::path file = dir / ((coarse ? "coarse" : "grain") + path.filename().string().substr(3));
                    if (!fs::exists(file)) continue;  // old export
                    core.SetGrain(true, 0.0, 1.0);
                    core.Synthesize(0, t);
                    if (coarse) {  // decided by the pair before, here the same one
                        core.SetGrain(true, 0.0, 0.0);
                        core.Synthesize(0, t);
                    }
                    core.Download(out.data(), pitch, out.data() + luma, pitch);
                    const Compare c = ComparePlanes(out, ReadBin<uint16_t>(file, frame), luma);
                    const double level = 255.0 * core.GrainLevel();
                    bool pass = c.psnr_y >= 60.0 && c.psnr_uv >= 60.0;
                    core.SetGrain(true, 1.0);  // no film has so much: as without the option
                    core.Synthesize(0, t);
                    core.Download(out.data(), pitch, out.data() + luma, pitch);
                    pass &= ComparePlanes(out, ReadBin<uint16_t>(path, frame), luma).psnr >= 60.0;
                    core.SetGrain(false);
                    ok &= pass;
                    std::printf("  %s   t=%.2f  Y %6.1f dB  UV %6.1f dB  max diff %d  differing %.4f%%  level %.2f / 255  %s\n",
                                coarse ? "coarse" : "grain ", t, c.psnr_y, c.psnr_uv, c.max_diff, 100 * c.differing, level, pass ? "ok" : "FAIL");
                }

            // 2a. blend without motion, against a double-precision version on the CPU
            for (const Curve curve : {Curve::PQ, Curve::Gamma, Curve::HLG})
                for (const double w : {0.25, 0.75}) {
                    core.Blend(0, w, curve);
                    core.Download(out.data(), pitch, out.data() + luma, pitch);
                    int diff = 0;
                    const auto ref_blend = BlendRef(a, b, W, H, w, MatrixCoeffs(cfg.matrix), curve);
                    for (size_t i = 0; i < frame; ++i)
                        if (ref_blend[i] != 0xffff)
                            diff = std::max(diff, std::abs(static_cast<int>(out[i] >> 6) - static_cast<int>(ref_blend[i])));
                    const bool pass = diff <= 1;
                    ok &= pass;
                    std::printf("  blend    w=%.2f curve %d  max diff %d  %s\n", w, static_cast<int>(curve), diff,
                                pass ? "ok" : "FAIL");
                }
            // The same with both frames moved towards each other first: equal to the blend of two intermediate frames.
            {
                core.SetPairFlow(0, 0, fm_ref.data());
                std::vector<uint16_t> ma(frame), mb(frame);
                for (const auto& [t, m] : {std::pair<double, std::vector<uint16_t>*>{0.2, &ma}, {0.85, &mb}}) {
                    core.Synthesize(0, t, -1, 0, SoftEdges::All);
                    core.Download(m->data(), pitch, m->data() + luma, pitch);
                }
                core.Blend(0, 0.25, Curve::PQ, 0.2, 0.85, SoftEdges::All);
                core.Download(out.data(), pitch, out.data() + luma, pitch);
                int diff = 0;
                const auto want = BlendRef(ma, mb, W, H, 0.25, MatrixCoeffs(cfg.matrix), Curve::PQ);
                for (size_t i = 0; i < frame; ++i)
                    if (want[i] != 0xffff) diff = std::max(diff, std::abs(static_cast<int>(out[i] >> 6) - static_cast<int>(want[i])));
                ok &= diff <= 1;
                std::printf("  blend    of moved frames  max diff %d  %s\n", diff, diff <= 1 ? "ok" : "FAIL");
            }
            core.SetPairFlow(0, 0, fm_ref.data());
            core.Blend(0, 0.75, Curve::PQ);
            core.Download(out.data(), pitch, out.data() + luma, pitch);
            ok &= out == a;
            std::printf("  blend    of a frame with itself %s\n", out == a ? "identical ok" : "differs FAIL");
            core.SetPairFlow(0, 1, fm_ref.data());

            // 2b. camera-motion fit on the reference flows
            if (fs::exists(dir / "fm_cam.f32")) {
                const std::string name = dir.filename().string();
                const size_t at = meta.find("\"" + name + "\"");
                const size_t cam_at = meta.find("\"camera\"", at);
                const std::string cs = meta.substr(cam_at, meta.find('}', cam_at) - cam_at);
                const bool ref_valid = JsonValue(cs, "valid") == "true";
                const double ref_used = std::stod(JsonValue(cs, "used"));
                auto cam_ref = ReadBin<float>(dir / "fm_cam.f32", 5 * plane);
                core.SetPairFlow(0, 1, fm_ref.data());
                core.Stats(0);
                const auto c0 = Clock::now();
                core.CameraFit(0);
                const CameraInfo ci = core.Camera(0);
                const double ms = Ms(c0, Clock::now());
                std::vector<float> fm(5 * plane);
                FILMFI_CUDA(cudaMemcpyAsync(fm.data(), core.pair_flow(), fm.size() * sizeof(float),
                                            cudaMemcpyDeviceToHost, core.stream()));
                core.Sync();
                double sum = 0, mx = 0;
                size_t n = 0, big = 0;
                for (int y = 0; y < g.nh; ++y)
                    for (int x = 0; x < g.nw; ++x)
                        for (int c = 0; c < 4; ++c, ++n) {
                            const size_t i = static_cast<size_t>(c) * plane + static_cast<size_t>(y) * g.pw + x;
                            const double d = std::fabs(fm[i] - cam_ref[i]);
                            sum += d;
                            mx = std::max(mx, d);
                            big += d > 0.05;
                        }
                const bool pass = ci.valid == ref_valid && std::fabs(ci.used - ref_used) < 0.02 && sum / n < 0.005 &&
                                  static_cast<double>(big) / n < 0.005;
                ok &= pass;
                std::printf("  camera   %s/%s inliers %.3f used %.3f/%.3f, flows mean |diff| %.5f px max %.3f, "
                            "> 0.05 px %.3f%%, %.2f ms  %s\n",
                            ci.valid ? "fit" : "none", ref_valid ? "fit" : "none", ci.inliers, ci.used, ref_used,
                            sum / n, mx, 100.0 * big / n, ms, pass ? "ok" : "FAIL");
            }

            // 3. full chain with TensorRT
            core.Analyze(0, 1);
            std::vector<float> fm(5 * plane);
            FILMFI_CUDA(cudaMemcpyAsync(fm.data(), core.pair_flow(), fm.size() * sizeof(float), cudaMemcpyDeviceToHost,
                                        core.stream()));
            core.Sync();
            double flow_err = 0, flow_max = 0, mask_err = 0;
            size_t n = 0;
            for (int y = 0; y < g.nh; ++y)
                for (int x = 0; x < g.nw; ++x, ++n) {
                    const size_t i = static_cast<size_t>(y) * g.pw + x;
                    for (int c = 0; c < 4; ++c) {
                        const double d = std::fabs(fm[c * plane + i] - fm_ref[c * plane + i]);
                        flow_err += d;
                        flow_max = std::max(flow_max, d);
                    }
                    mask_err += std::fabs(fm[4 * plane + i] - fm_ref[4 * plane + i]);
                }
            std::printf("  flows    mean |diff| %.4f px  max %.2f px (network pixels), mask mean |diff| %.4f\n",
                        flow_err / (4.0 * n), flow_max, mask_err / n);
            for (const auto& [t, path] : outs) {
                core.Synthesize(0, t);
                core.Download(out.data(), pitch, out.data() + luma, pitch);
                const Compare c = ComparePlanes(out, ReadBin<uint16_t>(path, frame), luma);
                const bool pass = c.psnr_y >= 45.0 && c.psnr_uv >= 45.0;
                ok &= pass;
                worst_full = std::min(worst_full, std::min(c.psnr_y, c.psnr_uv));
                std::printf("  full     t=%.2f  Y %6.1f dB  UV %6.1f dB  max diff %d  %s\n", t, c.psnr_y, c.psnr_uv,
                            c.max_diff, pass ? "ok" : "FAIL");
            }
        }

        // Without the memory for the film grain: as without the option, and the core goes on.
        if (!pairs.empty() && fs::exists(pairs[0] / "out_t0.20.p010")) {
            const fs::path& dir = pairs[0];
            const auto a = ReadBin<uint16_t>(dir / "a.p010", frame), b = ReadBin<uint16_t>(dir / "b.p010", frame);
            CoreConfig more = cfg;
            more.slots = 4;
            FilmCore poor;
            poor.Init(more, nullptr);
            poor.test_fail_grain = true;
            poor.Upload(0, a.data(), pitch, a.data() + luma, pitch);
            poor.Upload(1, b.data(), pitch, b.data() + luma, pitch);
            poor.Prepare(0);
            poor.Prepare(1);
            poor.SetPairFlow(0, 1, ReadBin<float>(dir / "fm05.f32", 5 * plane).data());
            poor.SetGrain(true, 0.0);
            bool pass = true;
            for (int i = 0; i < 2; ++i) {
                poor.Synthesize(0, 0.2);
                poor.Download(out.data(), pitch, out.data() + luma, pitch);
                pass &= !poor.GrainError().empty() && ComparePlanes(out, ReadBin<uint16_t>(dir / "out_t0.20.p010", frame), luma).psnr >= 60.0;
            }
            ok &= pass;
            std::printf("no memory for the film grain  %s\n", pass ? "ok" : "FAIL");

            // Weak grain: what is on stays on for a little less within a shot. The same frames in slots 0, 1, 2, 3 (no gap).
            poor.test_fail_grain = false;
            poor.SetGrain(true, 0.0, 1.0);
            poor.Synthesize(0, 0.2);
            const double level = poor.GrainLevel();
            if (level > 1e-4) {
                const auto step = [&](int from, double least) {
                    const int to = from + 1;
                    const auto& f = to % 2 ? b : a;
                    poor.Upload(to, f.data(), pitch, f.data() + luma, pitch);
                    poor.Prepare(to);
                    poor.SetPairFlow(from, to, ReadBin<float>(dir / "fm05.f32", 5 * plane).data());
                    poor.SetGrain(true, least, 1.0);
                    const FilmCore::GrainUse use = poor.PlanGrain(0);
                    poor.Synthesize(0, 0.2);
                    return use;
                };
                const bool on = step(1, level / 0.9) == FilmCore::GrainUse::Fine;   // was on
                poor.SetGrain(true, 1.0, 1.0);
                poor.Synthesize(0, 0.2);                                             // now off
                const double last = poor.GrainLevel();                               // the pair the other way round
                const bool off = step(2, last / 0.9) == FilmCore::GrainUse::Little;
                ok &= on && off;
                std::printf("weak grain stays on %s, off %s (%.2f, %.2f / 255)\n", on ? "ok" : "FAIL", off ? "ok" : "FAIL", 255 * level, 255 * last);
            }
        }

        // Weak grain in the chroma: left alone in pairs that follow each other, with the luma as always.
        if (!pairs.empty() && fs::exists(pairs[0] / "grain_t0.20.p010")) {
            const fs::path& dir = pairs[0];
            const std::vector<uint16_t> frames[2] = {ReadBin<uint16_t>(dir / "a.p010", frame), ReadBin<uint16_t>(dir / "b.p010", frame)};
            const auto flow = ReadBin<float>(dir / "fm05.f32", 5 * plane);
            CoreConfig more = cfg;
            more.slots = 4;
            FilmCore c;
            c.Init(more, nullptr);
            int last = 0;
            const auto upload = [&](int slot) {
                const auto& f = frames[slot % 2];
                c.Upload(slot, f.data(), pitch, f.data() + luma, pitch);
                c.Prepare(slot);
            };
            const auto render = [&](bool on, double chroma) {
                c.SetGrain(on, 0.0, 1.0, chroma);
                c.Synthesize(0, 0.2);
                c.Download(out.data(), pitch, out.data() + luma, pitch);
                return out;
            };
            const auto next = [&](double chroma) {  // the pair after the last one
                const int to = (last + 1) % 4;
                upload(to);
                c.SetPairFlow(last, to, flow.data());
                last = to;
                render(true, chroma);
                return c.ChromaGrainSplit();
            };
            upload(0);
            bool pass = next(1.0) && ComparePlanes(out, ReadBin<uint16_t>(dir / "grain_t0.20.p010", frame), luma).psnr >= 60.0;  // a gap before it
            pass &= !next(1.0);
            const std::vector<uint16_t> left = out, plain = render(false, 1.0), split = render(true, 1.0);  // the last one: a gap
            pass &= c.ChromaGrainSplit() && std::equal(left.begin(), left.begin() + luma, split.begin()) &&
                    std::equal(left.begin() + luma, left.end(), plain.begin() + luma);
            // Within a shot: on stays on for a little less, off stays off, and it comes back with enough grain.
            pass &= next(0.0);
            const double level = c.ChromaGrainLevel();
            bool weak = true;
            if (level > 1e-4) {
                weak = next(level / 0.9) && !next(1.0);
                for (int i = 0; i < 5; ++i) weak &= !next(c.ChromaGrainLevel() / 0.9);  // measured anew in between
                weak &= next(c.ChromaGrainLevel() / 1.1);
            }
            ok &= pass && weak;
            std::printf("weak grain in the chroma left alone %s, limits %s (%.2f / 255)\n", pass ? "ok" : "FAIL", weak ? "ok" : "FAIL", 255 * level);
        }

        // Chroma with grain only in a lit tenth of the picture: weak on the mean, but separated.
        {
            CoreConfig more = cfg;
            more.slots = 4;
            FilmCore c;
            c.Init(more, nullptr);
            std::mt19937 random(1);
            std::normal_distribution<float> noise(0.0f, 3.0f * 4.0f);  // 10 bits
            bool pass = true;
            for (const bool grainy : {true, false}) {
                for (int slot = 0; slot < 3; ++slot) {
                    std::vector<uint16_t> f(frame, 512 << 6);
                    for (size_t i = 0; i < luma; ++i) f[i] = static_cast<uint16_t>((i % W < W / 10 ? 700 : 200) << 6);
                    if (grainy)
                        for (size_t i = luma; i < frame; ++i)
                            if ((i - luma) % W < W / 10) f[i] = static_cast<uint16_t>(std::lround(512.0f + noise(random)) << 6);
                    c.Upload(slot, f.data(), pitch, f.data() + luma, pitch);
                    c.Prepare(slot);
                    if (slot) {
                        c.SetPairFlow(slot - 1, slot, std::vector<float>(5 * plane, 0.0f).data());
                        c.SetGrain(true, 0.0, 1.0);
                        c.Synthesize(0, 0.5);
                    }
                }
                pass &= c.ChromaGrainSplit() == grainy;
                std::printf("chroma grain %s: %.2f / 255  %s\n", grainy ? "in a tenth of the picture" : "nowhere", 255 * c.ChromaGrainLevel(),
                            c.ChromaGrainSplit() == grainy ? "ok" : "FAIL");
            }
            ok &= pass;
        }

        // Film grain with 8-bit frames (NV12), where the source has no more than 8 bits: the same but for the rounding.
        for (const fs::path& dir : pairs) {
            auto a = ReadBin<uint16_t>(dir / "a.p010", frame), b = ReadBin<uint16_t>(dir / "b.p010", frame);
            const auto whole = [](uint16_t v) { return v % 256 == 0; };
            const fs::path file = dir / "grain_t0.20.p010";
            if (!fs::exists(file) || !std::all_of(a.begin(), a.end(), whole) || !std::all_of(b.begin(), b.end(), whole)) continue;
            CoreConfig cfg8 = cfg;
            cfg8.nv12 = true;
            FilmCore core8;
            core8.Init(cfg8, nullptr);
            std::vector<uint8_t> a8(frame), b8(frame), out8(frame);
            for (size_t i = 0; i < frame; ++i) {
                a8[i] = static_cast<uint8_t>(a[i] >> 8);
                b8[i] = static_cast<uint8_t>(b[i] >> 8);
            }
            core8.Upload(0, a8.data(), W, a8.data() + luma, W);
            core8.Upload(1, b8.data(), W, b8.data() + luma, W);
            core8.Prepare(0);
            core8.Prepare(1);
            core8.SetPairFlow(0, 1, ReadBin<float>(dir / "fm05.f32", 5 * plane).data());
            core8.SetGrain(true, 0.0);
            core8.Synthesize(0, 0.2);
            core8.Download(out8.data(), W, out8.data() + luma, W);
            const auto want = ReadBin<uint16_t>(file, frame);
            for (const auto& [name, from, to] : {std::tuple{"Y", size_t{0}, luma}, std::tuple{"UV", luma, frame}}) {
                double sum = 0, mean = 0;
                for (size_t i = from; i < to; ++i) {
                    const double d = out8[i] - (want[i] >> 6) / 4.0;
                    sum += d * d;
                    mean += d;
                }
                const double rms = std::sqrt(sum / (to - from));
                mean /= to - from;
                const bool pass = rms < 0.6 && std::fabs(mean) < 0.05;  // one rounding: 0.3
                ok &= pass;
                std::printf("%s 8 bits: grain, %s rms %.3f of 255, mean %.4f  %s\n", dir.filename().string().c_str(), name, rms, mean, pass ? "ok" : "FAIL");
            }
        }

        // Timing of the camera-motion fit with fewer iterations (first pair, reference flows).
        if (cam_bench > 0 && !pairs.empty()) {
            auto a = ReadBin<uint16_t>(pairs[0] / "a.p010", frame);
            auto b = ReadBin<uint16_t>(pairs[0] / "b.p010", frame);
            auto fm_ref = ReadBin<float>(pairs[0] / "fm05.f32", 5 * plane);
            core.Upload(0, a.data(), pitch, a.data() + luma, pitch);
            core.Upload(1, b.data(), pitch, b.data() + luma, pitch);
            core.Prepare(0);
            core.Prepare(1);
            const CameraParams def;
            for (auto [iters, refine] : {std::pair{def.iters, def.refine}, std::pair{3, 3}, std::pair{3, 2},
                                         std::pair{5, 0}, std::pair{0, 0}}) {
                CameraParams p = def;
                p.iters = iters;
                p.refine = refine;
                core.SetCameraParams(p);
                double ms = 0;
                for (int i = 0; i < cam_bench + 2; ++i) {
                    core.SetPairFlow(0, 1, fm_ref.data());
                    core.Sync();
                    const auto c0 = Clock::now();
                    core.CameraFit(0);
                    core.Sync();
                    if (i >= 2) ms += Ms(c0, Clock::now());
                }
                std::printf("camera fit iters %d refine %d: %.2f ms\n", iters, refine, ms / cam_bench);
            }
            core.SetCameraParams(def);
        }

        // Timing: one source frame of 23.976 -> 59.94 (two new output frames per source frame on average:
        // t = 0.4 and 0.8 here), host memory pinned like in the filter.
        if (bench > 0 && !pairs.empty()) {
            auto a = ReadBin<uint16_t>(pairs[0] / "a.p010", frame);
            PinnedBuffer src(frame * sizeof(uint16_t)), dst(frame * sizeof(uint16_t));
            std::memcpy(src.get(), a.data(), frame * sizeof(uint16_t));
            auto* s = static_cast<uint16_t*>(src.get());
            auto* d = static_cast<uint16_t*>(dst.get());
            double t_up = 0, t_prep = 0, t_flow = 0, t_syn = 0, t_down = 0, t_soft = 0, t_borders = 0, t_past = 0, t_grain = 0, t_coarse = 0;
            for (int i = 0; i < bench + 3; ++i) {
                const int cur = (i + 1) % 3, prev = i % 3;
                const auto c0 = Clock::now();
                core.Upload(cur, s, pitch, s + luma, pitch);
                core.Sync();
                const auto c1 = Clock::now();
                core.Prepare(cur);
                core.Sync();
                const auto c2 = Clock::now();
                core.Analyze(prev, cur);
                core.Sync();
                const auto c3 = Clock::now();
                double syn = 0, down = 0;
                for (double t : {0.4, 0.8}) {
                    const auto s0 = Clock::now();
                    core.Synthesize(0, t);
                    core.Sync();
                    const auto s1 = Clock::now();
                    core.Download(d, pitch, d + luma, pitch);
                    const auto s2 = Clock::now();
                    syn += Ms(s0, s1);
                    down += Ms(s1, s2);
                }
                const auto e0 = Clock::now();
                for (double t : {0.4, 0.8}) core.Synthesize(0, t, -1, 0, SoftEdges::All);
                core.Sync();
                const auto e1 = Clock::now();
                for (double t : {0.4, 0.8}) core.Synthesize(0, t, -1, 0, SoftEdges::Borders);
                core.Sync();
                const auto p2 = Clock::now();
                for (double t : {1.4, 1.8}) core.Synthesize(0, t, -1, 0, SoftEdges::Borders);
                core.Sync();
                const auto e2 = Clock::now();
                core.SetGrain(true, 0.0, 1.0, 0.0);
                for (double t : {0.4, 0.8}) core.Synthesize(0, t);
                core.Sync();
                const auto e3 = Clock::now();
                core.SetGrain(true, 0.0, 0.0);
                for (double t : {0.4, 0.8}) core.Synthesize(0, t);
                core.Sync();
                core.SetGrain(false);
                const double soft_ms = Ms(e0, e1), borders_ms = Ms(e1, p2), past_ms = Ms(p2, e2), grain_ms = Ms(e2, e3), coarse_ms = Ms(e3, Clock::now());
                if (i >= 3) {  // warm-up
                    t_soft += soft_ms;
                    t_borders += borders_ms;
                    t_past += past_ms;
                    t_grain += grain_ms;
                    t_coarse += coarse_ms;
                    t_up += Ms(c0, c1);
                    t_prep += Ms(c1, c2);
                    t_flow += Ms(c2, c3);
                    t_syn += syn;
                    t_down += down;
                }
            }
            // Pairs that follow each other, without the split of the chroma.
            double t_luma = 0;
            core.SetGrain(true, 0.0, 1.0, 1.0);
            for (int i = 0; i < bench + 3; ++i) {
                core.Analyze(i % 3, (i + 1) % 3);
                core.Sync();
                const auto c0 = Clock::now();
                for (double t : {0.4, 0.8}) core.Synthesize(0, t);
                core.Sync();
                if (i >= 3) t_luma += Ms(c0, Clock::now());
            }
            core.SetGrain(false);
            const double nb = bench;
            const double total = (t_up + t_prep + t_flow + t_syn + t_down) / nb;
            std::printf("timing per source frame (24 -> 60, 2 new frames), mean of %d:\n", bench);
            std::printf("  upload %.2f ms, convert+encoder %.2f ms, flow net %.2f ms, 2x derive+warp %.2f ms, "
                        "2x download %.2f ms\n",
                        t_up / nb, t_prep / nb, t_flow / nb, t_syn / nb, t_down / nb);
            std::printf("  2x derive+warp with soft edges (very fast motion) %.2f ms, only where two motions meet %.2f ms\n", t_soft / nb,
                        t_borders / nb);
            std::printf("  2x moved on past the pair (before a cut), soft edges where two motions meet %.2f ms\n", t_past / nb);
            std::printf("  2x derive+warp with film grain kept in place %.2f ms, in the luma only %.2f ms, coarse noise too %.2f ms\n",
                        t_grain / nb, t_luma / nb, t_coarse / nb);
            std::printf("  total %.2f ms of 41.7 ms (%.0f %%)\n", total, 100 * total / 41.7);
        }

        std::printf("%s (worst full-chain PSNR %.1f dB)\n", ok ? "PASS" : "FAIL", worst_full);
        return ok ? 0 : 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
