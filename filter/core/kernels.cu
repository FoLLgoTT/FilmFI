// CUDA kernels of the core. The arithmetic mirrors filmvfi/core_ref.py step by step (same operation
// order as the PyTorch kernels it uses), so the test can demand near bit-exact results:
//   avg_pool2d                          -> box average in YuvToNetKernel
//   F.interpolate(bilinear, ac=False)   -> UpsampleFm
//   F.grid_sample(bilinear, border, ac=True) via ops.backwarp -> SampleCoord/Bilinear
#define FILMFI_FILE "kernels.cu"
#include "kernels.h"
#include "cuda_util.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>

namespace filmfi {

YuvCoeffs MatrixCoeffs(Matrix m) {
    const double kr = m == Matrix::BT2020 ? 0.2627 : m == Matrix::BT709 ? 0.2126 : 0.299;
    const double kb = m == Matrix::BT2020 ? 0.0593 : m == Matrix::BT709 ? 0.0722 : 0.114;
    const double kg = 1.0 - kr - kb;
    const double a = 2.0 * (1.0 - kr), d = 2.0 * (1.0 - kb);
    return {static_cast<float>(a), static_cast<float>(d * kb / kg), static_cast<float>(a * kr / kg),
            static_cast<float>(d)};
}

// Named (not anonymous): nvcc emits static host stubs for kernels in anonymous namespaces (C4211).
namespace kdetail {

constexpr int kBlockX = 32, kBlockY = 8;

dim3 Grid(int w, int h) { return dim3((w + kBlockX - 1) / kBlockX, (h + kBlockY - 1) / kBlockY); }

__device__ __forceinline__ const char* Row(const void* base, size_t pitch, int y) {
    return static_cast<const char*>(base) + y * pitch;
}
__device__ __forceinline__ char* Row(void* base, size_t pitch, int y) { return static_cast<char*>(base) + y * pitch; }

// Sample in the format's own code values: 10 bit for P010 (value / 64, like the reference), 8 bit for NV12.
__device__ __forceinline__ float Load(const char* row, int i, bool nv12) {
    return nv12 ? static_cast<float>(reinterpret_cast<const uint8_t*>(row)[i])
                : static_cast<float>(reinterpret_cast<const uint16_t*>(row)[i]) / 64.0f;
}
// Sample as a 10-bit code value (network input).
__device__ __forceinline__ float Load10(const char* row, int i, bool nv12) {
    return nv12 ? static_cast<float>(reinterpret_cast<const uint8_t*>(row)[i]) * 4.0f
                : static_cast<float>(reinterpret_cast<const uint16_t*>(row)[i]) / 64.0f;
}

// backwarp: sample position x + flow, normalised and unnormalised exactly like ops.backwarp and
// grid_sample(align_corners=True) do, then clamped to the border.
struct Sampler {
    float norm;     // 2 / (size - 1), as float like the PyTorch scalar
    float size_m1;  // size - 1
};

__device__ __forceinline__ float SampleCoord(int x, float flow, Sampler s) {
    const float g = (static_cast<float>(x) + flow) * s.norm - 1.0f;
    const float c = ((g + 1.0f) / 2.0f) * s.size_m1;
    return fminf(s.size_m1, fmaxf(c, 0.0f));
}

// Bilinear weights and the four taps (grid_sample order nw, ne, sw, se; taps outside are skipped).
struct Taps {
    int x0, y0;
    float nw, ne, sw, se;
    bool in_e, in_s;  // x0 + 1 < w, y0 + 1 < h
};

__device__ __forceinline__ Taps MakeTaps(float ix, float iy, int w, int h) {
    Taps t;
    const float fx = floorf(ix), fy = floorf(iy);
    t.x0 = static_cast<int>(fx);
    t.y0 = static_cast<int>(fy);
    const float x1 = fx + 1.0f, y1 = fy + 1.0f;
    t.nw = (x1 - ix) * (y1 - iy);
    t.ne = (ix - fx) * (y1 - iy);
    t.sw = (x1 - ix) * (iy - fy);
    t.se = (ix - fx) * (iy - fy);
    t.in_e = t.x0 + 1 < w;
    t.in_s = t.y0 + 1 < h;
    return t;
}

// Float plane with row stride `stride` (elements).
__device__ __forceinline__ float Bilinear(const float* p, size_t stride, const Taps& t) {
    const float* r0 = p + static_cast<size_t>(t.y0) * stride;
    float v = 0.0f;
    v += r0[t.x0] * t.nw;
    if (t.in_e) v += r0[t.x0 + 1] * t.ne;
    if (t.in_s) {
        const float* r1 = r0 + stride;
        v += r1[t.x0] * t.sw;
        if (t.in_e) v += r1[t.x0 + 1] * t.se;
    }
    return v;
}

// Bilinear sample of a frame in its own code values, by the texture units: much faster than four reads. They weigh in
// steps of 1/256 pixel, so that few pixels differ, by one code value.
__device__ __forceinline__ float CodeValues(bool nv12) { return nv12 ? 255.0f : 65535.0f / 64.0f; }
__device__ __forceinline__ float SampleLuma(const YuvFrame& f, float x, float y, bool nv12) {
    return CodeValues(nv12) * tex2D<float>(f.y_tex, x + 0.5f, y + 0.5f);
}
__device__ __forceinline__ float2 SampleChroma(const YuvFrame& f, float x, float y, bool nv12) {
    const float2 v = tex2D<float2>(f.uv_tex, x + 0.5f, y + 0.5f);
    return make_float2(CodeValues(nv12) * v.x, CodeValues(nv12) * v.y);
}

// Antialiased bilinear weights for output index i (PyTorch's upsample_bilinear2d_aa: triangle
// filter widened by the scale, weights normalised).
constexpr int kMaxTaps = 34;  // 2 * scale + 1 at most, for scales up to 16
struct AaSpan {
    int min, size;
    float w[kMaxTaps];
};

__device__ __forceinline__ void AaWeights(int i, float scale, int in_size, AaSpan& s) {
    const float support = scale >= 1.0f ? scale : 1.0f;
    const float invscale = scale >= 1.0f ? 1.0f / scale : 1.0f;
    const float center = scale * (static_cast<float>(i) + 0.5f);
    s.min = max(static_cast<int>(center - support + 0.5f), 0);
    s.size = min(min(static_cast<int>(center + support + 0.5f), in_size) - s.min, kMaxTaps);
    float total = 0.0f;
    for (int j = 0; j < s.size; ++j) {
        float x = fabsf((static_cast<float>(j + s.min) - center + 0.5f) * invscale);
        const float w = x < 1.0f ? 1.0f - x : 0.0f;
        s.w[j] = w;
        total += w;
    }
    if (total != 0.0f)
        for (int j = 0; j < s.size; ++j) s.w[j] /= total;
}

// One channel of a plane (ch interleaved channels) at a network pixel, 10-bit code values.
__device__ __forceinline__ float AaSample(const void* plane, size_t pitch, int ch, int c, const AaSpan& sx,
                                          const AaSpan& sy, bool nv12) {
    float out = 0.0f;
    for (int yy = 0; yy < sy.size; ++yy) {
        const char* r = Row(plane, pitch, sy.min + yy);
        float t = 0.0f;
        for (int xx = 0; xx < sx.size; ++xx) t += sx.w[xx] * Load10(r, (sx.min + xx) * ch + c, nv12);
        out += t * sy.w[yy];
    }
    return out;
}

__global__ void YuvToNetKernel(YuvFrame src, NetGeometry g, YuvCoeffs c, float* out) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= g.pw || y >= g.ph) return;
    const size_t plane = static_cast<size_t>(g.pw) * g.ph;
    const size_t i = static_cast<size_t>(y) * g.pw + x;
    if (x >= g.nw || y >= g.nh) {
        out[i] = 0.0f;
        out[i + plane] = 0.0f;
        out[i + 2 * plane] = 0.0f;
        return;
    }
    float ys = 0.0f, cbs = 0.0f, crs = 0.0f;
    if (g.box > 0) {
        const int k = g.box, kc = g.box / 2;
        for (int dy = 0; dy < k; ++dy) {
            const char* r = Row(src.y, src.y_pitch, y * k + dy);
            for (int dx = 0; dx < k; ++dx) ys += Load10(r, x * k + dx, g.nv12);
        }
        for (int dy = 0; dy < kc; ++dy) {
            const char* r = Row(src.uv, src.uv_pitch, y * kc + dy);
            for (int dx = 0; dx < kc; ++dx) {
                cbs += Load10(r, 2 * (x * kc + dx), g.nv12);
                crs += Load10(r, 2 * (x * kc + dx) + 1, g.nv12);
            }
        }
        if (k > 1) ys /= static_cast<float>(k * k);
        if (kc > 1) {
            cbs /= static_cast<float>(kc * kc);
            crs /= static_cast<float>(kc * kc);
        }
    } else {
        AaSpan sx, sy;
        AaWeights(x, static_cast<float>(g.width) / static_cast<float>(g.nw), g.width, sx);
        AaWeights(y, static_cast<float>(g.height) / static_cast<float>(g.nh), g.height, sy);
        ys = AaSample(src.y, src.y_pitch, 1, 0, sx, sy, g.nv12);
        AaWeights(x, static_cast<float>(g.width / 2) / static_cast<float>(g.nw), g.width / 2, sx);
        AaWeights(y, static_cast<float>(g.height / 2) / static_cast<float>(g.nh), g.height / 2, sy);
        cbs = AaSample(src.uv, src.uv_pitch, 2, 0, sx, sy, g.nv12);
        crs = AaSample(src.uv, src.uv_pitch, 2, 1, sx, sy, g.nv12);
    }
    const float yn = (ys - 64.0f) / 876.0f;
    const float cb = (cbs - 512.0f) / 896.0f;
    const float cr = (crs - 512.0f) / 896.0f;
    out[i] = fminf(fmaxf(yn + c.a * cr, 0.0f), 1.0f);
    out[i + plane] = fminf(fmaxf(yn - c.b * cb - c.c * cr, 0.0f), 1.0f);
    out[i + 2 * plane] = fminf(fmaxf(yn + c.d * cb, 0.0f), 1.0f);
}

__global__ void MotionKernel(const float* fm, int pw, int ph, float* v) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= pw || y >= ph) return;
    const size_t plane = static_cast<size_t>(pw) * ph;
    const size_t i = static_cast<size_t>(y) * pw + x;
    v[i] = fm[i + 2 * plane] - fm[i];
    v[i + plane] = fm[i + 3 * plane] - fm[i + plane];
}

struct DeriveParams {
    float nd;   // -(t - 0.5)
    float nt;   // -t
    float omt;  // 1 - t
    float t;
    float f1;   // 2 * (1 - t)
    int iters;
};

__global__ void DeriveKernel(const float* fm, const float* v, int pw, int ph, Sampler sx, Sampler sy,
                             DeriveParams p, float* out) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= pw || y >= ph) return;
    const size_t plane = static_cast<size_t>(pw) * ph;
    const size_t i = static_cast<size_t>(y) * pw + x;
    // Fixed-point iteration v_t(x) = v(x - (t - 0.5) * v_t(x)), pointwise per pixel.
    float vx = v[i], vy = v[i + plane];
    for (int it = 0; it < p.iters; ++it) {
        const Taps tp = MakeTaps(SampleCoord(x, p.nd * vx, sx), SampleCoord(y, p.nd * vy, sy), pw, ph);
        vx = Bilinear(v, pw, tp);
        vy = Bilinear(v + plane, pw, tp);
    }
    // Endpoint flows from the network's own F_0.5->0 and F_0.5->1 at that position (not +-v: they
    // differ at occlusion edges, and the symmetric version drags edges into the background).
    const Taps tp = MakeTaps(SampleCoord(x, p.nd * vx, sx), SampleCoord(y, p.nd * vy, sy), pw, ph);
    float m = Bilinear(fm + 4 * plane, pw, tp);
    const float w0 = m * p.omt;
    const float w1 = (1.0f - m) * p.t;
    m = w0 / fmaxf(w0 + w1, 1e-6f);
    out[i] = 2.0f * p.t * Bilinear(fm, pw, tp);
    out[i + plane] = 2.0f * p.t * Bilinear(fm + plane, pw, tp);
    out[i + 2 * plane] = p.f1 * Bilinear(fm + 2 * plane, pw, tp);
    out[i + 3 * plane] = p.f1 * Bilinear(fm + 3 * plane, pw, tp);
    out[i + 4 * plane] = m;
}

// ---- Moving on past the pair (LaunchMoveOn) ----
constexpr int kOnBins = 2048, kOnLevels = 12;  // levels down to a single value, so that every hole gets a motion
constexpr float kOnFixed = 1048576.0f;  // sums in whole numbers, so that their order does not matter
constexpr float kOnCovered = 0.35f;     // share of a pixel that has to arrive

// Motion of the second frame's points: as DeriveKernel at t = 1, but from the flow to that frame, which shows them for sure.
__global__ void LastMotionKernel(const float* fm, const float* v, int pw, int ph, Sampler sx, Sampler sy, int iters, float* out) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= pw || y >= ph) return;
    const size_t plane = static_cast<size_t>(pw) * ph, i = static_cast<size_t>(y) * pw + x;
    float vx = v[i], vy = v[i + plane];
    for (int it = 0; it < iters; ++it) {
        const Taps tp = MakeTaps(SampleCoord(x, -0.5f * vx, sx), SampleCoord(y, -0.5f * vy, sy), pw, ph);
        vx = Bilinear(v, pw, tp);
        vy = Bilinear(v + plane, pw, tp);
    }
    const Taps tp = MakeTaps(SampleCoord(x, -0.5f * vx, sx), SampleCoord(y, -0.5f * vy, sy), pw, ph);
    out[i] = 2.0f * Bilinear(fm + 2 * plane, pw, tp);
    out[i + plane] = 2.0f * Bilinear(fm + 3 * plane, pw, tp);
}

__global__ void OnHistKernel(const float* last, int pw, int ph, PictureArea area, MoveOnStats* st) {
    const int x = area.left + blockIdx.x * blockDim.x + threadIdx.x, y = area.top + blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= area.right || y >= area.bottom) return;
    for (int c = 0; c < 2; ++c) {
        const float m = last[(static_cast<size_t>(c) * ph + y) * pw + x];
        atomicAdd(&st->hist[c][static_cast<int>(fminf(fmaxf(2.0f * m + kOnBins / 2 + 0.5f, 0.0f), kOnBins - 1.0f))], 1u);
    }
}

__global__ void OnMedianKernel(MoveOnStats* st) {
    const int c = threadIdx.x;
    unsigned int all = 0, sum = 0;
    for (int i = 0; i < kOnBins; ++i) all += st->hist[c][i];
    int b = 0;
    for (; b < kOnBins - 1; ++b)
        if ((sum += st->hist[c][b]) * 2 >= all) break;
    st->median[c] = 0.5f * (b - kOnBins / 2);
}

// How much a motion differs from the median: e^0 to e^8.
__device__ __forceinline__ float OnFront(float vx, float vy, const MoveOnStats* st, float unit) {
    const float dx = vx - st->median[0], dy = vy - st->median[1];
    return expf(fminf(sqrtf(dx * dx + dy * dy) / unit, 8.0f));
}

__global__ void OnPushKernel(const float* last, NetGeometry g, PictureArea area, float d, float unit, const MoveOnStats* st, unsigned long long* sum, unsigned int* cover) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= g.nw || y >= g.nh || x < area.left || x >= area.right || y < area.top || y >= area.bottom) return;
    const size_t plane = static_cast<size_t>(g.pw) * g.ph, i = static_cast<size_t>(y) * g.pw + x;
    const float vx = last[i], vy = last[i + plane], px = x + d * vx, py = y + d * vy;
    if (!(px > -1.0f && py > -1.0f && px < g.pw && py < g.ph)) return;
    const float front = OnFront(vx, vy, st, unit), fx = floorf(px), fy = floorf(py);
    for (int k = 0; k < 4; ++k) {
        const int tx = static_cast<int>(fx) + (k & 1), ty = static_cast<int>(fy) + (k >> 1);
        if (tx < 0 || ty < 0 || tx >= g.pw || ty >= g.ph) continue;
        const float w = (1.0f - fabsf(px - tx)) * (1.0f - fabsf(py - ty)), q = w * front * kOnFixed;
        const size_t o = static_cast<size_t>(ty) * g.pw + tx;
        const long long part[3] = {static_cast<long long>(q * vx), static_cast<long long>(q * vy), static_cast<long long>(q)};
        for (int c = 0; c < 3; ++c) atomicAdd(&sum[o + c * plane], static_cast<unsigned long long>(part[c]));  // negative ones wrap around
        atomicAdd(&cover[o], static_cast<unsigned int>(w * 65536.0f));
    }
}

// Motion times weight and the weight, 0 where nothing arrived; the background's motion weighs most.
__global__ void OnSeenKernel(const long long* sum, const unsigned int* cover, int pw, int ph, float unit, const MoveOnStats* st, float* out) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= pw || y >= ph) return;
    const size_t plane = static_cast<size_t>(pw) * ph, i = static_cast<size_t>(y) * pw + x;
    float vx = 0.0f, vy = 0.0f, w = 0.0f;
    if (cover[i] > kOnCovered * 65536.0f && sum[i + 2 * plane] > 0) {
        const double q = static_cast<double>(sum[i + 2 * plane]);
        vx = static_cast<float>(sum[i] / q);
        vy = static_cast<float>(sum[i + plane] / q);
        w = 1.0f / OnFront(vx, vy, st, unit);
    }
    out[i] = vx * w;
    out[i + plane] = vy * w;
    out[i + 2 * plane] = w;
}

// Means of 2 x 2; the fourth plane is the share that is known (in the first level: where there is a weight).
__global__ void OnDownKernel(const float* in, int w, int h, bool first, float* out) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y, ow = (w + 1) / 2, oh = (h + 1) / 2;
    if (x >= ow || y >= oh) return;
    const size_t plane = static_cast<size_t>(w) * h;
    float s[4] = {};
    int n = 0;
    for (int yy = 2 * y; yy < min(2 * y + 2, h); ++yy)
        for (int xx = 2 * x; xx < min(2 * x + 2, w); ++xx, ++n) {
            const size_t i = static_cast<size_t>(yy) * w + xx;
            for (int c = 0; c < 3; ++c) s[c] += in[i + c * plane];
            s[3] += first ? (in[i + 2 * plane] > 0.0f ? 1.0f : 0.0f) : in[i + 3 * plane];
        }
    for (int c = 0; c < 4; ++c) out[(static_cast<size_t>(c) * oh + y) * ow + x] = s[c] / n;
}

// The level's own motion where enough of it is known, else that of the next coarser one (planes 0 and 1; null: none).
__global__ void OnUpKernel(const float* in, int w, int h, bool first, const float* coarse, float* out) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;
    const size_t plane = static_cast<size_t>(w) * h, i = static_cast<size_t>(y) * w + x;
    const float m = in[i + 2 * plane];
    const float own = m <= 1e-6f ? 0.0f : first || !coarse ? 1.0f : fminf(in[i + 3 * plane] / kOnCovered, 1.0f);
    float v[2] = {};
    if (own > 0.0f) v[0] = own * in[i] / m, v[1] = own * in[i + plane] / m;
    if (own < 1.0f && coarse) {
        const int cw = (w + 1) / 2, ch = (h + 1) / 2;
        const Taps tp = MakeTaps(fminf(fmaxf(0.5f * x - 0.25f, 0.0f), cw - 1.0f), fminf(fmaxf(0.5f * y - 0.25f, 0.0f), ch - 1.0f), cw, ch);
        for (int c = 0; c < 2; ++c) v[c] += (1.0f - own) * Bilinear(coarse + static_cast<size_t>(c) * cw * ch, cw, tp);
    }
    out[i] = v[0];
    out[i + plane] = v[1];
}

// The black bars stand still, and the picture's edge is repeated instead of them.
__global__ void OnFlowMaskKernel(const float* v, int pw, int ph, PictureArea area, float t, float d, float* out) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= pw || y >= ph) return;
    const size_t plane = static_cast<size_t>(pw) * ph, i = static_cast<size_t>(y) * pw + x;
    const bool in_x = x >= area.left && x < area.right, in_y = y >= area.top && y < area.bottom;
    const auto within = [](float flow, int at, int lo, int hi) { return fminf(fmaxf(at + flow, static_cast<float>(lo)), hi - 1.0f) - at; };
    out[i] = out[i + plane] = out[i + 2 * plane] = out[i + 3 * plane] = 0.0f;
    if (in_x && in_y) {
        out[i] = within(-t * v[i], x, area.left, area.right);
        out[i + plane] = within(-t * v[i + plane], y, area.top, area.bottom);
        out[i + 2 * plane] = within(-d * v[i], x, area.left, area.right);
        out[i + 3 * plane] = within(-d * v[i + plane], y, area.top, area.bottom);
    }
    out[i + 4 * plane] = 0.0f;
}

__device__ __forceinline__ bool Inside(const PictureArea& a, int x, int y) {
    return x >= a.left && x < a.right && y >= a.top && y < a.bottom;
}

__global__ void ShiftNetKernel(const float* in, NetGeometry g, PictureArea area, int dx, int dy, float* out) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= g.pw || y >= g.ph) return;
    const size_t plane = static_cast<size_t>(g.pw) * g.ph, i = static_cast<size_t>(y) * g.pw + x;
    const size_t from = Inside(area, x, y) ? static_cast<size_t>(min(max(y + dy, area.top), area.bottom - 1)) * g.pw +
                                                 min(max(x + dx, area.left), area.right - 1)
                                           : i;
    for (int c = 0; c < 3; ++c) out[i + c * plane] = in[from + c * plane];
}

__global__ void ShiftFlowKernel(const float* in, NetGeometry g, PictureArea area, float dx, float dy, int2 lo, int2 hi, float* fm) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= g.pw || y >= g.ph) return;
    const size_t plane = static_cast<size_t>(g.pw) * g.ph, i = static_cast<size_t>(y) * g.pw + x;
    // The bars move along themselves, never across their edge, so that no flow between the two takes the picture into them.
    const bool inside = Inside(area, x, y);
    if (x < area.left || x >= area.right) dx = 0.0f;
    if (y < area.top || y >= area.bottom) dy = 0.0f;
    const size_t from = static_cast<size_t>(min(max(y, lo.y), hi.y)) * g.pw + min(max(x, lo.x), hi.x);
    fm[i] = dx + (inside ? in[from] : 0.0f);
    fm[i + plane] = dy + (inside ? in[from + plane] : 0.0f);
    fm[i + 2 * plane] = (inside ? in[from + 2 * plane] : 0.0f) - dx;
    fm[i + 3 * plane] = (inside ? in[from + 3 * plane] : 0.0f) - dy;
    fm[i + 4 * plane] = in[from + 4 * plane];
}

__global__ void PanMaskKernel(const float* fm, NetGeometry g, PictureArea area, float per_px, float* out) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= g.pw || y >= g.ph) return;
    const size_t plane = static_cast<size_t>(g.pw) * g.ph, i = static_cast<size_t>(y) * g.pw + x;
    float f[4], w[2];
    for (int c = 0; c < 4; ++c) f[c] = fm[i + c * plane];
    float m = fm[i + 4 * plane];
    if (Inside(area, x, y)) {
        const float right = static_cast<float>(area.right - 1), bottom = static_cast<float>(area.bottom - 1);
        const float left = static_cast<float>(area.left), top = static_cast<float>(area.top);
        for (int k = 0; k < 2; ++k) {
            const float px = x + f[2 * k], py = y + f[2 * k + 1];
            const float depth = fminf(fminf(px - left, right - px), fminf(py - top, bottom - py));
            w[k] = fminf(fmaxf((depth + 1.0f) * per_px, 0.0f), 1.0f);
            // Corners that neither frame shows: mirrored at the edge.
            const float mx = px < left ? 2.0f * left - px : px > right ? 2.0f * right - px : px;
            const float my = py < top ? 2.0f * top - py : py > bottom ? 2.0f * bottom - py : py;
            f[2 * k] = fminf(fmaxf(mx, left), right) - x;
            f[2 * k + 1] = fminf(fmaxf(my, top), bottom) - y;
        }
        if (w[0] < 1.0f || w[1] < 1.0f) {
            const float k = fminf(fmaxf(m, 0.02f), 0.98f), wa = k * w[0], wb = (1.0f - k) * w[1];
            if (wa + wb > 1e-4f) m = wa / (wa + wb);
        }
    }
    for (int c = 0; c < 4; ++c) out[i + c * plane] = f[c];
    out[i + 4 * plane] = m;
}

// F.interpolate(bilinear, align_corners=False) of the nw x nh crop to an out_w x out_h grid,
// evaluated at one output pixel; flows (channels 0-3) multiplied by flow_scale.
struct Upsampler {
    float sx, sy;  // nw / out_w, nh / out_h
    float flow_scale;
};

// ox, oy: offset in network pixels; places outside take the value at the border.
__device__ __forceinline__ void UpsampleFm(const float* fm, const NetGeometry& g, const Upsampler& u, int x,
                                           int y, float r[5], float ox = 0.0f, float oy = 0.0f) {
    const float h1r = fminf(fmaxf(u.sy * (static_cast<float>(y) + 0.5f) - 0.5f + oy, 0.0f), static_cast<float>(g.nh - 1));
    const int h1 = static_cast<int>(h1r);
    const int h1p = h1 < g.nh - 1 ? 1 : 0;
    const float h1l = h1r - static_cast<float>(h1), h0l = 1.0f - h1l;
    const float w1r = fminf(fmaxf(u.sx * (static_cast<float>(x) + 0.5f) - 0.5f + ox, 0.0f), static_cast<float>(g.nw - 1));
    const int w1 = static_cast<int>(w1r);
    const int w1p = w1 < g.nw - 1 ? 1 : 0;
    const float w1l = w1r - static_cast<float>(w1), w0l = 1.0f - w1l;
    const size_t plane = static_cast<size_t>(g.pw) * g.ph;
    const size_t i00 = static_cast<size_t>(h1) * g.pw + w1;
    const size_t i10 = static_cast<size_t>(h1 + h1p) * g.pw + w1;
#pragma unroll
    for (int c = 0; c < 5; ++c) {
        const float* p = fm + c * plane;
        const float v = h0l * (w0l * p[i00] + w1l * p[i00 + w1p]) + h1l * (w0l * p[i10] + w1l * p[i10 + w1p]);
        r[c] = c < 4 ? v * u.flow_scale : v;
    }
}

// One plane (pw x ph) upsampled like UpsampleFm.
__device__ __forceinline__ float UpsamplePlane(const float* p, const NetGeometry& g, const Upsampler& u, int x, int y) {
    const float h = fminf(fmaxf(u.sy * (static_cast<float>(y) + 0.5f) - 0.5f, 0.0f), static_cast<float>(g.nh - 1));
    const float w = fminf(fmaxf(u.sx * (static_cast<float>(x) + 0.5f) - 0.5f, 0.0f), static_cast<float>(g.nw - 1));
    const int h0 = static_cast<int>(h), w0 = static_cast<int>(w), h1 = min(h0 + 1, g.nh - 1), w1 = min(w0 + 1, g.nw - 1);
    const float fh = h - static_cast<float>(h0), fw = w - static_cast<float>(w0);
    const float *a = p + static_cast<size_t>(h0) * g.pw, *b = p + static_cast<size_t>(h1) * g.pw;
    return (1.0f - fh) * ((1.0f - fw) * a[w0] + fw * a[w1]) + fh * ((1.0f - fw) * b[w0] + fw * b[w1]);
}

__device__ __forceinline__ void Store(char* row, int i, float v, bool nv12) {
    const float r = fminf(fmaxf(floorf(v + 0.5f), 0.0f), nv12 ? 255.0f : 1023.0f);
    if (nv12)
        reinterpret_cast<uint8_t*>(row)[i] = static_cast<uint8_t>(r);
    else
        reinterpret_cast<uint16_t*>(row)[i] = static_cast<uint16_t>(static_cast<int>(r) * 64);
}

// Places around a pixel whose flows + masks are averaged (LaunchWarpYuv, soft): offsets in network pixels
// and weights (sum 1), as SOFT_PLACES in filmvfi/ops.py. The first is the pixel itself.
constexpr int kSoftPlaces = 9;
__constant__ float kSoft[kSoftPlaces][3] = {
    {0.0f, 0.0f, 1.0f / 6.2f},  {2.0f, 0.0f, 0.5f / 6.2f},   {-2.0f, 0.0f, 0.5f / 6.2f},
    {0.0f, 2.0f, 0.5f / 6.2f},  {0.0f, -2.0f, 0.5f / 6.2f},  {0.7f, 0.7f, 0.8f / 6.2f},
    {-0.7f, 0.7f, 0.8f / 6.2f}, {0.7f, -0.7f, 0.8f / 6.2f},  {-0.7f, -0.7f, 0.8f / 6.2f}};

// Planes of LaunchSoftFlowMask after the mean flows and mask.
enum { kSoftAll = 5, kSoftScratch = 6, kSoftReachAt = 7, kSoftFlows = 8 };
// Instead of the mean flows and mask with SoftEdges::Borders.
enum { kSoftWeight = 0, kSoftWeightScratch = 1 };

// Flows + masks averaged over the soft places at every network pixel. The places' bilinear weights summed up: the pixel,
// the four next to it, the four diagonal ones and the four two pixels away. borders: only the flows as float4.
__global__ void SoftFmKernel(const float* fm, NetGeometry g, bool borders, float* out) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= g.nw || y >= g.nh) return;
    const size_t plane = static_cast<size_t>(g.pw) * g.ph;
    const size_t at = static_cast<size_t>(y) * g.pw + x;
    reinterpret_cast<float4*>(out + kSoftFlows * plane)[at] = make_float4(fm[at], fm[at + plane], fm[at + 2 * plane], fm[at + 3 * plane]);
    if (borders) return;
    constexpr float d = 0.7f, s = 0.8f / 6.2f;  // the diagonal places of kSoft
    constexpr float w0 = 1.0f / 6.2f + 4.0f * s * (1.0f - d) * (1.0f - d), w1 = 2.0f * s * d * (1.0f - d), w2 = s * d * d;
    const int xl = max(x - 1, 0), xr = min(x + 1, g.nw - 1), yu = max(y - 1, 0), yd = min(y + 1, g.nh - 1);
    const int xl2 = max(x - 2, 0), xr2 = min(x + 2, g.nw - 1), yu2 = max(y - 2, 0), yd2 = min(y + 2, g.nh - 1);
    for (int c = 0; c < 5; ++c) {
        const float* p = fm + c * plane;
        const float *m = p + static_cast<size_t>(y) * g.pw, *u = p + static_cast<size_t>(yu) * g.pw, *l = p + static_cast<size_t>(yd) * g.pw;
        out[c * plane + static_cast<size_t>(y) * g.pw + x] =
            w0 * m[x] + w1 * (m[xl] + m[xr] + u[x] + l[x]) + w2 * (u[xl] + u[xr] + l[xl] + l[xr]) +
            kSoft[1][2] * (m[xl2] + m[xr2] + p[static_cast<size_t>(yu2) * g.pw + x] + p[static_cast<size_t>(yd2) * g.pw + x]);
    }
}

// Where two motions meet, the places reach farther, up to SoftReach::hi, and are more, so that the farther ones do not show
// as fine multiple edges: distances as share of the reach and weights (sum 1), as SOFT_WIDE in filmvfi/ops.py.
constexpr int kWidePlaces = 25;
constexpr float kWideFrom = 1.25f;  // from this multiple of the smallest reach on
__constant__ float kWide[kWidePlaces][3] = {
    {0.00000f, 0.00000f, 0.05736f}, {0.33333f, 0.00000f, 0.05311f}, {0.16667f, 0.28868f, 0.05311f},
    {-0.16667f, 0.28868f, 0.05311f}, {-0.33333f, 0.00000f, 0.05311f}, {-0.16667f, -0.28868f, 0.05311f},
    {0.16667f, -0.28868f, 0.05311f}, {0.65386f, 0.13006f, 0.04215f}, {0.37038f, 0.55431f, 0.04215f},
    {-0.13006f, 0.65386f, 0.04215f}, {-0.55431f, 0.37038f, 0.04215f}, {-0.65386f, -0.13006f, 0.04215f},
    {-0.37038f, -0.55431f, 0.04215f}, {0.13006f, -0.65386f, 0.04215f}, {0.55431f, -0.37038f, 0.04215f},
    {0.95106f, 0.30902f, 0.02868f}, {0.58779f, 0.80902f, 0.02868f}, {0.00000f, 1.00000f, 0.02868f},
    {-0.58779f, 0.80902f, 0.02868f}, {-0.95106f, 0.30902f, 0.02868f}, {-0.95106f, -0.30902f, 0.02868f},
    {-0.58779f, -0.80902f, 0.02868f}, {0.00000f, -1.00000f, 0.02868f}, {0.58779f, -0.80902f, 0.02868f},
    {0.95106f, -0.30902f, 0.02868f}};

// Reach of the soft edges in network pixels: lo where the motion is even, hi where it jumps.
struct SoftReach {
    float lo, hi;
    bool grows() const { return hi > lo; }
};

// The places of one output pixel.
struct SoftPlaces {
    bool wide;
    float scale;
    __device__ __forceinline__ SoftPlaces nine() const { return {false, wide ? 0.5f * scale : scale}; }  // same reach
    __device__ __forceinline__ int count() const { return wide ? kWidePlaces : kSoftPlaces; }
    __device__ __forceinline__ float dx(int i) const { return scale * (wide ? kWide[i][0] : kSoft[i][0]); }
    __device__ __forceinline__ float dy(int i) const { return scale * (wide ? kWide[i][1] : kSoft[i][1]); }
    __device__ __forceinline__ float weight(int i) const { return wide ? kWide[i][2] : kSoft[i][2]; }
};

__device__ __forceinline__ SoftPlaces PlacesAt(const float* mean, const NetGeometry& g, const Upsampler& u, SoftReach r, int x, int y) {
    if (r.hi > r.lo) {
        const float reach = UpsamplePlane(mean + kSoftReachAt * (static_cast<size_t>(g.pw) * g.ph), g, u, x, y);
        return {reach > kWideFrom * r.lo, reach > kWideFrom * r.lo ? reach : 0.5f * reach};  // kSoft reaches 2 network pixels
    }
    return {false, 0.5f * r.lo};
}

// Jump of the motion around every network pixel, 0 (even) .. 1 (two motions meet): range of the flows within the reach hi,
// from 0.5 to 3 % of the width. borders: also the weight of the soft edges, from 0.3 to 1.2 %.
__global__ void SoftJumpKernel(NetGeometry g, SoftReach r, bool borders, float* mean) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= g.nw || y >= g.nh) return;
    const size_t plane = static_cast<size_t>(g.pw) * g.ph;
    const float4* f = reinterpret_cast<const float4*>(mean + kSoftFlows * plane);
    float4 lo = f[static_cast<size_t>(y) * g.pw + x], hi = lo;
    for (int j = -2; j <= 2; ++j)
        for (int i = -2; i <= 2; ++i) {
            if ((i + j) & 1) continue;  // every second place is enough
            const int px = min(max(x + static_cast<int>(rintf(0.5f * i * r.hi)), 0), g.nw - 1);
            const int py = min(max(y + static_cast<int>(rintf(0.5f * j * r.hi)), 0), g.nh - 1);
            const float4 v = f[static_cast<size_t>(py) * g.pw + px];
            lo = make_float4(fminf(lo.x, v.x), fminf(lo.y, v.y), fminf(lo.z, v.z), fminf(lo.w, v.w));
            hi = make_float4(fmaxf(hi.x, v.x), fmaxf(hi.y, v.y), fmaxf(hi.z, v.z), fmaxf(hi.w, v.w));
        }
    const float range = fmaxf(fmaxf(hi.x - lo.x, hi.y - lo.y), fmaxf(hi.z - lo.z, hi.w - lo.w));
    const float t = fminf(fmaxf((range / g.nw - 0.005f) / 0.025f, 0.0f), 1.0f);
    mean[kSoftScratch * plane + static_cast<size_t>(y) * g.pw + x] = t * t * (3.0f - 2.0f * t);
    if (borders) {
        const float w = fminf(fmaxf((range / g.nw - 0.003f) / 0.009f, 0.0f), 1.0f);
        mean[kSoftWeightScratch * plane + static_cast<size_t>(y) * g.pw + x] = w * w * (3.0f - 2.0f * w);
    }
}

// The reach at every network pixel, from the jumps averaged over 5 x 5; borders: the weight likewise.
__global__ void SoftReachKernel(NetGeometry g, SoftReach r, bool borders, float* mean) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= g.nw || y >= g.nh) return;
    const size_t plane = static_cast<size_t>(g.pw) * g.ph;
    const float* p = mean + kSoftScratch * plane;
    const float* q = mean + kSoftWeightScratch * plane;
    float sum = 0.0f, weight = 0.0f;
    for (int j = -2; j <= 2; ++j)
        for (int i = -2; i <= 2; ++i) {
            const size_t at = static_cast<size_t>(min(max(y + j, 0), g.nh - 1)) * g.pw + min(max(x + i, 0), g.nw - 1);
            sum += p[at];
            if (borders) weight += q[at];
        }
    mean[kSoftReachAt * plane + static_cast<size_t>(y) * g.pw + x] = r.lo + (r.hi - r.lo) * sum / 25.0f;
    if (borders) mean[kSoftWeight * plane + static_cast<size_t>(y) * g.pw + x] = weight / 25.0f;
}

// UpsampleFm for the many places of soft edges, from the flows in the four values of a float4 (planes kSoftFlows) and the
// mask: far fewer memory accesses.
__device__ __forceinline__ void UpsampleSoft(const float* fm, const float* mean, const NetGeometry& g, const Upsampler& u, int x, int y,
                                             float r[5], float ox, float oy) {
    const float h = fminf(fmaxf(u.sy * (static_cast<float>(y) + 0.5f) - 0.5f + oy, 0.0f), static_cast<float>(g.nh - 1));
    const float w = fminf(fmaxf(u.sx * (static_cast<float>(x) + 0.5f) - 0.5f + ox, 0.0f), static_cast<float>(g.nw - 1));
    const int h0 = static_cast<int>(h), w0 = static_cast<int>(w);
    const size_t plane = static_cast<size_t>(g.pw) * g.ph;
    const size_t i00 = static_cast<size_t>(h0) * g.pw + w0, i10 = h0 < g.nh - 1 ? i00 + g.pw : i00;
    const int dx = w0 < g.nw - 1 ? 1 : 0;
    const float fh = h - static_cast<float>(h0), fw = w - static_cast<float>(w0);
    const float a = (1.0f - fh) * (1.0f - fw), b = (1.0f - fh) * fw, c = fh * (1.0f - fw), d = fh * fw;
    const float4* f = reinterpret_cast<const float4*>(mean + kSoftFlows * plane);
    const float4 p = f[i00], q = f[i00 + dx], s = f[i10], t = f[i10 + dx];
    r[0] = u.flow_scale * (a * p.x + b * q.x + c * s.x + d * t.x);
    r[1] = u.flow_scale * (a * p.y + b * q.y + c * s.y + d * t.y);
    r[2] = u.flow_scale * (a * p.z + b * q.z + c * s.z + d * t.z);
    r[3] = u.flow_scale * (a * p.w + b * q.w + c * s.w + d * t.w);
    const float* m = fm + 4 * plane;
    r[4] = a * m[i00] + b * m[i00 + dx] + c * m[i10] + d * m[i10 + dx];
}

// Output pixel (luma x, y, or chroma with `chroma`) from the mean of nine places, and from one place with the mean
// flow and mask: the largest difference in 10-bit code values. borders: from one place with its own flow and mask, times
// the weight of the soft edges.
__device__ __forceinline__ float SoftDifference(const YuvFrame& a, const YuvFrame& b, const float* fm, const float* mean,
                                                const NetGeometry& g, const Upsampler& u, Sampler sx, Sampler sy,
                                                SoftReach reach, bool borders, bool chroma, int x, int y) {
    const float weight = borders ? UpsamplePlane(mean + kSoftWeight * (static_cast<size_t>(g.pw) * g.ph), g, u, x, y) : 1.0f;
    if (weight <= 0.0f) return 0.0f;
    const SoftPlaces pl = PlacesAt(mean, g, u, reach, x, y).nine();  // nine tell as well whether they differ
    float all[2] = {}, one[2] = {};
    for (int i = -1; i < pl.count(); ++i) {
        float f[5];
        if (i < 0) UpsampleFm(borders ? fm : mean, g, u, x, y, f);
        else UpsampleSoft(fm, mean, g, u, x, y, f, pl.dx(i), pl.dy(i));
        const float ax = SampleCoord(x, f[0], sx), ay = SampleCoord(y, f[1], sy);
        const float bx = SampleCoord(x, f[2], sx), by = SampleCoord(y, f[3], sy);
        const float2 va = chroma ? SampleChroma(a, ax, ay, g.nv12) : make_float2(SampleLuma(a, ax, ay, g.nv12), 0.0f);
        const float2 vb = chroma ? SampleChroma(b, bx, by, g.nv12) : make_float2(SampleLuma(b, bx, by, g.nv12), 0.0f);
        for (int c = 0; c < (chroma ? 2 : 1); ++c) {
            const float v = f[4] * (c ? va.y : va.x) + (1.0f - f[4]) * (c ? vb.y : vb.x);
            if (i < 0) one[c] = v;
            else all[c] += pl.weight(i) * v;
        }
    }
    return fmaxf(fabsf(all[0] - one[0]), fabsf(all[1] - one[1])) * (g.nv12 ? 4.0f : 1.0f) * weight;
}

// Is the part shown anywhere in the output pixels that read what SoftTestKernel finds at a network pixel (widened by one)?
__device__ __forceinline__ bool PartNear(const WarpPart& part, const NetGeometry& g, int x, int y) {
    if (!part.weight) return true;
    const float kx = static_cast<float>(part.w) / g.nw, ky = static_cast<float>(part.h) / g.nh;
    const int x0 = max(static_cast<int>(floorf((x - 0.5f) * kx - 0.5f)), 0), x1 = min(static_cast<int>(floorf((x + 2.5f) * kx - 0.5f)) + 1, part.w - 1);
    const int y0 = max(static_cast<int>(floorf((y - 0.5f) * ky - 0.5f)), 0), y1 = min(static_cast<int>(floorf((y + 2.5f) * ky - 0.5f)) + 1, part.h - 1);
    for (int j = y0; j <= y1; ++j)
        for (int i = x0; i <= x1; ++i)
            if (const float v = part.weight[static_cast<size_t>(j) * part.w + i]; part.over ? v > 0.0f : v < 1.0f) return true;
    return false;
}

// Per network pixel: does averaging over all places change the picture there? Tried at one luma and one chroma
// sample in the middle between this network pixel and the next ones.
__global__ void SoftTestKernel(YuvFrame a, YuvFrame b, const float* fm, NetGeometry g, Upsampler uy, Upsampler uc, Sampler yx,
                               Sampler yy, Sampler cx, Sampler cy, SoftReach reach, bool borders, float limit, WarpPart part, float* mean) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= g.nw || y >= g.nh) return;
    const size_t plane = static_cast<size_t>(g.pw) * g.ph;
    const size_t at = static_cast<size_t>(y) * g.pw + x;
    const int cw = g.width / 2, chh = g.height / 2;
    const int lx = min(static_cast<int>((x + 1) / uy.sx), g.width - 1), ly = min(static_cast<int>((y + 1) / uy.sy), g.height - 1);
    const bool hit = PartNear(part, g, x, y) &&
                     (SoftDifference(a, b, fm, mean, g, uy, yx, yy, reach, borders, false, lx, ly) > limit ||
                      SoftDifference(a, b, fm, mean, g, uc, cx, cy, reach, borders, true, min(lx / 2, cw - 1), min(ly / 2, chh - 1)) > limit);
    mean[at + kSoftScratch * plane] = hit ? 1.0f : 0.0f;
}

// Widens the places found by one network pixel.
__global__ void SoftWidenKernel(NetGeometry g, float* mean) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= g.nw || y >= g.nh) return;
    const size_t plane = static_cast<size_t>(g.pw) * g.ph;
    const float* p = mean + kSoftScratch * plane;
    float hit = 0.0f;
    for (int j = max(y - 1, 0); j <= min(y + 1, g.nh - 1); ++j)
        for (int i = max(x - 1, 0); i <= min(x + 1, g.nw - 1); ++i) hit = fmaxf(hit, p[static_cast<size_t>(j) * g.pw + i]);
    mean[kSoftAll * plane + static_cast<size_t>(y) * g.pw + x] = hit;
}

// True where output pixel (x, y) needs all its places; elsewhere one place with the mean flow and mask does.
__device__ __forceinline__ bool NeedsAll(const float* mean, const NetGeometry& g, const Upsampler& u, int x, int y) {
    const int h = static_cast<int>(fmaxf(u.sy * (static_cast<float>(y) + 0.5f) - 0.5f, 0.0f));
    const int w = static_cast<int>(fmaxf(u.sx * (static_cast<float>(x) + 0.5f) - 0.5f, 0.0f));
    return mean[kSoftAll * (static_cast<size_t>(g.pw) * g.ph) + static_cast<size_t>(h) * g.pw + w] > 0.0f;
}

// Weight of a WarpPart at a pixel of a plane of pw x ph pixels; 1 without a part.
__device__ __forceinline__ float PartWeight(const WarpPart& part, int x, int y, int pw, int ph) {
    if (!part.weight) return 1.0f;
    const float fx = fminf(fmaxf((x + 0.5f) * part.w / pw - 0.5f, 0.0f), static_cast<float>(part.w - 1));
    const float fy = fminf(fmaxf((y + 0.5f) * part.h / ph - 0.5f, 0.0f), static_cast<float>(part.h - 1));
    return Bilinear(part.weight, part.w, MakeTaps(fx, fy, part.w, part.h));
}
__device__ __forceinline__ bool PartLeftOut(const WarpPart& part, float weight) {
    return part.weight && (part.over ? weight <= 0.0f : weight >= 1.0f);
}

template <SoftEdges soft>
__global__ void WarpLumaKernel(YuvFrame a, YuvFrame b, const float* fm, NetGeometry g, Upsampler u, Sampler sx,
                               Sampler sy, const float* mean, SoftReach reach, GrainMix grain, WarpPart part, YuvFrame out) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= g.width || y >= g.height) return;
    const float share = PartWeight(part, x, y, g.width, g.height);
    if (PartLeftOut(part, share)) return;
    constexpr bool borders = soft == SoftEdges::Borders;
    const bool all = soft != SoftEdges::Off && NeedsAll(mean, g, u, x, y);
    const SoftPlaces pl = all ? PlacesAt(mean, g, u, reach, x, y) : SoftPlaces{};
    float r = 0.0f, one = 0.0f;
    for (int i = all && borders ? -1 : 0; i < (all ? pl.count() : 1); ++i) {  // -1: the picture without soft edges
        float f[5];
        if (all && i >= 0) UpsampleSoft(fm, mean, g, u, x, y, f, pl.dx(i), pl.dy(i));
        else UpsampleFm(soft == SoftEdges::All ? mean : fm, g, u, x, y, f);
        const float w0 = SampleLuma(a, SampleCoord(x, f[0], sx), SampleCoord(y, f[1], sy), g.nv12);
        const float w1 = SampleLuma(b, SampleCoord(x, f[2], sx), SampleCoord(y, f[3], sy), g.nv12);
        const float v = w0 * f[4] + w1 * (1.0f - f[4]);
        if (i < 0) one = v;
        else r = all ? r + pl.weight(i) * v : v;
    }
    if (all && borders) r = one + UpsamplePlane(mean + kSoftWeight * (static_cast<size_t>(g.pw) * g.ph), g, u, x, y) * (r - one);
    if (grain.a.y)
        r += grain.wa * (Load(Row(grain.a.y, grain.a.y_pitch, y), x, g.nv12) - Load(Row(a.y, a.y_pitch, y), x, g.nv12)) +
             grain.wb * (Load(Row(grain.b.y, grain.b.y_pitch, y), x, g.nv12) - Load(Row(b.y, b.y_pitch, y), x, g.nv12));
    if (part.over) {
        const float under = Load(Row(out.y, out.y_pitch, y), x, g.nv12);
        r = under + share * (r - under);
    }
    Store(Row(out.y, out.y_pitch, y), x, r, g.nv12);
}

template <SoftEdges soft>
__global__ void WarpChromaKernel(YuvFrame a, YuvFrame b, const float* fm, NetGeometry g, Upsampler u,
                                 Sampler sx, Sampler sy, const float* mean, SoftReach reach, GrainMix grain, WarpPart part, YuvFrame out) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int cw = g.width / 2, chh = g.height / 2;
    if (x >= cw || y >= chh) return;
    const float share = PartWeight(part, x, y, cw, chh);
    if (PartLeftOut(part, share)) return;
    constexpr bool borders = soft == SoftEdges::Borders;
    const bool all = soft != SoftEdges::Off && NeedsAll(mean, g, u, x, y);
    const SoftPlaces pl = all ? PlacesAt(mean, g, u, reach, x, y).nine() : SoftPlaces{};  // fine edges do not show in colour
    float r[2] = {0.0f, 0.0f}, one[2] = {0.0f, 0.0f};
    for (int i = all && borders ? -1 : 0; i < (all ? pl.count() : 1); ++i) {
        float f[5];
        if (all && i >= 0) UpsampleSoft(fm, mean, g, u, x, y, f, pl.dx(i), pl.dy(i));
        else UpsampleFm(soft == SoftEdges::All ? mean : fm, g, u, x, y, f);
        const float2 w0 = SampleChroma(a, SampleCoord(x, f[0], sx), SampleCoord(y, f[1], sy), g.nv12);
        const float2 w1 = SampleChroma(b, SampleCoord(x, f[2], sx), SampleCoord(y, f[3], sy), g.nv12);
        for (int c = 0; c < 2; ++c) {
            const float v = (c ? w0.y : w0.x) * f[4] + (c ? w1.y : w1.x) * (1.0f - f[4]);
            if (i < 0) one[c] = v;
            else r[c] = all ? r[c] + pl.weight(i) * v : v;
        }
    }
    if (all && borders) {
        const float weight = UpsamplePlane(mean + kSoftWeight * (static_cast<size_t>(g.pw) * g.ph), g, u, x, y);
        for (int c = 0; c < 2; ++c) r[c] = one[c] + weight * (r[c] - one[c]);
    }
    if (grain.a.uv)
        for (int c = 0; c < 2; ++c) {
            const int i = 2 * x + c;
            r[c] += grain.wa * (Load(Row(grain.a.uv, grain.a.uv_pitch, y), i, g.nv12) - Load(Row(a.uv, a.uv_pitch, y), i, g.nv12)) +
                    grain.wb * (Load(Row(grain.b.uv, grain.b.uv_pitch, y), i, g.nv12) - Load(Row(b.uv, b.uv_pitch, y), i, g.nv12));
        }
    char* o = Row(out.uv, out.uv_pitch, y);
    for (int c = 0; c < 2; ++c) {
        if (part.over) {
            const float under = Load(o, 2 * x + c, g.nv12);
            r[c] = under + share * (r[c] - under);
        }
        Store(o, 2 * x + c, r[c], g.nv12);
    }
}

__device__ __forceinline__ float NetLuma(const float* p, size_t i, size_t plane) {
    return 0.2126f * p[i] + 0.7152f * p[i + plane] + 0.0722f * p[i + 2 * plane];
}

__device__ __forceinline__ int HistBin(float v) {
    v = fminf(fmaxf(v, 0.0f), 1.0f);
    return min(static_cast<int>(v * kHistBins), kHistBins - 1);
}

__device__ __forceinline__ double WarpSum(double v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ int WarpMax(int v) {
    for (int o = 16; o > 0; o >>= 1) v = max(v, __shfl_down_sync(0xffffffffu, v, o));
    return v;
}

// Luma up to which a frame's pixels are black bars. The bars reach into the corners, whichever edges they are at.
__device__ __forceinline__ float BlackLuma(const float* p, const NetGeometry& g) {
    const size_t plane = static_cast<size_t>(g.pw) * g.ph, right = g.nw - 1, below = static_cast<size_t>(g.nh - 1) * g.pw;
    const float c0 = NetLuma(p, 0, plane), c1 = NetLuma(p, right, plane);
    const float c2 = NetLuma(p, below, plane), c3 = NetLuma(p, below + right, plane);
    const float lo = fminf(fminf(c0, c1), fminf(c2, c3)), hi = fmaxf(fmaxf(c0, c1), fmaxf(c2, c3));
    return hi <= kRaisedBlack && hi - lo <= kCornerSpread ? fmaxf(kBarLuma, hi + kCornerNoise) : kBarLuma;
}

// Extent of the picture without black bars, one thread per pixel of the nw x nh crop.
__global__ void PictureExtentKernel(const float* a, const float* b, NetGeometry g, PairStatsRaw* out) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    bool lit = false;
    if (x < g.nw && y < g.nh) {
        const size_t plane = static_cast<size_t>(g.pw) * g.ph;
        const size_t i = static_cast<size_t>(y) * g.pw + x;
        lit = NetLuma(a, i, plane) > BlackLuma(a, g) || NetLuma(b, i, plane) > BlackLuma(b, g);
    }
    const int from_left = WarpMax(lit ? g.nw - x : 0), to_right = WarpMax(lit ? x + 1 : 0);
    const int from_top = WarpMax(lit ? g.nh - y : 0), to_bottom = WarpMax(lit ? y + 1 : 0);
    if (((threadIdx.y * blockDim.x + threadIdx.x) & 31) == 0 && to_right) {
        atomicMax(&out->from_left, from_left);
        atomicMax(&out->to_right, to_right);
        atomicMax(&out->from_top, from_top);
        atomicMax(&out->to_bottom, to_bottom);
    }
}

// The black bars: the narrowest black edges of this pair and the ones before, each edge on its own, so
// that nothing is left out that showed a picture. A pair with an edge of more than a quarter is a dark
// picture and says nothing about bars. Black on all four sides is text on black (credits), no bars; up to
// 2 % is allowed (black columns at the sides of DVDs).
__device__ __forceinline__ BlackEdges Bars(const PairStatsRaw* st, BlackEdges e, const NetGeometry& g) {
    const int left = g.nw - st->from_left, right = g.nw - st->to_right;
    const int top = g.nh - st->from_top, bottom = g.nh - st->to_bottom;
    if (max(left, right) <= g.nw / 4 && max(top, bottom) <= g.nh / 4)
        e = {min(e.left, left), min(e.right, right), min(e.top, top), min(e.bottom, bottom)};
    if (e.left >= kNoBars || (min(e.left, e.right) * 50 > g.nw && min(e.top, e.bottom) * 50 > g.nh)) return {0, 0, 0, 0};
    return e;
}

// One thread per pixel of the nw x nh crop; block histograms in shared memory. warped: luma of both frames moved to
// t = 0.5, two values per pixel, for PairStructureKernel, whose windows overlap.
__global__ void PairStatsKernel(const float* a, const float* b, const float* fm, NetGeometry g, int bw, int bh,
                                BlackEdges bars, PictureArea common, Sampler sx, Sampler sy, float2* warped, PairStatsRaw* out) {
    __shared__ unsigned int ha[kHistBins], hb[kHistBins], hm[kMotionBins];
    const int tid = threadIdx.y * blockDim.x + threadIdx.x;
    const int nthreads = blockDim.x * blockDim.y;
    for (int i = tid; i < kHistBins; i += nthreads) ha[i] = hb[i] = 0;
    for (int i = tid; i < kMotionBins; i += nthreads) hm[i] = 0;
    __syncthreads();

    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    // The motion is measured without black bars: they stand still and would lower its quantiles.
    const BlackEdges bar = Bars(out, bars, g);
    double raw = 0.0, warp = 0.0;
    unsigned int inner = 0;
    if (x < g.nw && y < g.nh) {
        const size_t plane = static_cast<size_t>(g.pw) * g.ph;
        const size_t i = static_cast<size_t>(y) * g.pw + x;
        atomicAdd(&ha[HistBin(NetLuma(a, i, plane))], 1u);
        atomicAdd(&hb[HistBin(NetLuma(b, i, plane))], 1u);
        const float f0x = fm[i], f0y = fm[i + plane], f1x = fm[i + 2 * plane], f1y = fm[i + 3 * plane];
        const Taps t0 = MakeTaps(SampleCoord(x, f0x, sx), SampleCoord(y, f0y, sy), g.nw, g.nh);
        const Taps t1 = MakeTaps(SampleCoord(x, f1x, sx), SampleCoord(y, f1y, sy), g.nw, g.nh);
        float wa[3], wb[3];
        for (int c = 0; c < 3; ++c) {
            wa[c] = Bilinear(a + c * plane, g.pw, t0);
            wb[c] = Bilinear(b + c * plane, g.pw, t1);
        }
        warped[i] = make_float2(0.2126f * wa[0] + 0.7152f * wa[1] + 0.0722f * wa[2],
                                0.2126f * wb[0] + 0.7152f * wb[1] + 0.0722f * wb[2]);
        const auto shown = [&](float fx, float fy) {
            return x + fx >= common.left && x + fx < common.right && y + fy >= common.top && y + fy < common.bottom;
        };
        const bool both = common.right <= 0 || (shown(f0x, f0y) && shown(f1x, f1y));
        if (!both) warped[i] = make_float2(0.0f, 0.0f);  // plain: no structure there
        if (x >= bw && x < g.nw - bw && y >= bh && y < g.nh - bh) {
            float r = 0.0f, w = 0.0f;
            for (int c = 0; c < 3; ++c) {
                r += fabsf(a[i + c * plane] - b[i + c * plane]);
                w += fabsf(wa[c] - wb[c]);
            }
            if (both) {
                raw = r;
                warp = w;
                inner = 1;
            }
            const float dx = f1x - f0x, dy = f1y - f0y;
            const float mag = sqrtf(dx * dx + dy * dy) / static_cast<float>(g.nw);
            if (x >= bar.left + bw && x < g.nw - bar.right - bw && y >= bar.top + bh && y < g.nh - bar.bottom - bh)
                atomicAdd(&hm[min(static_cast<int>(mag * (kMotionBins / kMotionMax)), kMotionBins - 1)], 1u);
        }
    }
    raw = WarpSum(raw);
    warp = WarpSum(warp);
    for (int o = 16; o > 0; o >>= 1) inner += __shfl_down_sync(0xffffffffu, inner, o);
    if ((tid & 31) == 0 && inner) {
        atomicAdd(&out->raw_sum, raw);
        atomicAdd(&out->warp_sum, warp);
        atomicAdd(&out->inner, inner);
    }
    __syncthreads();
    for (int i = tid; i < kHistBins; i += nthreads) {
        if (ha[i]) atomicAdd(&out->hist_a[i], ha[i]);
        if (hb[i]) atomicAdd(&out->hist_b[i], hb[i]);
    }
    for (int i = tid; i < kMotionBins; i += nthreads)
        if (hm[i]) atomicAdd(&out->motion[i], hm[i]);
}

// Structure of a pair, one thread per window.
__global__ void PairStructureKernel(const float2* warped, NetGeometry g, int spacing, PairStatsRaw* out) {
    const int half = kStructSize / 2 * spacing;
    const int cx = half + (blockIdx.x * blockDim.x + threadIdx.x) * kStructStep;
    const int cy = half + (blockIdx.y * blockDim.y + threadIdx.y) * kStructStep;
    if (cx + half >= g.nw || cy + half >= g.nh) return;
    float sa = 0.0f, sb = 0.0f, saa = 0.0f, sbb = 0.0f, sab = 0.0f, diff = 0.0f;
    for (int y = cy - half; y <= cy + half; y += spacing) {
        for (int x = cx - half; x <= cx + half; x += spacing) {
            const float2 l = warped[static_cast<size_t>(y) * g.pw + x];
            const float la = l.x, lb = l.y;
            sa += la;
            sb += lb;
            saa += la * la;
            sbb += lb * lb;
            sab += la * lb;
            diff += fabsf(la - lb);
        }
    }
    constexpr float n = static_cast<float>(kStructSize * kStructSize);
    constexpr float flat = kStructFlat * kStructFlat;
    const float va = fmaxf(saa / n - sa / n * (sa / n), 0.0f), vb = fmaxf(sbb / n - sb / n * (sb / n), 0.0f);
    atomicAdd(&out->windows, 1u);
    if (fmaxf(va, vb) < flat) return;
    const float cov = sab / n - sa / n * (sb / n);
    const float corr = cov / sqrtf((va + 0.25f * flat) * (vb + 0.25f * flat));
    atomicAdd(&out->struct_sum, static_cast<double>(diff / n * fmaxf(corr, 0.0f)));
    atomicAdd(&out->diff_sum, static_cast<double>(diff / n));
    atomicAdd(&out->struct_n, 1u);
}

// Luma averages of both frames, one thread per sample.
__global__ void SmallLumaKernel(const float* a, const float* b, NetGeometry g, int rows, PairStatsRaw* out) {
    const int cx = blockIdx.x * blockDim.x + threadIdx.x, cy = blockIdx.y * blockDim.y + threadIdx.y;
    if (cx >= kAnchorWidth || cy >= rows) return;
    if (cx == 0 && cy == 0) out->thumb_rows = rows;
    const size_t plane = static_cast<size_t>(g.pw) * g.ph;
    const int x0 = cx * g.nw / kAnchorWidth, x1 = max(x0 + 1, (cx + 1) * g.nw / kAnchorWidth);
    const int y0 = cy * g.nh / rows, y1 = max(y0 + 1, (cy + 1) * g.nh / rows);
    float sa = 0.0f, sb = 0.0f;
    for (int y = y0; y < y1; ++y) {
        for (int x = x0; x < x1; ++x) {
            const size_t i = static_cast<size_t>(y) * g.pw + x;
            sa += 0.2126f * a[i] + 0.7152f * a[i + plane] + 0.0722f * a[i + 2 * plane];
            sb += 0.2126f * b[i] + 0.7152f * b[i + plane] + 0.0722f * b[i + 2 * plane];
        }
    }
    const float n = static_cast<float>((x1 - x0) * (y1 - y0));
    out->thumb[0][cy * kAnchorWidth + cx] = sa / n;
    out->thumb[1][cy * kAnchorWidth + cx] = sb / n;
}

Sampler MakeSampler(int size) {
    return {static_cast<float>(2.0 / (size > 1 ? size - 1 : 1)), static_cast<float>(size - 1)};
}

}  // namespace kdetail

using namespace kdetail;

void LaunchYuvToNet(const YuvFrame& src, const NetGeometry& g, YuvCoeffs c, float* out, cudaStream_t s) {
    YuvToNetKernel<<<Grid(g.pw, g.ph), dim3(kBlockX, kBlockY), 0, s>>>(src, g, c, out);
    FILMFI_CUDA(cudaGetLastError());
}

void LaunchSmallLuma(const float* net_a, const float* net_b, const NetGeometry& g, PairStatsRaw* out, cudaStream_t s) {
    const int rows = std::min(kAnchorRows, std::max(1, (g.nh * kAnchorWidth + g.nw / 2) / g.nw));
    SmallLumaKernel<<<Grid(kAnchorWidth, rows), dim3(kBlockX, kBlockY), 0, s>>>(net_a, net_b, g, rows, out);
    FILMFI_CUDA(cudaGetLastError());
}

// Luma of both frames, two planes.
__global__ void NetLumaKernel(const float* a, const float* b, NetGeometry g, float* out) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= g.nw || y >= g.nh) return;
    const size_t plane = static_cast<size_t>(g.pw) * g.ph, i = static_cast<size_t>(y) * g.pw + x;
    out[i] = NetLuma(a, i, plane);
    out[i + plane] = NetLuma(b, i, plane);
}

// A sum of squared differences from the mean over a part of the samples never falls when more are added. Above this it cannot end below
// `sum` any more, with some room for rounding.
__device__ __forceinline__ float Hopeless(float sum) { return 1.001f * sum + 1e-4f; }

// Counts what the camera follows in a whip pan (kHeldStep), one thread per sample. warped: from PairStatsKernel, 0 where only one frame shows it.
__global__ void PairHeldKernel(const float* luma, const float2* warped, NetGeometry g, PictureArea area, int step, PairStatsRaw* out) {
    constexpr float n = (2 * kHeldHalf + 1) * (2 * kHeldHalf + 1);
    const int half = kHeldHalf * step, left = max(area.left, 0), right = min(area.right, g.nw), top = max(area.top, 0), bottom = min(area.bottom, g.nh);
    const int cx = left + half + (blockIdx.x * blockDim.x + threadIdx.x) * kHeldStep * step;
    const int cy = top + half + (blockIdx.y * blockDim.y + threadIdx.y) * kHeldStep * step;
    if (cx + half >= right || cy + half >= bottom) return;
    atomicAdd(&out->held_n, 1u);
    const size_t plane = static_cast<size_t>(g.pw) * g.ph;
    const auto spread = [](float sum, float squares) { return sqrtf(fmaxf(squares / n - sum / n * (sum / n), 0.0f)); };
    // Difference of the aligned frames around a place, -1 if one of them does not show all of it.
    const auto beside = [&](int px, int py) {
        if (px - half < left || px + half >= right || py - half < top || py + half >= bottom) return -1.0f;
        float s = 0.0f, s2 = 0.0f;
        for (int y = py - half; y <= py + half; y += step) {
            for (int x = px - half; x <= px + half; x += step) {
                const float2 l = warped[static_cast<size_t>(y) * g.pw + x];
                if (l.x == 0.0f && l.y == 0.0f) return -1.0f;
                s += l.x - l.y;
                s2 += (l.x - l.y) * (l.x - l.y);
            }
        }
        return spread(s, s2);
    };
    const float e0 = beside(cx + area.dx, cy + area.dy), e1 = beside(cx - area.dx, cy - area.dy);
    const float ghost = e0 >= 0.0f && e1 >= 0.0f ? fminf(e0, e1) : fmaxf(e0, e1);
    if (ghost <= kHeldLeast) return;
    const auto luma_a = [&](int x, int y) { return luma[static_cast<size_t>(min(max(y, top), bottom - 1)) * g.pw + min(max(x, left), right - 1)]; };
    const auto luma_b = [&](int x, int y) { return luma[plane + static_cast<size_t>(min(max(y, top), bottom - 1)) * g.pw + min(max(x, left), right - 1)]; };
    float best = kHeldMatch * ghost;  // worse ones do not count
    bool found = false;
    int ax = 0, ay = 0, bx = 0, by = 0;  // both frames' offsets, half of the shift each
    for (int dy = -kHeldReach; dy <= kHeldReach; ++dy) {
        for (int dx = -kHeldReach; dx <= kHeldReach; ++dx) {
            const int ux = (dx >> 1) * step, uy = (dy >> 1) * step, vx = ux - dx * step, vy = uy - dy * step;
            const float far = 0.0004f * max(abs(dx), abs(dy));
            if (far >= best) continue;
            const float limit = Hopeless(n * (best - far) * (best - far));
            float s = 0.0f, s2 = 0.0f, count = 0.0f;
            bool lost = false;
            for (int y = cy - half; y <= cy + half && !lost; y += step) {
                for (int x = cx - half; x <= cx + half; x += step) {
                    const float d = luma_a(x + ux, y + uy) - luma_b(x + vx, y + vy);
                    s += d;
                    s2 += d * d;
                }
                count += 2 * kHeldHalf + 1;
                lost = s2 - s * s / count > limit;
            }
            if (lost) continue;
            const float e = spread(s, s2) + far;
            if (e < best) found = true, best = e, ax = ux, ay = uy, bx = vx, by = vy;
        }
    }
    if (!found) return;
    // The object has texture, and the aligned frames show something else in its place.
    float s = 0.0f, s2 = 0.0f, o = 0.0f, o2 = 0.0f;
    for (int y = cy - half; y <= cy + half; y += step) {
        for (int x = cx - half; x <= cx + half; x += step) {
            const float2 l = warped[static_cast<size_t>(y) * g.pw + x];
            const float h = 0.5f * (luma_a(x + ax, y + ay) + luma_b(x + bx, y + by)), d = h - 0.5f * (l.x + l.y);
            s += h;
            s2 += h * h;
            o += d;
            o2 += d * d;
        }
    }
    const float texture = spread(s, s2);
    if (texture > kHeldLeast && best < kHeldMatch * texture && spread(o, o2) > kHeldLeast) atomicAdd(&out->held, 1u);
}

__global__ void FollowKernel(const float* luma, NetGeometry g, PictureArea area, int step, FollowRaw* out) {
    constexpr float n = (2 * kHeldHalf + 1) * (2 * kHeldHalf + 1);
    const int half = kHeldHalf * step;
    const int cx = area.left + half + (blockIdx.x * blockDim.x + threadIdx.x) * 4 * step, cy = area.top + half + (blockIdx.y * blockDim.y + threadIdx.y) * 4 * step;
    if (cx + half >= area.right || cy + half >= area.bottom) return;
    atomicAdd(&out->samples, 1u);
    const size_t plane = static_cast<size_t>(g.pw) * g.ph;
    float own[(2 * kHeldHalf + 1) * (2 * kHeldHalf + 1)], s = 0.0f, s2 = 0.0f;
    int k = 0;
    for (int y = cy - half; y <= cy + half; y += step) {
        for (int x = cx - half; x <= cx + half; x += step) {
            const float v = own[k++] = luma[static_cast<size_t>(y) * g.pw + x];
            s += v;
            s2 += v * v;
        }
    }
    const float texture = s2 / n - s / n * (s / n);  // squared, as all below
    if (texture < kFollowTexture * kFollowTexture) return;
    // Directions of the texture (kFollowCorner).
    constexpr int w = 2 * kHeldHalf + 1;
    float xx = 0.0f, yy = 0.0f, xy = 0.0f;
    for (int y = 1; y < w - 1; ++y) {
        for (int x = 1; x < w - 1; ++x) {
            const float gx = own[y * w + x + 1] - own[y * w + x - 1], gy = own[(y + 1) * w + x] - own[(y - 1) * w + x];
            xx += gx * gx;
            yy += gy * gy;
            xy += gx * gy;
        }
    }
    atomicAdd(&out->texture, 1u);
    float best = 9.0f;
    const auto difference = [&](int dx, int dy) {
        const int px = cx + dx * step, py = cy + dy * step;
        if (px - half < area.left || px + half >= area.right || py - half < area.top || py + half >= area.bottom) return 9.0f;
        const float limit = Hopeless(n * best);
        float e = 0.0f, e2 = 0.0f;
        int i = 0;
        for (int y = py - half; y <= py + half; y += step) {
            for (int x = px - half; x <= px + half; x += step) {
                const float d = own[i++] - luma[plane + static_cast<size_t>(y) * g.pw + x];
                e += d;
                e2 += d * d;
            }
            if (e2 - e * e / i > limit) return 9.0f;
        }
        return e2 / n - e / n * (e / n);
    };
    int bx = 0, by = 0;
    for (int dy = -kFollowReach; dy <= kFollowReach; dy += 2) {
        for (int dx = -kFollowReach; dx <= kFollowReach; dx += 2) {
            const float e = difference(dx, dy);
            if (e < best) best = e, bx = dx, by = dy;
        }
    }
    const int mx = bx, my = by;
    for (int dy = max(my - 1, -kFollowReach); dy <= min(my + 1, kFollowReach); ++dy) {
        for (int dx = max(mx - 1, -kFollowReach); dx <= min(mx + 1, kFollowReach); ++dx) {
            const float e = difference(dx, dy);
            if (e < best) best = e, bx = dx, by = dy;
        }
    }
    if (best > kFollowMatch * kFollowMatch * texture || (abs(bx) < 2 && abs(by) < 2)) return;
    if (max(abs(bx), abs(by)) >= kFollowReach - 1) return;  // a straight edge, which slides along itself as far as it can
    const int at = (by + kFollowReach) * kFollowSide + bx + kFollowReach;
    atomicAdd(&out->shift[at], 1u);
    atomicAdd(&out->xx[at], xx);
    atomicAdd(&out->yy[at], yy);
    atomicAdd(&out->xy[at], xy);
}

void LaunchFollow(const float* net_a, const float* net_b, const NetGeometry& g, const PictureArea& area, float* scratch, FollowRaw* out, cudaStream_t s) {
    FILMFI_CUDA(cudaMemsetAsync(out, 0, sizeof(FollowRaw), s));
    const int step = std::max(1, (g.nw + 480) / 960);
    NetLumaKernel<<<Grid(g.nw, g.nh), dim3(kBlockX, kBlockY), 0, s>>>(net_a, net_b, g, scratch);
    FollowKernel<<<Grid(g.nw / (4 * step) + 1, g.nh / (4 * step) + 1), dim3(kBlockX, kBlockY), 0, s>>>(scratch, g, area, step, out);
    FILMFI_CUDA(cudaGetLastError());
}

void LaunchPairStats(const float* net_a, const float* net_b, const float* fm05, const NetGeometry& g,
                     const BlackEdges& bars, float* scratch, PairStatsRaw* out, cudaStream_t s, const PictureArea& common) {
    float2* const warped = reinterpret_cast<float2*>(scratch);
    FILMFI_CUDA(cudaMemsetAsync(out, 0, sizeof(PairStatsRaw), s));
    const int bh = std::max(2, static_cast<int>(0.02 * g.nh)), bw = std::max(2, static_cast<int>(0.02 * g.nw));
    PictureExtentKernel<<<Grid(g.nw, g.nh), dim3(kBlockX, kBlockY), 0, s>>>(net_a, net_b, g, out);
    PairStatsKernel<<<Grid(g.nw, g.nh), dim3(kBlockX, kBlockY), 0, s>>>(net_a, net_b, fm05, g, bw, bh, bars, common,
                                                                        MakeSampler(g.nw), MakeSampler(g.nh), warped, out);
    const int spacing = std::max(1, (g.nw + 160) / 320);  // window about 4 % of the width
    PairStructureKernel<<<Grid(g.nw / kStructStep + 1, g.nh / kStructStep + 1), dim3(kBlockX, kBlockY), 0, s>>>(
        warped, g, spacing, out);
    FILMFI_CUDA(cudaGetLastError());
    if (common.dx || common.dy) {
        const int step = std::max(1, (g.nw + 480) / 960);
        float* const luma = scratch + 2 * static_cast<size_t>(g.pw) * g.ph;
        NetLumaKernel<<<Grid(g.nw, g.nh), dim3(kBlockX, kBlockY), 0, s>>>(net_a, net_b, g, luma);
        PairHeldKernel<<<Grid(g.nw / (kHeldStep * step) + 1, g.nh / (kHeldStep * step) + 1), dim3(kBlockX, kBlockY), 0, s>>>(luma, warped, g, common, step, out);
        FILMFI_CUDA(cudaGetLastError());
    }
    LaunchSmallLuma(net_a, net_b, g, out, s);
    FILMFI_CUDA(cudaGetLastError());
}

void LaunchMotion(const float* fm05, const NetGeometry& g, float* v, cudaStream_t s) {
    MotionKernel<<<Grid(g.pw, g.ph), dim3(kBlockX, kBlockY), 0, s>>>(fm05, g.pw, g.ph, v);
    FILMFI_CUDA(cudaGetLastError());
}

void LaunchDeriveFlowMask(const float* fm05, const float* v, const NetGeometry& g, double t, int iters,
                          float* out, cudaStream_t s) {
    DeriveParams p;
    p.nd = static_cast<float>(-(t - 0.5));
    p.nt = static_cast<float>(-t);
    p.omt = static_cast<float>(1.0 - t);
    p.t = static_cast<float>(t);
    p.f1 = static_cast<float>(2.0 * (1.0 - t));
    p.iters = iters;
    DeriveKernel<<<Grid(g.pw, g.ph), dim3(kBlockX, kBlockY), 0, s>>>(fm05, v, g.pw, g.ph, MakeSampler(g.pw),
                                                                    MakeSampler(g.ph), p, out);
    FILMFI_CUDA(cudaGetLastError());
}

void LaunchMoveOn(const float* fm05, float* v, const NetGeometry& g, const PictureArea& area, double t, int iters, float* scratch,
                  float* last, MoveOnStats* stats, cudaStream_t s) {
    const size_t plane = static_cast<size_t>(g.pw) * g.ph;
    const dim3 block(kBlockX, kBlockY), grid = Grid(g.pw, g.ph);
    const float unit = g.nw / 210.0f;
    FILMFI_CUDA(cudaMemsetAsync(stats, 0, sizeof(*stats), s));
    FILMFI_CUDA(cudaMemsetAsync(scratch, 0, 7 * plane * sizeof(float), s));
    LastMotionKernel<<<grid, block, 0, s>>>(fm05, v, g.pw, g.ph, MakeSampler(g.pw), MakeSampler(g.ph), iters, last);
    OnHistKernel<<<Grid(area.right - area.left, area.bottom - area.top), block, 0, s>>>(last, g.pw, g.ph, area, stats);
    OnMedianKernel<<<1, 2, 0, s>>>(stats);
    // Planes 0-5 sums (64 bits), 6 what arrived, 7-9 the finest level, then 4 planes for each coarser one: a third of 4 in all.
    long long* const sum = reinterpret_cast<long long*>(scratch);
    unsigned int* const cover = reinterpret_cast<unsigned int*>(scratch + 6 * plane);
    OnPushKernel<<<Grid(g.nw, g.nh), block, 0, s>>>(last, g, area, static_cast<float>(t - 1.0), unit, stats, reinterpret_cast<unsigned long long*>(sum), cover);
    float* level[kOnLevels + 1] = {scratch + 7 * plane};
    int w[kOnLevels + 1] = {g.pw}, h[kOnLevels + 1] = {g.ph};
    OnSeenKernel<<<grid, block, 0, s>>>(sum, cover, g.pw, g.ph, unit, stats, level[0]);
    for (int k = 1; k <= kOnLevels; ++k) {
        w[k] = (w[k - 1] + 1) / 2, h[k] = (h[k - 1] + 1) / 2;
        level[k] = level[k - 1] + (k == 1 ? 3 : 4) * static_cast<size_t>(w[k - 1]) * h[k - 1];
        OnDownKernel<<<Grid(w[k], h[k]), block, 0, s>>>(level[k - 1], w[k - 1], h[k - 1], k == 1, level[k]);
    }
    for (int k = kOnLevels; k >= 0; --k)
        OnUpKernel<<<Grid(w[k], h[k]), block, 0, s>>>(level[k], w[k], h[k], k == 0, k < kOnLevels ? level[k + 1] : nullptr, k ? level[k] : v);
    FILMFI_CUDA(cudaGetLastError());
}

void LaunchMoveOnFlowMask(const float* v, const NetGeometry& g, const PictureArea& area, double t, double from, float* out, cudaStream_t s) {
    OnFlowMaskKernel<<<Grid(g.pw, g.ph), dim3(kBlockX, kBlockY), 0, s>>>(v, g.pw, g.ph, area, static_cast<float>(t), static_cast<float>(t - from), out);
    FILMFI_CUDA(cudaGetLastError());
}

void LaunchShiftNet(const float* in, const NetGeometry& g, const PictureArea& area, int dx, int dy, float* out, cudaStream_t s) {
    ShiftNetKernel<<<Grid(g.pw, g.ph), dim3(kBlockX, kBlockY), 0, s>>>(in, g, area, dx, dy, out);
    FILMFI_CUDA(cudaGetLastError());
}

void LaunchShiftFlow(const float* in, const NetGeometry& g, const PictureArea& area, int dx, int dy, float* fm05, cudaStream_t s) {
    // Where both moved pictures show something, without the last pixels before their repeated edges.
    const int kEdge = std::max(2, g.nw / 240), mx = std::abs(dx) + kEdge, my = std::abs(dy) + kEdge;
    const int2 lo = make_int2(std::min(area.left + mx, (area.left + area.right) / 2), std::min(area.top + my, (area.top + area.bottom) / 2));
    const int2 hi = make_int2(std::max(area.right - 1 - mx, lo.x), std::max(area.bottom - 1 - my, lo.y));
    ShiftFlowKernel<<<Grid(g.pw, g.ph), dim3(kBlockX, kBlockY), 0, s>>>(in, g, area, static_cast<float>(dx), static_cast<float>(dy), lo, hi, fm05);
    FILMFI_CUDA(cudaGetLastError());
}

void LaunchPanMask(const float* fm, const NetGeometry& g, const PictureArea& area, float* out, cudaStream_t s) {
    PanMaskKernel<<<Grid(g.pw, g.ph), dim3(kBlockX, kBlockY), 0, s>>>(fm, g, area, 50.0f / static_cast<float>(g.nw), out);
    FILMFI_CUDA(cudaGetLastError());
}

namespace {
// 0.42 % of the picture's width where the motion jumps, half of it where it is even, so that the soft edges look the same
// at every network size; at least the 2 network pixels that smooth the network's own steps.
kdetail::SoftReach MakeSoftReach(const NetGeometry& g) {
    const float hi = fmaxf(static_cast<float>(g.nw) / 240.0f, 2.0f);
    return {fmaxf(0.5f * hi, 2.0f), hi};
}

// Flows are in network pixels; scaled to the plane's pixels (1/res for luma, 0.5/res for chroma).
struct WarpGrids {
    Upsampler uy, uc;
    Sampler yx, yy, cx, cy;
};
WarpGrids MakeWarpGrids(const NetGeometry& g) {
    const double inv_res = static_cast<double>(g.width) / g.nw;
    const int cw = g.width / 2, chh = g.height / 2;
    return {{static_cast<float>(g.nw) / static_cast<float>(g.width), static_cast<float>(g.nh) / static_cast<float>(g.height),
             static_cast<float>(inv_res)},
            {static_cast<float>(g.nw) / static_cast<float>(cw), static_cast<float>(g.nh) / static_cast<float>(chh),
             static_cast<float>(0.5 * inv_res)},
            MakeSampler(g.width), MakeSampler(g.height), MakeSampler(cw), MakeSampler(chh)};
}
}  // namespace

void LaunchSoftFlowMask(const YuvFrame& a, const YuvFrame& b, const float* fm, const NetGeometry& g, SoftEdges soft, float* mean,
                        cudaStream_t s, const WarpPart& part) {
    const bool borders = soft == SoftEdges::Borders;
    constexpr float kLimit = 4.0f;  // 10-bit code values; less is grain, which the averaging would only blur
    const WarpGrids w = MakeWarpGrids(g);
    const dim3 grid = Grid(g.nw, g.nh), block(kBlockX, kBlockY);
    SoftFmKernel<<<grid, block, 0, s>>>(fm, g, borders, mean);
    FILMFI_CUDA(cudaGetLastError());
    const SoftReach reach = MakeSoftReach(g);
    if (reach.grows() || borders) {
        SoftJumpKernel<<<grid, block, 0, s>>>(g, reach, borders, mean);
        FILMFI_CUDA(cudaGetLastError());
        SoftReachKernel<<<grid, block, 0, s>>>(g, reach, borders, mean);
        FILMFI_CUDA(cudaGetLastError());
    }
    SoftTestKernel<<<grid, block, 0, s>>>(a, b, fm, g, w.uy, w.uc, w.yx, w.yy, w.cx, w.cy, reach, borders, kLimit, part, mean);
    FILMFI_CUDA(cudaGetLastError());
    SoftWidenKernel<<<grid, block, 0, s>>>(g, mean);
    FILMFI_CUDA(cudaGetLastError());
}

void LaunchWarpYuv(const YuvFrame& a, const YuvFrame& b, const float* fm, const NetGeometry& g,
                   const YuvFrame& out, cudaStream_t s, const float* mean, SoftEdges soft, const GrainMix& grain,
                   const WarpPart& part) {
    const WarpGrids w = MakeWarpGrids(g);
    const SoftReach reach = MakeSoftReach(g);
    const dim3 block(kBlockX, kBlockY), luma = Grid(g.width, g.height), chroma = Grid(g.width / 2, g.height / 2);
    auto launch = [&](auto luma_kernel, auto chroma_kernel) {
        luma_kernel<<<luma, block, 0, s>>>(a, b, fm, g, w.uy, w.yx, w.yy, mean, reach, grain, part, out);
        FILMFI_CUDA(cudaGetLastError());
        chroma_kernel<<<chroma, block, 0, s>>>(a, b, fm, g, w.uc, w.cx, w.cy, mean, reach, grain, part, out);
        FILMFI_CUDA(cudaGetLastError());
    };
    switch (soft) {
    case SoftEdges::Off: launch(WarpLumaKernel<SoftEdges::Off>, WarpChromaKernel<SoftEdges::Off>); break;
    case SoftEdges::Borders: launch(WarpLumaKernel<SoftEdges::Borders>, WarpChromaKernel<SoftEdges::Borders>); break;
    case SoftEdges::All: launch(WarpLumaKernel<SoftEdges::All>, WarpChromaKernel<SoftEdges::All>); break;
    }
}

// ---------------------------------------------------------------- film grain
// Mirrors split_grain in filmvfi/core_ref.py. Kernels with N channels: 1 for luma, 2 for Cb and Cr in one pass, whose maps and
// statistics lie one after the other (maps of a channel: gg.bw * gg.bh blocks).
namespace kdetail {

__device__ __forceinline__ float SmoothStep(float v, float lo, float hi) {
    const float t = fminf(fmaxf((v - lo) / (hi - lo), 0.0f), 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

// One plane of a frame, or of the block means of the second round, with 1 or 2 interleaved channels. Read as (code value - zero) / range, luma around 0.5.
struct GrainPlane {
    void* p = nullptr;
    size_t pitch = 0;
    int channels = 1;
    int w = 0, h = 0;
    enum Kind { kNv12, kP010, kFloat } kind = kFloat;
    float zero = 0.0f, range = 1.0f, per_range = 1.0f;  // per_range: 1 / range
    cudaTextureObject_t tex = 0;  // of a frame

    __device__ __forceinline__ float at(int x, int y, int c) const {
        const char* row = Row(p, pitch, y);
        const int i = x * channels + c;
        if (kind == kFloat) return reinterpret_cast<const float*>(row)[i];
        return ((kind == kNv12 ? 4.0f : 1.0f) * Load(row, i, kind == kNv12) - zero) * per_range;
    }
    __device__ __forceinline__ float at(const Taps& t, int c) const {
        float v = at(t.x0, t.y0, c) * t.nw;
        if (t.in_e) v += at(t.x0 + 1, t.y0, c) * t.ne;
        if (t.in_s) v += at(t.x0, t.y0 + 1, c) * t.sw;
        if (t.in_e && t.in_s) v += at(t.x0 + 1, t.y0 + 1, c) * t.se;
        return v;
    }
    // All N channels between the pixels. Tex: by the texture units (frames), which is not faster everywhere.
    template <bool Tex, int N>
    __device__ __forceinline__ void between(float x, float y, float (&v)[N]) const {
        if constexpr (Tex) {
            const float k = (kind == kNv12 ? 4.0f : 1.0f) * CodeValues(kind == kNv12);
            if constexpr (N == 1) {
                v[0] = (k * tex2D<float>(tex, x + 0.5f, y + 0.5f) - zero) * per_range;
            } else {
                const float2 s = tex2D<float2>(tex, x + 0.5f, y + 0.5f);
                v[0] = (k * s.x - zero) * per_range;
                v[1] = (k * s.y - zero) * per_range;
            }
        } else {
            const Taps t = MakeTaps(x, y, w, h);
            for (int c = 0; c < N; ++c) v[c] = at(t, c);
        }
    }
    __device__ __forceinline__ void set(int x, int y, int channel, float v) const {
        char* row = Row(p, pitch, y);
        const int i = x * channels + channel;
        const float c = v * range + zero;
        if (kind == kFloat) reinterpret_cast<float*>(row)[i] = v;
        else if (kind == kNv12) reinterpret_cast<uint8_t*>(row)[i] = static_cast<uint8_t>(fminf(fmaxf(c / 4.0f + 0.5f, 0.0f), 255.0f));
        else reinterpret_cast<uint16_t*>(row)[i] = static_cast<uint16_t>(fminf(fmaxf(c * 64.0f + 0.5f, 0.0f), 65535.0f));
    }
};

// Mean over (2 r + 1)^2 blocks, blocks at the border repeated.
template <int r>
__device__ __forceinline__ float4 BoxAt(const float4* p, const GrainGeometry& gg, int x, int y) {
    float4 s = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int j = -r; j <= r; ++j) {
        const float4* row = p + static_cast<size_t>(min(max(y + j, 0), gg.bh - 1)) * gg.bw;
        for (int i = -r; i <= r; ++i) {
            const float4 v = row[min(max(x + i, 0), gg.bw - 1)];
            s = make_float4(s.x + v.x, s.y + v.y, s.z + v.z, s.w + v.w);
        }
    }
    constexpr float n = static_cast<float>((2 * r + 1) * (2 * r + 1));
    return make_float4(s.x / n, s.y / n, s.z / n, s.w / n);
}

// Block maps for the texture units (GrainMemory), channel c below the first one. Values -1..1.
constexpr float kMapSigma = 8.0f, kMapMotion = 1.0f / 1024.0f;  // scale of a standard deviation, of a motion in pixels
__device__ __forceinline__ short4* MapBlock(const GrainMap& m, const GrainGeometry& gg, int x, int y, int c) {
    return reinterpret_cast<short4*>(static_cast<char*>(m.p) + (y + static_cast<size_t>(c) * gg.bh) * m.pitch) + x;
}
__device__ __forceinline__ short Pack16(float v) { return static_cast<short>(rintf(32767.0f * fminf(fmaxf(v, -1.0f), 1.0f))); }

// At a pixel position, bilinear.
__device__ __forceinline__ float4 MapAt(const GrainMap& m, const GrainGeometry& gg, float x, float y, int c) {
    const float fx = fminf(fmaxf((x + 0.5f) * gg.per_block, 0.5f), gg.bw - 0.5f), fy = fminf(fmaxf((y + 0.5f) * gg.per_block, 0.5f), gg.bh - 0.5f);
    return tex2D<float4>(m.tex, fx, fy + static_cast<float>(c * gg.bh));
}

// Per block: mean (x), mean of the square (y) and brightness (z; luma - 0.5). Chroma takes the brightness from the 2 x 2
// luma blocks at its place (luma, lg); null for luma.
template <int N>
__global__ void GrainBlockKernel(GrainPlane f, GrainGeometry gg, const float4* luma, GrainGeometry lg, float4* out) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= gg.bw || y >= gg.bh) return;
    const size_t blocks = static_cast<size_t>(gg.bw) * gg.bh, at = static_cast<size_t>(y) * gg.bw + x;
    float s[N] = {}, q[N] = {};
    int n = 0;
    for (int j = y * gg.block; j < min((y + 1) * gg.block, f.h); ++j)
        for (int i = x * gg.block; i < min((x + 1) * gg.block, f.w); ++i, ++n)
            for (int c = 0; c < N; ++c) {
                const float v = f.at(i, j, c);
                s[c] += v;
                q[c] += v * v;
            }
    float bright = s[0] / n;
    if (luma) {
        const int x0 = min(2 * x, lg.bw - 1), x1 = min(2 * x + 1, lg.bw - 1), y0 = min(2 * y, lg.bh - 1), y1 = min(2 * y + 1, lg.bh - 1);
        const float4 *u = luma + static_cast<size_t>(y0) * lg.bw, *l = luma + static_cast<size_t>(y1) * lg.bw;
        bright = 0.25f * (u[x0].x + u[x1].x + l[x0].x + l[x1].x);
    }
    for (int c = 0; c < N; ++c) out[c * blocks + at] = make_float4(s[c] / n, q[c] / n, bright, 0.0f);
}

// Black (bars) does not count.
__device__ __forceinline__ void CountVariance(unsigned int (*hist)[kGrainBins], float bright, float v) {
    if (bright < 0.01f) return;
    const int step = min(static_cast<int>(bright * kGrainSteps), kGrainSteps - 1);
    const int bin = static_cast<int>(fminf(fmaxf((log2f(fmaxf(v, 1e-9f)) + 30.0f) * 8.0f, 0.0f), kGrainBins - 1.0f));
    atomicAdd(&hist[step][bin], 1u);
}

// Local mean (x), variance (y) and brightness (z, 0..1) over 5 x 5 blocks, and the first histogram.
template <int N>
__global__ void GrainVarianceKernel(const float4* in, GrainGeometry gg, float4* out, GrainStats* stats) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= gg.bw || y >= gg.bh) return;
    const size_t blocks = static_cast<size_t>(gg.bw) * gg.bh, at = static_cast<size_t>(y) * gg.bw + x;
    for (int c = 0; c < N; ++c) {
        const float4 s = BoxAt<2>(in + c * blocks, gg, x, y);
        const float bright = s.z + 0.5f, v = fmaxf(s.y - s.x * s.x, 0.0f);
        out[c * blocks + at] = make_float4(s.x, v, bright, 0.0f);
        CountVariance(stats[c].hist[0], bright, v);
    }
}

// Motion from the frame at the centre of a block to the other frame of the pair, pixels of the plane (from the flows in the
// middle, one step). u: blocks to network pixels.
__device__ __forceinline__ float2 MotionToOther(const float* fm, const NetGeometry& g, const Upsampler& u, bool second, int x, int y) {
    float f[5], h[5];
    const int own = second ? 2 : 0, other = second ? 0 : 2;
    UpsampleFm(fm, g, u, x, y, f);
    UpsampleFm(fm, g, u, x, y, h, -f[own] / u.flow_scale, -f[own + 1] / u.flow_scale);
    return make_float2(h[other] - h[own], h[other + 1] - h[own + 1]);
}

// It takes many reads, and most steps need it: once for all blocks. second: known when compiling, it saves the reads of the other flows.
template <bool second>
__global__ void GrainMotionKernel(const float* fm, NetGeometry g, GrainGeometry gg, Upsampler u, float2* out) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= gg.bw || y >= gg.bh) return;
    out[static_cast<size_t>(y) * gg.bw + x] = MotionToOther(fm, g, u, second, x, y);
}

// Per block: mean (x) and mean of the square (y) of the difference to the other frame along the motion. Detail moves along and
// drops out, the grain of both frames is left. w: how much more variance that is than of one frame, whose grain gets weaker
// when read between the pixels. Every other pixel is enough in blocks of 4 x 4, as in a chessboard.
template <int N, bool Tex>
__global__ void GrainMovedKernel(GrainPlane f, GrainPlane o, const float2* motion, GrainGeometry gg, float4* out) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= gg.bw || y >= gg.bh) return;
    const size_t blocks = static_cast<size_t>(gg.bw) * gg.bh, at = static_cast<size_t>(y) * gg.bw + x;
    const float2 d = motion[at];
    float s[N] = {}, q[N] = {};
    int n = 0;
    const int step = gg.block >= 4 ? 2 : 1;
    for (int j = y * gg.block; j < min((y + 1) * gg.block, f.h); ++j)
        for (int i = x * gg.block + (step == 2 ? j & 1 : 0); i < min((x + 1) * gg.block, f.w); i += step, ++n) {
            const float px = fminf(fmaxf(i + d.x, 0.0f), o.w - 1.0f), py = fminf(fmaxf(j + d.y, 0.0f), o.h - 1.0f);
            float there[N];
            o.between<Tex>(px, py, there);
            for (int c = 0; c < N; ++c) {
                const float v = f.at(i, j, c) - there[c];
                s[c] += v;
                q[c] += v * v;
            }
        }
    n = max(n, 1);
    const float wx = d.x - floorf(d.x), wy = d.y - floorf(d.y);
    const float more = 1.0f + (wx * wx + (1.0f - wx) * (1.0f - wx)) * (wy * wy + (1.0f - wy) * (1.0f - wy));
    for (int c = 0; c < N; ++c) out[c * blocks + at] = make_float4(s[c] / n, q[c] / n, 0.0f, more);
}

// The second histogram, from GrainMovedKernel's blocks (in) and GrainVarianceKernel's (for the brightness).
template <int N>
__global__ void GrainMovedVarianceKernel(const float4* in, const float4* variances, GrainGeometry gg, GrainStats* stats) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= gg.bw || y >= gg.bh) return;
    const size_t blocks = static_cast<size_t>(gg.bw) * gg.bh, at = static_cast<size_t>(y) * gg.bw + x;
    for (int c = 0; c < N; ++c) {
        const float4 s = BoxAt<2>(in + c * blocks, gg, x, y);
        CountVariance(stats[c].hist[1], variances[c * blocks + at].z, fmaxf(s.y - s.x * s.x, 0.0f) / in[c * blocks + at].w);
    }
}

// 40 % quantile of the variances at every step of brightness, the lower one of the two histograms: the frame alone takes a
// picture full of fine detail for grain, the difference along the motion is too high where the motion is wrong. Grain is alike
// everywhere, detail is not: at most kGrainSpread above the 10 % quantile. Steps with few blocks from the others. One block for
// each channel with a thread for each step.
__global__ void GrainTableKernel(GrainStats* stats) {
    __shared__ float q[kGrainSteps];
    __shared__ unsigned int n[kGrainSteps];
    stats += blockIdx.x;
    const int k = threadIdx.x;
    n[k] = 0;
    for (int i = 0; i < kGrainBins; ++i) n[k] += stats->hist[0][k][i];
    int bin = kGrainBins;
    for (int h = 0; h < 2; ++h) {
        unsigned int sum = 0;
        bool low = true;
        for (int i = 0; i < bin; ++i) {
            sum += stats->hist[h][k][i];
            if (low && static_cast<double>(sum) >= 0.1 * n[k]) {
                low = false;
                bin = min(bin, i + kGrainSpread);
            }
            if (static_cast<double>(sum) >= 0.4 * n[k]) bin = i;
        }
    }
    q[k] = exp2f((bin + 0.5f) / 8.0f - 30.0f);
    __syncthreads();
    int first = -1, last = -1;
    for (int i = 0; i < kGrainSteps; ++i)
        if (n[i] > 200) {
            if (first < 0) first = i;
            last = i;
        }
    float v = 0.0f;
    if (first >= 0) {
        const int at = min(max(k, first), last);
        int lo = at, hi = at;
        while (n[lo] <= 200) --lo;
        while (n[hi] <= 200) ++hi;
        v = hi > lo ? q[lo] + (q[hi] - q[lo]) * static_cast<float>(at - lo) / static_cast<float>(hi - lo) : q[lo];
    }
    stats->variance[k] = v;
    __syncthreads();
    if (k) return;
    double level = 0.0;
    unsigned int total = 0;
    for (int i = 0; i < kGrainSteps; ++i) {
        level += static_cast<double>(n[i]) * sqrtf(stats->variance[i]);
        total += n[i];
    }
    stats->level = first >= 0 ? static_cast<float>(level / total) : 0.0f;
}

// Per block: the guided filter's a and b before their averaging, and the grain's variance at this brightness (z).
template <int N>
__global__ void GrainGuideKernel(const float4* in, GrainGeometry gg, const GrainStats* stats, float4* out) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= gg.bw || y >= gg.bh) return;
    const size_t blocks = static_cast<size_t>(gg.bw) * gg.bh, at = static_cast<size_t>(y) * gg.bw + x;
    const float k = fminf(fmaxf(in[at].z * kGrainSteps - 0.5f, 0.0f), kGrainSteps - 1.0f);  // the brightness is that of the luma
    const int i = min(static_cast<int>(k), kGrainSteps - 2);
    for (int c = 0; c < N; ++c) {
        const float m = in[c * blocks + at].x, v = in[c * blocks + at].y;
        const float s2 = stats[c].variance[i] * (1.0f - (k - i)) + stats[c].variance[i + 1] * (k - i);
        const float a = fmaxf(v - 3.0f * s2, 0.0f) / (v + 1e-9f);
        out[c * blocks + at] = make_float4(a, m * (1.0f - a), s2, 0.0f);
    }
}

// The map of a plane: picture = x * value + y, largest grain z, standard deviation of the grain w (times kMapSigma).
template <int N>
__global__ void GrainMapKernel(const float4* in, GrainGeometry gg, GrainMap out) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= gg.bw || y >= gg.bh) return;
    const size_t blocks = static_cast<size_t>(gg.bw) * gg.bh, at = static_cast<size_t>(y) * gg.bw + x;
    for (int c = 0; c < N; ++c) {
        const float4 s = BoxAt<2>(in + c * blocks, gg, x, y);
        const float sigma = sqrtf(in[c * blocks + at].z);
        *MapBlock(out, gg, x, y, c) = make_short4(Pack16(s.x), Pack16(s.y), Pack16(3.25f * sigma), Pack16(kMapSigma * sigma));
    }
}

__device__ __forceinline__ float GrainOf(float v, const float4& m) { return fminf(fmaxf(v - m.x * v - m.y, -m.z), m.z); }

// Grain of the other frame's plane where the motion d leads from a pixel.
template <bool Tex, int N>
__device__ __forceinline__ void GrainThere(const GrainPlane& o, const GrainMap& mo, const GrainGeometry& gg, float dx, float dy, int x, int y,
                                           float (&grain)[N]) {
    const float px = fminf(fmaxf(x + dx, 0.0f), o.w - 1.0f), py = fminf(fmaxf(y + dy, 0.0f), o.h - 1.0f);
    o.between<Tex>(px, py, grain);
    for (int c = 0; c < N; ++c) grain[c] = GrainOf(grain[c], MapAt(mo, gg, px, py, c));
}

// Per block: energy of the frame's grain (x), of the other's along the motion (y), and their product (z). Every other pixel
// is enough in blocks of 4 x 4, as in a chessboard.
template <int N, bool Tex>
__global__ void GrainCommonKernel(GrainPlane f, GrainPlane o, GrainMap mf, GrainMap mo, const float2* motion, GrainGeometry gg,
                                  float4* out) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= gg.bw || y >= gg.bh) return;
    const size_t blocks = static_cast<size_t>(gg.bw) * gg.bh, at = static_cast<size_t>(y) * gg.bw + x;
    const float2 d = motion[at];
    float gf[N] = {}, go[N] = {}, gp[N] = {}, there[N];
    int n = 0;
    const int step = gg.block >= 4 ? 2 : 1;
    for (int j = y * gg.block; j < min((y + 1) * gg.block, f.h); ++j)
        for (int i = x * gg.block + (step == 2 ? j & 1 : 0); i < min((x + 1) * gg.block, f.w); i += step, ++n) {
            GrainThere<Tex>(o, mo, gg, d.x, d.y, i, j, there);
            for (int c = 0; c < N; ++c) {
                const float own = GrainOf(f.at(i, j, c), MapAt(mf, gg, static_cast<float>(i), static_cast<float>(j), c));
                gf[c] += own * own;
                go[c] += there[c] * there[c];
                gp[c] += own * there[c];
            }
        }
    n = max(n, 1);
    for (int c = 0; c < N; ++c) out[c * blocks + at] = make_float4(gf[c] / n, go[c] / n, gp[c] / n, 0.0f);
}

// Per block: how much of the residual is detail that both frames have (x), and how much counts at all (y; edges: less;
// slow, for a plane of that width: none where the motion is fast, 0: everywhere), and the motion to the other frame (z, w; times
// kMapMotion).
template <int N>
__global__ void GrainWeightKernel(const float4* in, GrainMap mf, const float2* motion, float slow, GrainGeometry gg, GrainMap out) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= gg.bw || y >= gg.bh) return;
    const size_t blocks = static_cast<size_t>(gg.bw) * gg.bh, at = static_cast<size_t>(y) * gg.bw + x;
    const float2 d = motion[at];
    const float fast = slow > 0.0f ? 1.0f - SmoothStep(sqrtf(d.x * d.x + d.y * d.y) / slow, 0.02f, 0.04f) : 1.0f;
    for (int c = 0; c < N; ++c) {
        const float4 s = BoxAt<4>(in + c * blocks, gg, x, y);
        const float same = SmoothStep(s.z / (sqrtf(s.x * s.y) + 1e-7f), 0.1f, 0.5f);
        const float sigma = MapBlock(mf, gg, x, y, c)->w / (32767.0f * kMapSigma);
        const float keep = 1.0f - SmoothStep(BoxAt<1>(in + c * blocks, gg, x, y).x / (4.0f * sigma * sigma + 1e-9f), 0.6f, 1.4f);
        *MapBlock(out, gg, x, y, c) = make_short4(Pack16(same), Pack16(keep * fast), Pack16(d.x * kMapMotion), Pack16(d.y * kMapMotion));
    }
}

// The plane without grain, or (residual) the grain itself.
template <int N, bool Tex>
__global__ void GrainPictureKernel(GrainPlane f, GrainPlane o, GrainMap mf, GrainMap mo, GrainMap weight, bool residual,
                                   GrainGeometry gg, GrainPlane out) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= f.w || y >= f.h) return;
    const float px = static_cast<float>(x), py = static_cast<float>(y);
    float4 w[N];
    float there[N];
    bool common = false;
    for (int c = 0; c < N; ++c) {
        w[c] = MapAt(weight, gg, px, py, c);
        common = common || (w[c].y > 0.0f && w[c].x > 0.0f);
    }
    if (common) GrainThere<Tex>(o, mo, gg, w[0].z / kMapMotion, w[0].w / kMapMotion, x, y, there);
    for (int c = 0; c < N; ++c) {
        const float v = f.at(x, y, c);
        float grain = 0.0f;
        if (w[c].y > 0.0f) {
            grain = GrainOf(v, MapAt(mf, gg, px, py, c));
            if (w[c].x > 0.0f) grain -= w[c].x * 0.5f * (grain + there[c]);
            grain *= w[c].y;
        }
        out.set(x, y, c, residual ? grain : v - grain);
    }
}

// Means of n x n pixels.
template <int N>
__global__ void GrainMeanKernel(GrainPlane f, int n, GrainPlane out) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= out.w || y >= out.h) return;
    float s[N] = {};
    int k = 0;
    for (int j = y * n; j < min((y + 1) * n, f.h); ++j)
        for (int i = x * n; i < min((x + 1) * n, f.w); ++i, ++k)
            for (int c = 0; c < N; ++c) s[c] += f.at(i, j, c);
    for (int c = 0; c < N; ++c) out.set(x, y, c, s[c] / k);
}

// Takes the grain of the second round (one value per n x n pixels) out of the plane, bilinear.
template <int N>
__global__ void GrainTakeKernel(GrainPlane coarse, int n, GrainPlane f) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= f.w || y >= f.h) return;
    const float px = fminf(fmaxf((x + 0.5f) / n - 0.5f, 0.0f), coarse.w - 1.0f), py = fminf(fmaxf((y + 0.5f) / n - 0.5f, 0.0f), coarse.h - 1.0f);
    const Taps t = MakeTaps(px, py, coarse.w, coarse.h);
    for (int c = 0; c < N; ++c) f.set(x, y, c, f.at(x, y, c) - coarse.at(t, c));
}

// Scratch memory: float4 maps of all luma blocks. kGrainLuma: GrainBlockKernel's of the luma, for the brightness of the chroma.
// kGrainMotion: float2, both frames.
enum { kGrainLuma, kGrainTemp = 2, kGrainTemp2, kGrainMeans, kGrainMotion, kGrainMaps };

__host__ GrainPlane PlaneOf(const YuvFrame& f, const NetGeometry& g, bool chroma) {
    GrainPlane p;
    p.p = chroma ? f.uv : f.y;
    p.pitch = chroma ? f.uv_pitch : f.y_pitch;
    p.channels = chroma ? 2 : 1;
    p.w = chroma ? g.width / 2 : g.width;
    p.h = chroma ? g.height / 2 : g.height;
    p.kind = g.nv12 ? GrainPlane::kNv12 : GrainPlane::kP010;
    p.zero = chroma ? 512.0f : 502.0f;
    p.range = chroma ? 896.0f : 876.0f;
    p.per_range = 1.0f / p.range;
    p.tex = chroma ? f.uv_tex : f.y_tex;
    return p;
}

__host__ GrainGeometry BlocksOf(const GrainPlane& p, int block) {
    return {block, (p.w + block - 1) / block, (p.h + block - 1) / block, 1.0f / block};
}

// Blocks of a plane to network pixels. scale: luma pixels per pixel of the plane.
__host__ Upsampler BlockUpsampler(const NetGeometry& g, const GrainGeometry& gg, int scale) {
    const double per_block = static_cast<double>(scale) * gg.block;
    return {static_cast<float>(g.nw * per_block / g.width), static_cast<float>(g.nh * per_block / g.height),
            static_cast<float>(static_cast<double>(g.width) / g.nw / scale)};
}

struct GrainScratch {
    const GrainMemory& mem;
    size_t blocks;
    __host__ float4* map(int i) const { return reinterpret_cast<float4*>(mem.scratch) + i * blocks; }
    __host__ float2* motion(int frame) const { return reinterpret_cast<float2*>(map(kGrainMotion)) + frame * blocks; }
};

// Strength of the grain in the N channels of a plane of both frames (stats: N of the first frame, N of the second), and their
// maps unless `measure` is set. lg: blocks of the luma, whose means are there already (null: this is the luma). Leaves the motion
// of the blocks for PlaneSplit.
template <int N>
__host__ void PlaneStats(const GrainPlane (&f)[2], const GrainGeometry& gg, const GrainGeometry* lg, int scale, const float* fm05,
                         const NetGeometry& g, GrainStats* stats, const GrainScratch& m, bool measure, cudaStream_t s) {
    const dim3 grid = Grid(gg.bw, gg.bh), block(kBlockX, kBlockY);
    const Upsampler u = BlockUpsampler(g, gg, scale);
    float4 *const t1 = m.map(kGrainTemp), *const t2 = m.map(kGrainTemp2);
    FILMFI_CUDA(cudaMemsetAsync(stats, 0, 2 * N * sizeof(GrainStats), s));
    for (int i = 0; i < 2; ++i) {
        float4 *const luma = m.map(kGrainLuma + i), *const means = lg ? t1 : luma;
        GrainStats* const own = stats + i * N;
        GrainBlockKernel<N><<<grid, block, 0, s>>>(f[i], gg, lg ? luma : nullptr, lg ? *lg : gg, means);
        FILMFI_CUDA(cudaGetLastError());
        GrainVarianceKernel<N><<<grid, block, 0, s>>>(means, gg, t2, own);
        FILMFI_CUDA(cudaGetLastError());
        if (i) GrainMotionKernel<true><<<grid, block, 0, s>>>(fm05, g, gg, u, m.motion(i));
        else GrainMotionKernel<false><<<grid, block, 0, s>>>(fm05, g, gg, u, m.motion(i));
        FILMFI_CUDA(cudaGetLastError());
        if (N == 1 && f[0].tex) GrainMovedKernel<N, true><<<grid, block, 0, s>>>(f[i], f[1 - i], m.motion(i), gg, t1);
        else GrainMovedKernel<N, false><<<grid, block, 0, s>>>(f[i], f[1 - i], m.motion(i), gg, t1);
        FILMFI_CUDA(cudaGetLastError());
        GrainMovedVarianceKernel<N><<<grid, block, 0, s>>>(t1, t2, gg, own);
        FILMFI_CUDA(cudaGetLastError());
        GrainTableKernel<<<N, kGrainSteps, 0, s>>>(own);
        FILMFI_CUDA(cudaGetLastError());
        if (measure) continue;
        GrainGuideKernel<N><<<grid, block, 0, s>>>(t2, gg, own, t1);
        FILMFI_CUDA(cudaGetLastError());
        GrainMapKernel<N><<<grid, block, 0, s>>>(t1, gg, m.mem.picture[i]);
        FILMFI_CUDA(cudaGetLastError());
    }
}

// A plane of both frames after PlaneStats: without grain, or only the grain (residual).
template <int N>
__host__ void PlaneSplit(const GrainPlane (&f)[2], const GrainPlane (&out)[2], const GrainGeometry& gg, bool residual, int scale,
                         const NetGeometry& g, const GrainScratch& m, cudaStream_t s) {
    const dim3 grid = Grid(gg.bw, gg.bh), block(kBlockX, kBlockY);
    const float slow = N > 1 ? g.nw * BlockUpsampler(g, gg, scale).flow_scale : 0.0f;
    float4* const t1 = m.map(kGrainTemp);
    const GrainMap& weight = m.mem.weight;
    const bool tex = f[0].tex != 0;
    for (int i = 0; i < 2; ++i) {
        const GrainMap &mf = m.mem.picture[i], &mo = m.mem.picture[1 - i];
        if (N == 1 && tex) GrainCommonKernel<N, true><<<grid, block, 0, s>>>(f[i], f[1 - i], mf, mo, m.motion(i), gg, t1);
        else GrainCommonKernel<N, false><<<grid, block, 0, s>>>(f[i], f[1 - i], mf, mo, m.motion(i), gg, t1);
        FILMFI_CUDA(cudaGetLastError());
        GrainWeightKernel<N><<<grid, block, 0, s>>>(t1, mf, m.motion(i), slow, gg, weight);
        FILMFI_CUDA(cudaGetLastError());
        const dim3 pixels = Grid(f[i].w, f[i].h);
        if (tex) GrainPictureKernel<N, true><<<pixels, block, 0, s>>>(f[i], f[1 - i], mf, mo, weight, residual, gg, out[i]);
        else GrainPictureKernel<N, false><<<pixels, block, 0, s>>>(f[i], f[1 - i], mf, mo, weight, residual, gg, out[i]);
        FILMFI_CUDA(cudaGetLastError());
    }
}

// The second round for a plane that has been through the first one: the same with its means of gg.block x gg.block pixels. luma:
// its blocks, set by the luma for the chroma.
template <int N>
__host__ void PlaneCoarse(const GrainPlane (&full)[2], const GrainGeometry& gg, GrainGeometry* luma, const float* fm05, const NetGeometry& g,
                          GrainStats* stats, const GrainScratch& m, cudaStream_t s) {
    const dim3 block(kBlockX, kBlockY);
    const GrainGeometry size = BlocksOf(full[0], gg.block);
    GrainPlane f[2], grain[2];
    for (int i = 0; i < 4; ++i) {
        GrainPlane& p = i < 2 ? f[i] : grain[i - 2];
        p.p = reinterpret_cast<float*>(m.map(kGrainMeans)) + i * gg.blocks();
        p.channels = N;
        p.pitch = size.bw * N * sizeof(float);
        p.w = size.bw;
        p.h = size.bh;
    }
    for (int i = 0; i < 2; ++i) {
        GrainMeanKernel<N><<<Grid(size.bw, size.bh), block, 0, s>>>(full[i], gg.block, f[i]);
        FILMFI_CUDA(cudaGetLastError());
    }
    const GrainGeometry pg = BlocksOf(f[0], 4);
    if (N == 1) *luma = pg;
    const int scale = N * gg.block;  // chroma has half the size
    PlaneStats<N>(f, pg, N == 1 ? nullptr : luma, scale, fm05, g, stats, m, false, s);
    PlaneSplit<N>(f, grain, pg, true, scale, g, m, s);
    for (int i = 0; i < 2; ++i) {
        GrainTakeKernel<N><<<Grid(full[i].w, full[i].h), block, 0, s>>>(grain[i], gg.block, full[i]);
        FILMFI_CUDA(cudaGetLastError());
    }
}

}  // namespace kdetail

GrainGeometry MakeGrainGeometry(const NetGeometry& g) {
    GrainGeometry gg;
    gg.block = std::max(1, (4 * g.width + 960) / 1920 / 2);
    gg.bw = (g.width + gg.block - 1) / gg.block;
    gg.bh = (g.height + gg.block - 1) / gg.block;
    gg.per_block = 1.0f / gg.block;
    return gg;
}

size_t GrainScratchFloats(const GrainGeometry& gg) { return 4 * kGrainMaps * gg.blocks(); }
size_t GrainMapBytes(const GrainGeometry& gg) { return gg.bw * sizeof(short4); }
size_t GrainMapRows(const GrainGeometry& gg) { return gg.bh + 2; }  // or both channels of the chroma, half as high, rounded up

void LaunchGrainStats(const YuvFrame& a, const YuvFrame& b, const float* fm05, const NetGeometry& g, const GrainGeometry& gg, GrainStats* stats,
                      const GrainMemory& mem, bool measure, cudaStream_t s) {
    const GrainPlane f[2] = {PlaneOf(a, g, false), PlaneOf(b, g, false)};
    PlaneStats<1>(f, gg, nullptr, 1, fm05, g, stats, {mem, gg.blocks()}, measure, s);
}

void LaunchSplitGrain(const YuvFrame& a, const YuvFrame& b, const float* fm05, const NetGeometry& g, const GrainGeometry& gg,
                      GrainStats* stats, const GrainMemory& mem, bool coarse, GrainChroma colour, const YuvFrame& out_a,
                      const YuvFrame& out_b, cudaStream_t s) {
    const GrainScratch m{mem, gg.blocks()};
    const GrainPlane luma[2] = {PlaneOf(a, g, false), PlaneOf(b, g, false)}, chroma[2] = {PlaneOf(a, g, true), PlaneOf(b, g, true)};
    const GrainPlane out_luma[2] = {PlaneOf(out_a, g, false), PlaneOf(out_b, g, false)};
    const GrainPlane out_chroma[2] = {PlaneOf(out_a, g, true), PlaneOf(out_b, g, true)};
    PlaneSplit<1>(luma, out_luma, gg, false, 1, g, m, s);
    const GrainGeometry cg = BlocksOf(chroma[0], gg.block);
    if (colour != GrainChroma::Leave) PlaneStats<2>(chroma, cg, &gg, 2, fm05, g, stats + kGrainChromaStats, m, colour == GrainChroma::Measure, s);
    if (colour != GrainChroma::Split) return;
    PlaneSplit<2>(chroma, out_chroma, cg, false, 2, g, m, s);
    if (!coarse) return;
    GrainGeometry coarse_luma;
    GrainStats* const other = stats + kGrainRead;
    PlaneCoarse<1>(out_luma, gg, &coarse_luma, fm05, g, other, m, s);
    PlaneCoarse<2>(out_chroma, gg, &coarse_luma, fm05, g, other, m, s);
}

// ---------------------------------------------------------------- marks
namespace kdetail {

// Mixes a plane with fixed code values (10 bit), c1 for every second sample, and draws the border in b0, b1.
// step: samples per pixel column of the plane (2: chroma, whose border is given in its own columns and rows).
__global__ void MarkKernel(const void* src, size_t src_pitch, int w, int h, bool nv12, float c0, float c1, float share,
                           float b0, float b1, Border b, int step, void* out, size_t out_pitch) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;
    const float v = Load10(static_cast<const char*>(src) + y * src_pitch, x, nv12);
    const int px = x / step;
    const bool picture = px >= b.left && px < b.right && y >= b.top && y < b.bottom;
    const bool inner = px >= b.left + b.width && px < b.right - b.width && y >= b.top + b.width && y < b.bottom - b.width;
    const float r = b.width > 0 && picture && !inner ? ((x & 1) ? b1 : b0) : v + (((x & 1) ? c1 : c0) - v) * share;
    char* o = static_cast<char*>(out) + y * out_pitch;
    if (nv12) reinterpret_cast<uint8_t*>(o)[x] = static_cast<uint8_t>(r / 4.0f + 0.5f);
    else reinterpret_cast<uint16_t*>(o)[x] = static_cast<uint16_t>(static_cast<uint16_t>(r + 0.5f) << 6);
}

}  // namespace kdetail

void LaunchMarkYuv(const YuvFrame& src, Tint tint, const Border& border, const NetGeometry& g, const YuvFrame& out, cudaStream_t s) {
    struct Colour { float y, cb, cr; };
    constexpr Colour kRed{400.0f, 420.0f, 800.0f}, kYellow{600.0f, 200.0f, 570.0f}, kBlue{350.0f, 800.0f, 440.0f}, kGreen{500.0f, 260.0f, 220.0f};
    const Colour c = tint == Tint::Yellow ? kYellow : tint == Tint::Blue ? kBlue : kRed;
    const bool on = tint != Tint::None;
    MarkKernel<<<Grid(g.width, g.height), dim3(kBlockX, kBlockY), 0, s>>>(src.y, src.y_pitch, g.width, g.height, g.nv12, c.y, c.y, on ? 0.3f : 0.0f,
                                                                          kGreen.y, kGreen.y, border, 1, out.y, out.y_pitch);
    FILMFI_CUDA(cudaGetLastError());
    const int w = g.width / 2 * 2, h = g.height / 2;
    const Border half{border.left / 2, border.top / 2, border.right / 2, border.bottom / 2, border.width / 2};
    MarkKernel<<<Grid(w, h), dim3(kBlockX, kBlockY), 0, s>>>(src.uv, src.uv_pitch, w, h, g.nv12, c.cb, c.cr, on ? 0.7f : 0.0f,
                                                             kGreen.cb, kGreen.cr, half, 2, out.uv, out.uv_pitch);
    FILMFI_CUDA(cudaGetLastError());
}

// ---------------------------------------------------------------- blend without motion
namespace kdetail {

// R'G'B' to linear light and back; odd around 0, so that values below black survive the round trip.
__device__ __forceinline__ float ToLinear(float v, Curve curve) {
    const float x = fminf(fabsf(v), 1.5f);
    float l;
    if (curve == Curve::PQ) {
        const float p = powf(x, 32.0f / 2523.0f);
        l = powf(fmaxf(p - 0.8359375f, 0.0f) / (18.8515625f - 18.6875f * p), 16384.0f / 2610.0f);
    } else if (curve == Curve::HLG) {
        l = x <= 0.5f ? x * x / 3.0f : (expf((x - 0.55991073f) / 0.17883277f) + 0.28466892f) / 12.0f;
        l = powf(l, 1.2f);  // system gamma, per channel
    } else {
        l = powf(x, 2.2f);
    }
    return v < 0.0f ? -l : l;
}
__device__ __forceinline__ float FromLinear(float v, Curve curve) {
    float l = fabsf(v), x;
    if (curve == Curve::PQ) {
        const float p = powf(l, 2610.0f / 16384.0f);
        x = powf((0.8359375f + 18.8515625f * p) / (1.0f + 18.6875f * p), 2523.0f / 32.0f);
    } else if (curve == Curve::HLG) {
        l = powf(l, 1.0f / 1.2f);
        x = l <= 1.0f / 12.0f ? sqrtf(3.0f * l) : 0.17883277f * logf(12.0f * l - 0.28466892f) + 0.55991073f;
    } else {
        x = powf(l, 1.0f / 2.2f);
    }
    return v < 0.0f ? -x : x;
}

// One thread per chroma sample: its 2 x 2 luma samples and the chroma pair.
__global__ void BlendKernel(YuvFrame a, YuvFrame b, float w, YuvCoeffs c, Curve curve, NetGeometry g, YuvFrame out) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= g.width / 2 || y >= g.height / 2) return;
    const YuvFrame* f[2] = {&a, &b};
    float yy[2][4], uv[2][2];  // code values of the format
    for (int k = 0; k < 2; ++k) {
        for (int i = 0; i < 4; ++i) yy[k][i] = Load(Row(f[k]->y, f[k]->y_pitch, 2 * y + i / 2), 2 * x + i % 2, g.nv12);
        for (int i = 0; i < 2; ++i) uv[k][i] = Load(Row(f[k]->uv, f[k]->uv_pitch, y), 2 * x + i, g.nv12);
    }
    float oy[4], ouv[2];
    bool same = uv[0][0] == uv[1][0] && uv[0][1] == uv[1][1];
    for (int i = 0; i < 4; ++i) same &= yy[0][i] == yy[1][i];
    if (same) {
        for (int i = 0; i < 4; ++i) oy[i] = yy[0][i];
        ouv[0] = uv[0][0];
        ouv[1] = uv[0][1];
    } else {
        const float q = g.nv12 ? 1.0f : 4.0f;  // limited range: 16-235 and 16-240, 4 times that with 10 bits
        const float kr = 1.0f - 0.5f * c.a, kb = 1.0f - 0.5f * c.d;
        float mcb = 0.0f, mcr = 0.0f;
        for (int i = 0; i < 4; ++i) {
            float rgb[2][3];
            for (int k = 0; k < 2; ++k) {
                const float l = (yy[k][i] - 16.0f * q) / (219.0f * q);
                const float cb = (uv[k][0] - 128.0f * q) / (224.0f * q), cr = (uv[k][1] - 128.0f * q) / (224.0f * q);
                rgb[k][0] = l + c.a * cr;
                rgb[k][1] = l - c.b * cb - c.c * cr;
                rgb[k][2] = l + c.d * cb;
            }
            float m[3];
            for (int j = 0; j < 3; ++j)
                m[j] = FromLinear((1.0f - w) * ToLinear(rgb[0][j], curve) + w * ToLinear(rgb[1][j], curve), curve);
            const float l = kr * m[0] + (1.0f - kr - kb) * m[1] + kb * m[2];
            oy[i] = l * 219.0f * q + 16.0f * q;
            mcb += 0.25f * (m[2] - l) / c.d;
            mcr += 0.25f * (m[0] - l) / c.a;
        }
        ouv[0] = mcb * 224.0f * q + 128.0f * q;
        ouv[1] = mcr * 224.0f * q + 128.0f * q;
    }
    for (int i = 0; i < 4; ++i) Store(Row(out.y, out.y_pitch, 2 * y + i / 2), 2 * x + i % 2, oy[i], g.nv12);
    for (int i = 0; i < 2; ++i) Store(Row(out.uv, out.uv_pitch, y), 2 * x + i, ouv[i], g.nv12);
}

}  // namespace kdetail

void LaunchBlendYuv(const YuvFrame& a, const YuvFrame& b, float w, YuvCoeffs c, Curve curve, const NetGeometry& g,
                    const YuvFrame& out, cudaStream_t s) {
    using namespace kdetail;
    BlendKernel<<<Grid(g.width / 2, g.height / 2), dim3(kBlockX, kBlockY), 0, s>>>(a, b, w, c, curve, g, out);
    FILMFI_CUDA(cudaGetLastError());
}

// ---------------------------------------------------------------- camera-motion fit
// Mirrors filmvfi/realtime.py, camera_fit. Positions and motions in network pixels. The fit and the
// Gauss-Newton refinement run on a sampled grid of the inner area; the normal equations are summed
// in double precision and solved by a one-thread kernel, so the whole fit stays on the stream.
namespace kdetail {

constexpr int kCamThreads = 256;

__device__ __forceinline__ void CamBasis(int x, int y, int nw, int nh, float b[6]) {
    const float xn = -1.0f + 2.0f * static_cast<float>(x) / static_cast<float>(nw - 1);
    const float yn = -1.0f + 2.0f * static_cast<float>(y) / static_cast<float>(nh - 1);
    b[0] = 1.0f;
    b[1] = xn;
    b[2] = yn;
    b[3] = xn * xn;
    b[4] = xn * yn;
    b[5] = yn * yn;
}

// Sums a value over the warp into *dst (all threads of the warp must call it).
__device__ __forceinline__ void WarpAdd(double v, double* dst) {
    v = WarpSum(v);
    if ((threadIdx.x & 31) == 0 && v != 0.0) atomicAdd(dst, v);
}

// Sums N per-thread values over a 1-D block of kCamThreads into dst[0..N-1]: float within the warp,
// double across the warps, one atomic per value and block (all threads of the block must call it).
template <int N>
__device__ __forceinline__ void BlockAddN(const float (&v)[N], double* dst) {
    constexpr int kWarps = kCamThreads / 32;
    __shared__ double sh[kWarps][N];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    for (int n = 0; n < N; ++n) {
        float x = v[n];
        for (int o = 16; o > 0; o >>= 1) x += __shfl_down_sync(0xffffffffu, x, o);
        if (lane == 0) sh[warp][n] = static_cast<double>(x);
    }
    __syncthreads();
    for (int n = threadIdx.x; n < N; n += blockDim.x) {
        double sum = 0.0;
        for (int w = 0; w < kWarps; ++w) sum += sh[w][n];
        if (sum != 0.0) atomicAdd(dst + n, sum);
    }
}

// Grid point k of the sampled inner area.
struct CamGrid {
    int x0, y0, step, gw, gh;
};
__device__ __forceinline__ bool GridPoint(const CamGrid& gr, int k, int* x, int* y) {
    if (k >= gr.gw * gr.gh) return false;
    *x = gr.x0 + (k % gr.gw) * gr.step;
    *y = gr.y0 + (k / gr.gw) * gr.step;
    return true;
}

// Scratch planes (pw x ph each): 0-2 luma, d/dx, d/dy of frame a; 3-5 of frame b; 6 error with the
// network's flow; 7 error with the camera motion; 8 blend weight; 9 temporary.
__global__ void CamLumaKernel(const float* a, const float* b, NetGeometry g, float* s) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= g.nw || y >= g.nh) return;
    const size_t plane = static_cast<size_t>(g.pw) * g.ph, i = static_cast<size_t>(y) * g.pw + x;
    s[i] = NetLuma(a, i, plane);
    s[3 * plane + i] = NetLuma(b, i, plane);
}

// Central differences with replicated borders (conv2d with [-0.5, 0, 0.5]).
__global__ void CamGradKernel(NetGeometry g, float* s) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= g.nw || y >= g.nh) return;
    const size_t plane = static_cast<size_t>(g.pw) * g.ph, i = static_cast<size_t>(y) * g.pw + x;
    const size_t row = static_cast<size_t>(y) * g.pw;
    const int xl = max(x - 1, 0), xr = min(x + 1, g.nw - 1), yu = max(y - 1, 0), yd = min(y + 1, g.nh - 1);
    for (int f = 0; f < 2; ++f) {
        const float* l = s + 3 * f * plane;
        s[(3 * f + 1) * plane + i] = -0.5f * l[row + xl] + 0.0f * l[i] + 0.5f * l[row + xr];
        s[(3 * f + 2) * plane + i] =
            -0.5f * l[static_cast<size_t>(yu) * g.pw + x] + 0.0f * l[i] + 0.5f * l[static_cast<size_t>(yd) * g.pw + x];
    }
}

// IRLS pass: normal equations with Cauchy weights from the current coefficients (weight 1 before the
// first solve); with coefficients also the inlier count and mask (residual < scale).
__global__ void CamIrlsKernel(const float* fm, NetGeometry g, CamGrid gr, double scale, CamState* st,
                              unsigned char* inl_mask) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    int x, y;
    float acc[33] = {};
    float ic[2] = {};  // inliers, points
    if (GridPoint(gr, k, &x, &y)) {
        const size_t plane = static_cast<size_t>(g.pw) * g.ph, i = static_cast<size_t>(y) * g.pw + x;
        float b[6];
        CamBasis(x, y, g.nw, g.nh, b);
        const double vx = static_cast<double>(fm[2 * plane + i] - fm[i]);
        const double vy = static_cast<double>(fm[3 * plane + i] - fm[plane + i]);
        double w = 1.0;
        if (st->have_coef) {
            double mx = 0, my = 0;
            for (int q = 0; q < 6; ++q) {
                mx += static_cast<double>(b[q]) * st->coef[q];
                my += static_cast<double>(b[q]) * st->coef[6 + q];
            }
            const double r = sqrt((vx - mx) * (vx - mx) + (vy - my) * (vy - my)) / scale;
            w = 1.0 / (1.0 + r * r);
            ic[0] = r < 1.0 ? 1.0f : 0.0f;
            inl_mask[k] = r < 1.0 ? 1 : 0;
        }
        const float wf = static_cast<float>(w), vxf = static_cast<float>(vx), vyf = static_cast<float>(vy);
        int n = 0;
        for (int p = 0; p < 6; ++p)
            for (int q = p; q < 6; ++q) acc[n++] = wf * b[p] * b[q];
        for (int p = 0; p < 6; ++p) {
            acc[21 + p] = wf * b[p] * vxf;
            acc[27 + p] = wf * b[p] * vyf;
        }
        ic[1] = 1.0f;
    }
    BlockAddN<33>(acc, st->acc);
    BlockAddN<2>(ic, &st->inl);
}

// Gauss-Newton on the luma difference at t = 0.5 at the inlier points of the IRLS fit.
// pass 0: histogram of |residual| (for its median), pass 1: normal equations with robust weights.
__global__ void CamGnKernel(const float* s, NetGeometry g, CamGrid gr, int pass, CamState* st,
                            const unsigned char* inl_mask) {
    if (!st->valid) return;  // the same for the whole grid
    __shared__ unsigned int hist[kCamResBins];
    if (pass == 0) {
        for (int i = threadIdx.x; i < kCamResBins; i += blockDim.x) hist[i] = 0;
        __syncthreads();
    }
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    int x, y;
    float acc[90] = {};
    if (GridPoint(gr, k, &x, &y) && inl_mask[k]) {
        const size_t plane = static_cast<size_t>(g.pw) * g.ph;
        float b[6];
        CamBasis(x, y, g.nw, g.nh, b);
        float mx = 0, my = 0;
        for (int q = 0; q < 6; ++q) {
            mx += b[q] * static_cast<float>(st->coef[q]);
            my += b[q] * static_cast<float>(st->coef[6 + q]);
        }
        const float px = static_cast<float>(x), py = static_cast<float>(y);
        const float wx = static_cast<float>(g.nw - 1), wy = static_cast<float>(g.nh - 1);
        const Taps ta = MakeTaps(fminf(wx, fmaxf(px - 0.5f * mx, 0.0f)), fminf(wy, fmaxf(py - 0.5f * my, 0.0f)),
                                 g.nw, g.nh);
        const Taps tb = MakeTaps(fminf(wx, fmaxf(px + 0.5f * mx, 0.0f)), fminf(wy, fmaxf(py + 0.5f * my, 0.0f)),
                                 g.nw, g.nh);
        const float res = Bilinear(s + 3 * plane, g.pw, tb) - Bilinear(s, g.pw, ta);
        if (pass == 0) {
            const int bin = min(static_cast<int>(fabsf(res) * (kCamResBins / kCamResMax)), kCamResBins - 1);
            atomicAdd(&hist[bin], 1u);
        } else {
            const float jx = 0.5f * (Bilinear(s + 4 * plane, g.pw, tb) + Bilinear(s + plane, g.pw, ta));
            const float jy = 0.5f * (Bilinear(s + 5 * plane, g.pw, tb) + Bilinear(s + 2 * plane, g.pw, ta));
            const float r = res / static_cast<float>(st->sig);
            const float rw = 1.0f / (1.0f + r * r);
            float J[12];
            for (int q = 0; q < 6; ++q) {
                J[q] = b[q] * jx;
                J[6 + q] = b[q] * jy;
            }
            int n = 0;
            for (int p = 0; p < 12; ++p)
                for (int q = p; q < 12; ++q) acc[n++] = rw * J[p] * J[q];
            for (int p = 0; p < 12; ++p) acc[78 + p] = rw * J[p] * res;
        }
    }
    if (pass == 1) {
        BlockAddN<90>(acc, st->acc);
    } else {
        __syncthreads();
        for (int i = threadIdx.x; i < kCamResBins; i += blockDim.x)
            if (hist[i]) atomicAdd(&st->hist[i], hist[i]);
    }
}

// Solves the symmetric system A x = rhs (n <= 12, upper triangle packed row by row) with a 1e-9 ridge
// by Cholesky; returns false if it is not positive definite.
__device__ bool CamSolve(const double* packed, int n, const double* rhs, double* x) {
    double L[12][12];
    int idx = 0;
    double A[12][12];
    for (int p = 0; p < n; ++p)
        for (int q = p; q < n; ++q) A[p][q] = A[q][p] = packed[idx++];
    for (int p = 0; p < n; ++p) A[p][p] += 1e-9;
    for (int j = 0; j < n; ++j) {
        double d = A[j][j];
        for (int k = 0; k < j; ++k) d -= L[j][k] * L[j][k];
        if (!(d > 0.0)) return false;
        L[j][j] = sqrt(d);
        for (int i = j + 1; i < n; ++i) {
            double v = A[i][j];
            for (int k = 0; k < j; ++k) v -= L[i][k] * L[j][k];
            L[i][j] = v / L[j][j];
        }
    }
    double z[12];
    for (int i = 0; i < n; ++i) {
        double v = rhs[i];
        for (int k = 0; k < i; ++k) v -= L[i][k] * z[k];
        z[i] = v / L[i][i];
    }
    for (int i = n - 1; i >= 0; --i) {
        double v = z[i];
        for (int k = i + 1; k < n; ++k) v -= L[k][i] * x[k];
        x[i] = v / L[i][i];
    }
    return true;
}

enum CamStep { kIrlsSolve, kIrlsCheck, kMedian, kGnSolve };

__global__ void CamStepKernel(CamState* st, int step, double min_inliers) {
    if (step == kIrlsSolve) {
        double cx[6], cy[6];
        const bool ok = CamSolve(st->acc, 6, st->acc + 21, cx) && CamSolve(st->acc, 6, st->acc + 27, cy);
        if (ok) {
            for (int q = 0; q < 6; ++q) {
                st->coef[q] = cx[q];
                st->coef[6 + q] = cy[q];
            }
            st->have_coef = 1;
        } else {
            st->failed = 1;
        }
    } else if (step == kIrlsCheck) {
        st->inliers = st->count > 0 ? st->inl / st->count : 0.0;
        st->valid = !st->failed && st->have_coef && st->inliers >= min_inliers;
    } else if (step == kMedian) {
        // Lower median of |residual| (like torch.median), linear within the bin.
        unsigned int n = 0;
        for (int i = 0; i < kCamResBins; ++i) n += st->hist[i];
        double med = 0;
        if (n > 0) {
            const double target = static_cast<double>((n - 1) / 2);
            double cum = 0;
            for (int i = 0; i < kCamResBins; ++i) {
                const double c = st->hist[i];
                if (c > 0 && cum + c > target) {
                    med = (i + (target - cum + 0.5) / c) * (kCamResMax / kCamResBins);
                    break;
                }
                cum += c;
            }
        }
        st->sig = fmax(med, 1e-4) * 3.0;
        for (int i = 0; i < kCamResBins; ++i) st->hist[i] = 0;
    } else if (step == kGnSolve && st->valid) {
        double rhs[12], d[12];
        for (int p = 0; p < 12; ++p) rhs[p] = -st->acc[78 + p];
        if (CamSolve(st->acc, 12, rhs, d)) {
            // Coefficients are float in the reference between the Gauss-Newton steps.
            for (int p = 0; p < 12; ++p)
                st->coef[p] = static_cast<double>(static_cast<float>(static_cast<float>(st->coef[p]) + static_cast<float>(d[p])));
        }
    }
    for (int i = 0; i < 90; ++i) st->acc[i] = 0;
    st->inl = st->count = 0;
}

// Per pixel: luma error at t = 0.5 with the network's flow and with the camera motion, and whether the
// camera motion is within `near_px` of the network's.
__global__ void CamErrKernel(const float* fm, const float* s, NetGeometry g, Sampler sx, Sampler sy, float near_px,
                             const CamState* st, float* e_net, float* e_cam, float* close) {
    if (!st->valid) return;
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= g.nw || y >= g.nh) return;
    const size_t plane = static_cast<size_t>(g.pw) * g.ph, i = static_cast<size_t>(y) * g.pw + x;
    float b[6];
    CamBasis(x, y, g.nw, g.nh, b);
    float gx = 0, gy = 0;
    for (int q = 0; q < 6; ++q) {
        gx += static_cast<float>(st->coef[q]) * b[q];
        gy += static_cast<float>(st->coef[6 + q]) * b[q];
    }
    const float f0x = fm[i], f0y = fm[plane + i], f1x = fm[2 * plane + i], f1y = fm[3 * plane + i];
    const float* y0 = s;
    const float* y1 = s + 3 * plane;
    const Taps n0 = MakeTaps(SampleCoord(x, f0x, sx), SampleCoord(y, f0y, sy), g.nw, g.nh);
    const Taps n1 = MakeTaps(SampleCoord(x, f1x, sx), SampleCoord(y, f1y, sy), g.nw, g.nh);
    const Taps c0 = MakeTaps(SampleCoord(x, -0.5f * gx, sx), SampleCoord(y, -0.5f * gy, sy), g.nw, g.nh);
    const Taps c1 = MakeTaps(SampleCoord(x, 0.5f * gx, sx), SampleCoord(y, 0.5f * gy, sy), g.nw, g.nh);
    e_net[i] = fabsf(Bilinear(y0, g.pw, n0) - Bilinear(y1, g.pw, n1));
    e_cam[i] = fabsf(Bilinear(y0, g.pw, c0) - Bilinear(y1, g.pw, c1));
    const float dx = (f1x - f0x) - gx, dy = (f1y - f0y) - gy;
    close[i] = sqrtf(dx * dx + dy * dy) < near_px ? 1.0f : 0.0f;
}

// Box average of (2r+1) samples along x (dir 0) or y (dir 1), borders replicated.
__global__ void CamBoxKernel(const float* in, float* out, NetGeometry g, int r, int dir, const CamState* st) {
    if (!st->valid) return;
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= g.nw || y >= g.nh) return;
    float sum = 0.0f;
    for (int d = -r; d <= r; ++d) {
        const int xx = dir == 0 ? min(max(x + d, 0), g.nw - 1) : x;
        const int yy = dir == 1 ? min(max(y + d, 0), g.nh - 1) : y;
        sum += in[static_cast<size_t>(yy) * g.pw + xx];
    }
    out[static_cast<size_t>(y) * g.pw + x] = sum / static_cast<float>(2 * r + 1);
}

// |luma a - its box average| (texture before its own box average), in place on `mean`.
__global__ void CamTexKernel(const float* y0, float* mean, NetGeometry g, const CamState* st) {
    if (!st->valid) return;
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= g.nw || y >= g.nh) return;
    const size_t i = static_cast<size_t>(y) * g.pw + x;
    mean[i] = fabsf(y0[i] - mean[i]);
}

// Blend weight before its box average: near the network's motion and at least as good, or (repeating
// patterns, alias > 0) far from it, at least about as good and small against the texture.
__global__ void CamUseKernel(const float* e_net, const float* e_cam, const float* tex, float* close, NetGeometry g,
                             float alias, float alias_tex, const CamState* st) {
    if (!st->valid) return;
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= g.nw || y >= g.nh) return;
    const size_t i = static_cast<size_t>(y) * g.pw + x;
    const bool is_near = close[i] > 0.5f;
    const bool near_use = e_cam[i] <= e_net[i] * 1.05f + 1e-4f && is_near;
    const bool far_use = alias > 0.0f && !is_near && e_cam[i] <= e_net[i] * alias + 1e-4f && e_cam[i] < alias_tex * tex[i];
    close[i] = (near_use || far_use) ? 1.0f : 0.0f;
}

// Moves the flows towards the camera motion by the blend weight; sums the weight.
__global__ void CamApplyKernel(float* fm, const float* use, NetGeometry g, CamState* st) {
    if (!st->valid) return;
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    double u = 0;
    if (x < g.nw && y < g.nh) {
        const size_t plane = static_cast<size_t>(g.pw) * g.ph, i = static_cast<size_t>(y) * g.pw + x;
        float b[6];
        CamBasis(x, y, g.nw, g.nh, b);
        float gx = 0, gy = 0;
        for (int q = 0; q < 6; ++q) {
            gx += static_cast<float>(st->coef[q]) * b[q];
            gy += static_cast<float>(st->coef[6 + q]) * b[q];
        }
        const float w = use[i];
        fm[i] += w * (-0.5f * gx - fm[i]);
        fm[plane + i] += w * (-0.5f * gy - fm[plane + i]);
        fm[2 * plane + i] += w * (0.5f * gx - fm[2 * plane + i]);
        fm[3 * plane + i] += w * (0.5f * gy - fm[3 * plane + i]);
        u = w;
    }
    WarpAdd(u, &st->used);
}

}  // namespace kdetail

size_t CameraScratchFloats(const NetGeometry& g) { return 11 * static_cast<size_t>(g.pw) * g.ph; }
size_t CameraMaskBytes(const NetGeometry& g, const CameraParams& p) {
    const int bh = std::max(2, static_cast<int>(0.02 * g.nh)), bw = std::max(2, static_cast<int>(0.02 * g.nw));
    const size_t gw = (g.nw - 2 * bw + p.step - 1) / p.step, gh = (g.nh - 2 * bh + p.step - 1) / p.step;
    return gw * gh;
}

void LaunchCameraFit(const float* net_a, const float* net_b, float* fm05, const NetGeometry& g, const CameraParams& p,
                     CamState* st, float* scratch, unsigned char* mask, cudaStream_t s, bool apply) {
    using namespace kdetail;
    const size_t plane = static_cast<size_t>(g.pw) * g.ph;
    const int bh = std::max(2, static_cast<int>(0.02 * g.nh)), bw = std::max(2, static_cast<int>(0.02 * g.nw));
    CamGrid gr{bw, bh, p.step, (g.nw - 2 * bw + p.step - 1) / p.step, (g.nh - 2 * bh + p.step - 1) / p.step};
    const int points = gr.gw * gr.gh;
    const dim3 grid1((points + kCamThreads - 1) / kCamThreads), block1(kCamThreads);
    const dim3 grid2 = Grid(g.nw, g.nh), block2(kBlockX, kBlockY);

    FILMFI_CUDA(cudaMemsetAsync(st, 0, sizeof(CamState), s));
    CamLumaKernel<<<grid2, block2, 0, s>>>(net_a, net_b, g, scratch);
    CamGradKernel<<<grid2, block2, 0, s>>>(g, scratch);
    for (int it = 0; it <= p.iters; ++it) {
        CamIrlsKernel<<<grid1, block1, 0, s>>>(fm05, g, gr, p.scale, st, mask);
        CamStepKernel<<<1, 1, 0, s>>>(st, it < p.iters ? kIrlsSolve : kIrlsCheck, p.min_inliers);
    }
    for (int it = 0; it < p.refine; ++it) {
        CamGnKernel<<<grid1, block1, 0, s>>>(scratch, g, gr, 0, st, mask);
        CamStepKernel<<<1, 1, 0, s>>>(st, kMedian, p.min_inliers);
        CamGnKernel<<<grid1, block1, 0, s>>>(scratch, g, gr, 1, st, mask);
        CamStepKernel<<<1, 1, 0, s>>>(st, kGnSolve, p.min_inliers);
    }
    if (!apply) {
        FILMFI_CUDA(cudaGetLastError());
        return;
    }
    float* e_net = scratch + 6 * plane;
    float* e_cam = scratch + 7 * plane;
    float* use = scratch + 8 * plane;
    float* tmp = scratch + 9 * plane;
    float* tex = scratch + 10 * plane;
    CamErrKernel<<<grid2, block2, 0, s>>>(fm05, scratch, g, MakeSampler(g.nw), MakeSampler(g.nh),
                                          static_cast<float>(p.near_px), st, e_net, e_cam, use);
    const int r = p.win / 2;
    auto box = [&](const float* in, float* out) {
        CamBoxKernel<<<grid2, block2, 0, s>>>(in, tmp, g, r, 0, st);
        CamBoxKernel<<<grid2, block2, 0, s>>>(tmp, out, g, r, 1, st);
    };
    box(e_net, e_net);
    box(e_cam, e_cam);
    if (p.alias > 0) {
        box(scratch, tex);                                   // local mean of luma a
        CamTexKernel<<<grid2, block2, 0, s>>>(scratch, tex, g, st);
        box(tex, tex);
    }
    CamUseKernel<<<grid2, block2, 0, s>>>(e_net, e_cam, tex, use, g, static_cast<float>(p.alias),
                                          static_cast<float>(p.alias_tex), st);
    box(use, use);
    CamApplyKernel<<<grid2, block2, 0, s>>>(fm05, use, g, st);
    FILMFI_CUDA(cudaGetLastError());
}

// ---------------------------------------------------------------- repair of torn objects
namespace kdetail {

// The value of a plane of the network crop at a sample of the map (rw x rh), or beside it (dx, dy in samples).
__device__ __forceinline__ float AtSample(const float* p, const NetGeometry& g, const RepairGeometry& rg, float x, float y) {
    const float fx = fminf(fmaxf((x + 0.5f) * g.nw / rg.w - 0.5f, 0.0f), static_cast<float>(g.nw - 1));
    const float fy = fminf(fmaxf((y + 0.5f) * g.nh / rg.h - 0.5f, 0.0f), static_cast<float>(g.nh - 1));
    return Bilinear(p, g.pw, MakeTaps(fx, fy, g.nw, g.nh));
}

// Planes of the scratch memory, rg.samples() each.
enum RepairPlane { kDiff, kErr, kErr2, kSpeed, kSpeed2, kArea, kHeld, kSlow, kLost, kFrameA, kFrameB, kTmp, kTmp2, kLabel, kCount, kSum, kSum2, kRepairPlanes };

// Per sample: difference of the two pictures at t = 0.5, for both flows the difference of the two frames there, and their
// speed (share of the width). For the first flows also both frames.
__global__ void RepairPictureKernel(const float* a, const float* b, const float* fm, NetGeometry g, const float* fm2, NetGeometry g2,
                                    Upsampler u, Sampler sx, Sampler sy, RepairGeometry rg, float* out) {
    const int cx = blockIdx.x * blockDim.x + threadIdx.x, cy = blockIdx.y * blockDim.y + threadIdx.y;
    if (cx >= rg.w || cy >= rg.h) return;
    const size_t plane = static_cast<size_t>(g.pw) * g.ph;
    const auto luma = [&](const float* p, const Taps& t) {
        return 0.2126f * Bilinear(p, g.pw, t) + 0.7152f * Bilinear(p + plane, g.pw, t) + 0.0722f * Bilinear(p + 2 * plane, g.pw, t);
    };
    float diff = 0.0f, frame[2] = {0.0f, 0.0f}, err[2] = {0.0f, 0.0f}, speed[2] = {0.0f, 0.0f};
    int n = 0;
    for (int y = cy * rg.step; y < min((cy + 1) * rg.step, g.nh); ++y) {
        for (int x = cx * rg.step; x < min((cx + 1) * rg.step, g.nw); ++x, ++n) {
            float f[2][5], pic[2];
            const size_t i = static_cast<size_t>(y) * g.pw + x;
            for (int c = 0; c < 5; ++c) f[0][c] = fm[i + c * plane];
            UpsampleFm(fm2, g2, u, x, y, f[1]);
            for (int k = 0; k < 2; ++k) {
                const float la = luma(a, MakeTaps(SampleCoord(x, f[k][0], sx), SampleCoord(y, f[k][1], sy), g.nw, g.nh));
                const float lb = luma(b, MakeTaps(SampleCoord(x, f[k][2], sx), SampleCoord(y, f[k][3], sy), g.nw, g.nh));
                pic[k] = la * f[k][4] + lb * (1.0f - f[k][4]);
                if (k == 0) {
                    frame[0] += la;
                    frame[1] += lb;
                }
                err[k] += fabsf(la - lb);
                speed[k] += hypotf(f[k][2] - f[k][0], f[k][3] - f[k][1]);
            }
            diff += pic[0] - pic[1];
        }
    }
    const size_t o = static_cast<size_t>(cy) * rg.w + cx, m = static_cast<size_t>(rg.w) * rg.h;
    out[kDiff * m + o] = fabsf(diff) / n;
    for (int k = 0; k < 2; ++k) {
        out[(kFrameA + k) * m + o] = frame[k] / n;
        out[(kErr + k) * m + o] = err[k] / n;
        out[(kSpeed + k) * m + o] = speed[k] / (n * static_cast<float>(g.nw));
    }
}

enum class Line { Mean, Max, Min };
// Mean, largest or smallest value of the 2 * r + 1 samples in a row or column; the border goes on outside.
template <Line op>
__global__ void RepairLineKernel(const float* in, float* out, RepairGeometry rg, int r, bool column) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= rg.w || y >= rg.h) return;
    float v = op == Line::Mean ? 0.0f : in[static_cast<size_t>(y) * rg.w + x];
    for (int i = -r; i <= r; ++i) {
        const int xx = column ? x : min(max(x + i, 0), rg.w - 1), yy = column ? min(max(y + i, 0), rg.h - 1) : y;
        const float s = in[static_cast<size_t>(yy) * rg.w + xx];
        v = op == Line::Mean ? v + s : op == Line::Max ? fmaxf(v, s) : fminf(v, s);
    }
    out[static_cast<size_t>(y) * rg.w + x] = op == Line::Mean ? v / static_cast<float>(2 * r + 1) : v;  // 1 stays exactly 1
}

// out = 1 where in is above the limit.
__global__ void RepairAboveKernel(const float* in, float* out, size_t n, float limit) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) out[i] = in[i] > limit ? 1.0f : 0.0f;
}

// Connected samples (also diagonally) with the same root: a forest in which every sample points to one with a smaller index,
// joined without locks. -1: not in an area.
__device__ __forceinline__ int FindRoot(const volatile int* parent, int i) {
    for (int p = parent[i]; p != i; p = parent[i]) i = p;
    return i;
}
__device__ __forceinline__ void Join(int* parent, int a, int b) {
    for (;;) {
        a = FindRoot(parent, a);
        b = FindRoot(parent, b);
        if (a == b) return;
        if (a < b) {
            const int t = a;
            a = b;
            b = t;
        }
        const int old = atomicMin(&parent[a], b);
        if (old == a) return;
        a = old;  // another thread was faster: its root has to be joined as well
    }
}
// inside: value of the samples that belong to areas, 1 or 0.
__global__ void AreaStartKernel(const float* in, RepairGeometry rg, float inside, int* parent) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= rg.w || y >= rg.h) return;
    const int i = y * rg.w + x;
    // Each run within the block row starts as one piece.
    int start = x;
    while (start % kBlockX && in[y * rg.w + start - 1] == inside) --start;
    parent[i] = in[i] == inside ? y * rg.w + start : -1;
}
__global__ void AreaJoinKernel(RepairGeometry rg, int* parent) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= rg.w || y >= rg.h) return;
    const int i = y * rg.w + x;
    if (parent[i] < 0) return;
    if (x > 0 && x % kBlockX == 0 && parent[i - 1] >= 0) Join(parent, i, i - 1);
    if (y == 0) return;
    if (parent[i - rg.w] >= 0) {
        Join(parent, i, i - rg.w);
        return;  // the diagonal neighbours hang on that one
    }
    if (x > 0 && parent[i - rg.w - 1] >= 0) Join(parent, i, i - rg.w - 1);
    if (x < rg.w - 1 && parent[i - rg.w + 1] >= 0) Join(parent, i, i - rg.w + 1);
}
// Every sample points to its root; size and error sums of the areas at the root. Whole numbers: the same result whatever the
// order of the threads.
constexpr float kErrorUnits = 2048.0f;
__global__ void AreaSumKernel(const float* e, const float* e2, size_t n, int* parent, unsigned int* count, unsigned int* sum, unsigned int* sum2) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n || parent[i] < 0) return;
    const int root = FindRoot(parent, static_cast<int>(i));
    parent[i] = root;
    atomicAdd(&count[root], 1u);
    if (!e) return;
    atomicAdd(&sum[root], static_cast<unsigned int>(e[i] * kErrorUnits + 0.5f));
    atomicAdd(&sum2[root], static_cast<unsigned int>(e2[i] * kErrorUnits + 0.5f));
}

// The areas in which the second flows match better. before: per root the samples repaired in the pair before, null: none.
__global__ void RepairTakeKernel(size_t n, const int* parent, const unsigned int* count, const unsigned int* sum, const unsigned int* sum2,
                                 const unsigned int* before, float least_count, float large_count, float ratio, float large_ratio, float kept_ratio,
                                 float least_error, float* out) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    bool take = false;
    if (const int root = parent[i]; root >= 0) {
        const float c = static_cast<float>(count[root]), e = sum[root] / (c * kErrorUnits), e2 = sum2[root] / (c * kErrorUnits);
        const float limit = c < large_count ? ratio : before && 2.0f * before[root] > c ? kept_ratio : large_ratio;
        take = c >= least_count && e2 < limit * e && e > least_error;
    }
    out[i] = take ? 1.0f : 0.0f;
}
// Areas smaller than `least` get the value.
__global__ void SmallAreaKernel(size_t n, const int* parent, const unsigned int* count, float least, float value, float* map) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n && parent[i] >= 0 && count[parent[i]] < least) map[i] = value;
}

constexpr float kSpeedMax = 0.25f;
__global__ void RepairSpeedKernel(const float* speed, const float* area, size_t n, RepairInfo* info) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n && area[i] > 0.0f) atomicAdd(&info->speeds[min(static_cast<int>(speed[i] * (256 / kSpeedMax)), 255)], 1u);
}
// Held: slower than `share` of the median speed of the areas taken.
__global__ void RepairStillKernel(float share, RepairInfo* info) {
    unsigned int total = 0, sum = 0;
    for (const unsigned int c : info->speeds) total += c;
    int i = 0;
    while (i < 255 && (sum += info->speeds[i]) * 2 < total) ++i;
    info->moving = total;
    info->still = total ? share * (i + 0.5f) * (kSpeedMax / 256) : 0.0f;
}
__global__ void RepairBetterKernel(const float* e, const float* e2, size_t n, float* out) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) out[i] = e[i] < 0.5f * e2[i] - 0.002f ? 1.0f : 0.0f;
}
__global__ void RepairHeldKernel(const float* better, const float* speed, size_t n, const RepairInfo* info, float* out) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) out[i] = better[i] > 0.5f && speed[i] < info->still ? 1.0f : 0.0f;
}
// What may belong to a held object: as slow, and the first flows do not match worse at this very place.
__global__ void RepairSlowKernel(const float* speed, const float* e, const float* e2, size_t n, const RepairInfo* info, float* out) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) out[i] = speed[i] < info->still && e[i] <= e2[i] + 0.002f ? 1.0f : 0.0f;
}
// Something small that the second flows lose: the first ones find it in both frames at almost the same place, and the second picture
// shows something else there. Its error does not tell, as the background drawn over it matches well. In both frames it has to be
// darker, or brighter, than what is on two opposite sides of it: otherwise it is the background beside something that passes.
__global__ void RepairLostKernel(const float* a, const float* b, const float* diff, const float* speed, const float* e,
                                 RepairGeometry rg, const RepairInfo* info, float* out) {
    constexpr int kReach = 6;           // samples
    constexpr float kContrast = 0.04f;  // luma
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= rg.w || y >= rg.h) return;
    const size_t i = static_cast<size_t>(y) * rg.w + x;
    out[i] = 0.0f;
    if (!(diff[i] > 0.03f && e[i] < 0.25f * diff[i] && speed[i] < info->still)) return;
    constexpr int kSide[4][2] = {{kReach, 0}, {0, kReach}, {kReach * 2 / 3, kReach * 2 / 3}, {kReach * 2 / 3, -kReach * 2 / 3}};
    for (const auto& d : kSide) {
        float least = 1.0f, most = -1.0f;
        for (const int side : {-1, 1}) {
            const int sx = min(max(x + side * d[0], 0), rg.w - 1), sy = min(max(y + side * d[1], 0), rg.h - 1);
            const size_t j = static_cast<size_t>(sy) * rg.w + sx;
            for (const float* p : {a, b}) {
                least = fminf(least, p[i] - p[j]);
                most = fmaxf(most, p[i] - p[j]);
            }
        }
        if (least > kContrast || most < -kContrast) out[i] = 1.0f;
    }
}
// The held samples always belong to it.
__global__ void RepairJoinKernel(const float* held, size_t n, float* slow) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n && held[i] > 0.0f) slow[i] = 1.0f;
}
// Per area the number of samples of a map above the limit.
__global__ void RepairSeedKernel(const float* map, float limit, size_t n, const int* parent, unsigned int* seeds) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n && map[i] > limit && parent[i] >= 0) atomicAdd(&seeds[parent[i]], 1u);
}
// An area with held samples that is small against all that is taken is an object in front of it: held as a whole. Otherwise it is
// a calm background, in front of which something passes: only its held samples stay, in rest.
__global__ void RepairWholeKernel(size_t n, const int* parent, const unsigned int* count, const unsigned int* seeds, const RepairInfo* info,
                                  float share, float* held, float* rest) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int root = parent[i];
    const bool whole = root >= 0 && seeds[root] && count[root] < share * info->moving;
    rest[i] = !whole && held[i] > 0.0f ? 1.0f : 0.0f;
    held[i] = whole ? 1.0f : 0.0f;
}
__global__ void RepairClearKernel(const float* rest, size_t n, float* area) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n && rest[i] > 0.0f) area[i] = 0.0f;
}
// Motion of the held samples (samples per film frame), 0 elsewhere; after averaging it is divided by the share of held samples.
__global__ void HeldMotionKernel(const float* fm, NetGeometry g, RepairGeometry rg, const float* held, float* vx, float* vy) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= rg.w || y >= rg.h) return;
    const size_t i = static_cast<size_t>(y) * rg.w + x, plane = static_cast<size_t>(g.pw) * g.ph;
    const auto f = [&](int c) { return AtSample(fm + c * plane, g, rg, static_cast<float>(x), static_cast<float>(y)); };
    vx[i] = held[i] > 0.0f ? (f(2) - f(0)) * rg.w / g.nw : 0.0f;
    vy[i] = held[i] > 0.0f ? (f(3) - f(1)) * rg.h / g.nh : 0.0f;
}
__global__ void HeldDivideKernel(const float* share, size_t n, float* vx, float* vy) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float k = share[i] > 1e-5f ? 1.0f / share[i] : 0.0f;
    vx[i] *= k;
    vy[i] *= k;
}
__global__ void RepairLeaveKernel(const float* all, const float* held, size_t n, float* weight) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) weight[i] = held[i] > 0.9999f ? 0.0f : all[i] * (1.0f - held[i]);
}
__global__ void RepairCountKernel(const float* weight, size_t n, RepairInfo* info) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int c = i < n && weight[i] > 0.0f;
    for (int o = 16; o > 0; o >>= 1) c += __shfl_down_sync(0xffffffffu, c, o);
    if (threadIdx.x % 32 == 0 && c) atomicAdd(&info->taken, static_cast<unsigned int>(c));
}

__global__ void MoveRepairKernel(const float* weight, RepairGeometry rg, const float* v, NetGeometry g, const float* v2, NetGeometry g2,
                                 float d, int iters, float* out) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= rg.w || y >= rg.h) return;
    const size_t n = static_cast<size_t>(rg.w) * rg.h;
    float best = 0.0f;
    for (int k = 0; k < 2; ++k) {
        const NetGeometry& gk = k ? g2 : g;
        const float* const p = k ? v2 : v;
        const float sx = d * rg.w / gk.nw, sy = d * rg.h / gk.nh;
        const size_t plane = static_cast<size_t>(gk.pw) * gk.ph;
        float px = static_cast<float>(x), py = static_cast<float>(y);
        for (int it = 0; it < iters; ++it) {
            const float vx = AtSample(p, gk, rg, px, py), vy = AtSample(p + plane, gk, rg, px, py);
            px = x - sx * vx;
            py = y - sy * vy;
        }
        px = fminf(fmaxf(px, 0.0f), static_cast<float>(rg.w - 1));
        py = fminf(fmaxf(py, 0.0f), static_cast<float>(rg.h - 1));
        best = fmaxf(best, Bilinear(weight + n, rg.w, MakeTaps(px, py, rg.w, rg.h)));
    }
    const size_t i = static_cast<size_t>(y) * rg.w + x;
    const float hx = fminf(fmaxf(x - d * weight[3 * n + i], 0.0f), static_cast<float>(rg.w - 1));
    const float hy = fminf(fmaxf(y - d * weight[4 * n + i], 0.0f), static_cast<float>(rg.h - 1));
    const float held = Bilinear(weight + 2 * n, rg.w, MakeTaps(hx, hy, rg.w, rg.h));
    out[i] = held > 0.9999f ? 0.0f : best * (1.0f - held);
}

}  // namespace kdetail

RepairGeometry MakeRepairGeometry(const NetGeometry& g) {
    RepairGeometry rg;
    rg.step = std::max(1, (g.nw + 240) / 480);
    rg.w = (g.nw + rg.step - 1) / rg.step;
    rg.h = (g.nh + rg.step - 1) / rg.step;
    return rg;
}

size_t RepairScratchFloats(const RepairGeometry& rg) { return kdetail::kRepairPlanes * rg.samples(); }
size_t RepairWeightFloats(const RepairGeometry& rg) { return 5 * rg.samples(); }

void LaunchRepairMask(const float* net_a, const float* net_b, const float* fm05, const NetGeometry& g, const float* second05,
                      const NetGeometry& gs, const RepairGeometry& rg, const float* before, float* scratch, float* weight, RepairInfo* info, cudaStream_t s) {
    using namespace kdetail;
    constexpr float kDifferent = 0.012f;                       // luma difference of the two pictures
    constexpr float kLeastArea = 3e-4f, kLeastHole = 3e-3f, kLeastHeld = 9e-4f, kLeastLost = 1e-4f;  // shares of the picture
    constexpr float kRatio = 0.87f, kLeastError = 0.03f;       // the second flows have to be better by that, and the first ones bad
    // Torn large areas catch the eye most, and their mean error says more: there, better at all is enough.
    constexpr float kLargeArea = 0.03f, kLargeRatio = 1.0f;
    // One repaired for the most part in the pair before may even match a little worse, so that the repair does not drop out for a
    // single pair: the error hardly shows wavy lines, which the first flows have there.
    constexpr float kKeptRatio = 1.2f;
    constexpr float kHeldSpeed = 0.35f, kHeldSize = 0.25f;
    const size_t n = rg.samples();
    const float samples = static_cast<float>(n);
    const dim3 grid = Grid(rg.w, rg.h), block(kBlockX, kBlockY), line(static_cast<unsigned int>((n + 255) / 256)), threads(256);
    const auto at = [&](int plane) { return scratch + plane * n; };
    int* const parent = reinterpret_cast<int*>(at(kLabel));
    unsigned int* const count = reinterpret_cast<unsigned int*>(at(kCount));
    unsigned int* const sum = reinterpret_cast<unsigned int*>(at(kSum));
    unsigned int* const sum2 = reinterpret_cast<unsigned int*>(at(kSum2));
    const auto mean = [&](const float* in, float* out, int r) {
        RepairLineKernel<Line::Mean><<<grid, block, 0, s>>>(in, at(kTmp2), rg, r, false);
        RepairLineKernel<Line::Mean><<<grid, block, 0, s>>>(at(kTmp2), out, rg, r, true);
    };
    const auto widen = [&](const float* in, float* out, int r) {
        RepairLineKernel<Line::Max><<<grid, block, 0, s>>>(in, at(kTmp2), rg, r, false);
        RepairLineKernel<Line::Max><<<grid, block, 0, s>>>(at(kTmp2), out, rg, r, true);
    };
    const auto areas = [&](const float* in, float inside, bool errors) {
        AreaStartKernel<<<grid, block, 0, s>>>(in, rg, inside, parent);
        AreaJoinKernel<<<grid, block, 0, s>>>(rg, parent);
        FILMFI_CUDA(cudaMemsetAsync(count, 0, (errors ? 3 : 1) * n * sizeof(float), s));  // count, sum, sum2
        AreaSumKernel<<<line, threads, 0, s>>>(errors ? at(kErr) : nullptr, at(kErr2), n, parent, count, sum, sum2);
    };

    FILMFI_CUDA(cudaMemsetAsync(info, 0, sizeof(RepairInfo), s));
    const Upsampler u{static_cast<float>(gs.nw) / g.nw, static_cast<float>(gs.nh) / g.nh, static_cast<float>(g.nw) / gs.nw};
    RepairPictureKernel<<<grid, block, 0, s>>>(net_a, net_b, fm05, g, second05, gs, u, MakeSampler(g.nw), MakeSampler(g.nh), rg, scratch);
    // Areas in which the pictures differ, small gaps closed.
    mean(at(kDiff), at(kTmp), 1);
    RepairAboveKernel<<<line, threads, 0, s>>>(at(kTmp), at(kArea), n, kDifferent);
    widen(at(kArea), at(kTmp), 2);
    RepairLineKernel<Line::Min><<<grid, block, 0, s>>>(at(kTmp), at(kTmp2), rg, 2, false);
    RepairLineKernel<Line::Min><<<grid, block, 0, s>>>(at(kTmp2), at(kArea), rg, 2, true);
    areas(at(kArea), 1.0f, true);
    unsigned int* const kept = reinterpret_cast<unsigned int*>(at(kHeld));  // not in use yet
    if (before) {
        FILMFI_CUDA(cudaMemsetAsync(kept, 0, n * sizeof(float), s));
        RepairSeedKernel<<<line, threads, 0, s>>>(before, 0.5f, n, parent, kept);
    }
    RepairTakeKernel<<<line, threads, 0, s>>>(n, parent, count, sum, sum2, before ? kept : nullptr, kLeastArea * samples, kLargeArea * samples, kRatio, kLargeRatio, kKeptRatio,
                                              kLeastError, at(kArea));
    areas(at(kArea), 0.0f, false);
    SmallAreaKernel<<<line, threads, 0, s>>>(n, parent, count, kLeastHole * samples, 1.0f, at(kArea));
    // Held objects keep the first flows.
    RepairSpeedKernel<<<line, threads, 0, s>>>(at(kSpeed2), at(kArea), n, info);
    RepairStillKernel<<<1, 1, 0, s>>>(kHeldSpeed, info);
    RepairSlowKernel<<<line, threads, 0, s>>>(at(kSpeed), at(kErr), at(kErr2), n, info, at(kSlow));
    RepairLostKernel<<<grid, block, 0, s>>>(at(kFrameA), at(kFrameB), at(kDiff), at(kSpeed), at(kErr), rg, info, at(kLost));
    for (const int e : {kErr, kErr2}) {
        mean(at(e), at(e), 3);
        mean(at(e), at(e), 3);
    }
    RepairBetterKernel<<<line, threads, 0, s>>>(at(kErr), at(kErr2), n, at(kTmp));
    mean(at(kTmp), at(kTmp), 3);
    RepairHeldKernel<<<line, threads, 0, s>>>(at(kTmp), at(kSpeed), n, info, at(kHeld));
    areas(at(kHeld), 1.0f, false);
    SmallAreaKernel<<<line, threads, 0, s>>>(n, parent, count, kLeastHeld * samples, 0.0f, at(kHeld));
    areas(at(kLost), 1.0f, false);
    SmallAreaKernel<<<line, threads, 0, s>>>(n, parent, count, kLeastLost * samples, 0.0f, at(kLost));
    RepairJoinKernel<<<line, threads, 0, s>>>(at(kLost), n, at(kHeld));
    // From there to the whole object: tips and edges in front of something of the same brightness are not clearly better by themselves.
    RepairJoinKernel<<<line, threads, 0, s>>>(at(kHeld), n, at(kSlow));
    areas(at(kSlow), 1.0f, false);
    FILMFI_CUDA(cudaMemsetAsync(sum, 0, n * sizeof(float), s));
    RepairSeedKernel<<<line, threads, 0, s>>>(at(kHeld), 0.0f, n, parent, sum);
    RepairWholeKernel<<<line, threads, 0, s>>>(n, parent, count, sum, info, kHeldSize, at(kHeld), at(kTmp));
    widen(at(kTmp), at(kTmp), 4);
    RepairClearKernel<<<line, threads, 0, s>>>(at(kTmp), n, at(kArea));
    // Its motion, carried on around it.
    float *const all = weight + n, *const held = weight + 2 * n, *const vx = weight + 3 * n, *const vy = weight + 4 * n;
    HeldMotionKernel<<<grid, block, 0, s>>>(fm05, g, rg, at(kHeld), vx, vy);
    mean(at(kHeld), at(kTmp), 7);
    mean(at(kTmp), at(kTmp), 7);
    for (float* p : {vx, vy}) {
        mean(p, p, 7);
        mean(p, p, 7);
    }
    HeldDivideKernel<<<line, threads, 0, s>>>(at(kTmp), n, vx, vy);
    // Both a little larger and with soft edges, the held objects by so much that they stay whole.
    widen(at(kHeld), held, 3);
    widen(at(kArea), all, 2);
    for (float* p : {held, all}) {
        mean(p, p, 1);
        mean(p, p, 2);
    }
    RepairLeaveKernel<<<line, threads, 0, s>>>(all, held, n, weight);
    RepairCountKernel<<<line, threads, 0, s>>>(weight, n, info);
    FILMFI_CUDA(cudaGetLastError());
}

void LaunchMoveRepair(const float* weight, const RepairGeometry& rg, const float* v, const NetGeometry& g, const float* second_v,
                      const NetGeometry& gs, double t, float* out, cudaStream_t s) {
    kdetail::MoveRepairKernel<<<kdetail::Grid(rg.w, rg.h), dim3(kdetail::kBlockX, kdetail::kBlockY), 0, s>>>(
        weight, rg, v, g, second_v, gs, static_cast<float>(t - 0.5), t > 1.0 ? 1 : 3, out);  // past the pair they are those at that place
    FILMFI_CUDA(cudaGetLastError());
}

}  // namespace filmfi
