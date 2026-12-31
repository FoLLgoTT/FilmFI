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
    float f1;   // factor of the second frame's flow, 2 * (1 - t) unless t is past another frame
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
    // t > 1 continues the motion past the second frame: only that one is used.
    m = p.t > 1.0f ? 0.0f : w0 / fmaxf(w0 + w1, 1e-6f);
    out[i] = 2.0f * p.t * Bilinear(fm, pw, tp);
    out[i + plane] = 2.0f * p.t * Bilinear(fm + plane, pw, tp);
    out[i + 2 * plane] = p.f1 * Bilinear(fm + 2 * plane, pw, tp);
    out[i + 3 * plane] = p.f1 * Bilinear(fm + 3 * plane, pw, tp);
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

// Per network pixel: does averaging over all places change the picture there? Tried at one luma and one chroma
// sample in the middle between this network pixel and the next ones.
__global__ void SoftTestKernel(YuvFrame a, YuvFrame b, const float* fm, NetGeometry g, Upsampler uy, Upsampler uc, Sampler yx,
                               Sampler yy, Sampler cx, Sampler cy, SoftReach reach, bool borders, float limit, float* mean) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= g.nw || y >= g.nh) return;
    const size_t plane = static_cast<size_t>(g.pw) * g.ph;
    const size_t at = static_cast<size_t>(y) * g.pw + x;
    const int cw = g.width / 2, chh = g.height / 2;
    const int lx = min(static_cast<int>((x + 1) / uy.sx), g.width - 1), ly = min(static_cast<int>((y + 1) / uy.sy), g.height - 1);
    const bool hit = SoftDifference(a, b, fm, mean, g, uy, yx, yy, reach, borders, false, lx, ly) > limit ||
                     SoftDifference(a, b, fm, mean, g, uc, cx, cy, reach, borders, true, min(lx / 2, cw - 1), min(ly / 2, chh - 1)) > limit;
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

template <SoftEdges soft>
__global__ void WarpLumaKernel(YuvFrame a, YuvFrame b, const float* fm, NetGeometry g, Upsampler u, Sampler sx,
                               Sampler sy, const float* mean, SoftReach reach, GrainMix grain, YuvFrame out) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= g.width || y >= g.height) return;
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
    Store(Row(out.y, out.y_pitch, y), x, r, g.nv12);
}

template <SoftEdges soft>
__global__ void WarpChromaKernel(YuvFrame a, YuvFrame b, const float* fm, NetGeometry g, Upsampler u,
                                 Sampler sx, Sampler sy, const float* mean, SoftReach reach, GrainMix grain, YuvFrame out) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int cw = g.width / 2, chh = g.height / 2;
    if (x >= cw || y >= chh) return;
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
    for (int c = 0; c < 2; ++c) Store(o, 2 * x + c, r[c], g.nv12);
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
                                BlackEdges bars, Sampler sx, Sampler sy, float2* warped, PairStatsRaw* out) {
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
        if (x >= bw && x < g.nw - bw && y >= bh && y < g.nh - bh) {
            float r = 0.0f, w = 0.0f;
            for (int c = 0; c < 3; ++c) {
                r += fabsf(a[i + c * plane] - b[i + c * plane]);
                w += fabsf(wa[c] - wb[c]);
            }
            raw = r;
            warp = w;
            inner = 1;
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

void LaunchPairStats(const float* net_a, const float* net_b, const float* fm05, const NetGeometry& g,
                     const BlackEdges& bars, float* scratch, PairStatsRaw* out, cudaStream_t s) {
    float2* const warped = reinterpret_cast<float2*>(scratch);
    FILMFI_CUDA(cudaMemsetAsync(out, 0, sizeof(PairStatsRaw), s));
    const int bh = std::max(2, static_cast<int>(0.02 * g.nh)), bw = std::max(2, static_cast<int>(0.02 * g.nw));
    PictureExtentKernel<<<Grid(g.nw, g.nh), dim3(kBlockX, kBlockY), 0, s>>>(net_a, net_b, g, out);
    PairStatsKernel<<<Grid(g.nw, g.nh), dim3(kBlockX, kBlockY), 0, s>>>(net_a, net_b, fm05, g, bw, bh, bars,
                                                                        MakeSampler(g.nw), MakeSampler(g.nh), warped, out);
    const int spacing = std::max(1, (g.nw + 160) / 320);  // window about 4 % of the width
    PairStructureKernel<<<Grid(g.nw / kStructStep + 1, g.nh / kStructStep + 1), dim3(kBlockX, kBlockY), 0, s>>>(
        warped, g, spacing, out);
    FILMFI_CUDA(cudaGetLastError());
    const int rows = std::min(kAnchorRows, std::max(1, (g.nh * kAnchorWidth + g.nw / 2) / g.nw));
    SmallLumaKernel<<<Grid(kAnchorWidth, rows), dim3(kBlockX, kBlockY), 0, s>>>(net_a, net_b, g, rows, out);
    FILMFI_CUDA(cudaGetLastError());
}

void LaunchMotion(const float* fm05, const NetGeometry& g, float* v, cudaStream_t s) {
    MotionKernel<<<Grid(g.pw, g.ph), dim3(kBlockX, kBlockY), 0, s>>>(fm05, g.pw, g.ph, v);
    FILMFI_CUDA(cudaGetLastError());
}

void LaunchDeriveFlowMask(const float* fm05, const float* v, const NetGeometry& g, double t, int iters,
                          float* out, cudaStream_t s, double from) {
    DeriveParams p;
    p.nd = static_cast<float>(-(t - 0.5));
    p.nt = static_cast<float>(-t);
    p.omt = static_cast<float>(1.0 - t);
    p.t = static_cast<float>(t);
    p.f1 = static_cast<float>(2.0 * (from - t));
    p.iters = iters;
    DeriveKernel<<<Grid(g.pw, g.ph), dim3(kBlockX, kBlockY), 0, s>>>(fm05, v, g.pw, g.ph, MakeSampler(g.pw),
                                                                    MakeSampler(g.ph), p, out);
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
                        cudaStream_t s) {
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
    SoftTestKernel<<<grid, block, 0, s>>>(a, b, fm, g, w.uy, w.uc, w.yx, w.yy, w.cx, w.cy, reach, borders, kLimit, mean);
    FILMFI_CUDA(cudaGetLastError());
    SoftWidenKernel<<<grid, block, 0, s>>>(g, mean);
    FILMFI_CUDA(cudaGetLastError());
}

void LaunchWarpYuv(const YuvFrame& a, const YuvFrame& b, const float* fm, const NetGeometry& g,
                   const YuvFrame& out, cudaStream_t s, const float* mean, SoftEdges soft, const GrainMix& grain) {
    const WarpGrids w = MakeWarpGrids(g);
    const SoftReach reach = MakeSoftReach(g);
    const dim3 block(kBlockX, kBlockY), luma = Grid(g.width, g.height), chroma = Grid(g.width / 2, g.height / 2);
    auto launch = [&](auto luma_kernel, auto chroma_kernel) {
        luma_kernel<<<luma, block, 0, s>>>(a, b, fm, g, w.uy, w.yx, w.yy, mean, reach, grain, out);
        FILMFI_CUDA(cudaGetLastError());
        chroma_kernel<<<chroma, block, 0, s>>>(a, b, fm, g, w.uc, w.cx, w.cy, mean, reach, grain, out);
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

}  // namespace filmfi
