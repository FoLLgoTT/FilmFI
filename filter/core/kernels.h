// CUDA kernels of the core, callable from plain C++ (no CUDA syntax in this header).
// The exact arithmetic follows filmvfi/core_ref.py, which is the reference for the tests.
#pragma once

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>

namespace filmfi {

enum class Matrix { BT2020, BT709, BT601 };

// R = Y + a*Cr, G = Y - b*Cb - c*Cr, B = Y + d*Cb (Y in [0,1], Cb/Cr in [-0.5, 0.5]).
struct YuvCoeffs {
    float a, b, c, d;
};
YuvCoeffs MatrixCoeffs(Matrix m);

// A 4:2:0 frame on the GPU: Y plane and interleaved CbCr plane at half resolution, pitches in bytes.
// P010: 16-bit samples with the value in the upper 10 bits. NV12: 8-bit samples.
struct YuvFrame {
    void* y = nullptr;
    size_t y_pitch = 0;
    void* uv = nullptr;
    size_t uv_pitch = 0;
    // The planes for the texture units; needed of the frames to be warped (LaunchSoftFlowMask, LaunchWarpYuv).
    cudaTextureObject_t y_tex = 0, uv_tex = 0;
};

// Network geometry: the image is reduced to nw x nh and zero-padded to pw x ph.
// box = k > 0: reduction by exactly 1/k (k even) as a k x k box average (luma) and a (k/2)^2 box of
// the chroma plane. box = 0: any other ratio, antialiased bilinear like PyTorch's
// F.interpolate(mode="bilinear", antialias=True), on the luma and on the chroma plane.
struct NetGeometry {
    int width = 0, height = 0;  // source frame
    int box = 2;
    int nw = 0, nh = 0;         // network crop
    int pw = 0, ph = 0;         // padded network size (engine input)
    bool nv12 = false;          // 8-bit NV12 instead of P010
};

// Frame -> network input, 3 planes (R, G, B) of pw x ph float32, limited range, clamped to [0, 1].
// NV12 samples are scaled to 10-bit code values first (x4), so both formats use the same formula.
void LaunchYuvToNet(const YuvFrame& src, const NetGeometry& g, YuvCoeffs c, float* out, cudaStream_t s);

// v = F_t->1 - F_t->0 of the t = 0.5 result (2 planes pw x ph), once per pair.
void LaunchMotion(const float* fm05, const NetGeometry& g, float* v, cudaStream_t s);

// Flows + mask for time t from the t = 0.5 result (5 planes pw x ph), see derive_flow_mask. from: time of the
// second frame, 1; larger if a later frame takes its place (then t > from, and the motion goes on evenly).
void LaunchDeriveFlowMask(const float* fm05, const float* v, const NetGeometry& g, double t, int iters,
                          float* out, cudaStream_t s, double from = 1.0);

// Soft edges of an intermediate frame. All: in the whole picture, for very fast motion. Borders: only where two motions
// meet, the rest as without them, so that a calm background keeps its sharpness.
enum class SoftEdges { Off, Borders, All };

// Grain added to an intermediate frame: both source frames minus their pictures without grain (a, b of LaunchWarpYuv,
// LaunchSplitGrain), in place, with these weights. a.y null: none.
struct GrainMix {
    YuvFrame a, b;
    float wa = 0.0f, wb = 0.0f;
};

// Intermediate frame: flows + mask (5 planes pw x ph, only the nw x nh crop is used) upsampled to
// the Y and the CbCr plane, backward warping of both source frames, blending, rounding to the
// format's bit depth. mean (LaunchSoftFlowMask, of the same fm; or null): every pixel is the weighted mean over the
// flows + masks at nine places around it, which softens the hard contours where two motions meet. The places
// reach 0.21 % of the picture's width far, and at least 2 network pixels; where the motion jumps they are 25 (chroma: nine)
// and reach up to 0.42 %. Where that makes no difference, one place with the mean flow and mask is enough.
// soft as for LaunchSoftFlowMask. grain: a and b are without grain, and it is added here.
void LaunchWarpYuv(const YuvFrame& a, const YuvFrame& b, const float* fm, const NetGeometry& g,
                   const YuvFrame& out, cudaStream_t s, const float* mean = nullptr, SoftEdges soft = SoftEdges::Off,
                   const GrainMix& grain = {});

// For soft edges, 12 planes pw x ph: 0-4 flows + masks averaged over the nine places; 5 where the picture needs all places
// (> 0), tried at one pixel per network pixel; 6 scratch; 7 how far the places reach (network pixels); 8-11 the
// flows of fm as one float4 per pixel. SoftEdges::Borders: 0 weight of the soft edges, 1 scratch, 2-4 unused; the picture
// without them comes from fm itself. a, b: as for LaunchWarpYuv.
void LaunchSoftFlowMask(const YuvFrame& a, const YuvFrame& b, const float* fm, const NetGeometry& g, SoftEdges soft, float* mean,
                        cudaStream_t s);

// Film grain (split_grain in filmvfi/core_ref.py). Interpolation moves the grain along with the picture and averages two
// patterns, which makes it weaker. So the picture is moved without it, and the grain of both frames stays in place.
// Statistics on blocks of `block` pixels of the luma or chroma plane: 4 in 4K, 2 in FHD.
struct GrainGeometry {
    int block = 1, bw = 0, bh = 0;  // bw x bh blocks
    float per_block = 1.0f;         // 1 / block
    size_t blocks() const { return static_cast<size_t>(bw) * bh; }
};
GrainGeometry MakeGrainGeometry(const NetGeometry& g);  // of the luma
constexpr int kGrainSteps = 12;     // steps of brightness
constexpr int kGrainBins = 240;     // of the local variance, eight per power of two from 2^-30 on
constexpr int kGrainSpread = 6;     // bins from the 10 % to the 40 % quantile at most (1.3 times the standard deviation; real grain: 1.1 to 1.3)
struct GrainStats {
    unsigned int hist[2][kGrainSteps][kGrainBins];  // of the frame alone, of the difference to the other one along the motion
    float variance[kGrainSteps];    // of the grain, picture 0..1
    float level;                    // its standard deviation, mean over the picture
};
// Order of them for the launches: luma of both frames, Cb and Cr of the first, of the second, and four in use for the second round.
constexpr int kGrainChromaStats = 2, kGrainRead = 6, kGrainStats = 10;  // kGrainRead: results for the caller
// Floats of the scratch memory for both launches.
size_t GrainScratchFloats(const GrainGeometry& gg);
// Memory of the grain split: scratch (GrainScratchFloats), and block maps that the texture units read, four signed 16 bit values
// per block: GrainMapBytes wide, GrainMapRows high.
struct GrainMap {
    void* p = nullptr;
    size_t pitch = 0;
    cudaTextureObject_t tex = 0;
};
struct GrainMemory {
    float* scratch = nullptr;
    GrainMap picture[2], weight;  // of both frames; of the frame at work
};
size_t GrainMapBytes(const GrainGeometry& gg);
size_t GrainMapRows(const GrainGeometry& gg);
// Grain in the luma of the pair's frames (first: 0, second: 1) by brightness into stats[0] and [1], and the maps that
// LaunchSplitGrain needs (measure: without them).
void LaunchGrainStats(const YuvFrame& a, const YuvFrame& b, const float* fm05, const NetGeometry& g, const GrainGeometry& gg, GrainStats* stats,
                      const GrainMemory& mem, bool measure, cudaStream_t s);
// Both frames without grain (P010 keeps 6 more bits than the frame). fm05: flows + mask at t = 0.5; detail that both frames
// have in common along the motion is no grain. grain = frame - result. coarse: a second round with the block means, for noise
// with large blobs.
// colour: chroma split too, only measured (its stats), or left alone. out_a.uv and out_b.uv are written only if split; coarse needs that.
enum class GrainChroma { Split, Measure, Leave };
void LaunchSplitGrain(const YuvFrame& a, const YuvFrame& b, const float* fm05, const NetGeometry& g, const GrainGeometry& gg,
                      GrainStats* stats, const GrainMemory& mem, bool coarse, GrainChroma colour, const YuvFrame& out_a,
                      const YuvFrame& out_b, cudaStream_t s);

// Transfer function of the samples, for blending in linear light.
enum class Curve { Gamma, PQ, HLG };

// Both source frames blended without motion: (1 - w) * a + w * b in linear light, as the eye averages
// two pictures shown one after the other (blended code values would be too dark at edges). Each 2 x 2
// block uses its one chroma sample; blocks that are equal in both frames are copied unchanged.
void LaunchBlendYuv(const YuvFrame& a, const YuvFrame& b, float w, YuvCoeffs c, Curve curve, const NetGeometry& g,
                    const YuvFrame& out, cudaStream_t s);

// Marks for debugging: the whole frame tinted, and a green border along the edges of the picture. Pixels, even numbers.
enum class Tint { None, Red, Yellow, Blue };
struct Border { int left, top, right, bottom, width; };  // right and bottom are outside, width 0: none
// src and out may be the same.
void LaunchMarkYuv(const YuvFrame& src, Tint tint, const Border& border, const NetGeometry& g, const YuvFrame& out, cudaStream_t s);

// Raw statistics of a pair at network resolution (see filmvfi/realtime.py, RealtimeVFI.analyze):
// sums over the inner area (2 % border left out) of |a - b| and |warped a - warped b| over the
// three channels, 32-bin luma histograms of both frames over the whole crop, and a histogram of
// the motion |F_0.5->1 - F_0.5->0| as a fraction of the network width (kMotionBins bins up to
// kMotionMax, larger values in the last bin).
// Structure: correlation of the warped lumas in windows of kStructSize x kStructSize samples, each
// frame without its local mean and contrast, averaged with the windows' differences |a - b| as the
// weight: is the picture still the same where it changed? High for a flash that only changes the
// light, low for a cut and also where an object jumps in front of an unchanged background. Windows
// that are flat in both frames (deviation below kStructFlat) are left out.
constexpr int kStructStep = 8;  // distance of the windows, network pixels
constexpr int kStructSize = 13;
constexpr float kStructFlat = 0.008f;
// Both frames' lumas averaged to kAnchorWidth samples across, for the anchor (film_core.h).
constexpr int kAnchorWidth = 80;
constexpr int kAnchorRows = 80;
constexpr int kHistBins = 32;
constexpr int kMotionBins = 1024;
constexpr float kMotionMax = 0.25f;
constexpr float kBarLuma = 6.0f / 255.0f;  // luma of black bars at most (compression noise); dark scenes are above
// Some films have bars of a raised black: up to kRaisedBlack if all four corners of the frame are equal within kCornerSpread,
// and kCornerNoise above them.
constexpr float kRaisedBlack = 16.0f / 255.0f, kCornerSpread = 1.0f / 255.0f, kCornerNoise = 1.5f / 255.0f;
// Black at the left, right, upper and lower edge in network pixels.
struct BlackEdges {
    int left, right, top, bottom;
};
constexpr int kNoBars = 1 << 20;  // edges without a measurement yet
struct PairStatsRaw {
    double raw_sum, warp_sum;
    unsigned int inner;  // pixels in the inner area
    unsigned int hist_a[kHistBins], hist_b[kHistBins];
    unsigned int motion[kMotionBins];  // motion of the inner area without black bars
    // Extent of the picture without black bars in either frame, each counted from the opposite edge
    // (0: nothing brighter than black): nw - left bar, right end, nh - upper bar, lower end.
    int from_left, to_right, from_top, to_bottom;
    double struct_sum;       // structure: sum of window difference x window correlation
    double diff_sum;         // sum of the window differences
    unsigned int struct_n;   // windows with texture
    unsigned int windows;    // all windows
    float thumb[2][kAnchorRows * kAnchorWidth];  // first and second frame, 0..1
    int thumb_rows;                              // rows in use
};
// Zeroes `out` (device memory) and accumulates the statistics of the pair into it.
// bars: narrowest black edges of the pairs before (BarHistory), all kNoBars without any.
// scratch: 2 x pw x ph floats, only used during the call.
void LaunchPairStats(const float* net_a, const float* net_b, const float* fm05, const NetGeometry& g,
                     const BlackEdges& bars, float* scratch, PairStatsRaw* out, cudaStream_t s);

// Camera-motion fit (filmvfi/realtime.py, camera_fit): fits a quadratic motion field to the pair's
// motion v = F_0.5->1 - F_0.5->0 with robust weights (IRLS on a grid of every `step`-th pixel of the
// inner area), refines it by Gauss-Newton on the luma difference at t = 0.5, and moves the flows of
// fm05 (in place) towards it where its luma error, averaged over win x win, is not larger than that
// of the network's flows and it is within `near_px` network pixels of them. Skipped (fm05 unchanged)
// if less than min_inliers of the grid follow the fit. Repeating patterns: the camera motion is also
// used where it differs by near_px or more but explains the pair at least as well (e_cam <= alias *
// e_net) with an error below alias_tex times the local texture (mean |luma - local mean|, win x win);
// there the network matched a grating one period off.
struct CameraParams {
    int step = 4;
    int iters = 3;
    double scale = 0.5;
    double near_px = 3.0;
    int win = 9;
    double min_inliers = 0.3;
    int refine = 2;
    double alias = 1.0;      // 0: off
    double alias_tex = 0.5;
};
constexpr int kCamResBins = 2048;
constexpr float kCamResMax = 0.1f;
struct CamState {
    double coef[12];   // x: coef[0..5], y: coef[6..11]; basis 1, x, y, x^2, xy, y^2 with x, y in [-1, 1]
    double acc[90];    // normal equations being summed
    double inl, count; // grid points with residual < scale, grid points
    double sig;        // robust scale of the luma residual
    double inliers;    // share of inliers of the fit
    double used;       // sum of the blend weight over the crop
    int have_coef, valid, failed;
    unsigned int hist[kCamResBins];
};
size_t CameraScratchFloats(const NetGeometry& g);
size_t CameraMaskBytes(const NetGeometry& g, const CameraParams& p);
// apply = false: only fit, fm05 unchanged.
void LaunchCameraFit(const float* net_a, const float* net_b, float* fm05, const NetGeometry& g, const CameraParams& p,
                     CamState* state, float* scratch, unsigned char* mask, cudaStream_t s, bool apply = true);

}  // namespace filmfi
