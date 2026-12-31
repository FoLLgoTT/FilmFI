// FilmFI GPU core: 4:2:0 frames (P010 or NV12) in, interpolated frames of the same format out.
// No DirectShow dependency.
//
// Per source frame:  Upload into a frame slot -> Prepare (network input + IFRNet encoder)
// Per pair (a, b):   Analyze into a pair slot (IFRNet decoder once at t = 0.5 -> flows + mask, statistics)
// Per output frame:  Synthesize(pair, t) (flows for t derived from t = 0.5, warp + blend in YUV)
//                    -> Download; or DownloadFrame for a source frame
//
// Frame slots hold the YUV frames (as many as the look-ahead needs); the network input and the
// encoder features are only kept for the last kNetSlots prepared frames, enough to analyse the
// newest pair. Pair slots hold flows + mask per analysed pair.
// Optionally a second, smaller network set (fast_res, "level 1"): Prepare then encodes every frame
// at both resolutions, and Analyze takes the level per pair (motion-adaptive network resolution:
// very fast motion is matched better at a low resolution). All later steps of a pair use its level.
// Upload, Prepare, Analyze and CameraFit run on the analysis stream; Synthesize and the
// downloads on a second, higher-priority render stream, so the network for the next frame can run
// while the frames of the current pair are rendered and copied out. Events order the two streams:
// a render waits for its pair's analysis (and the upload of its frames), an upload waits for the
// renders before it. Download waits for the render stream only. Not thread-safe.
#pragma once

#include "kernels.h"
#include "trt_engine.h"
#include "cuda_util.h"
#include "frame_download.h"

#include <cstdint>
#include <deque>
#include <memory>
#include <string>
#include <vector>

struct ID3D11Texture2D;

namespace filmfi {

class TextureReader;
class TextureWriter;

struct CoreConfig {
    int width = 0, height = 0;    // source frame size (even)
    double res = 0.5;             // network resolution relative to the frame (0.5 = half size)
    bool nv12 = false;            // 8-bit NV12 instead of P010
    Matrix matrix = Matrix::BT2020;
    std::string enc_onnx;         // IFRNet encoder (ONNX, any size)
    std::string flow_onnx;        // IFRNet decoder returning flows + mask (ONNX, any size)
    double fast_res = 0;          // second network resolution (level 1), smaller than res; 0: none
    std::string engine_dir;       // cache for the engines built on this machine
    BuildOptions build;
    int slots = 3;                // source frames held on the GPU
    int pairs = 1;                // analysed pairs held on the GPU
    int derive_iters = 2;         // fixed-point iterations for flows at t != 0.5
    CameraParams camera;          // camera-motion fit (CameraFit)
};

// Result of the camera-motion fit of a pair.
struct CameraInfo {
    bool valid = false;   // fitted and applied
    double inliers = 0;   // share of the sampled points that follow the camera motion
    double used = 0;      // share of the image whose flow was replaced (blend weight)
};

// Network size for a frame size at resolution res.
int NetworkSize(int frame_size, double res);
// Factor network / frame for a network setting. The setting is relative to the format: 0.5 is half of
// UHD (1920 pixels wide) and half of FHD (960). Up to 1920x1080 is FHD, everything above UHD. Smaller videos get the network width of FHD, at most
// their own width (factor 1). Pictures taller than 16:9 get the network area of 16:9 (same GPU time).
// double_fhd: twice that for FHD and smaller, i.e. the network of UHD.
double FrameNetworkRes(int frame_width, int frame_height, double setting, bool double_fhd);
// The same with the setting relative to UHD width for every format.
double NetworkWidthRes(int frame_width, int frame_height, double setting);
// Size of the engines for a frame size: multiples of 16 (IFRNet's encoder works down to 1/16), and the
// height filled up to 16:9 (960x544), so that wider pictures with cropped bars share the engines. They
// take the GPU time of 16:9, which has to run anyway. The area outside the picture is black. Only the
// height: filling up the width (4:3) costs quality at the right edge (measured 23 Dec 2026).
struct NetSize {
    int w = 0, h = 0;
};
NetSize EngineSize(int frame_width, int frame_height, double res);

// Statistics of a pair (filmvfi/realtime.py, PairStats), at network resolution.
struct PairStats {
    double raw_err = 0;     // mean |a - b|
    double warp_err = 0;    // mean |warped a - warped b| (both warped to t = 0.5)
    double warp_ratio = 0;  // warp_err / raw_err: how much of the difference the flow explains
    double hist_corr = 1;   // correlation of the 32-bin luma histograms
    double structure = 0;   // local picture structure kept where the warped frames differ, independent of
                            // brightness and contrast (1 = only the light changed); -1: unknown, nearly all is flat
    double anchor = -1;     // the same picture, changed abruptly but only moved as a whole? See Anchor(). Only
                            // measured where a cut is possible (kAnchor...), otherwise -1
    double black_b = 0;     // share of b in the darkest histogram bin (1 = black picture)
    double motion_p50 = 0;  // median motion per source frame, fraction of the image width
    double motion_p95 = 0;  // 95th percentile of the motion
};
// Anchor: how clearly one shift of the whole picture stands out as the match of two frames. Correlation of the
// frames, 80 samples wide and each sample without its local mean and contrast, for every shift up to 10 % of the
// width; the best one minus the best at least 4 samples away from it. Needs no motion estimation, which finds wrong
// motion when lightning changes the light. Black bars are left out. The upper 60 % of the picture have to confirm the
// match (at most 1.6 times their own value): subtitles in the picture stay across a cut. -1: too little picture.
double Anchor(const float* a, const float* b, int width, int rows);
// The same picture in other light: second frame = gain * first + offset at this size (correlation at least 0.93, the rest at
// most 3 / 255, gain 0.6 to 1.67; samples up to 20 / 255 do not count), also in the upper 60 % alone (subtitles). A fade in strong noise (TV static) hides the structure
// from the small windows, but not from this. Fades in six such logos: at least 0.96 and at most 2.4 / 255; cuts at most 0.52,
// at least 5.7 / 255.
bool SameButLight(const float* a, const float* b, int width, int rows);
constexpr double kAnchorRaw = 0.03, kAnchorHist = 0.6, kAnchorStructure = 0.43;
PairStats FinishPairStats(const PairStatsRaw& raw);

// Narrowest black edges of the last kLength pairs (10 s of film). A dark scene only widens the black, so the
// narrowest edge is the bar; it does not jump with the brightness of the picture. Bars that appear within a
// film (changing formats) count after 10 s. Kept across cuts and seeks.
class BarHistory {
public:
    void Push(const PairStatsRaw& raw, const NetGeometry& g);  // the network size may change from pair to pair
    BlackEdges Get(const NetGeometry& g) const;
    // Width of the black bars at the sides as a share of the frame's width, 0 without any or before a second of film. Unlike
    // Get, a scene with dark sides does not count: see FindSides.
    double Sides() const { return sides_; }
    struct Shares { double left, right, top, bottom; };  // of the width or height
    // The black edges, as in Get; all 0 before the first pair.
    Shares Edges() const { return pairs_.empty() ? Shares{} : Narrowest(); }

private:
    static constexpr size_t kLength = 240;
    Shares Narrowest() const;  // not without pairs
    void FindSides();
    std::deque<Shares> pairs_;
    double sides_ = 0;
};

// Page-locks ordinary host memory for faster copies; the memory must not share a page with other data
// and must be unlocked before it is freed. false: not possible (no CUDA, too little memory), copies still work.
bool PinHostMemory(void* p, size_t bytes);
void UnpinHostMemory(void* p);

class FilmCore {
public:
    FilmCore() = default;
    ~FilmCore();
    FilmCore(const FilmCore&) = delete;
    FilmCore& operator=(const FilmCore&) = delete;

    // Builds/loads the engines and allocates all buffers; throws CoreError.
    void Init(const CoreConfig& cfg, const LogFn& log);

    const NetGeometry& geometry(int level = 0) const { return levels_[level].geo; }
    bool has_fast() const { return levels_[1].active; }  // level 1 loaded
    // YCbCr matrix for the network input of the next Prepare calls.
    void SetMatrix(Matrix m) { coeffs_ = MatrixCoeffs(m); }
    cudaStream_t stream() const { return stream_; }  // analysis stream

    // Copies a host frame (pitches in bytes) into a slot. From page-locked memory (PinHostMemory) the
    // copy still runs afterwards: the frame must stay valid until WaitUpload.
    void Upload(int slot, const void* y, size_t y_pitch, const void* uv, size_t uv_pitch);
    // The same from a decoder texture that the reader is prepared for; throws TextureError if only the
    // texture path failed. The decoder's texture is free at once, WaitUpload is needed all the same.
    void UploadTexture(int slot, TextureReader& reader, ID3D11Texture2D* texture, unsigned slice);
    void WaitUpload(int slot);
    // Waits until the analysis stream is done, also after an error.
    void Drain() noexcept;
    // Network input + encoder features for the frame in the slot (at every loaded level).
    void Prepare(int slot);
    // the flow network at t = 0.5 for frame slots (a, b) into a pair slot, plus the pair statistics. Both
    // frames must be among the last kNetSlots prepared ones. level 1: the second network set.
    void Analyze(int a, int b, int pair = 0, int level = 0);
    int PairLevel(int pair) const { return pairs_.at(pair).level; }
    // Like Analyze, but with given flows + mask (5 x ph x pw float32, host), for tests.
    void SetPairFlow(int a, int b, const float* host_fm05, int pair = 0);
    // Statistics of the pair (waits for its analysis).
    PairStats Stats(int pair = 0);
    // Anchor() of the first frame of pair `first` and the second one of pair `second` (both analysed): do two
    // frames with others between them belong together?
    double AnchorAcross(int first, int second);
    // Replaces the pair's flows by the fitted camera motion where it explains the pair as well
    // (filmvfi/realtime.py, camera_fit). Call after Analyze/SetPairFlow (and Stats) while both frames
    // are still among the last kNetSlots prepared ones; not for cuts.
    // apply = false: only fit.
    void CameraFit(int pair = 0, bool apply = true);
    // Parameters of the camera-motion fit (tests); the grid step must not be smaller than at Init.
    void SetCameraParams(const CameraParams& p) { cfg_.camera = p; }
    // Result of the last CameraFit of the pair (waits for that fit).
    CameraInfo Camera(int pair = 0);
    // Intermediate frame at time t (0 < t < 1) of a pair into the output buffer. The pair's frame
    // slots must still hold its frames.
    // t > 1: the pair's motion continued past its second frame. With `later`, the frame slot `frame` is moved on
    // instead, which is `later` source frames after the pair's second one (t > 1 + later).
    // soft: soft edges where two motions meet (LaunchWarpYuv).
    void Synthesize(int pair, double t, int frame = -1, int later = 0, SoftEdges soft = SoftEdges::Off);
    // The pair's two source frames blended without motion, w = share of the later one, into the
    // output buffer (see LaunchBlendYuv).
    // ta, tb: the earlier frame moved on to time ta and the later one back to tb first (0 and 1: as they are), with
    // soft edges as in Synthesize.
    void Blend(int pair, double w, Curve curve, double ta = 0.0, double tb = 1.0, SoftEdges soft = SoftEdges::Off);
    // Film grain (Settings::keep_grain): intermediate frames move the picture without its grain, and the grain of both frames
    // stays where it is (LaunchSplitGrain). Left out for a pair if the grain of the last one measured is weaker
    // than `least`; then only every fourth pair is measured.
    // The second round for coarse noise comes in if it was at least `coarse`. In pairs that follow each other what is on stays
    // on for less: the split down to 0.75 of `least`, the second round down to a fifth of `coarse` (fades).
    // Chroma is split only if its grain is at least `chroma` (on: down to 0.75 of it), and always in the first pair after a gap.
    // Without enough video memory for it, frames are made as without the option (GrainError).
    void SetGrain(bool on, double least = kGrainMin, double coarse = kGrainCoarse, double chroma = kGrainChromaMin) {
        if (grain_ == on && grain_min_ == least && grain_coarse_ == coarse && grain_chroma_min_ == chroma) return;
        grain_ = on;
        grain_min_ = least;
        grain_coarse_ = coarse;
        grain_chroma_min_ = chroma;
        coarse_on_ = false;
        grain_pair_ = -1;
        grain_error_.clear();
    }
    const std::string& GrainError() const { return grain_error_; }  // empty: none
    bool test_fail_grain = false;  // tests: its memory cannot be had
    // Strength of the grain in the last pair rendered with SetGrain (standard deviation, picture 0..1), or -1.
    double GrainLevel();
    // Grain in the chroma where it was measured last in this shot (the stronger one of Cb and Cr; what it reaches in at least
    // kGrainChromaShare of the picture), or -1, and whether the last pair's was split.
    double ChromaGrainLevel();
    bool ChromaGrainSplit() const { return grain_split_ && chroma_split_; }
    // What SetGrain does with this pair (Synthesize with t below 1): too little grain, one round, or two for coarse noise.
    double SideBars() const { return bars_.Sides(); }  // see BarHistory::Sides
    enum class GrainUse { Little, Fine, Coarse };
    GrainUse PlanGrain(int pair);
    // The output buffer (-1) or a source frame with marks for debugging, into the output buffer. border: green, around the
    // picture inside the black bars.
    void Mark(int slot, Tint tint, bool border);
    // Copies the output buffer, or a source frame, to the host and waits for the render stream.
    void Download(void* y, size_t y_pitch, void* uv, size_t uv_pitch);
    void DownloadFrame(int slot, void* y, size_t y_pitch, void* uv, size_t uv_pitch);
    // The same into a texture; throws TextureError if only the texture path failed. slot -1: the output buffer.
    void WriteTexture(int slot, TextureWriter& writer, ID3D11Texture2D* target);
    void Sync();  // both streams

    // Device buffers for tests: network input of a prepared slot (3 x ph x pw), flows + mask of a pair (5 x ph x pw).
    const float* net_input(int slot, int level = 0) const;
    const float* pair_flow(int pair = 0) const { return pairs_.at(pair).fm05.get(); }

    static constexpr int kNetSlots = 3;
    static constexpr double kGrainMin = 0.8 / 255.0;
    static constexpr double kGrainChromaMin = 0.5 / 255.0, kGrainChromaShare = 0.05;
    static constexpr double kGrainCoarse = 6.5 / 255.0;  // noise like TV static, more than in grainy films: costs time and a little detail

private:
    void SynthesizeTo(const YuvFrame& out, int pair, double t, int frame, int later, SoftEdges soft);
    bool SplitGrain(int pair);
    GrainChroma PlanChromaGrain(bool goes_on);
    struct Slot {
        DevicePlane y, uv;
        YuvFrame frame() const;
    };
    struct NetSlot {
        DeviceBuffer<float> net;
        DeviceBuffer<unsigned char> feat;  // encoder features, as the engine stores them
        int frame = -1;  // frame slot whose network input this is
    };
    struct Pair {
        DeviceBuffer<float> fm05;
        int a = -1, b = -1;
        int level = 0;             // network set of fm05
    };
    struct Level {
        bool active = false;
        NetGeometry geo;
        TrtEngine enc, flow;
        NetSlot nets[kNetSlots];
        int next_net = 0;
    };
    const NetSlot& Net(int slot, int level) const;
    void InitLevel(Level& lv, double res,
                   const BuildOptions& enc_build, const BuildOptions& flow_build, const LogFn& log);
    void BeginUpload(int slot);
    void PairDone(int a, int b, int pair);
    void DownloadPlanes(const DevicePlane& py, const DevicePlane& puv, void* y, size_t y_pitch, void* uv, size_t uv_pitch);

    // Engine file of a model at network resolution res.
    std::string EnginePath(const std::string& onnx, double res) const;
    void RemoveOldEngines(const LogFn& log) const;

    CoreConfig cfg_;
    Level levels_[2];
    YuvCoeffs coeffs_{};
    cudaStream_t stream_ = nullptr;   // analysis
    cudaStream_t render_ = nullptr;   // synthesis and downloads
    // Events (recorded on the analysis stream unless noted): frame slot uploaded; pair analysed or
    // camera-fitted (input of Synthesize); statistics and camera result copied to the host; render
    // stream done with its last download (recorded on the render stream).
    std::vector<cudaEvent_t> slot_ready_, pair_ready_, stats_ready_, cam_ready_;
    cudaEvent_t render_idle_ = nullptr;
    std::vector<Slot> slots_;
    std::vector<Pair> pairs_;
    DeviceBuffer<float> t_half_;   // the flow network's time input, 0.5
    DeviceBuffer<float> motion_, fm_t_;
    DeviceBuffer<float> soft_fm_;  // LaunchSoftFlowMask
    int motion_pair_ = -1;         // pair whose motion is in motion_
    DeviceBuffer<PairStatsRaw> stats_dev_;
    BarHistory bars_;
    DeviceBuffer<CamState> cam_dev_;
    DeviceBuffer<float> cam_scratch_;     // also of the pair statistics; both on stream_
    DeviceBuffer<unsigned char> cam_mask_;
    PinnedBuffer cam_host_;        // one CamState per pair slot
    std::vector<bool> cam_done_;
    PinnedBuffer stats_host_;      // one PairStatsRaw per pair slot
    DevicePlane out_y_, out_uv_;
    DevicePlane mix_y_, mix_uv_;   // the moved earlier frame of a Blend
    // Film grain: only of the pair rendered last. The memory is taken at the first use.
    bool grain_ = false;
    double grain_min_ = kGrainMin, grain_coarse_ = kGrainCoarse, grain_chroma_min_ = kGrainChromaMin;
    bool coarse_on_ = false;       // second round for the last pair
    int grain_last_ = -1;          // its second frame (slot)
    int grain_pair_ = -1;          // pair in pic_y_, pic_uv_
    bool grain_split_ = false;     // false: grain_pair_ has too little grain
    int grain_skipped_ = 0;        // pairs without a measurement up to grain_pair_
    bool grain_measured_ = false;  // grain_host_ holds (or gets, grain_ready_) a measurement
    bool chroma_split_ = false;    // pic_uv_ holds the chroma of grain_pair_
    bool chroma_planned_ = false;  // that came from a measurement, not from a gap
    bool chroma_measured_ = false; // the chroma in grain_host_ is of this shot
    int chroma_skipped_ = 0;       // as grain_skipped_
    DeviceBuffer<float> grain_maps_;
    DevicePlane grain_tex_[3];     // block maps for the texture units (GrainMemory)
    DeviceBuffer<GrainStats> grain_dev_;
    PinnedBuffer grain_host_;      // kGrainRead GrainStats
    cudaEvent_t grain_ready_ = nullptr;
    std::string grain_error_;      // its memory could not be had: left out until SetGrain changes something
    DevicePlane pic_y_[2], pic_uv_[2];  // the pair's frames without grain
    FrameDownload download_;
};

}  // namespace filmfi
