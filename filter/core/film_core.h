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
// Optionally a second, smaller network set (second_res, "level 1"), which finds larger motion. Its encoder only runs for the
// frames that need it. Repair adds its flows to a pair, for the objects that the set network (level 0) tears.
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
    double second_res = 0;        // second network resolution (level 1), smaller than res; 0: none. Goes on without it if it cannot be loaded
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
    double pan = -1;        // the same picture, only moved far by the camera? See PanMatch(). Only measured where the flow explains
                            // little and there is an anchor, otherwise -1
    bool followed = false;  // set by the cut decision (CutDetector::Push): no cut, as the camera follows something that both frames show
    double held = 0;        // after Align: share of the picture that shows something the camera follows, which the alignment loses
    double pan_x = 0, pan_y = 0;  // that shift, as a share of the width: b(p) = a(p + shift). 0 without pan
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
// How well the two frames match at their best shift: a whip pan moves the picture further between two frames than the network can
// follow. Correlation of the overlap, 80 samples wide and without differences in brightness broader than about 6 samples, for every shift
// that leaves at least 45 % of the picture in both; at most 3.5 times its distance to the best one at least 8 samples away. 0 if
// the best shift is below kPanLeast of the width (a subtitle that stays across a cut). -1: too little picture.
// shift_x, shift_y: where b(p) = a(p + shift), as a share of the width.
// overlap, lead: the 45 % and the 3.5 times.
double PanMatch(const float* a, const float* b, int width, int rows, double* shift_x = nullptr, double* shift_y = nullptr, double overlap = 0.45, double lead = 3.5);
constexpr double kPanLeast = 0.05, kPanRatio = 0.6, kPanMotion = 0.03;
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
    bool has_second() const { return levels_[1].active; }  // level 1 loaded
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
    // Network input + encoder features for the frame in the slot (level 0; level 1 follows when a pair needs it).
    void Prepare(int slot);
    // the flow network at t = 0.5 for frame slots (a, b) into a pair slot, plus the pair statistics. Both
    // frames must be among the last kNetSlots prepared ones.
    void Analyze(int a, int b, int pair = 0);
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
    // pan, pan_x and pan_y of two prepared frames without their flows (waits for the analysis stream); overlap, lead: PanMatch.
    PairStats FindPan(int a, int b, double overlap = 0.45, double lead = 3.5);
    // Share of the picture (0..1) taken by something the camera follows: both prepared frames show it, shifted by at most 2.5 % of the
    // width, and all of it moves alike. Waits for the GPU.
    double Followed(int a, int b, double* shift_x = nullptr, double* shift_y = nullptr);
    // Whip pan: finds the pair's flows with the network of level 0, both pictures moved towards each other first by half of
    // the shift (PairStats::pan_x, pan_y), so that only the rest is left to the network. Then new statistics (Stats). Instead of Analyze or after it, while both
    // frames are still among the last kNetSlots prepared ones; no CameraFit or Repair afterwards. false: too little video memory
    // (AlignError), nothing has changed.
    bool Align(int a, int b, int pair, double shift_x, double shift_y);
    const std::string& AlignError() const { return align_error_; }  // empty: none
    // Torn objects: where the smaller network matches the two frames clearly better, the pair's intermediate frames come from
    // it (LaunchRepairMask). After Analyze and CameraFit, while both frames are still among the last
    // kNetSlots prepared ones; needs has_second(). Without enough video memory nothing is repaired (RepairError).
    void Repair(int pair);
    // Starts the smaller network for a pair that Repair will probably be called for, before its Analyze: both networks then run
    // at the same time, which is faster than one after the other. Harmless without a Repair.
    void StartRepair(int a, int b, int pair);
    double Repaired(int pair);  // share of the picture that comes from the smaller network (waits for it), 0 without Repair
    const std::string& RepairError() const { return repair_error_; }  // empty: none
    const float* repair_weight(int pair) const { return pairs_.at(pair).weight.get(); }  // tests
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
    bool test_fail_repair = false;  // likewise for Repair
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
        bool aligned = false;      // by Align; area: its picture
        PictureArea area;
        bool repaired = false;     // the next two are in use
        int second_a = -1, second_b = -1;  // frame slots of second05 if StartRepair has run
        DeviceBuffer<float> second05;  // flows + mask of level 1
        DeviceBuffer<float> weight;    // their weight at t = 0.5, RepairGeometry
    };
    struct Level {
        bool active = false;
        NetGeometry geo;
        TrtEngine enc, flow;
        NetSlot nets[kNetSlots];
        int next_net = 0;
    };
    const NetSlot& Net(int slot, int level) const;
    void PrepareLevel(int slot, int level);
    bool HasNet(int slot, int level) const;
    void InitLevel(Level& lv, double res,
                   const BuildOptions& enc_build, const BuildOptions& flow_build, const LogFn& log);
    void BeginUpload(int slot);
    void PairDone(int a, int b, int pair, const PictureArea& common = {});  // common: LaunchPairStats
    void DownloadPlanes(const DevicePlane& py, const DevicePlane& puv, void* y, size_t y_pitch, void* uv, size_t uv_pitch);

    // Engine file of a model at network resolution res.
    std::string EnginePath(const std::string& onnx, double res) const;
    void RemoveOldEngines(const LogFn& log) const;

    CoreConfig cfg_;
    Level levels_[2];
    YuvCoeffs coeffs_{};
    cudaStream_t stream_ = nullptr;   // analysis
    cudaStream_t render_ = nullptr;   // synthesis and downloads
    cudaStream_t second_ = nullptr;   // the networks of level 1
    cudaEvent_t second_done_ = nullptr;  // the last work on it
    bool RepairMemory();
    // Events (recorded on the analysis stream unless noted): frame slot uploaded; pair analysed or
    // camera-fitted (input of Synthesize); statistics and camera result copied to the host; render
    // stream done with its last download (recorded on the render stream).
    std::vector<cudaEvent_t> slot_ready_, pair_ready_, stats_ready_, cam_ready_;
    cudaEvent_t render_idle_ = nullptr;
    std::vector<Slot> slots_;
    std::vector<Pair> pairs_;
    DeviceBuffer<float> t_half_;   // the flow network's time input, 0.5
    DeviceBuffer<float> motion_, fm_t_;
    DeviceBuffer<float> soft_fm_;  // LaunchSoftFlowMask, before it LaunchMoveOn
    DeviceBuffer<MoveOnStats> on_stats_;
    int repair_last_ = -1;         // pair of the last Repair, -1 if its second frame is gone
    int motion_pair_ = -1;         // pair whose motion is in motion_
    DeviceBuffer<PairStatsRaw> stats_dev_;
    DeviceBuffer<FollowRaw> follow_dev_;  // Followed
    PinnedBuffer follow_host_;
    PictureArea Area(const NetGeometry& g) const;  // the picture without black bars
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
    // Align; the memory is taken at the first use. One network input, moved, later the flows; the features of both frames.
    DeviceBuffer<float> align_net_;
    DeviceBuffer<unsigned char> align_feat_[2];
    std::string align_error_;
    // Repair; the memory is taken at the first use.
    RepairGeometry repair_geo_;
    DeviceBuffer<float> repair_scratch_;
    DeviceBuffer<RepairInfo> repair_dev_;
    PinnedBuffer repair_host_;     // one RepairInfo per pair slot
    std::vector<cudaEvent_t> repair_ready_;
    DeviceBuffer<float> second_motion_, weight_t_;  // as motion_ (motion_pair_); weight at the time of the frame
    std::string repair_error_;
    FrameDownload download_;
};

}  // namespace filmfi
