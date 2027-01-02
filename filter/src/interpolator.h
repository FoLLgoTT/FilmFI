// Connects the filter's output thread with the GPU core (filter/core) and the decision logic
// (policy.h).
//
// Configure() prepares the core for a stream format: the TensorRT engines are loaded, or built on
// the first start (a few seconds) in a background thread; until the core is ready the filter keeps
// repeating source frames.
//
// Push() hands over every source frame in order. Each frame is uploaded and kept on the GPU; with
// the previous frame it forms a pair, which is analysed at once (flow network, statistics, cut rule) and
// passed to the ShotPolicy. With StreamFormat::dual the core holds a second,
// smaller network set, which repairs torn objects in fast pairs. The decision for a pair is known once `kLookahead` further pairs have
// been pushed (0: right after its analysis; at the end of the stream, Finish()). The filter holds the output frames of a pair
// until then and renders them with Render() (intermediate frame) or RenderSource() (a source frame
// from the GPU copy), then releases the pair with Done().
//
// Push/Render/Reset are called by the output thread only; Configure while the output thread is idle.
#pragma once

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "kernels.h"  // Matrix
#include "policy.h"
#include "settings.h"

namespace filmfi {

class FilmCore;
struct CoreConfig;
struct FrameSource;
struct FrameTarget;

struct StreamFormat {
    int width = 0, height = 0;  // allocated frame size in pixels
    bool nv12 = false;          // 8-bit NV12, else P010 (10-bit in 16-bit samples)
    Matrix matrix = Matrix::BT709;
    double network_res = 0.21875;
    bool double_fhd = true;     // Settings::double_fhd
    bool dual = false;          // with the second network (Settings::repair)
    // Same core (engines, buffers); the matrix can change without reloading.
    // double_fhd counts only where it changes the network (FHD and smaller).
    bool SameCore(const StreamFormat& o) const;
};

const char* MatrixName(Matrix m);

class Interpolator {
public:
    static constexpr int kLookahead = 0;  // pairs; a decision needs only its own pair

    Interpolator();
    ~Interpolator();  // cancels a running engine build
    Interpolator(const Interpolator&) = delete;
    Interpolator& operator=(const Interpolator&) = delete;

    // Core configuration (models, engine folder, sizes) for a stream format; size: padded network size "WxH".
    static CoreConfig MakeConfig(const StreamFormat& f, std::string* size, std::string* second_size = nullptr);

    // Building the engines ahead of playback (filmfi_graphtest prebuild): in a background thread, for the
    // network setting in UHD and FHD (16:9, which serves wider pictures too) plus the given frame
    // size (the playing video, 0 for none). Missing engines are built, existing ones only loaded.
    struct PrebuildStatus {
        bool running = false;
        int done = 0, total = 0;     // network sizes
        std::string current;         // e.g. "IFRNet-L 720x416"
        double progress = -1;        // of the current size, 0..1
        std::string error;           // last error, or empty
    };
    static bool StartPrebuild(double network_res, bool double_fhd, bool dual, int extra_width, int extra_height);
    static PrebuildStatus PrebuildState();

    // Starts preparing the core for this format; keeps the current core if only the matrix or the
    // mode changed (LAV adds the colour information with the first frame). The mode only changes
    // between streams (start, seek), when no pairs are held. Returns false if this format cannot
    // be interpolated.
    bool Configure(const StreamFormat& f, const Settings& s);
    // Another strength during playback, from the next pair on; pairs may be held.
    void SetStrength(Mode mode, double custom);
    // Loading the engines failed (e.g. too little free video memory at the start) some seconds
    // ago and retries are left: Configure with the same format tries again.
    bool LoadRetryDue() const;
    // Description of the strength for the log.
    std::string PolicyNote() const;
    // State for the property page.
    enum class State { Idle, Loading, Ready, Failed };
    State state() const { return state_.load(); }
    std::string last_error() const;
    // Progress of a running engine build, 0..1; -1 if no engine is being built.
    double BuildProgress() const { return state_.load() == State::Loading ? build_progress_.load() : -1.0; }
    // Message for the picture while interpolation is off because of an error: one or two lines of
    // UTF-8 text. NoticeId is 0 without a message (also while another attempt is due), and new for
    // every message. Notice: output thread only.
    uint64_t NoticeId() const { return state_.load() == State::Failed ? notice_id_.load() : 0; }
    std::string Notice() const;
    int network_width() const { return net_w_; }
    int network_height() const { return net_h_; }
    // Test hook: FILMFI_TEST_FAIL_AFTER=n makes the n-th Push fail like a CUDA error.
    bool Ready() const { return state_.load() == State::Ready; }
    // Waits while the engines are loading or building (tests); true if ready.
    bool WaitReady(unsigned timeout_ms);
    const StreamFormat& format() const { return fmt_; }
    Mode mode() const { return mode_; }

    // Forgets all frames and pairs (flush, new segment, dropped frame, end of stream).
    void Reset();
    // Stops interpolating and frees the GPU core (mode off, unsupported format); the next
    // Configure sets it up again (cached engines load in about 0.1 s).
    void Release();
    // Upload + analysis of the next source frame. Layout: Y plane with `stride` bytes per row,
    // CbCr plane right after it at the same stride. Returns the index of the new pair (previous
    // pushed frame, this frame), -1 if the frame starts a new sequence, -2 on failure.
    int64_t Push(uint64_t seq, const FrameSource& frame, int width, int height);
    // End of the stream: all pushed pairs can be decided.
    void Finish();
    // Decision for a pair, once it is known.
    bool Decided(int64_t pair, Decision* d);
    // Intermediate frame at time t (0 < t < 1) of a pair, same layout as Push. t > 1: the pair has no usable
    // motion; its earlier frame, moved on by t - 1 with the motion of an earlier pair (`motion`, at most
    // kMaxCarry pairs before; false if that is gone).
    static constexpr int kMaxCarry = kLookahead + 3;
    bool Render(int64_t pair, double t, const FrameTarget& dst, int64_t motion = -1);
    // The pair's two source frames blended without motion, w = share of the later one.
    // ta, tb: moved to these times of the pair first (0 and 1: as they are).
    bool RenderBlend(int64_t pair, double w, Curve curve, const FrameTarget& dst, double ta = 0.0, double tb = 1.0);
    // What becomes of the film grain in an intermediate frame of the pair, before or after its Render (for Settings::show_kind).
    // Unknown: the setting is off, or there is no such pair.
    enum class Grain { Unknown, Unused, Little, Fine, Coarse };
    Grain GrainUse(int64_t pair);
    // Share of the picture that follows the fitted camera motion in the pair, 0: none fitted (for Settings::show_kind).
    double CameraUse(int64_t pair);
    // Share of the picture that the smaller network repaired in the pair; -1: not tried (setting off, slow motion).
    double RepairUse(int64_t pair);
    // Width of the black bars at the sides as a share of the frame's width; 0: none, or not known yet.
    double SideBars() const { return Ready() ? core_->SideBars() : 0; }
    // A pushed source frame from the GPU copy.
    bool RenderSource(uint64_t seq, const FrameTarget& dst);
    // Debugging: the frames rendered from here on are tinted or get a green border.
    void SetMarks(Tint tint, bool border) { tint_ = tint; border_ = border; }
    // The filter has output every frame of pairs <= pair.
    void Done(int64_t pair);

private:
    void Shutdown();
    // Interpolation off. reason: for the picture (see Notice), empty: no message; retry: Configure tries again.
    void Fail(const char* what, const std::string& msg, const std::string& reason = {}, bool retry = false);
    void Fail(const char* what, const std::exception& e);
    struct PairInfo;
    const PairInfo* FindPair(int64_t pair) const;
    struct Uploaded {
        int slot = -1;
        int pair_slot = -1;  // -1: no pair (first frame of a sequence)
    };
    // Upload, encoder and (with a previous frame) analysis of a frame into the next slots; throws.
    Uploaded UploadFrame(const FrameSource& frame);
    void Upload(int slot, const FrameSource& frame);
    // The frame in a slot (-1: the one just rendered) to its target; throws.
    void Output(int slot, const FrameTarget& dst);

    std::thread loader_;
    std::atomic<bool> cancel_{false};
    std::atomic<State> state_{State::Idle};
    std::atomic<double> build_progress_{-1.0};  // set by the loader thread while building
    StreamFormat fmt_;
    std::unique_ptr<FilmCore> core_;  // set by the loader thread before state_ becomes Ready
    std::atomic<int> matrix_{0};      // wanted matrix (Matrix), applied by Push
    Matrix core_matrix_ = Matrix::BT709;
    Mode mode_ = Mode::Level3;
    double custom_ = 0.6;             // Settings::custom
    bool fast_blend_ = true;          // Settings::fast_blend
    ShotPolicy policy_;
    CutDetector cuts_;
    FastMotionSwitch switch_;         // very fast motion: soft edges everywhere
    FastMotionSwitch border_switch_{0.0};  // fast motion in any part of the picture: soft edges where two motions meet
    bool log_pairs_ = false;          // FILMFI_LOG_PAIRS: statistics and decision of every pair
    bool soft_edges_ = true;          // Settings::soft_edges
    bool keep_grain_ = false;         // Settings::keep_grain
    int64_t grain_logged_ = -1;       // last pair whose grain is in the log
    bool camera_ = true;              // camera-motion fit per pair (Settings::camera)
    bool repair_ = false;             // Settings::repair
    // A whip pan goes on, probably: the shift of the next pair is looked for first, which saves its plain analysis if there is one.
    bool pan_ = false;
    double pan_x_ = 0, pan_y_ = 0;    // its last shift
    PairStats pan_found_;             // of the last frame pushed, pan -1 without
    PairStats plain_;                 // the last pair of a whip pan with a plain analysis
    int align_wait_ = 0;              // pairs left after a refused alignment (kAlignWait)
    bool align_off_ = false;          // no memory for FilmCore::Align (logged)
    bool repair_off_ = false;         // no memory for it (logged)
    Tint tint_ = Tint::None;
    bool border_ = false;
    // What the core's output picture shows: an output frame with the same picture (SharedTime: halfway, several times
    // in a row) is not computed again. pair -1: unknown.
    struct Made {
        int64_t pair = -1;
        double w = -1, ta = 0, tb = 0;  // w -1: intermediate frame at ta
        bool operator==(const Made& o) const { return pair == o.pair && w == o.w && ta == o.ta && tb == o.tb; }
    };
    Made made_;
    void LogGrain(int64_t pair);
    void CheckGrain();                // logs once if the core has no memory for the film grain
    bool grain_off_ = false;
    bool final_ = false;              // Finish() called
    mutable std::mutex err_mu_;
    std::string last_error_;
    std::string notice_;             // reason, without the beginning that Notice() adds
    bool stopped_ = false;           // the error came during playback, not while loading
    std::atomic<uint64_t> notice_id_{0};
    uint64_t notice_count_ = 0;
    int net_w_ = 0, net_h_ = 0;
    long fail_after_ = 0, pushes_ = 0;
    static constexpr int kMaxRetries = 2;
    static constexpr uint64_t kLoadRetryMs = 10'000;
    // Written before state_ becomes Failed (by the loader thread for a load), read after.
    bool can_retry_ = false;        // failed while loading or during playback, not for good
    bool load_failed_ = false;      // failed while loading
    uint64_t failed_at_ = 0;        // GetTickCount64
    int failures_ = 0;              // for the current format
    static constexpr int kGoodPushes = 1000;  // frames without an error after which failures_ is reset
    int good_pushes_ = 0;
    StreamFormat last_core_fmt_;

    // GPU slots: frames needed by pairs that are not yet output plus the newest frame, and the pairs.
    static constexpr int kFrameSlots = kLookahead + 5;
    static constexpr int kPairSlots = kLookahead + 4;
    struct PairInfo {
        int64_t index = -1;
        uint64_t a_seq = 0, b_seq = 0;
        int a = -1, b = -1, slot = -1;
        PairStats st;
        bool cut = false, jump = false;
        bool back = false;            // Decision::back
        bool aligned = false;         // whip pan: both pictures moved towards each other before the network
        double warp_before = 0;       // warped difference without that
        bool repair = false;          // repair of torn objects tried
        bool logged = false;
    };
    uint64_t frame_seq_[kFrameSlots] = {};
    bool frame_valid_[kFrameSlots] = {};
    SoftEdges pair_soft_[kPairSlots] = {};  // All: very fast motion (switch_), Borders: only parts move fast (border_switch_)
    std::vector<PairInfo> pairs_;     // not yet released, in order
    int next_frame_ = 0;
    int last_frame_ = -1;             // slot of the last pushed frame (-1: none since Reset)
    uint64_t last_seq_ = 0;
    int64_t next_pair_ = 0;           // index of the next pair (policy numbering)
    int next_pair_slot_ = 0;
    int64_t slot_pair_[kPairSlots] = {-1, -1, -1, -1};  // pair in each slot, also after Done
    int last_cut_slot_ = -1;          // slot of the last pushed pair if that was a cut
};

}  // namespace filmfi
