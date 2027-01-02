// FilmFI DirectShow filter.
//
// The output frame rate follows the refresh rate of the display (capped at 60 fps).
// Receive() only queues source frames; an output thread places output frames on the grid of the
// output rate and delivers them to the renderer, so the GPU work never blocks the decoder thread.
// Output frames between two source frames are interpolated by the GPU core (phase 4) at the
// mode's fixed strength; cuts and failed pairs show a source frame (ShotPolicy). The output thread
// holds the output frames of a pair until its analysis and decision are done; the held source
// frames live on the GPU, so the decoder's samples are released at once.
// Until the core is ready (first start: engine build), or for formats it cannot handle, the
// nearest source frame is repeated. Media type, colour information and HDR side data pass through.
#pragma once

#include <streams.h>

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <optional>
#include <thread>
#include <vector>

#include "display_rate.h"
#include "filmfi_status.h"
#include "interpolator.h"
#include "native_output.h"
#include "clock_sync.h"
#include "scheduler.h"
#include "build_overlay.h"
#include "side_data.h"
#include "texture_reader.h"

namespace filmfi {

// {B5328C6D-6BEB-4ADC-B878-5D162C8C2675}
DEFINE_GUID(CLSID_FilmFI, 0xb5328c6d, 0x6beb, 0x4adc, 0xb8, 0x78, 0x5d, 0x16, 0x2c, 0x8c, 0x26, 0x75);

constexpr wchar_t kFilterName[] = L"FilmFI";
constexpr size_t kInputQueueSize = 4;    // source frames waiting for the output thread

// Frame layout derived from a media type.
struct FrameFormat {
    GUID subtype{};
    int width = 0;        // allocated width in pixels (row length)
    int height = 0;       // allocated height in pixels
    int stride = 0;       // bytes per luma row
    int bytes_per_px = 1; // 1 for 8-bit, 2 for 10/16-bit
    bool planar_420_vu = false;  // YV12: three planes, V before U
    bool valid = false;
};

FrameFormat ParseFormat(const CMediaType& mt);
bool IsSupportedSubtype(const GUID& subtype);
// Copies a frame plane by plane; strides may differ. If the renderer kept another height or bit
// depth, the frame is cut or surrounded by black, and NV12 <-> P010/P016 is converted.
void CopyFrame(const BYTE* src, const FrameFormat& in, BYTE* dst, const FrameFormat& out);
LONG FrameSize(const FrameFormat& f);  // bytes for all planes at the given stride

// Optional diagnostics, appended to the log file (Settings::LogPath; none if empty). The file is
// started anew (old one kept as .old) once it exceeds 20 MB.
void Log(const char* fmt, ...);
void SetLogPath(const std::wstring& path);

// A source frame held by the filter (one reference on the decoder's sample).
struct SourceFrame {
    IMediaSample* sample = nullptr;
    int64_t start = 0;
    int64_t stop = 0;
    uint64_t seq = 0;
    FrameFormat fmt;
    // The type the decoder last attached to a sample (null: none since the connection). Every frame
    // carries it, so a change is not lost with a frame that a flush or stop discards.
    std::shared_ptr<CMediaType> type;

    SourceFrame() = default;
    SourceFrame(const SourceFrame&) = delete;
    SourceFrame& operator=(const SourceFrame&) = delete;
    SourceFrame(SourceFrame&& o) noexcept { *this = std::move(o); }
    SourceFrame& operator=(SourceFrame&& o) noexcept;
    ~SourceFrame() { Release(); }
    void Release();
};

// A source frame whose sample has been released: the picture is on the GPU (interpolator), the
// filter keeps what the output needs besides the picture.
struct HeldFrame {
    int64_t start = 0;
    int64_t stop = 0;
    uint64_t seq = 0;
    bool preroll = false;
    SideDataSnapshot side;
};

// The output frames of a pair, held until the interpolator has decided on the pair.
struct PendingPair {
    std::shared_ptr<HeldFrame> a, b;  // a is null for the first frame of a sequence
    std::vector<OutputSlot> slots;
    int64_t pair = -1;                // interpolator's pair index, -1 without a
};

struct QueueItem {
    enum class Kind { Frame, NewSegment, EndOfStream } kind = Kind::Frame;
    SourceFrame frame;
    REFERENCE_TIME seg_start = 0, seg_stop = 0;
    double seg_rate = 1.0;
    // NewSegment: the input type and format as of this point of the stream, copied on the
    // streaming thread. The worker must not read the input pin's type: Receive replaces it
    // when the decoder attaches a new one (review 21 Dec 2026, use after free).
    std::shared_ptr<CMediaType> seg_type;
    FrameFormat seg_fmt;
};

class FilmFIFilter : public CTransformFilter, public ISpecifyPropertyPages, public IFilmFIStatus {
public:
    static CUnknown* WINAPI CreateInstance(LPUNKNOWN outer, HRESULT* hr);
    ~FilmFIFilter() override;

    DECLARE_IUNKNOWN
    STDMETHODIMP NonDelegatingQueryInterface(REFIID riid, void** ppv) override;
    // ISpecifyPropertyPages
    STDMETHODIMP GetPages(CAUUID* pages) override;
    // IFilmFIStatus
    STDMETHODIMP GetStatus(FilmFIStatus* status) override;
    STDMETHODIMP ApplySettings() override;

    // CTransformFilter: connection
    CBasePin* GetPin(int n) override;
    HRESULT CheckInputType(const CMediaType* in) override;
    HRESULT CheckTransform(const CMediaType* in, const CMediaType* out) override;
    HRESULT GetMediaType(int position, CMediaType* mt) override;
    HRESULT DecideBufferSize(IMemAllocator* allocator, ALLOCATOR_PROPERTIES* props) override;
    HRESULT SetMediaType(PIN_DIRECTION dir, const CMediaType* mt) override;
    HRESULT CompleteConnect(PIN_DIRECTION dir, IPin* pin) override;
    HRESULT BreakConnect(PIN_DIRECTION dir) override;
    // The decoder gives us its D3D11 device: its samples hold textures (IMediaSampleD3D11).
    HRESULT ActivateNativeInput(ID3D11Device* device, HANDLE mutex);
    bool NativeInputActive() {
        std::lock_guard<std::mutex> lock(decoder_mu_);
        return !decoder_devices_.empty();
    }
    // Output as D3D11 textures for a connection to this renderer; null: not wanted or not possible.
    std::unique_ptr<NativeOutput> MakeNativeOutput(IMemInputPin* renderer);

    // CTransformFilter: streaming
    HRESULT Receive(IMediaSample* sample) override;
    // Around the input pin's Receive: keep the type of a sample refused during a flush or stop
    // (the decoder attaches a type only once).
    void BeforeReceive() { type_read_ = false; }
    void AfterReceive(IMediaSample* sample, HRESULT hr);
    HRESULT Transform(IMediaSample*, IMediaSample*) override { return E_UNEXPECTED; }  // not used
    HRESULT EndOfStream() override;
    HRESULT BeginFlush() override;
    HRESULT EndFlush() override;
    HRESULT NewSegment(REFERENCE_TIME start, REFERENCE_TIME stop, double rate) override;
    HRESULT StartStreaming() override;
    HRESULT StopStreaming() override;
    STDMETHODIMP Stop() override;
    STDMETHODIMP Pause() override;
    STDMETHODIMP Run(REFERENCE_TIME start) override;
    STDMETHODIMP GetState(DWORD timeout_ms, FILTER_STATE* state) override;

private:
    FilmFIFilter(LPUNKNOWN outer, HRESULT* hr);

    // Output rate for the display showing the renderer; pass_through if no conversion is due.
    // in: the input type to read the source rate from (default: the input pin's current type;
    // the worker passes its own copy).
    // refresh: use this refresh rate instead of asking Windows (the rate thread's result).
    Rational ChooseOutputRate(bool* pass_through, const CMediaType* in = nullptr, const Rational* refresh = nullptr);
    // Reads the settings (registry + environment) and opens/closes the log accordingly.
    void ReloadSettings();
    // Where the renderer shows the video. FindRenderTarget asks the renderer (COM), so only the
    // player's threads call it; the filter's own threads use the copy from the last start or
    // flush and plain Win32 calls. Asking from there could hang Stop, which waits for these
    // threads, if the renderer passed the call on to the stopping thread's window.
    struct RenderTarget {
        HWND window = nullptr;  // the player's window that owns the video window
        RECT rect{};            // else: position of the renderer's own window (empty: unknown)
    };
    RenderTarget FindRenderTarget();
    void UpdateRenderTarget();  // FindRenderTarget into target_
    // Refresh rate of the monitor of target_ (no COM).
    Rational TargetRefresh(bool* from_target = nullptr);
    // from_target: false if the monitor is only a guess (foreground window, primary monitor).
    static HMONITOR MonitorOf(const RenderTarget& target, bool* from_target = nullptr);

    bool Enqueue(QueueItem&& item);  // false if flushing or stopping
    void ClearQueue();

    // Output thread
    void WorkerLoop();
    void ProcessFrame(SourceFrame&& frame);
    // After a start the filter holds the first frame and reports the pause as unfinished until the
    // network is loaded, so that the film is interpolated from the start. Only while the clock stands:
    // later, every frame would be late.
    bool LoadingAtStart() const;
    bool WaitForStart();  // false: flush or stop
    std::atomic<double> start_ms_{0};
    static constexpr double kStartWaitMs = 3000;
    void ProcessEndOfStream();
    void ProcessNewSegment(const QueueItem& item);
    void ResetStream();
    // Prepares the interpolator for an input format (output thread idle or the output thread itself).
    void ConfigureInterpolator(const CMediaType& mt, const FrameFormat& f);
    // Delivers one output frame: a copy of src (sample still held, no look-ahead).
    void Deliver(const OutputSlot& slot, const SourceFrame& src);
    // Look-ahead path: outputs the held pairs whose decision is known (all of them if final).
    void EmitPending(bool final);
    double SourceRate();   // measured, or the header's until enough frames are known
    bool FilmFramesFit();  // every film frame lasts a whole number of output frames
    void CheckSourceRate();  // mode off: loads the core if the measured rate turns out not to fit
    // One output frame of a held pair: a source frame from the GPU copy, or (interp_t >= 0) the
    // intermediate frame of `pair` at interp_t; `src` supplies side data and flags.
    // False if nothing was sent (the picture is gone, or stopping).
    // kind: name of the picture for DrawKind.
    bool DeliverHeld(const OutputSlot& slot, const HeldFrame& src, const wchar_t* kind, int64_t pair = -1, double interp_t = -1.0,
                     bool blend = false, double ta = 0.0, double tb = 1.0);  // blend: interp_t is the share of the pair's later frame, no motion; ta, tb: Interpolator::RenderBlend
    // Share of the true speed at which film frames move in very fast motion; 0 with the strength off.
    double FastMotion() const {
        const double s = settings_.blend_motion * ModeStrength(settings_.mode, settings_.custom);
        return s < 1e-3 ? 0.0 : s;  // at strength 0 the film frames stand still
    }
    // One output frame of a pair of very fast motion with Settings::blend_motion > 0, unless it is shown as in other
    // scenes. level: which are made (PickShare); step: output frame in film frames; whole: FilmFramesFit.
    void DeliverMovingBlend(const OutputSlot& slot, const PendingPair& e, const ShareLevel& level, double step, bool whole,
                            const wchar_t* original);
    // The pair after it has no usable motion (cut, flash or jump, veto), at a level other than "all": the earlier film
    // frame moves on as before.
    void DeliverMovingOn(const OutputSlot& slot, const PendingPair& e, const ShareLevel& level, const wchar_t* original, const wchar_t* kind);
    // Output sample for a slot (applies media type changes); null if stopping. dst: its buffer or texture.
    IMediaSample* NewOutput(const OutputSlot& slot, uint64_t src_seq, REFERENCE_TIME start, REFERENCE_TIME stop,
                            FrameTarget* dst);
    // Waits for a free output buffer, but not beyond a flush: a paused renderer (madVR) may hold all of
    // them, also while it is flushed, and EndFlush waits for the output thread.
    HRESULT GetOutputBuffer(IMediaSample** out, REFERENCE_TIME* start, REFERENCE_TIME* stop);
    // Hands a finished output frame to the sending thread (takes over the reference).
    void SendOutput(IMediaSample* out);
    void SendLoop();   // sending thread
    void WaitSent();   // until every finished frame is with the renderer or dropped
    void ClearOutbox();
    // The picture of a decoder's sample; false: it cannot be read.
    bool Picture(const SourceFrame& frame, FrameSource* src);
    // The renderer's buffers can hold the core's frames of this format.
    bool OutputFits(int width, int height, int bytes_per_px) const;
    // Adds a frame to the GPU core and makes it the last held frame; pair index as Interpolator::Push.
    int64_t PushToCore(const SourceFrame& frame);
    bool Aborted() const { return flush_gen_.load() != worker_gen_.load() || delivery_hr_.load() != S_OK; }

    FrameFormat in_fmt_;   // current input format (streaming thread)
    std::shared_ptr<CMediaType> in_type_;    // last type attached by the decoder (streaming thread)
    std::shared_ptr<CMediaType> late_type_;  // type of a refused sample, applied with the next one
    bool type_read_ = false;                 // Receive has read the current sample's type
    FrameFormat out_fmt_;  // current output format (output thread while streaming)
    uint64_t next_seq_ = 0;
    REFERENCE_TIME last_stop_ = 0;  // for frames without timestamps

    // Queue between Receive() and the output thread.
    std::mutex mu_;
    std::condition_variable cv_;
    std::deque<QueueItem> queue_;
    bool stopping_ = false;
    bool flushing_ = false;
    bool worker_done_ = false;             // the output thread has left its loop
    std::atomic<uint64_t> flush_gen_{0};   // incremented by BeginFlush
    std::atomic<uint64_t> worker_gen_{0};  // flush generation the output thread has reset for
    std::atomic<HRESULT> delivery_hr_{S_OK};
    std::thread worker_;

    // Finished frames on their way to the renderer. A thread of its own delivers them: a renderer may
    // hold Receive until the frame is due (MPC Video Renderer), and the analysis of a pair can take longer
    // than an output frame lasts. On one thread the next frame was then late. The number of output
    // buffers limits the queue.
    struct Finished {
        IMediaSample* sample;
        uint64_t gen;  // worker_gen_; frames from before a flush are dropped
        GpuMark done;  // textures: the GPU has finished the picture
    };
    std::mutex send_mu_;
    std::condition_variable send_cv_;
    std::deque<Finished> outbox_;
    bool sending_ = false;       // a frame is in the renderer's Receive
    bool send_stop_ = true;
    HRESULT sent_hr_ = S_FALSE;  // the renderer's answer to the last frame, S_FALSE if it was dropped
    std::thread sender_;

    // Output thread state
    bool start_wait_ = false;  // no frame processed since the start
    Scheduler sched_;
    std::optional<SourceFrame> prev_;
    std::shared_ptr<CMediaType> pending_type_;  // not yet sent to the renderer; survives flush and stop
    uint64_t pending_type_seq_ = 0;
    bool type_attached_ = false;  // the output sample just made carries pending_type_
    std::shared_ptr<CMediaType> seen_type_;     // SourceFrame::type of the last processed frame
    double segment_rate_ = 1.0;
    // Display rate check during playback (review 21 Dec 2026): a thread asks Windows once a
    // second (QueryDisplayConfig can take milliseconds, so not on the output thread) and only if
    // the renderer's window gives the monitor; the worker compares the result after each frame.
    // last_refresh_: refresh rate seen by the last ChooseOutputRate; worker_type_/worker_fmt_:
    // the worker's copy of the input type and format.
    Rational last_refresh_;
    bool refresh_forced_ = false;
    std::shared_ptr<CMediaType> worker_type_;
    FrameFormat worker_fmt_;
    std::atomic<uint64_t> polled_refresh_{0};  // num << 32 | den, 0: none
    std::thread rate_thread_;
    // Ctrl+J in the player switches the display of Settings::show_kind until the setting changes. The key goes
    // on to the player and the renderer. By a hook, because madVR keeps it from everybody else.
    // Ctrl+Shift+Page Up / Page Down / End change the strength and save it at once, also while paused (PressKey). The
    // output thread applies it with the next source frame (ApplyKeys), and for a moment the picture shows it.
    void KeyLoop();
    void PressKey(StrengthKey key);
    void ApplyKeys(uint64_t seq);
    std::mutex keys_mu_;
    // Under keys_mu_: the strength as loaded or set by the keys, and whether a key was pressed that is not yet applied.
    Mode key_mode_ = Mode::Off;
    double key_custom_ = 0;
    bool key_pressed_ = false;
    bool keys_used_ = false;         // the core stays loaded in mode off from then on, to switch on again at once
    static constexpr uint64_t kStrengthShownMs = 2'000;
    uint64_t strength_until_ = 0;  // GetTickCount64
    std::wstring StrengthText() const;
    // What is drawn into the output frames, read once per frame.
    enum class Osd { None, Strength, All };
    Osd OsdNow() const { return show_kind_ ? Osd::All : GetTickCount64() < strength_until_ ? Osd::Strength : Osd::None; }
    std::thread key_thread_;
    std::atomic<bool> key_stop_{false};
    std::atomic<bool> show_kind_{false};
    bool show_kind_set_ = false;  // Settings::show_kind when it was last loaded
    std::mutex rate_mu_;
    RenderTarget target_;  // under rate_mu_
    std::condition_variable rate_cv_;
    bool rate_stop_ = false;
    // Display's measured rate (clock_sync.h): the rate thread takes the samples, the worker applies them.
    DisplayClock display_clock_;
    Microsoft::WRL::ComPtr<IReferenceClock> clock_;  // the graph's clock at the last start
    std::atomic<bool> clock_sync_{false};            // Settings::clock_sync
    std::atomic<bool> running_{false};
    std::atomic<REFERENCE_TIME> run_start_{0};       // the clock's time at stream time 0
    double source_fps_ = 0;       // from the input type, 0: unknown
    double clock_correction_ = 0; // 0: none or unknown
    double clock_phase_ = -1;     // where between two refreshes the output frames are due, -1: not measured
    double clock_logged_ms_ = 0;
    void ApplyClock();
    void RateLoop();
    void StopRateThread();
    void CheckDisplayRate();
    Settings settings_;
    std::atomic<REFERENCE_TIME> seg_start_{0};       // start of the current segment (media time)
    std::atomic<REFERENCE_TIME> last_out_start_{0};  // stream time of the last output frame
    std::vector<OutputSlot> slots_;
    FrameRateMeter source_rate_;     // output thread (else only while it is idle)
    bool fit_released_ = false;      // mode off: no core because the film frames fit
    std::atomic<uint64_t> delivered_{0};  // sending thread
    uint64_t interpolated_ = 0;
    uint64_t blended_ = 0;     // output frames blended from two film frames (very fast motion)
    uint64_t held_back_ = 0;   // output frames between source frames shown as a source frame (mode, cuts)
    Interpolator interp_;
    // D3D11 devices of the decoder and the mutexes (our handles) that guard their contexts, newest last.
    struct DecoderDevice {
        Microsoft::WRL::ComPtr<ID3D11Device> device;
        HANDLE mutex = nullptr;
    };
    std::mutex decoder_mu_;
    std::vector<DecoderDevice> decoder_devices_;
    void ForgetDecoderDevices();
    TextureReader reader_;           // output thread
    int input_kind_ = -1;            // last frame from memory (0) or a texture (1), for the log
    bool OverlayDue() const;
    void DrawOverlay(BYTE* frame);
    // show_kind_: what the output frame shows, at the right. seq: source frame; offset: how far
    // the picture is from it towards the next one (negative: it is the source frame itself).
    // With Settings::keep_grain a line tells what becomes of the film grain (grain_), one more what the display clock
    // does (ApplyClock), and a graph how far the picture is ahead of the sound.
    // Into the memory; for a texture as part of the next picture written to it (with_next), or at once
    // (throws TextureError).
    // osd: with Osd::Strength only that line.
    void DrawKind(Osd osd, const FrameTarget& dst, const OutputSlot& slot, const wchar_t* kind, uint64_t seq, double offset, bool with_next = false);
    KindOverlay kind_overlay_;
    double side_bars_ = 0;           // Interpolator::SideBars, as used for the place of kind_overlay_
    Interpolator::Grain grain_ = Interpolator::Grain::Unknown;  // in the last frame made; source frames leave it
    double camera_used_ = 0;  // likewise: share of the picture that follows the camera motion
    double repaired_ = -1;  // of this pair, see Interpolator::RepairUse
    // The last minutes of OutputSlot::film_offset, for the graph.
    struct FilmOffset {
        int64_t time;
        double offset;
        bool moving;  // on the way to the next grid with the film frames
    };
    std::deque<FilmOffset> film_offsets_;
    void AddFilmOffset(const OutputSlot& slot);
    void TrackFilmOffset(const OutputSlot& slot);  // every output frame, also while nothing is shown
    int FilmOffsetGraph(OverlayGraph* graph) const;  // returns the time it covers in minutes
    // What the output frames show, as letters: O film frame, I new picture, B blend; in rounds after which the output frames
    // stand at the same places between the film frames again (24 -> 60: 5), or the shares where a round is long or endless.
    void TrackCadence(const OutputSlot& slot, wchar_t kind);
    std::wstring CadenceText() const;
    std::wstring cadence_, cadence_shown_;  // being collected; the last whole one
    size_t cadence_round_ = 0;              // output frames per round, 0: none
    bool cadence_on_film_ = false;          // cadence_ begins on a film frame's time
    // Time the output thread works on one film frame (upload, analysis and its output frames, not the waiting for free
    // buffers): mean of about the last second, -1: not measured yet. Over 1 / film rate the picture stutters.
    void TrackLoad();
    std::wstring LoadText();
    std::wstring RateText();  // rates and network
    void WaitRest();
    GpuMark last_done_;  // of the last frame handed to the sending thread
    double load_ms_ = -1, load_from_ = 0;
    int load_frames_ = 0;
    uint64_t shown_seq_ = UINT64_MAX;  // source frame shown last, UINT64_MAX: none or a new picture
    BuildOverlay overlay_;           // engine build progress or error message drawn into the frames
    std::wstring notice_;            // the interpolator's error message
    uint64_t notice_id_ = 0;
    static constexpr uint64_t kNoticeMs = 15'000;
    uint64_t notice_until_ = 0;      // GetTickCount64
    Transfer transfer_ = Transfer::SDR;
    std::deque<PendingPair> pending_;
    bool after_cut_ = false;          // the last output pair was a cut
    // Last interpolated pair of the shot, whose motion goes on over pairs without usable motion (-1: none), its
    // strength, and the same pair of the shot before the last cut, in case that was a flash.
    int64_t motion_pair_ = -1, motion_before_cut_ = -1;
    double motion_strength_ = 0;
    int64_t back_pair_ = -1;      // the last output pair if it was interpolated: Spacing::Half and Swing may still show a place in it
    bool motion_shared_ = false;  // motion_pair_ was very fast motion with only some output frames made (Settings::blend_shares)
    std::shared_ptr<HeldFrame> last_held_;

    // Time spent per step on the output thread (logged at stop).
    struct StepTime {
        double ms = 0;
        uint64_t n = 0;
        void Add(double v) { ms += v; ++n; }
        double avg() const { return n ? ms / n : 0; }
    };
    StepTime t_push_, t_render_, t_copy_, t_source_;  // with textures, rendering only hands the work to the GPU
    StepTime t_rest_;  // the rest of this work, where the output thread has nothing else to do (WaitRest)
    StepTime t_receive_;  // sending thread

    // Snapshot for IFilmFIStatus (property page), written by the streaming and output threads.
    void PublishStatus();
    std::mutex status_mu_;
    FilmFIStatus status_;
};

}  // namespace filmfi
