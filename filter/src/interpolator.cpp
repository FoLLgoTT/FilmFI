#include "interpolator.h"

#include <cstring>

#include "filmfi_filter.h"  // Log; includes windows.h via the BaseClasses

#include <cuda_runtime_api.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <mutex>
#include <stdexcept>

#include "film_core.h"
#include "gpu_check.h"

namespace fs = std::filesystem;

namespace filmfi {

namespace {
// The look-ahead slots are all taken: frames were pushed while nothing was output (the renderer
// refused a frame, the graph is stopping). Not a GPU error: the history is dropped and the frame
// goes the direct way; before 21 Dec 2026 it counted as a runtime failure, and after three of them
// interpolation stayed off for the format.
struct LookaheadFull : std::runtime_error {
    using std::runtime_error::runtime_error;
};
}  // namespace

const char* MatrixName(Matrix m) {
    return m == Matrix::BT2020 ? "BT.2020" : m == Matrix::BT709 ? "BT.709" : "BT.601";
}

namespace {

fs::path ModuleDir() {
    HMODULE h = nullptr;
    GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                       reinterpret_cast<LPCWSTR>(&ModuleDir), &h);
    wchar_t path[MAX_PATH];
    const DWORD n = GetModuleFileNameW(h, path, MAX_PATH);
    return n ? fs::path(path).parent_path() : fs::path();
}

// fs::exists without exceptions: it throws e.g. if a network share has just failed, and no caller
// on the output thread could catch that.
bool Exists(const fs::path& p) {
    std::error_code ec;
    return fs::exists(p, ec);
}

fs::path EnvPath(const wchar_t* name) {
    wchar_t buf[MAX_PATH];
    const DWORD n = GetEnvironmentVariableW(name, buf, MAX_PATH);
    return n && n < MAX_PATH ? fs::path(buf) : fs::path();
}

// TensorRT DLLs: next to filmfi.ax (installation), else the SDK used for the build (development).
fs::path TensorRtDir() {
    if (fs::path p = EnvPath(L"FILMFI_TENSORRT"); !p.empty()) return p;
    if (fs::path p = ModuleDir(); Exists(p / "tensorrt_rtx_1_8.dll")) return p;
#ifdef FILMFI_TENSORRT_DEV_DIR  // not in release builds
    if (fs::path p = FILMFI_TENSORRT_DEV_DIR; Exists(p / "tensorrt_rtx_1_8.dll")) return p;
#endif
    return ModuleDir();
}

fs::path ModelDir() {
    if (fs::path p = EnvPath(L"FILMFI_MODELS"); !p.empty()) return p;
    if (fs::path p = ModuleDir() / "models"; Exists(p)) return p;
#ifdef FILMFI_MODELS_DEV_DIR
    if (fs::path p = FILMFI_MODELS_DEV_DIR; Exists(p)) return p;
#endif
    return ModuleDir() / "models";
}

fs::path EngineDir() {
    if (fs::path p = EnvPath(L"FILMFI_ENGINES"); !p.empty()) return p;
    return EnvPath(L"LOCALAPPDATA") / "FilmFI" / "engines";
}

// Result of LoadTensorRt; notice: reason for the user if a DLL is missing.
struct TensorRtFiles {
    std::mutex mu;
    int result = -1;
    std::string error, notice;
};
TensorRtFiles& TrtFiles() {
    static TensorRtFiles f;
    return f;
}

// Path as the user writes it.
std::string ShownPath(fs::path p) { return PathToUtf8(p.make_preferred()); }

// The filter links TensorRT with delay loading, so a missing TensorRT never stops filmfi.ax from
// loading. The DLLs are loaded here by full path; the delay-load helper then finds them by name.
bool LoadTensorRt(std::string* err) {
    auto& [mu, result, error, notice] = TrtFiles();
    std::lock_guard<std::mutex> lock(mu);
    if (result < 0) {
        const fs::path dir = TensorRtDir();
        result = 1;
        for (const char* name : {"tensorrt_rtx_1_8.dll", "tensorrt_onnxparser_rtx_1_8.dll"}) {
            if (!LoadLibraryExW((dir / name).c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH)) {
                const DWORD code = GetLastError();
                error = "cannot load " + PathToUtf8(dir / name) + " (error " + std::to_string(code) + ")";
                notice = std::string(name) +
                         (Exists(dir / name) ? " cannot be loaded (error " + std::to_string(code) + ")" : std::string(" is missing")) +
                         "\nFolder: " + ShownPath(dir);
                result = 0;
                break;
            }
        }
        if (result) {
            int dev = 0;
            cudaDeviceProp p{};
            if (cudaGetDevice(&dev) != cudaSuccess || cudaGetDeviceProperties(&p, dev) != cudaSuccess) {
                error = "no CUDA device";
                result = 0;
            }
        }
        Log("TensorRT from %s: %s", PathToUtf8(dir).c_str(), result ? "loaded" : error.c_str());
    }
    if (!result && err) *err = error;
    return result == 1;
}

// A reason in one line, for the log and the property page.
std::string OneLine(std::string s) {
    if (const size_t p = s.find('\n'); p != std::string::npos) s.replace(p, 1, ". ");
    return s;
}

std::string ModelsMissing() { return "ifrnetl_enc.onnx or ifrnetl_flow.onnx is missing\nFolder: " + ShownPath(ModelDir()); }

// Reason of an error while loading that another attempt cannot help, empty for the others.
std::string FinalReason(const std::exception& e) {
    const auto* core = dynamic_cast<const CoreError*>(&e);
    const ErrorKind kind = core ? core->kind : ErrorKind::Other;
    if (kind == ErrorKind::Storage) return "the engine folder is full or not writable\nFolder: " + ShownPath(EngineDir());
    TensorRtFiles& f = TrtFiles();
    std::lock_guard<std::mutex> lock(f.mu);
    return f.notice;
}

}  // namespace

bool StreamFormat::SameCore(const StreamFormat& o) const {
    return width == o.width && height == o.height && nv12 == o.nv12 && dual == o.dual &&
           FrameNetworkRes(width, height, network_res, double_fhd) ==
               FrameNetworkRes(o.width, o.height, o.network_res, o.double_fhd);
}

// Encoder and flow model files exist.
static bool HaveModels(const std::string& enc, const std::string& flow) {
    return Exists(PathFromUtf8(enc)) && Exists(PathFromUtf8(flow));
}

CoreConfig Interpolator::MakeConfig(const StreamFormat& f, std::string* size, std::string* second_size) {
    const double res = FrameNetworkRes(f.width, f.height, f.network_res, f.double_fhd);
    const auto sized = [&](double r) {
        const NetSize s = EngineSize(f.width, f.height, r);
        return std::to_string(s.w) + "x" + std::to_string(s.h);
    };
    *size = sized(res);
    const fs::path models = ModelDir();
    CoreConfig cfg;
    cfg.width = f.width;
    cfg.height = f.height;
    cfg.res = res;
    cfg.nv12 = f.nv12;
    cfg.matrix = f.matrix;
    cfg.enc_onnx = PathToUtf8(models / "ifrnetl_enc.onnx");  // IFRNet-L, export_onnx.py
    cfg.flow_onnx = PathToUtf8(models / "ifrnetl_flow.onnx");
    cfg.engine_dir = PathToUtf8(EngineDir());
    cfg.slots = kFrameSlots;
    cfg.pairs = kPairSlots;
    // Second network set; only below the set resolution.
    if (f.dual) {
        const double second = NetworkWidthRes(f.width, f.height, kSecondNetworkRes);
        if (second < res) {
            cfg.second_res = second;
            if (second_size) *second_size = sized(second);
        }
    }
    return cfg;
}

// ---- Building the engines ahead of playback (property page) ----

namespace {

struct PrebuildShared {
    std::mutex mu;
    Interpolator::PrebuildStatus st;
    std::vector<StreamFormat> todo;
};
PrebuildShared& Prebuild() {
    static PrebuildShared s;
    return s;
}

// The thread holds a reference on filmfi.ax, so that the player cannot unload it while building.
DWORD WINAPI PrebuildThread(void*) {
    PrebuildShared& ps = Prebuild();
    std::vector<StreamFormat> todo;
    {
        std::lock_guard<std::mutex> lock(ps.mu);
        todo = ps.todo;
    }
    std::string err = OneLine(GpuProblem());
    if (!err.empty() || !LoadTensorRt(&err)) {
        std::lock_guard<std::mutex> lock(ps.mu);
        ps.st.error = err;
        todo.clear();
    }
    for (size_t i = 0; i < todo.size(); ++i) {
        std::string size;
        CoreConfig cfg = Interpolator::MakeConfig(todo[i], &size);
        const std::string name = "IFRNet-L " + size +
                                 (cfg.second_res > 0 ? " + dual network" : "");
        {
            std::lock_guard<std::mutex> lock(ps.mu);
            ps.st.current = name;
            ps.st.progress = 0;
        }
        try {
            cfg.build.progress = [&ps](double f) {
                std::lock_guard<std::mutex> lock(ps.mu);
                ps.st.progress = f;
            };
            Log("engine prebuild: %s (%dx%d)", name.c_str(), todo[i].width, todo[i].height);
            FilmCore core;  // loads the engines, building those that are missing
            core.Init(cfg, [](const std::string& m) { Log("%s", m.c_str()); });
        } catch (const std::exception& e) {
            Log("engine prebuild: %s failed: %s", name.c_str(), e.what());
            std::lock_guard<std::mutex> lock(ps.mu);
            const std::string reason = OneLine(HaveModels(cfg.enc_onnx, cfg.flow_onnx) ? FinalReason(e) : ModelsMissing());
            ps.st.error = reason.empty() ? name + ": " + e.what() : reason;
        }
        std::lock_guard<std::mutex> lock(ps.mu);
        ps.st.done = static_cast<int>(i) + 1;
    }
    {
        std::lock_guard<std::mutex> lock(ps.mu);
        ps.st.running = false;
        ps.st.current.clear();
        ps.st.progress = -1;
    }
    Log("engine prebuild finished");
    HMODULE self = nullptr;
    GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                       reinterpret_cast<LPCWSTR>(&PrebuildThread), &self);
    FreeLibraryAndExitThread(self, 0);
}

}  // namespace

bool Interpolator::StartPrebuild(double network_res, bool double_fhd, bool dual, int extra_width, int extra_height) {
    PrebuildShared& ps = Prebuild();
    std::lock_guard<std::mutex> lock(ps.mu);
    if (ps.st.running) return false;
    // UHD and FHD (16:9, which serves all wider pictures too) and the playing video's; one entry per engine size.
    std::vector<std::pair<int, int>> sizes = {{3840, 2160}, {1920, 1080}};
    if (extra_width > 0 && extra_height > 0) sizes.insert(sizes.begin(), {extra_width & ~1, extra_height & ~1});
    std::vector<StreamFormat> todo;
    std::vector<std::string> seen;
    for (const auto& [w, h] : sizes) {
        StreamFormat f;
        f.width = w;
        f.height = h;
        f.network_res = network_res;
        f.double_fhd = double_fhd;
        f.dual = dual;
        std::string size;
        std::string second_size;
        MakeConfig(f, &size, &second_size);
        size += "|" + second_size;
        if (std::find(seen.begin(), seen.end(), size) != seen.end()) continue;
        seen.push_back(size);
        todo.push_back(f);
    }
    HMODULE self = nullptr;
    if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, reinterpret_cast<LPCWSTR>(&PrebuildThread), &self))
        return false;
    ps.todo = todo;
    ps.st = PrebuildStatus();
    ps.st.running = true;
    ps.st.total = static_cast<int>(todo.size());
    HANDLE t = CreateThread(nullptr, 0, PrebuildThread, nullptr, 0, nullptr);
    if (!t) {
        ps.st.running = false;
        FreeLibrary(self);
        return false;
    }
    CloseHandle(t);
    return true;
}

Interpolator::PrebuildStatus Interpolator::PrebuildState() {
    PrebuildShared& ps = Prebuild();
    std::lock_guard<std::mutex> lock(ps.mu);
    return ps.st;
}

Interpolator::Interpolator() = default;

Interpolator::~Interpolator() { Shutdown(); }

void Interpolator::Release() {
    if (state_.load() != State::Idle) Log("interpolation: core released");
    Shutdown();
    fmt_ = StreamFormat();
}

void Interpolator::Shutdown() {
    cancel_ = true;
    if (loader_.joinable()) loader_.join();
    cancel_ = false;
    core_.reset();
    state_ = State::Idle;
    Reset();
}

void Interpolator::Fail(const char* what, const std::exception& e) {
    const auto* core = dynamic_cast<const CoreError*>(&e);
    const ErrorKind kind = core ? core->kind : ErrorKind::Other;
    const bool loading = std::strcmp(what, "engine") == 0;
    if (cancel_) return Fail(what, e.what());
    if (loading)
        if (const std::string reason = FinalReason(e); !reason.empty()) return Fail(what, e.what(), reason);
    // Tried again: a failed load after some seconds, an error during playback at the next seek.
    const bool last = failures_ + 1 > kMaxRetries;
    std::string text;
    if (loading) {
        if (last)
            text = kind == ErrorKind::Memory
                       ? "not enough free video memory\nClose other programs or choose a smaller network"
                       : "the motion network could not be loaded\nThe FilmFI settings show the error";
    } else {
        text = std::string(kind == ErrorKind::Memory ? "not enough free video memory" : "GPU error") +
               (last ? "\nOpen the video again to retry" : "\nJump to another position to retry");
    }
    Fail(what, e.what(), text, true);
}

std::string Interpolator::Notice() const {
    std::lock_guard<std::mutex> lock(err_mu_);
    // Mode off needs the core as well: it finds the cuts for the even blending of the film frames.
    const char* begin = mode_ == Mode::Off ? (stopped_ ? "FilmFI: blending of the film frames stopped, " : "FilmFI: the film frames cannot be blended, ")
                                           : (stopped_ ? "FilmFI: interpolation stopped, " : "FilmFI: no interpolation, ");
    return begin + notice_;
}

void Interpolator::Fail(const char* what, const std::string& msg, const std::string& reason, bool retry) {
    Log("interpolation off: %s: %s", what, msg.c_str());
    load_failed_ = std::strcmp(what, "engine") == 0;
    if (retry) {
        can_retry_ = true;
        ++failures_;
        failed_at_ = GetTickCount64();
        good_pushes_ = 0;
    }
    {
        std::lock_guard<std::mutex> lock(err_mu_);
        // For the property page: the reason as in the picture; where that is only general (retry), the
        // technical message follows. The log always has the latter.
        const std::string general = reason.empty() ? what : reason.substr(0, reason.find('\n'));
        last_error_ = reason.empty() || retry ? general + ": " + msg : OneLine(reason);
        notice_ = reason;
        stopped_ = retry && !load_failed_;
        notice_id_ = reason.empty() ? 0 : ++notice_count_;
    }
    state_ = State::Failed;
}

std::string Interpolator::last_error() const {
    std::lock_guard<std::mutex> lock(err_mu_);
    return last_error_;
}

std::string Interpolator::PolicyNote() const {
    char buf[64] = " (film frames, evenly blended)";
    if (mode_ != Mode::Off)
        sprintf_s(buf, " (strength %.2f%s)", ModeStrength(mode_, custom_), fast_blend_ ? ", blend on very fast motion" : "");
    return buf;
}

bool Interpolator::LoadRetryDue() const {
    return state_.load() == State::Failed && can_retry_ && load_failed_ && failures_ <= kMaxRetries &&
           GetTickCount64() - failed_at_ >= kLoadRetryMs;
}

void Interpolator::SetStrength(Mode mode, double custom) {
    mode_ = mode;
    custom_ = custom;
    policy_.SetStrength(mode, custom);
    Log("interpolation: mode %s%s", ModeName(mode_), PolicyNote().c_str());
}

bool Interpolator::Configure(const StreamFormat& f, const Settings& s) {
    log_pairs_ = s.log_pairs;
    camera_ = s.camera;
    if (soft_edges_ != s.soft_edges) Log("interpolation: soft edges on fast motion %s", s.soft_edges ? "on" : "off");
    soft_edges_ = s.soft_edges;
    if (keep_grain_ != s.keep_grain) Log("interpolation: film grain %s", s.keep_grain ? "kept in place" : "moves with the picture");
    keep_grain_ = s.keep_grain;
    if (repair_ != s.repair) Log("interpolation: dual network %s", s.repair ? "on" : "off");
    repair_ = s.repair;
    {
        wchar_t buf[32];
        fail_after_ = GetEnvironmentVariableW(L"FILMFI_TEST_FAIL_AFTER", buf, 32) ? _wtol(buf) : 0;
        pushes_ = 0;
    }
    // After an error the core is set up again at the next stream start or seek (after a failed
    // load also during playback, see LoadRetryDue), at most kMaxRetries times per format (a broken
    // CUDA context fails every time).
    // A failed load waits kLoadRetryMs in any case: the causes (video memory) take time to pass, and
    // one seek alone calls Configure twice.
    if (state_.load() == State::Failed && can_retry_ && f.SameCore(fmt_) && failures_ <= kMaxRetries &&
        (!load_failed_ || LoadRetryDue())) {
        Log("interpolation: restarting the core after an error (%d of %d)", failures_, kMaxRetries);
        Shutdown();
        fmt_ = StreamFormat();  // forces the full set-up below
    }
    if (state_.load() != State::Idle && f.SameCore(fmt_)) {
        if (f.matrix != fmt_.matrix) Log("interpolation: matrix %s", MatrixName(f.matrix));
        fmt_.matrix = f.matrix;
        matrix_ = static_cast<int>(f.matrix);
        if ((s.mode != mode_ || s.custom != custom_ || s.fast_blend != fast_blend_) && pairs_.empty()) {
            mode_ = s.mode;
            custom_ = s.custom;
            fast_blend_ = s.fast_blend;
            policy_ = ShotPolicy(mode_, custom_, kLookahead, fast_blend_);
            Log("interpolation: mode %s%s", ModeName(mode_), PolicyNote().c_str());
        }
        return state_.load() != State::Failed;
    }
    Shutdown();
    if (!f.SameCore(last_core_fmt_)) failures_ = 0;
    last_core_fmt_ = f;
    can_retry_ = false;
    load_failed_ = false;
    {
        std::lock_guard<std::mutex> lock(err_mu_);
        last_error_.clear();
    }
    fmt_ = f;
    matrix_ = static_cast<int>(f.matrix);
    if (f.width <= 0 || f.height <= 0 || f.width % 2 || f.height % 2) {
        Fail("configure", "unsupported frame size");
        return false;
    }
    std::string size;
    std::string second_size;
    CoreConfig cfg = MakeConfig(f, &size, &second_size);
    const double res = cfg.res;
    const int nw = NetworkSize(f.width, res), nh = NetworkSize(f.height, res);
    net_w_ = nw;
    net_h_ = nh;
    repair_off_ = false;
    const fs::path models = ModelDir();
    const std::string prefix = "IFRNet-L";
    cfg.build.cancel = &cancel_;
    build_progress_ = -1.0;
    cfg.build.progress = [this](double f) { build_progress_ = f; };
    mode_ = s.mode;
    custom_ = s.custom;
    fast_blend_ = s.fast_blend;
    policy_ = ShotPolicy(mode_, custom_, kLookahead, fast_blend_);
    Log("interpolation: %dx%d %s %s, mode %s%s, network %s %.5g = %dx%d (%s), models %s", f.width, f.height,
        f.nv12 ? "NV12" : "P010", MatrixName(f.matrix), ModeName(mode_), PolicyNote().c_str(),
        prefix.c_str(), res, nw, nh, size.c_str(),
        PathToUtf8(models).c_str());
    if (cfg.second_res > 0)
        Log("interpolation: second network %.4g (%s)", cfg.second_res, second_size.c_str());
    else if (f.dual)
        Log("interpolation: no second network (the set resolution is not above it)");
    if (!HaveModels(cfg.enc_onnx, cfg.flow_onnx)) {
        Fail("configure", prefix + " model files not found in " + PathToUtf8(models),
             ModelsMissing());
        return false;
    }
    state_ = State::Loading;
    loader_ = std::thread([this, cfg] {
        try {
            if (!GpuProblem().empty()) {
                Fail("GPU", OneLine(GpuProblem()), GpuProblem());
                return;
            }
            std::string err;
            if (!LoadTensorRt(&err)) throw CoreError(err);
            // Tests: FILMFI_TEST_FAIL_LOAD=n makes the first n loads fail like too little video memory.
            static int loads = 0;
            wchar_t buf[32];
            if (GetEnvironmentVariableW(L"FILMFI_TEST_FAIL_LOAD", buf, 32) && ++loads <= _wtol(buf))
                throw CoreError(ErrorKind::Memory, "test failure (FILMFI_TEST_FAIL_LOAD)");
            const auto t0 = GetTickCount64();
            auto core = std::make_unique<FilmCore>();
            core->Init(cfg, [](const std::string& m) { Log("%s", m.c_str()); });
            core->test_fail_grain = GetEnvironmentVariableW(L"FILMFI_TEST_FAIL_GRAIN", buf, 32) != 0;
            core->test_fail_repair = GetEnvironmentVariableW(L"FILMFI_TEST_FAIL_REPAIR", buf, 32) != 0;
            core_matrix_ = cfg.matrix;
            core_ = std::move(core);
            Log("interpolation ready after %.1f s", (GetTickCount64() - t0) / 1000.0);
            state_ = State::Ready;
        } catch (const std::exception& e) {
            Fail("engine", e);
        }
    });
    return true;
}

bool Interpolator::WaitReady(unsigned timeout_ms) {
    const auto end = GetTickCount64() + timeout_ms;
    while (state_.load() == State::Loading && GetTickCount64() < end) Sleep(10);
    return Ready();
}

void Interpolator::Reset() {
    for (bool& v : frame_valid_) v = false;
    pairs_.clear();
    last_frame_ = -1;
    for (int64_t& p : slot_pair_) p = -1;
    last_cut_slot_ = -1;
    last_seq_ = 0;
    next_pair_ = 0;
    final_ = false;
    policy_.Reset();
    cuts_.Reset();
    pan_ = false;
    align_wait_ = 0;
    switch_.Reset();
    border_switch_.Reset();
}

Interpolator::Uploaded Interpolator::UploadFrame(const FrameSource& frame) {
    if (const Matrix m = static_cast<Matrix>(matrix_.load()); m != core_matrix_) {
        core_->SetMatrix(m);
        core_matrix_ = m;
    }
    // Frame slot: must not hold the last frame or a frame of a pair that is not yet output.
    if (fail_after_ > 0 && ++pushes_ >= fail_after_) throw CoreError("test failure (FILMFI_TEST_FAIL_AFTER)");
    const int slot = next_frame_;
    bool busy = slot == last_frame_;
    for (const PairInfo& p : pairs_) busy |= p.a == slot || p.b == slot;
    if (busy) throw LookaheadFull("look-ahead buffer full (frames)");
    int ps = -1;
    if (last_frame_ >= 0) {
        ps = next_pair_slot_;
        for (const PairInfo& p : pairs_)
            if (p.slot == ps) throw LookaheadFull("look-ahead buffer full (pairs)");
        slot_pair_[ps] = -1;
    }
    next_frame_ = (next_frame_ + 1) % kFrameSlots;
    frame_valid_[slot] = false;
    try {
        Upload(slot, frame);
        core_->Prepare(slot);
        if (ps >= 0) {
            next_pair_slot_ = (next_pair_slot_ + 1) % kPairSlots;
            pan_found_ = {};
            if (pan_ && mode_ != Mode::Off) pan_found_ = core_->FindPan(last_frame_, slot);
            if (pan_ && mode_ != Mode::Off && pan_found_.pan < kPan) {
                pan_found_ = core_->FindPan(last_frame_, slot, kPanOverlap, kPanLead);
                if (std::hypot(pan_found_.pan_x - pan_x_, pan_found_.pan_y - pan_y_) > kPanNear) pan_found_ = {};
            }
            if (pan_found_.pan < kPan || !core_->Align(last_frame_, slot, ps, pan_found_.pan_x, pan_found_.pan_y)) pan_found_ = {};
            // As fast as the pair before, probably.
            const bool fast = switch_.fast() || border_switch_.fast();
            const bool plain = pan_found_.pan < 0;
            if (plain && repair_ && fast && core_->has_second() && mode_ != Mode::Off) core_->StartRepair(last_frame_, slot, ps);
            if (plain) core_->Analyze(last_frame_, slot, ps);
        }
        core_->WaitUpload(slot);  // the decoder gets its buffer back after this
    } catch (...) {
        core_->Drain();
        throw;
    }
    return {slot, ps};
}

int64_t Interpolator::Push(uint64_t seq, const FrameSource& frame, int width, int height) {
    made_ = {};
    if (!Ready()) return -2;
    if (width != fmt_.width || height != fmt_.height || frame.stride < width * (fmt_.nv12 ? 1 : 2)) {
        Reset();
        return -2;
    }
    try {
        const Uploaded st = UploadFrame(frame);
        const int slot = st.slot;
        frame_seq_[slot] = seq;
        frame_valid_[slot] = true;

        int64_t index = -1;
        if (st.pair_slot >= 0) {
            const int ps = st.pair_slot;
            PairInfo p;
            p.index = index = next_pair_++;
            p.a_seq = last_seq_;
            p.b_seq = seq;
            p.a = last_frame_;
            p.b = slot;
            p.slot = ps;
            p.st = core_->Stats(ps);
            p.aligned = pan_found_.pan >= 0;
            const auto plain_analysis = [&] {
                core_->Analyze(p.a, p.b, ps);
                p.st = core_->Stats(ps);
                p.aligned = false;
            };
            // Nothing in the picture is torn by the alignment (structure -1: nearly all is flat).
            const auto whole = [&](const PairStats& st, double shift_x, double shift_y) {
                const bool far_shift = std::hypot(shift_x, shift_y) >= kAlignFar;
                if (log_pairs_) Log("interpolation: whip pan aligned: structure %.3f held %.5f shift %.3f", st.structure, st.held, std::hypot(shift_x, shift_y));
                return st.held < kAlignHeld &&
                       (st.structure < 0 || st.structure >= (far_shift ? kAlignStructureFar : kAlignStructure));
            };
            if (align_wait_ > 0) --align_wait_;
            if (p.aligned && !whole(p.st, pan_found_.pan_x, pan_found_.pan_y)) {
                plain_analysis();
                align_wait_ = kAlignWait;
            }
            if (p.aligned) {
                // The cut rule knows pairs without the alignment: as the last one, or the next plain pair would stand out.
                PairStats seen = plain_;
                seen.raw_err = p.st.raw_err;
                seen.hist_corr = p.st.hist_corr;
                seen.warp_err = seen.warp_ratio * seen.raw_err;
                p.st.pan = seen.pan = pan_found_.pan;
                p.st.pan_x = pan_found_.pan_x, p.st.pan_y = pan_found_.pan_y;
                p.cut = cuts_.Push(seen);
            } else {
                p.cut = cuts_.Push(p.st, [&] {
                    double x = 0, y = 0;
                    const double share = core_->Followed(p.a, p.b, &x, &y);
                    if (log_pairs_) Log("interpolation: pair %lld would be a cut or jump, followed %.5f shift %.4f,%.4f", static_cast<long long>(p.index), share, x, y);
                    return share;
                });
                p.st.followed = cuts_.followed();
            }
            p.jump = cuts_.jump();
            slot_pair_[ps] = p.index;
            // A flash that was taken for a cut: this pair is no usable one either, and the picture from before
            // the flash is back.
            if (last_cut_slot_ >= 0 && (p.cut || p.jump || p.st.warp_ratio > kVetoRatio))
                p.back = core_->AnchorAcross(last_cut_slot_, ps) >= kJumpAnchor;
            if (p.back && p.cut) {
                p.cut = false;
                p.jump = true;
            }
            last_cut_slot_ = p.cut ? ps : -1;
            // A whip pan is beyond the network's reach, unless both pictures are moved towards each other first.
            if (!p.aligned && !p.cut && !p.jump && p.st.pan >= kPan && mode_ != Mode::Off &&
                (align_wait_ == 0 || std::hypot(p.st.pan_x, p.st.pan_y) >= kAlignFar)) {
                p.aligned = core_->Align(p.a, p.b, ps, p.st.pan_x, p.st.pan_y);
                if (p.aligned) {
                    const PairStats before = p.st;
                    p.st = core_->Stats(ps);
                    if (p.st.warp_err > kAlignGain * before.warp_err || !whole(p.st, before.pan_x, before.pan_y)) {
                        plain_analysis();
                        align_wait_ = kAlignWait;
                    } else {
                        p.st.pan = before.pan, p.st.pan_x = before.pan_x, p.st.pan_y = before.pan_y;
                        p.warp_before = before.warp_err;
                        plain_ = before;
                    }
                } else if (!align_off_) {
                    Log("interpolation: whip pans not aligned: %s", core_->AlignError().c_str());
                    align_off_ = true;
                }
            }
            if (p.cut) align_wait_ = 0;
            pan_ = p.aligned;
            pan_x_ = p.st.pan_x, pan_y_ = p.st.pan_y;
            bool very_fast = switch_.fast(), borders = border_switch_.fast();
            if (!p.jump) {
                borders |= border_switch_.Starts(p.st, p.cut);
                border_switch_.Push(p.st, p.cut);
                very_fast |= switch_.Starts(p.st, p.cut);
                switch_.Push(p.st, p.cut);
            }
            pair_soft_[ps] = very_fast ? SoftEdges::All : borders ? SoftEdges::Borders : SoftEdges::Off;
            if (camera_ && !p.cut && !p.jump && !p.aligned) core_->CameraFit(ps);
            policy_.Push(p.st, p.cut, p.jump);
            // Large motion somewhere in the picture, which the network may not reach.
            p.repair = repair_ && core_->has_second() && !p.cut && !p.jump && !p.aligned && (very_fast || borders) && mode_ != Mode::Off &&
                       p.st.warp_ratio <= kVetoRatio;
            if (p.repair) {
                core_->Repair(ps);
                if (!core_->RepairError().empty() && !repair_off_) Log("interpolation: dual network not used: %s", core_->RepairError().c_str());
                repair_off_ = !core_->RepairError().empty();
            }
            pairs_.push_back(p);
        }
        last_frame_ = slot;
        last_seq_ = seq;
        if (failures_ && ++good_pushes_ >= kGoodPushes) failures_ = 0;  // recovered: all retries again
        return index;
    } catch (const LookaheadFull& e) {
        Log("interpolation: %s, history dropped", e.what());
        Reset();
        return -2;
    } catch (const std::exception& e) {
        Fail("push", e);
        return -2;
    }
}

void Interpolator::Finish() { final_ = true; }

const Interpolator::PairInfo* Interpolator::FindPair(int64_t pair) const {
    for (const PairInfo& p : pairs_)
        if (p.index == pair) return &p;
    return nullptr;
}

bool Interpolator::Decided(int64_t pair, Decision* d) {
    const PairInfo* p = FindPair(pair);
    if (!p || policy_.Ready(final_) <= pair) return false;
    *d = policy_.At(pair);
    d->back = p->back;
    if (log_pairs_ && !p->logged) {
        const_cast<PairInfo*>(p)->logged = true;
        CameraInfo cam;
        char repaired[64] = "";
        if (p->aligned && p->warp_before > 0) sprintf_s(repaired, " aligned from %.4f", p->warp_before);
        else if (p->aligned) sprintf_s(repaired, " aligned at once");
        try {
            cam = core_->Camera(p->slot);
            if (p->repair) sprintf_s(repaired, " repaired %.3f", core_->Repaired(p->slot));
        } catch (const std::exception& e) {
            Fail("render", e);
            return false;
        }
        Log("pair %lld: raw %.4f warp %.4f ratio %.3f hist %.4f struct %.3f anchor %.3f pan %.3f motion p50 %.5f p95 %.5f%s%s camera %.2f%s -> "
            "strength %.3f %s%s",
            static_cast<long long>(pair), p->st.raw_err, p->st.warp_err, p->st.warp_ratio, p->st.hist_corr, p->st.structure, p->st.anchor, p->st.pan,
            p->st.motion_p50, p->st.motion_p95, p->back ? (p->jump ? " JUMP BACK" : " BACK") : p->cut ? " CUT" : p->jump ? " JUMP" : "",
            !soft_edges_ || pair_soft_[p->slot] == SoftEdges::Off ? "" : pair_soft_[p->slot] == SoftEdges::All ? " soft" : " soft borders", cam.used, repaired, d->strength, d->reason,
            camera_ && !p->cut && !p->jump && !p->aligned && !cam.valid ? " (no camera fit)" : "");
    }
    return true;
}

void Interpolator::Upload(int slot, const FrameSource& frame) {
    const uint8_t* data = frame.data;
    if (frame.texture) {
        if (frame.reader->cuda()) {
            try {
                // Tests: FILMFI_TEST_FAIL_INPUT=n makes reading the n-th texture fail.
                static int textures = 0;
                wchar_t buf[32];
                if (GetEnvironmentVariableW(L"FILMFI_TEST_FAIL_INPUT", buf, 32) && ++textures == _wtol(buf))
                    throw TextureError("test failure (FILMFI_TEST_FAIL_INPUT)");
                core_->UploadTexture(slot, *frame.reader, frame.texture.Get(), frame.slice);
                return;
            } catch (const TextureError& e) {
                Log("%s; the decoder's frames go through memory from here on", e.what());
                frame.reader->DisableCuda();
            }
        }
        data = frame.reader->ReadBack(frame.texture.Get(), frame.slice);
    }
    core_->Upload(slot, data, frame.stride, data + static_cast<size_t>(frame.stride) * fmt_.height, frame.stride);
}

void Interpolator::Output(int slot, const FrameTarget& dst) {
    if (tint_ != Tint::None || border_) {
        core_->Mark(slot, tint_, border_);
        made_ = {};
        slot = -1;
    }
    if (dst.texture && dst.writer->Takes(fmt_.width, fmt_.height, fmt_.nv12)) {
        try {
            // Tests: FILMFI_TEST_FAIL_TEXTURE=n makes the n-th texture fail.
            static int textures = 0;
            wchar_t buf[32];
            if (GetEnvironmentVariableW(L"FILMFI_TEST_FAIL_TEXTURE", buf, 32) && ++textures == _wtol(buf))
                throw TextureError("test failure (FILMFI_TEST_FAIL_TEXTURE)");
            core_->WriteTexture(slot, *dst.writer, dst.texture);
            return;
        } catch (const TextureError& e) {
            Log("%s; the frames go to the textures through memory from here on", e.what());
            dst.writer->DisableCuda();
        }
    }
    uint8_t* uv = dst.data + static_cast<size_t>(dst.stride) * fmt_.height;
    if (slot >= 0) core_->DownloadFrame(slot, dst.data, dst.stride, uv, dst.stride);
    else core_->Download(dst.data, dst.stride, uv, dst.stride);
    if (dst.texture) dst.writer->Upload(dst.data, dst.stride, dst.texture);
}

bool Interpolator::Render(int64_t pair, double t, const FrameTarget& dst, int64_t motion) {
    const PairInfo* p = FindPair(pair);
    if (!Ready() || !p) return false;
    int from = -1;
    if (t > 1.0) {
        for (int i = 0; i < kPairSlots; ++i)
            if (motion >= 0 && motion < pair && slot_pair_[i] == motion) from = i;
        if (from < 0) return false;
    }
    try {
        const int later = from >= 0 ? static_cast<int>(pair - motion) - 1 : 0;
        const SoftEdges soft = soft_edges_ ? pair_soft_[from >= 0 ? from : p->slot] : SoftEdges::Off;
        const Made made{from >= 0 ? -1 : pair, -1, t, 0};
        if (made.pair < 0 || !(made == made_)) {
            made_ = {};
            core_->SetGrain(keep_grain_);
            if (from >= 0) core_->Synthesize(from, t + later, p->a, later, soft);
            else core_->Synthesize(p->slot, t, -1, 0, soft);
            CheckGrain();
            if (from < 0) LogGrain(pair);
            made_ = made;
        }
        Output(-1, dst);
        return true;
    } catch (const std::exception& e) {
        Fail("render", e);
        return false;
    }
}

Interpolator::Grain Interpolator::GrainUse(int64_t pair) {
    const PairInfo* p = FindPair(pair);
    if (!keep_grain_ || !Ready() || !p) return Grain::Unknown;
    try {
        core_->SetGrain(true);
        if (!core_->GrainError().empty()) return Grain::Unused;
        switch (core_->PlanGrain(p->slot)) {
        case FilmCore::GrainUse::Little: return Grain::Little;
        case FilmCore::GrainUse::Fine: return Grain::Fine;
        case FilmCore::GrainUse::Coarse: return Grain::Coarse;
        }
    } catch (const std::exception& e) {
        Fail("grain", e);
    }
    return Grain::Unknown;
}

double Interpolator::CameraUse(int64_t pair) {
    const PairInfo* p = FindPair(pair);
    if (!camera_ || !Ready() || !p) return 0;
    try {
        return core_->Camera(p->slot).used;
    } catch (const std::exception& e) {
        Fail("camera", e);
    }
    return 0;
}

double Interpolator::RepairUse(int64_t pair) {
    const PairInfo* p = FindPair(pair);
    if (!Ready() || !p || !p->repair || repair_off_) return -1;
    try {
        return core_->Repaired(p->slot);
    } catch (const std::exception& e) {
        Fail("repair", e);
    }
    return -1;
}

void Interpolator::CheckGrain() {
    const bool off = !core_->GrainError().empty();
    if (off && !grain_off_) Log("interpolation: film grain not separated: %s", core_->GrainError().c_str());
    grain_off_ = off;
}

void Interpolator::LogGrain(int64_t pair) {
    if (!log_pairs_ || !keep_grain_ || grain_off_ || grain_logged_ == pair) return;
    grain_logged_ = pair;
    const double level = 255.0 * core_->GrainLevel(), chroma = core_->ChromaGrainLevel();
    if (chroma < 0.0) Log("pair %lld: grain %.2f / 255", static_cast<long long>(pair), level);
    else Log("pair %lld: grain %.2f / 255, chroma %.2f (%s)", static_cast<long long>(pair), level, 255.0 * chroma,
             core_->ChromaGrainSplit() ? "separated" : "left as it is");
}

bool Interpolator::RenderBlend(int64_t pair, double w, Curve curve, const FrameTarget& dst, double ta, double tb) {
    const PairInfo* p = FindPair(pair);
    if (!Ready() || !p) return false;
    try {
        // Tests: FILMFI_TEST_FAIL_BLEND=n makes the first n blends fail.
        static int blends = 0;
        wchar_t buf[32];
        if (GetEnvironmentVariableW(L"FILMFI_TEST_FAIL_BLEND", buf, 32) && ++blends <= _wtol(buf))
            throw CoreError("test failure (FILMFI_TEST_FAIL_BLEND)");
        const Made made{pair, w, ta, tb};
        if (!(made == made_)) {
            made_ = {};
            core_->SetGrain(keep_grain_);
            core_->Blend(p->slot, w, curve, ta, tb, soft_edges_ ? pair_soft_[p->slot] : SoftEdges::Off);
            CheckGrain();
            made_ = made;
        }
        Output(-1, dst);
        return true;
    } catch (const std::exception& e) {
        Fail("blend", e);
        return false;
    }
}

bool Interpolator::RenderSource(uint64_t seq, const FrameTarget& dst) {
    if (!Ready()) return false;
    for (int i = 0; i < kFrameSlots; ++i) {
        if (!frame_valid_[i] || frame_seq_[i] != seq) continue;
        try {
            Output(i, dst);
            return true;
        } catch (const std::exception& e) {
            Fail("render", e);
            return false;
        }
    }
    return false;
}

void Interpolator::Done(int64_t pair) {
    while (!pairs_.empty() && pairs_.front().index <= pair) pairs_.erase(pairs_.begin());
    policy_.Trim(pair + 1);
}

}  // namespace filmfi
