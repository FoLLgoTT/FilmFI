#include "film_core.h"

#include "texture_reader.h"
#include "texture_writer.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <regex>
#include <utility>
#include <vector>

namespace filmfi {

int NetworkSize(int frame_size, double res) { return static_cast<int>(std::lround(frame_size * res)); }

double FrameNetworkRes(int frame_width, int frame_height, double setting, bool double_fhd) {
    const bool fhd = frame_width <= 1920 && frame_height <= 1088;  // 1088: 1080 lines as coded
    return NetworkWidthRes(frame_width, frame_height, fhd && !double_fhd ? setting / 2 : setting);
}

double NetworkWidthRes(int frame_width, int frame_height, double setting) {
    constexpr double kUhdWidth = 3840, kUhdHeight = 2160;
    if (frame_width <= 0 || frame_height <= 0) return setting;
    // UHD and DCI 4K take the setting as it is (whole box averages).
    double res = frame_width >= kUhdWidth && frame_width <= 4096 ? setting : (std::min)(1.0, setting * kUhdWidth / frame_width);
    // Taller pictures than 16:9 (4:3, portrait): the same network area as 16:9, hence the same GPU
    // time. 10 % more is accepted, so that padded heights (1088) and DCI 4K keep their factor.
    const double area = frame_width * res * frame_height * res, limit = setting * kUhdWidth * setting * kUhdHeight;
    if (area > 1.1 * limit) res *= std::sqrt(limit / area);
    return res;
}

NetSize EngineSize(int frame_width, int frame_height, double res) {
    const auto pad = [](int n) { return (n + 15) / 16 * 16; };
    NetSize s{pad(NetworkSize(frame_width, res)), pad(NetworkSize(frame_height, res))};
    s.h = (std::max)(s.h, pad((s.w * 9 + 15) / 16));
    return s;
}

YuvFrame FilmCore::Slot::frame() const {
    YuvFrame f;
    f.y = y.get();
    f.y_pitch = y.pitch();
    f.uv = uv.get();
    f.uv_pitch = uv.pitch();
    f.y_tex = y.texture();
    f.uv_tex = uv.texture();
    return f;
}

FilmCore::~FilmCore() {
    if (stream_) cudaStreamSynchronize(stream_);
    if (render_) cudaStreamSynchronize(render_);
    for (auto* v : {&slot_ready_, &pair_ready_, &stats_ready_, &cam_ready_})
        for (cudaEvent_t e : *v)
            if (e) cudaEventDestroy(e);
    if (render_idle_) cudaEventDestroy(render_idle_);
    if (grain_ready_) cudaEventDestroy(grain_ready_);
    if (render_) cudaStreamDestroy(render_);
    if (stream_) cudaStreamDestroy(stream_);
}

// FNV-1a 64 of the file, 8 hex digits: a re-exported model gets new engines instead of stale ones.
static std::string FileStamp(const std::string& path) {
    std::ifstream in(PathFromUtf8(path), std::ios::binary);
    if (!in) throw CoreError("FilmCore: cannot read " + path);
    uint64_t h = 1469598103934665603ull;
    std::vector<char> buf(1 << 20);
    while (in) {
        in.read(buf.data(), static_cast<std::streamsize>(buf.size()));
        for (std::streamsize i = 0; i < in.gcount(); ++i) {
            h ^= static_cast<unsigned char>(buf[static_cast<size_t>(i)]);
            h *= 1099511628211ull;
        }
    }
    char hex[17];
    std::snprintf(hex, sizeof(hex), "%016llx", static_cast<unsigned long long>(h));
    return std::string(hex, 8);
}

std::string FilmCore::EnginePath(const std::string& onnx, double res) const {
    int dev = 0;
    FILMFI_CUDA(cudaGetDevice(&dev));
    const std::string stem = PathToUtf8(PathFromUtf8(onnx).stem());
    const NetSize size = EngineSize(cfg_.width, cfg_.height, res);
    return PathToUtf8(PathFromUtf8(cfg_.engine_dir) /
            (stem + "_" + std::to_string(size.w) + "x" + std::to_string(size.h) + "_" + FileStamp(onnx) + "_o" +
             std::to_string(cfg_.build.optimization_level) + "_" + TrtEngine::Tag(dev) + ".engine"));
}

// Engines of other models (the stamp in the name differs) are removed after a build, so that the
// cache does not keep growing with new models. Two model folders in use need two engine folders.
void FilmCore::RemoveOldEngines(const LogFn& log) const {
    int removed = 0;
    std::error_code ec;
    for (const std::string* onnx : {&cfg_.enc_onnx, &cfg_.flow_onnx}) {
        const std::regex name(PathToUtf8(PathFromUtf8(*onnx).stem()) + "_[0-9]+x[0-9]+_([0-9a-f]{8})_.*\\.engine(\\.bad|\\.cache)?");
        const std::string stamp = FileStamp(*onnx);
        std::vector<std::filesystem::path> old;
        for (std::filesystem::directory_iterator it(PathFromUtf8(cfg_.engine_dir), ec), end; !ec && it != end; it.increment(ec)) {
            const std::string file = PathToUtf8(it->path().filename());
            std::smatch m;
            if (std::regex_match(file, m, name) && m[1].str() != stamp) old.push_back(it->path());
        }
        for (const auto& p : old) {
            std::error_code e;
            if (std::filesystem::remove(p, e)) ++removed;
        }
    }
    if (removed && log) log(std::to_string(removed) + " engines of earlier models removed");
}

void FilmCore::Init(const CoreConfig& cfg, const LogFn& log) {
    cfg_ = cfg;
    if (cfg.width <= 0 || cfg.height <= 0 || cfg.width % 2 || cfg.height % 2 || cfg.res <= 0.0 || cfg.res > 1.0 ||
        cfg.slots < 2)
        throw CoreError("FilmCore: invalid configuration");
    FILMFI_CUDA(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));
    int least = 0, greatest = 0;
    FILMFI_CUDA(cudaDeviceGetStreamPriorityRange(&least, &greatest));
    FILMFI_CUDA(cudaStreamCreateWithPriority(&render_, cudaStreamNonBlocking, greatest));
    auto events = [](std::vector<cudaEvent_t>& v, size_t n, unsigned flags) {
        v.assign(n, nullptr);
        for (cudaEvent_t& e : v) FILMFI_CUDA(cudaEventCreateWithFlags(&e, flags));
    };
    // Host waits block the thread instead of spinning a CPU core.
    const unsigned host_wait = cudaEventDisableTiming | cudaEventBlockingSync;
    events(slot_ready_, cfg.slots, host_wait);
    events(pair_ready_, cfg.pairs, cudaEventDisableTiming);
    events(stats_ready_, cfg.pairs, host_wait);
    events(cam_ready_, cfg.pairs, host_wait);
    FILMFI_CUDA(cudaEventCreateWithFlags(&render_idle_, cudaEventDisableTiming));
    FILMFI_CUDA(cudaEventRecord(render_idle_, render_));

    // Build progress over the engines to build: the encoder takes about a third of the time of the
    // flow network; the second set scales with its network area.
    const bool fast = cfg.fast_res > 0 && cfg.fast_res < cfg.res;
    struct Job { const std::string* onnx; double res; double weight; bool build; };
    const double fs = fast ? (cfg.fast_res / cfg.res) * (cfg.fast_res / cfg.res) : 0.0;
    Job jobs[4] = {{&cfg.enc_onnx, cfg.res, 1.0, false}, {&cfg.flow_onnx, cfg.res, 3.0, false},
                   {&cfg.enc_onnx, cfg.fast_res, fs, false}, {&cfg.flow_onnx, cfg.fast_res, 3.0 * fs, false}};
    double total = 0;
    for (int i = 0; i < (fast ? 4 : 2); ++i) {
        jobs[i].build = !std::filesystem::exists(PathFromUtf8(EnginePath(*jobs[i].onnx, jobs[i].res)));
        if (jobs[i].build) total += jobs[i].weight;
    }
    BuildOptions builds[4];
    double done = 0;
    for (int i = 0; i < 4; ++i) {
        builds[i] = cfg.build;
        const NetSize size = EngineSize(cfg.width, cfg.height, jobs[i].res);
        builds[i].net_w = size.w;
        builds[i].net_h = size.h;
        const double lo = total > 0 ? done / total : 0.0;
        const double hi = total > 0 && jobs[i].build ? (done + jobs[i].weight) / total : lo;
        if (jobs[i].build) done += jobs[i].weight;
        if (cfg.build.progress)
            builds[i].progress = [p = cfg.build.progress, lo, hi](double f) { p(lo + (hi - lo) * f); };
    }
    InitLevel(levels_[0], cfg.res, builds[0], builds[1], log);
    if (fast) InitLevel(levels_[1], cfg.fast_res, builds[2], builds[3], log);
    if (total > 0) {
        try {
            RemoveOldEngines(log);
        } catch (const std::exception& e) {  // the engines are loaded: a failed clean-up must not stop them
            if (log) log(std::string("old engines not removed: ") + e.what());
        }
    }
    const NetGeometry& geo = levels_[0].geo;
    const size_t plane = static_cast<size_t>(geo.pw) * geo.ph;   // level 0 is the larger one

    coeffs_ = MatrixCoeffs(cfg.matrix);
    const size_t row = static_cast<size_t>(cfg.width) * (cfg.nv12 ? 1 : 2);
    slots_.resize(cfg.slots);
    const int bits = cfg.nv12 ? 8 : 16;
    for (Slot& s : slots_) {
        s.y.AllocTexture(row, cfg.height, 1, bits);
        s.uv.AllocTexture(row, cfg.height / 2, 2, bits);
    }
    pairs_.resize(cfg.pairs);
    for (Pair& p : pairs_) {
        p.fm05.Alloc(5 * plane);
    }
    t_half_.Alloc(1);
    const float half = 0.5f;
    FILMFI_CUDA(cudaMemcpy(t_half_.get(), &half, sizeof(half), cudaMemcpyHostToDevice));
    motion_.Alloc(2 * plane);
    fm_t_.Alloc(5 * plane);
    soft_fm_.Alloc(12 * plane);
    stats_dev_.Alloc(cfg.pairs);
    stats_host_.Alloc(sizeof(PairStatsRaw) * cfg.pairs);
    cam_dev_.Alloc(1);
    cam_scratch_.Alloc(CameraScratchFloats(geo));
    cam_mask_.Alloc(CameraMaskBytes(geo, cfg.camera));
    cam_host_.Alloc(sizeof(CamState) * cfg.pairs);
    cam_done_.assign(cfg.pairs, false);
    out_y_.Alloc(row, cfg.height);
    out_uv_.Alloc(row, cfg.height / 2);
    try {
        download_.Init(row * cfg.height + row * (cfg.height / 2));
    } catch (const std::exception& e) {  // only slower without it
        if (log) log(std::string("frames are copied without page-locked memory: ") + e.what());
    }

    // Engine I/O that never changes.
    for (Level& lv : levels_)
        if (lv.active) lv.flow.SetTensor("t", t_half_.get());
}

void FilmCore::InitLevel(Level& lv, double res, const BuildOptions& enc_build, const BuildOptions& flow_build, const LogFn& log) {
    lv.enc.LoadOrBuild(cfg_.enc_onnx, EnginePath(cfg_.enc_onnx, res), enc_build, log);
    lv.flow.LoadOrBuild(cfg_.flow_onnx, EnginePath(cfg_.flow_onnx, res), flow_build, log);
    NetGeometry& g = lv.geo;
    g.width = cfg_.width;
    g.height = cfg_.height;
    g.nv12 = cfg_.nv12;
    g.nw = NetworkSize(cfg_.width, res);
    g.nh = NetworkSize(cfg_.height, res);
    // Exactly 1/k with k even and dividing the frame: box average (validated path for 0.5).
    const double inv = 1.0 / res;
    const int k = static_cast<int>(std::lround(inv));
    g.box = (std::fabs(inv - k) < 1e-9 && k % 2 == 0 && cfg_.width % k == 0 && cfg_.height % k == 0) ? k : 0;
    const auto shape = lv.enc.Shape("img");  // (1, 3, ph, pw)
    if (shape.size() != 4 || shape[1] != 3) throw CoreError("FilmCore: unexpected encoder input shape");
    g.ph = static_cast<int>(shape[2]);
    g.pw = static_cast<int>(shape[3]);
    if (g.pw < g.nw || g.ph < g.nh)
        throw CoreError("FilmCore: the engines were built for a smaller network size (" + std::to_string(g.pw) +
                        "x" + std::to_string(g.ph) + ") than " + std::to_string(g.nw) + "x" +
                        std::to_string(g.nh));
    const size_t plane = static_cast<size_t>(g.pw) * g.ph;
    // Encoder features (fp16 in models exported since 20 Dec 2026, fp32 before).
    const size_t feat = lv.enc.Bytes("out");
    // The flow network only uses the encoder features (no image inputs).
    if (lv.flow.Bytes("f0") != feat || lv.flow.Bytes("f1") != feat || lv.flow.Elements("out") != 5 * plane)
        throw CoreError("FilmCore: encoder and flow engines do not match");
    for (NetSlot& n : lv.nets) {
        n.net.Alloc(3 * plane);
        n.feat.Alloc(feat);
    }
    lv.active = true;
}

void FilmCore::BeginUpload(int slot) {
    cudaGetLastError();  // an old error of this thread must not count against a core set up again
    (void)slots_.at(slot);
    // The slot's old frame is gone: forget its network input.
    for (Level& lv : levels_)
        for (NetSlot& n : lv.nets)
            if (n.frame == slot) n.frame = -1;
    // The slot may still be read by an earlier render.
    FILMFI_CUDA(cudaStreamWaitEvent(stream_, render_idle_, 0));
}

void FilmCore::UploadTexture(int slot, TextureReader& reader, ID3D11Texture2D* texture, unsigned slice) {
    BeginUpload(slot);
    Slot& s = slots_[slot];
    reader.Read(texture, slice, s.y.get(), s.y.pitch(), s.uv.get(), s.uv.pitch(), stream_);
    FILMFI_CUDA(cudaEventRecord(slot_ready_.at(slot), stream_));
}

void FilmCore::Upload(int slot, const void* y, size_t y_pitch, const void* uv, size_t uv_pitch) {
    BeginUpload(slot);
    Slot& s = slots_[slot];
    FILMFI_CUDA(cudaMemcpy2DAsync(s.y.get(), s.y.pitch(), y, y_pitch, s.y.width_bytes(), s.y.rows(),
                                  cudaMemcpyHostToDevice, stream_));
    FILMFI_CUDA(cudaMemcpy2DAsync(s.uv.get(), s.uv.pitch(), uv, uv_pitch, s.uv.width_bytes(), s.uv.rows(),
                                  cudaMemcpyHostToDevice, stream_));
    FILMFI_CUDA(cudaEventRecord(slot_ready_.at(slot), stream_));
}

void FilmCore::WaitUpload(int slot) { FILMFI_CUDA(cudaEventSynchronize(slot_ready_.at(slot))); }

void FilmCore::Drain() noexcept { cudaStreamSynchronize(stream_); }

bool PinHostMemory(void* p, size_t bytes) {
    if (cudaHostRegister(p, bytes, cudaHostRegisterDefault) == cudaSuccess) return true;
    cudaGetLastError();
    return false;
}

void UnpinHostMemory(void* p) {
    if (cudaHostUnregister(p) != cudaSuccess) cudaGetLastError();
}

void FilmCore::Prepare(int slot) {
    Slot& s = slots_.at(slot);
    for (Level& lv : levels_) {
        if (!lv.active) continue;
        NetSlot& n = lv.nets[lv.next_net];
        lv.next_net = (lv.next_net + 1) % kNetSlots;
        n.frame = slot;
        LaunchYuvToNet(s.frame(), lv.geo, coeffs_, n.net.get(), stream_);
        lv.enc.SetTensor("img", n.net.get());
        lv.enc.SetTensor("out", n.feat.get());
        lv.enc.Enqueue(stream_);
    }
}

const FilmCore::NetSlot& FilmCore::Net(int slot, int level) const {
    for (const NetSlot& n : levels_[level].nets)
        if (n.frame == slot && slot >= 0) return n;
    throw CoreError("FilmCore: frame slot " + std::to_string(slot) + " has no network input");
}

const float* FilmCore::net_input(int slot, int level) const { return Net(slot, level).net.get(); }

void FilmCore::PairDone(int a, int b, int pair) {
    Pair& p = pairs_[pair];
    p.a = a;
    p.b = b;
    if (motion_pair_ == pair) motion_pair_ = -1;
    if (grain_pair_ == pair) grain_pair_ = -1;
    cam_done_[pair] = false;
    LaunchPairStats(Net(a, p.level).net.get(), Net(b, p.level).net.get(), p.fm05.get(), levels_[p.level].geo,
                    bars_.Get(levels_[p.level].geo), cam_scratch_.get(), stats_dev_.get() + pair, stream_);
    FILMFI_CUDA(cudaMemcpyAsync(static_cast<PairStatsRaw*>(stats_host_.get()) + pair, stats_dev_.get() + pair,
                                sizeof(PairStatsRaw), cudaMemcpyDeviceToHost, stream_));
    FILMFI_CUDA(cudaEventRecord(stats_ready_[pair], stream_));
    FILMFI_CUDA(cudaEventRecord(pair_ready_[pair], stream_));
}

void FilmCore::Analyze(int a, int b, int pair, int level) {
    if (level < 0 || level > 1 || !levels_[level].active) throw CoreError("FilmCore: network level not loaded");
    Level& lv = levels_[level];
    const NetSlot& na = Net(a, level);
    const NetSlot& nb = Net(b, level);
    Pair& p = pairs_.at(pair);
    p.level = level;
    lv.flow.SetTensor("f0", na.feat.get());
    lv.flow.SetTensor("f1", nb.feat.get());
    lv.flow.SetTensor("out", p.fm05.get());
    lv.flow.Enqueue(stream_);
    PairDone(a, b, pair);
}

void FilmCore::SetPairFlow(int a, int b, const float* host_fm05, int pair) {
    if (a < 0 || b < 0 || a >= static_cast<int>(slots_.size()) || b >= static_cast<int>(slots_.size()))
        throw CoreError("FilmCore: invalid slot");
    Pair& p = pairs_.at(pair);
    p.level = 0;
    FILMFI_CUDA(cudaMemcpyAsync(p.fm05.get(), host_fm05, p.fm05.bytes(), cudaMemcpyHostToDevice, stream_));
    PairDone(a, b, pair);
}

PairStats FilmCore::Stats(int pair) {
    if (pair < 0 || pair >= static_cast<int>(pairs_.size()) || pairs_[pair].a < 0)
        throw CoreError("FilmCore: no statistics for this pair");
    FILMFI_CUDA(cudaEventSynchronize(stats_ready_[pair]));
    const PairStatsRaw& raw = static_cast<const PairStatsRaw*>(stats_host_.get())[pair];
    bars_.Push(raw, levels_[pairs_[pair].level].geo);
    return FinishPairStats(raw);
}

double FilmCore::AnchorAcross(int first, int second) {
    for (int p : {first, second}) FILMFI_CUDA(cudaEventSynchronize(stats_ready_.at(p)));
    const PairStatsRaw* const raw = static_cast<const PairStatsRaw*>(stats_host_.get());
    if (raw[first].thumb_rows != raw[second].thumb_rows) return -1.0;
    return Anchor(raw[first].thumb[0], raw[second].thumb[1], kAnchorWidth, raw[second].thumb_rows);
}

void FilmCore::CameraFit(int pair, bool apply) {
    Pair& p = pairs_.at(pair);
    if (p.a < 0) throw CoreError("FilmCore: CameraFit without Analyze");
    LaunchCameraFit(Net(p.a, p.level).net.get(), Net(p.b, p.level).net.get(), p.fm05.get(), levels_[p.level].geo, cfg_.camera, cam_dev_.get(),
                    cam_scratch_.get(), cam_mask_.get(), stream_, apply);
    FILMFI_CUDA(cudaMemcpyAsync(static_cast<CamState*>(cam_host_.get()) + pair, cam_dev_.get(), sizeof(CamState),
                                cudaMemcpyDeviceToHost, stream_));
    FILMFI_CUDA(cudaEventRecord(cam_ready_[pair], stream_));
    FILMFI_CUDA(cudaEventRecord(pair_ready_[pair], stream_));
    if (motion_pair_ == pair) motion_pair_ = -1;
    if (grain_pair_ == pair) grain_pair_ = -1;
    cam_done_[pair] = true;
}

CameraInfo FilmCore::Camera(int pair) {
    CameraInfo info;
    if (pair < 0 || pair >= static_cast<int>(pairs_.size()) || !cam_done_[pair]) return info;
    FILMFI_CUDA(cudaEventSynchronize(cam_ready_[pair]));
    const CamState& s = static_cast<const CamState*>(cam_host_.get())[pair];
    const NetGeometry& geo = levels_[pairs_[pair].level].geo;
    info.valid = s.valid != 0;
    info.inliers = s.inliers;
    info.used = info.valid ? s.used / (static_cast<double>(geo.nw) * geo.nh) : 0.0;
    return info;
}

static YuvFrame Frame(const DevicePlane& y, const DevicePlane& uv) {
    YuvFrame f;
    f.y = y.get();
    f.y_pitch = y.pitch();
    f.uv = uv.get();
    f.uv_pitch = uv.pitch();
    f.y_tex = y.texture();
    f.uv_tex = uv.texture();
    return f;
}

void FilmCore::Synthesize(int pair, double t, int frame, int later, SoftEdges soft) {
    SynthesizeTo(Frame(out_y_, out_uv_), pair, t, frame, later, soft);
}

double FilmCore::GrainLevel() {
    if (!grain_measured_) return -1.0;
    FILMFI_CUDA(cudaEventSynchronize(grain_ready_));
    const GrainStats* const s = static_cast<const GrainStats*>(grain_host_.get());
    return 0.5 * (s[0].level + s[1].level);
}

// The decision comes from the pair before, whose measurement is done, so that the render does not have to wait for the GPU.
FilmCore::GrainUse FilmCore::PlanGrain(int pair) {
    if (grain_pair_ == pair) return !grain_split_ ? GrainUse::Little : coarse_on_ ? GrainUse::Coarse : GrainUse::Fine;
    const double before = GrainLevel();
    // Within a shot what is on stays on for less grain, so that it does not change to and fro around a limit, and coarse noise
    // that fades out stays coarse. A cut or a seek leaves a gap between the pairs.
    const bool goes_on = pairs_.at(pair).a == grain_last_;
    if (before >= 0.0 && before < (goes_on && grain_split_ ? 0.75 : 1.0) * grain_min_) return GrainUse::Little;
    return before >= (goes_on && coarse_on_ ? 0.2 : 1.0) * grain_coarse_ ? GrainUse::Coarse : GrainUse::Fine;
}

// Strength that the grain reaches in at least `share` of the picture without black, by its steps of brightness: the mean over the
// picture (GrainStats::level) would hide grain in a small part of it.
static double GrainReached(const GrainStats& s, double share) {
    std::array<std::pair<float, unsigned int>, kGrainSteps> steps;
    double total = 0.0;
    for (int k = 0; k < kGrainSteps; ++k) {
        unsigned int n = 0;
        for (const unsigned int blocks : s.hist[0][k]) n += blocks;
        steps[k] = {s.variance[k], n};
        total += n;
    }
    std::sort(steps.begin(), steps.end(), std::greater<>());
    double sum = 0.0;
    for (const auto& [variance, n] : steps) {
        sum += n;
        if (n > 0 && sum >= share * total) return std::sqrt(variance);
    }
    return 0.0;  // black
}

double FilmCore::ChromaGrainLevel() {
    if (!chroma_measured_) return -1.0;
    FILMFI_CUDA(cudaEventSynchronize(grain_ready_));
    const GrainStats* const s = static_cast<const GrainStats*>(grain_host_.get()) + kGrainChromaStats;
    const auto reached = [s](int i) { return GrainReached(s[i], kGrainChromaShare); };
    return 0.5 * (std::max)(reached(0) + reached(2), reached(1) + reached(3));
}

// What to do with the chroma of the next pair to split: many grainy films have hardly any grain there. goes_on: the pair follows
// the last one. Left alone, it is measured in every fourth pair only.
GrainChroma FilmCore::PlanChromaGrain(bool goes_on) {
    const bool plan = goes_on && chroma_measured_ && !coarse_on_;
    const bool split = !plan || ChromaGrainLevel() >= (chroma_planned_ && chroma_split_ ? 0.75 : 1.0) * grain_chroma_min_;
    chroma_planned_ = plan;
    chroma_split_ = split;
    chroma_skipped_ = !split && chroma_skipped_ < 3 ? chroma_skipped_ + 1 : 0;
    return split ? GrainChroma::Split : chroma_skipped_ ? GrainChroma::Leave : GrainChroma::Measure;
}

// The pair's frames without grain into pic_y_ and pic_uv_ (chroma_split_). false: too little grain.
bool FilmCore::SplitGrain(int pair) {
    if (grain_pair_ == pair) return grain_split_;
    const Pair& p = pairs_[pair];
    const NetGeometry& geo = levels_[p.level].geo;
    const GrainGeometry gg = MakeGrainGeometry(geo);
    if (!grain_error_.empty()) return false;
    if (!pic_uv_[1].get()) {
        const int bits = cfg_.nv12 ? 8 : 16;
        try {
            grain_dev_.Alloc(kGrainStats);
            grain_host_.Alloc(kGrainRead * sizeof(GrainStats));
            if (!grain_ready_) FILMFI_CUDA(cudaEventCreateWithFlags(&grain_ready_, cudaEventDisableTiming | cudaEventBlockingSync));
            for (int i = 0; i < 2; ++i) {
                pic_y_[i].AllocTexture(out_y_.width_bytes(), out_y_.rows(), 1, bits);
                if (i == 0) pic_uv_[i].AllocTexture(out_uv_.width_bytes(), out_uv_.rows(), 2, bits);
            }
            grain_maps_.Alloc(test_fail_grain ? size_t{1} << 45 : GrainScratchFloats(gg));
            for (DevicePlane& m : grain_tex_) m.AllocTexture(GrainMapBytes(gg), GrainMapRows(gg), 4, 16, true);
            pic_uv_[1].AllocTexture(out_uv_.width_bytes(), out_uv_.rows(), 2, bits);  // the last one: all are there
        } catch (const CoreError& e) {
            // Too little video memory: interpolation goes on without this.
            grain_maps_.Free();
            for (DevicePlane& m : grain_tex_) m.Free();
            for (int i = 0; i < 2; ++i) {
                pic_y_[i].Free();
                pic_uv_[i].Free();
            }
            cudaGetLastError();  // or the next kernel launch reports it
            grain_error_ = e.what();
            return false;
        }
    }
    const GrainUse use = PlanGrain(pair);
    grain_split_ = use != GrainUse::Little;
    coarse_on_ = use == GrainUse::Coarse;
    // Without grain only every fourth pair is measured, as long as the pairs follow each other.
    const bool goes_on = p.a == grain_last_;
    grain_skipped_ = !grain_split_ && goes_on && grain_skipped_ < 3 ? grain_skipped_ + 1 : 0;
    grain_last_ = p.b;
    if (!grain_split_) chroma_measured_ = false;
    if (grain_skipped_) {
        grain_pair_ = pair;
        return false;
    }
    const YuvFrame a = slots_.at(p.a).frame(), b = slots_.at(p.b).frame();
    const GrainChroma colour = grain_split_ ? PlanChromaGrain(goes_on) : GrainChroma::Leave;  // waits for the last measurement, before the next one
    const auto map = [this](int i) { return GrainMap{grain_tex_[i].get(), grain_tex_[i].pitch(), grain_tex_[i].texture()}; };
    const GrainMemory mem{grain_maps_.get(), {map(0), map(1)}, map(2)};
    LaunchGrainStats(a, b, p.fm05.get(), geo, gg, grain_dev_.get(), mem, !grain_split_, render_);
    if (grain_split_) {
        LaunchSplitGrain(a, b, p.fm05.get(), geo, gg, grain_dev_.get(), mem, coarse_on_, colour, Frame(pic_y_[0], pic_uv_[0]),
                         Frame(pic_y_[1], pic_uv_[1]), render_);
        chroma_measured_ = chroma_measured_ || colour != GrainChroma::Leave;
    }
    FILMFI_CUDA(cudaMemcpyAsync(grain_host_.get(), grain_dev_.get(), kGrainRead * sizeof(GrainStats), cudaMemcpyDeviceToHost, render_));
    FILMFI_CUDA(cudaEventRecord(grain_ready_, render_));
    grain_measured_ = true;
    grain_pair_ = pair;
    return grain_split_;
}

void FilmCore::SynthesizeTo(const YuvFrame& out, int pair, double t, int frame, int later, SoftEdges soft) {
    const Pair& p = pairs_.at(pair);
    if (p.a < 0) throw CoreError("FilmCore: Synthesize without Analyze");
    FILMFI_CUDA(cudaStreamWaitEvent(render_, pair_ready_[pair], 0));
    const NetGeometry& geo = levels_[p.level].geo;
    if (motion_pair_ != pair) {
        LaunchMotion(p.fm05.get(), geo, motion_.get(), render_);
        motion_pair_ = pair;
    }
    const float* fm = p.fm05.get();
    if (t < 0.5 - 1e-6 || t > 0.5 + 1e-6) {
        LaunchDeriveFlowMask(p.fm05.get(), motion_.get(), geo, t, cfg_.derive_iters, fm_t_.get(), render_, 1.0 + later);
        fm = fm_t_.get();
    }
    // Past the pair only the second frame counts (mask 0), and with `later` that is `frame`.
    if (later > 0) FILMFI_CUDA(cudaStreamWaitEvent(render_, slot_ready_.at(frame), 0));
    YuvFrame a = slots_.at(later > 0 ? frame : p.a).frame(), b = slots_.at(later > 0 ? frame : p.b).frame();
    GrainMix grain;  // t is at least 1 with `later`, where neither frame of the pair is shown
    if (grain_ && t < 1.0 && SplitGrain(pair)) {
        const double n = std::sqrt((1.0 - t) * (1.0 - t) + t * t);  // two patterns mixed keep their strength
        grain = {a, b, static_cast<float>((1.0 - t) / n), static_cast<float>(t / n)};
        const auto picture = [this](YuvFrame f, int i) {
            const YuvFrame pic = Frame(pic_y_[i], pic_uv_[i]);
            f.y = pic.y, f.y_pitch = pic.y_pitch, f.y_tex = pic.y_tex;
            if (chroma_split_) f.uv = pic.uv, f.uv_pitch = pic.uv_pitch, f.uv_tex = pic.uv_tex;  // else the frame's own: no grain to add
            return f;
        };
        a = picture(a, 0);
        b = picture(b, 1);
    }
    float* mean = nullptr;
    if (soft != SoftEdges::Off) {
        mean = soft_fm_.get();
        LaunchSoftFlowMask(a, b, fm, geo, soft, mean, render_);
    }
    LaunchWarpYuv(a, b, fm, geo, out, render_, mean, soft, grain);
}

void FilmCore::Blend(int pair, double w, Curve curve, double ta, double tb, SoftEdges soft) {
    const Pair& p = pairs_.at(pair);
    if (p.a < 0) throw CoreError("FilmCore: Blend without Analyze");
    FILMFI_CUDA(cudaStreamWaitEvent(render_, pair_ready_[pair], 0));
    const YuvFrame out = Frame(out_y_, out_uv_);
    YuvFrame a = slots_.at(p.a).frame(), b = slots_.at(p.b).frame();
    if (ta > 0.0) {
        if (!mix_y_.get()) {
            mix_y_.Alloc(out_y_.width_bytes(), out_y_.rows());
            mix_uv_.Alloc(out_uv_.width_bytes(), out_uv_.rows());
        }
        a = Frame(mix_y_, mix_uv_);
        SynthesizeTo(a, pair, ta, -1, 0, soft);
    }
    if (tb < 1.0) {
        SynthesizeTo(out, pair, tb, -1, 0, soft);
        b = out;  // the blend reads every block before it writes it
    }
    LaunchBlendYuv(a, b, static_cast<float>(w), coeffs_, curve, levels_[p.level].geo, out, render_);
}

void FilmCore::Mark(int slot, Tint tint, bool border) {
    YuvFrame out;
    out.y = out_y_.get();
    out.y_pitch = out_y_.pitch();
    out.uv = out_uv_.get();
    out.uv_pitch = out_uv_.pitch();
    if (slot >= 0) FILMFI_CUDA(cudaStreamWaitEvent(render_, slot_ready_.at(slot), 0));
    const NetGeometry& g = levels_[0].geo;
    Border b{0, 0, g.width / 2 * 2, g.height / 2 * 2, 0};
    if (border) {
        const BarHistory::Shares bars = bars_.Edges();
        const auto even = [](double share, int n) { return static_cast<int>(share * n / 2 + 0.5) * 2; };
        b = {even(bars.left, g.width), even(bars.top, g.height), b.right - even(bars.right, g.width), b.bottom - even(bars.bottom, g.height),
             std::max(4, g.height / 270 * 2)};
    }
    LaunchMarkYuv(slot >= 0 ? slots_.at(slot).frame() : out, tint, b, g, out, render_);
}

void FilmCore::Download(void* y, size_t y_pitch, void* uv, size_t uv_pitch) {
    DownloadPlanes(out_y_, out_uv_, y, y_pitch, uv, uv_pitch);
}

void FilmCore::DownloadFrame(int slot, void* y, size_t y_pitch, void* uv, size_t uv_pitch) {
    const Slot& s = slots_.at(slot);
    FILMFI_CUDA(cudaStreamWaitEvent(render_, slot_ready_.at(slot), 0));
    DownloadPlanes(s.y, s.uv, y, y_pitch, uv, uv_pitch);
}

void FilmCore::DownloadPlanes(const DevicePlane& py, const DevicePlane& puv, void* y, size_t y_pitch, void* uv, size_t uv_pitch) {
    const FrameDownload::Plane planes[2] = {{py.get(), py.pitch(), y, y_pitch, py.width_bytes(), py.rows()},
                                            {puv.get(), puv.pitch(), uv, uv_pitch, puv.width_bytes(), puv.rows()}};
    if (download_.ready()) {
        download_.Copy(planes, render_);
    } else {
        for (const auto& p : planes)
            FILMFI_CUDA(cudaMemcpy2DAsync(p.dst, p.dst_pitch, p.src, p.src_pitch, p.width_bytes, p.rows, cudaMemcpyDeviceToHost, render_));
    }
    FILMFI_CUDA(cudaEventRecord(render_idle_, render_));
    FILMFI_CUDA(cudaStreamSynchronize(render_));
}

void FilmCore::WriteTexture(int slot, TextureWriter& writer, ID3D11Texture2D* target) {
    if (slot >= 0) FILMFI_CUDA(cudaStreamWaitEvent(render_, slot_ready_.at(slot), 0));
    const DevicePlane& y = slot >= 0 ? slots_.at(slot).y : out_y_;
    const DevicePlane& uv = slot >= 0 ? slots_.at(slot).uv : out_uv_;
    writer.Write(y.get(), y.pitch(), uv.get(), uv.pitch(), target, render_, render_idle_);
}

void FilmCore::Sync() {
    FILMFI_CUDA(cudaStreamSynchronize(stream_));
    FILMFI_CUDA(cudaStreamSynchronize(render_));
}

namespace {
constexpr float kDark = 20.0f / 255.0f;  // up to here black bars

// How clearly the best shift of b against a stands out (see Anchor).
double ShiftMatch(const float* a, const float* b, int width, int rows) {
    constexpr int kFar = 4, kBlur = 4;
    constexpr float kFlat = 2.0f / 255.0f;
    // The picture without black bars, and without their half covered edge samples.
    std::vector<int> per_row(rows), per_col(width);
    for (int y = 0; y < rows; ++y)
        for (int x = 0; x < width; ++x)
            if (std::max(a[y * width + x], b[y * width + x]) > kDark) {
                ++per_row[y];
                ++per_col[x];
            }
    auto range = [](const std::vector<int>& v, int* lo, int* hi) {
        *lo = 0;
        *hi = static_cast<int>(v.size()) - 1;
        while (*lo <= *hi && v[*lo] < 2) ++*lo;
        while (*hi >= *lo && v[*hi] < 2) --*hi;
        ++*lo;  // [lo, hi) without the outermost samples
    };
    int left, right, top, bottom;
    range(per_col, &left, &right);
    range(per_row, &top, &bottom);
    const int w = right - left, h = bottom - top;
    if (w < 50 || h < 12) return -1.0;  // narrower, there are too few shifts to compare with
    // Each sample without its local mean and contrast (Gaussian, sigma 1 sample).
    float gauss[kBlur + 1], total = 0;
    for (int i = 0; i <= kBlur; ++i) total += (i ? 2.0f : 1.0f) * (gauss[i] = std::exp(-0.5f * static_cast<float>(i * i)));
    for (float& g : gauss) g /= total;
    auto mirror = [](int i, int n) { return i < 0 ? -i : i >= n ? 2 * n - 2 - i : i; };
    const size_t n = static_cast<size_t>(w) * h;
    auto blur = [&](const std::vector<float>& in) {
        std::vector<float> tmp(n), out(n);
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x) {
                float s = gauss[0] * in[y * w + x];
                for (int i = 1; i <= kBlur; ++i) s += gauss[i] * (in[y * w + mirror(x - i, w)] + in[y * w + mirror(x + i, w)]);
                tmp[y * w + x] = s;
            }
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x) {
                float s = gauss[0] * tmp[y * w + x];
                for (int i = 1; i <= kBlur; ++i) s += gauss[i] * (tmp[mirror(y - i, h) * w + x] + tmp[mirror(y + i, h) * w + x]);
                out[y * w + x] = s;
            }
        return out;
    };
    auto detail = [&](const float* in) {
        std::vector<float> v(n), sq(n);
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x) {
                v[y * w + x] = in[(y + top) * width + x + left];
                sq[y * w + x] = v[y * w + x] * v[y * w + x];
            }
        const std::vector<float> mean = blur(v), power = blur(sq);
        for (size_t i = 0; i < n; ++i)
            v[i] = (v[i] - mean[i]) / std::sqrt(std::max(power[i] - mean[i] * mean[i], 0.0f) + kFlat * kFlat);
        return v;
    };
    const std::vector<float> da = detail(a), db = detail(b);
    // Correlation at every shift.
    const int rx = w / 10, ry = std::min(rx, h / 2), cols = 2 * rx + 1;
    std::vector<double> score(static_cast<size_t>(cols) * (2 * ry + 1));
    size_t best = 0;
    for (int dy = -ry; dy <= ry; ++dy) {
        for (int dx = -rx; dx <= rx; ++dx) {
            const int ww = w - std::abs(dx), hh = h - std::abs(dy);
            double ab = 0, aa = 0, bb = 0;
            for (int y = 0; y < hh; ++y) {
                const float* pa = &da[(y + std::max(0, dy)) * w + std::max(0, dx)];
                const float* pb = &db[(y + std::max(0, -dy)) * w + std::max(0, -dx)];
                float sab = 0, saa = 0, sbb = 0;
                for (int x = 0; x < ww; ++x) {
                    sab += pa[x] * pb[x];
                    saa += pa[x] * pa[x];
                    sbb += pb[x] * pb[x];
                }
                ab += sab;
                aa += saa;
                bb += sbb;
            }
            const size_t i = static_cast<size_t>(dy + ry) * cols + (dx + rx);
            score[i] = ab / std::sqrt(std::max(aa * bb, 1e-12));
            if (score[i] > score[best]) best = i;
        }
    }
    const int bx = static_cast<int>(best % cols), by = static_cast<int>(best / cols);
    double other = -1.0;
    for (int y = 0; y <= 2 * ry; ++y)
        for (int x = 0; x < cols; ++x)
            if (std::max(std::abs(y - by), std::abs(x - bx)) >= kFar) other = std::max(other, score[y * cols + x]);
    return score[best] - other;
}
}  // namespace

double Anchor(const float* a, const float* b, int width, int rows) {
    const double all = ShiftMatch(a, b, width, rows);
    if (all <= 0) return all;
    // Subtitles in the picture stay across a cut and match alone: the upper part has to confirm it.
    auto visible = [&](int y) {
        int n = 0;
        for (int x = 0; x < width; ++x) n += std::max(a[y * width + x], b[y * width + x]) > kDark;
        return n >= 2;
    };
    int top = 0, bottom = rows - 1;
    while (top < bottom && !visible(top)) ++top;
    while (bottom > top && !visible(bottom)) --bottom;
    const size_t first = static_cast<size_t>(top) * width;
    const double upper = ShiftMatch(a + first, b + first, width, (bottom - top + 1) * 6 / 10 + 1);
    return upper < 0 ? all : std::min(all, 1.6 * upper);
}

bool SameButLight(const float* a, const float* b, int width, int rows) {
    const auto same = [&](int count, int least) {
        double n = 0, sa = 0, sb = 0, saa = 0, sbb = 0, sab = 0;
        for (int i = 0; i < width * count; ++i) {
            if (std::max(a[i], b[i]) <= kDark) continue;
            const double x = a[i], y = b[i];
            ++n;
            sa += x;
            sb += y;
            saa += x * x;
            sbb += y * y;
            sab += x * y;
        }
        if (n < least) return false;
        const double aa = saa / n - sa / n * (sa / n), bb = sbb / n - sb / n * (sb / n), ab = sab / n - sa / n * (sb / n);
        if (aa <= 0 || ab <= 0 || ab * ab < 0.93 * 0.93 * aa * bb) return false;
        const double gain = ab / aa;
        return gain >= 0.6 && gain <= 1.0 / 0.6 && bb - gain * ab <= 3.0 / 255.0 * (3.0 / 255.0);
    };
    // A subtitle stays across a cut, and in dark pictures nothing else counts: the upper part has to confirm it.
    return same(rows, 200) && same(rows * 6 / 10, 120);
}

void BarHistory::Push(const PairStatsRaw& r, const NetGeometry& g) {
    const int left = g.nw - r.from_left, right = g.nw - r.to_right, top = g.nh - r.from_top, bottom = g.nh - r.to_bottom;
    if (std::max(left, right) > g.nw / 4 || std::max(top, bottom) > g.nh / 4) return;  // dark picture, as in Bars (kernels.cu)
    const double w = g.nw, h = g.nh;
    pairs_.push_back({left / w, right / w, top / h, bottom / h});
    if (pairs_.size() > kLength) pairs_.pop_front();
    FindSides();
}

BarHistory::Shares BarHistory::Narrowest() const {
    Shares m = pairs_.front();
    for (const Shares& p : pairs_)
        m = {std::min(m.left, p.left), std::min(m.right, p.right), std::min(m.top, p.top), std::min(m.bottom, p.bottom)};
    return m;
}

void BarHistory::FindSides() {
    const Shares m = Narrowest();
    const double sides = std::min(m.left, m.right);
    // Known bars stay until the picture reaches into them, dark scenes only widen the black.
    if (sides < sides_) sides_ = sides < 0.01 ? 0.0 : sides;
    // New ones are equally wide at both sides and do not change; the sides of a dark scene differ or move with the picture.
    // Black all around is text on black, as in Bars (kernels.cu).
    if (pairs_.size() < 24 || sides < 0.01 || sides <= sides_ || std::fabs(m.left - m.right) > 0.01 || std::min(m.top, m.bottom) > 0.02)
        return;
    const auto same = [&](const Shares& p) { return p.left - m.left <= 0.005 && p.right - m.right <= 0.005; };
    if (2 * std::count_if(pairs_.begin(), pairs_.end(), same) >= static_cast<std::ptrdiff_t>(pairs_.size())) sides_ = sides;
}

BlackEdges BarHistory::Get(const NetGeometry& g) const {
    if (pairs_.empty()) return {kNoBars, kNoBars, kNoBars, kNoBars};
    const Shares m = Narrowest();
    auto px = [](double share, int n) { return static_cast<int>(share * n + 0.5); };
    return {px(m.left, g.nw), px(m.right, g.nw), px(m.top, g.nh), px(m.bottom, g.nh)};
}

PairStats FinishPairStats(const PairStatsRaw& r) {
    PairStats st;
    const double inner = r.inner ? static_cast<double>(r.inner) : 1.0;
    st.raw_err = r.raw_sum / (3.0 * inner);
    st.warp_err = r.warp_sum / (3.0 * inner);
    st.warp_ratio = st.warp_err / std::max(st.raw_err, 1e-4);
    // Histogram correlation of the normalised histograms (as in realtime.py).
    double sa = 0, sb = 0;
    for (int i = 0; i < kHistBins; ++i) {
        sa += r.hist_a[i];
        sb += r.hist_b[i];
    }
    double ha[kHistBins], hb[kHistBins], ma = 0, mb = 0;
    for (int i = 0; i < kHistBins; ++i) {
        ha[i] = sa > 0 ? r.hist_a[i] / sa : 0;
        hb[i] = sb > 0 ? r.hist_b[i] / sb : 0;
        ma += ha[i];
        mb += hb[i];
    }
    ma /= kHistBins;
    mb /= kHistBins;
    double dot = 0, na = 0, nb = 0;
    for (int i = 0; i < kHistBins; ++i) {
        const double a = ha[i] - ma, b = hb[i] - mb;
        dot += a * b;
        na += a * a;
        nb += b * b;
    }
    st.black_b = sb > 0 ? r.hist_b[0] / sb : 0.0;
    st.hist_corr = dot / std::max(std::sqrt(na) * std::sqrt(nb), 1e-12);
    // Too few windows with texture (fades to black, plain areas) say nothing about the structure.
    st.structure = -1.0;
    if (r.struct_n > 0 && r.struct_n * 20ull >= r.windows) st.structure = r.struct_sum / std::max(r.diff_sum, 1e-9);
    if ((st.raw_err > kAnchorRaw || st.hist_corr < kAnchorHist) && st.structure < kAnchorStructure)
        st.anchor = Anchor(r.thumb[0], r.thumb[1], kAnchorWidth, r.thumb_rows);
    // Quantiles of the motion from its histogram, linear within a bin.
    double moving = 0;
    for (const unsigned int n : r.motion) moving += n;
    auto quantile = [&](double q) {
        const double target = q * moving;
        double cum = 0;
        for (int i = 0; i < kMotionBins; ++i) {
            const double n = r.motion[i];
            if (n > 0 && cum + n >= target) return (i + (target - cum) / n) * (kMotionMax / kMotionBins);
            cum += n;
        }
        return static_cast<double>(kMotionMax);
    };
    st.motion_p50 = moving > 0 ? quantile(0.5) : 0.0;
    st.motion_p95 = moving > 0 ? quantile(0.95) : 0.0;
    if (st.structure < kAnchorStructure && st.motion_p95 < 0.02 && SameButLight(r.thumb[0], r.thumb[1], kAnchorWidth, r.thumb_rows))
        st.structure = 1.0;
    return st;
}

}  // namespace filmfi
