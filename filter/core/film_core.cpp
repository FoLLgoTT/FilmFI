#include "film_core.h"

#include "texture_reader.h"
#include "texture_writer.h"

#include <cuda_runtime.h>
#include <xmmintrin.h>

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
    if (second_) cudaStreamSynchronize(second_);
    for (auto* v : {&slot_ready_, &pair_ready_, &stats_ready_, &cam_ready_, &repair_ready_})
        for (cudaEvent_t e : *v)
            if (e) cudaEventDestroy(e);
    if (render_idle_) cudaEventDestroy(render_idle_);
    if (grain_ready_) cudaEventDestroy(grain_ready_);
    if (second_done_) cudaEventDestroy(second_done_);
    if (second_) cudaStreamDestroy(second_);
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
    FILMFI_CUDA(cudaStreamCreateWithFlags(&second_, cudaStreamNonBlocking));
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
    events(repair_ready_, cfg.pairs, host_wait);
    FILMFI_CUDA(cudaEventCreateWithFlags(&render_idle_, cudaEventDisableTiming));
    FILMFI_CUDA(cudaEventRecord(render_idle_, render_));
    FILMFI_CUDA(cudaEventCreateWithFlags(&second_done_, cudaEventDisableTiming));
    FILMFI_CUDA(cudaEventRecord(second_done_, second_));

    // Build progress over the engines to build: the encoder takes about a third of the time of the
    // flow network; the second set scales with its network area.
    const bool fast = cfg.second_res > 0 && cfg.second_res < cfg.res;
    struct Job { const std::string* onnx; double res; double weight; bool build; };
    const double fs = fast ? (cfg.second_res / cfg.res) * (cfg.second_res / cfg.res) : 0.0;
    Job jobs[4] = {{&cfg.enc_onnx, cfg.res, 1.0, false}, {&cfg.flow_onnx, cfg.res, 3.0, false},
                   {&cfg.enc_onnx, cfg.second_res, fs, false}, {&cfg.flow_onnx, cfg.second_res, 3.0 * fs, false}};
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
    on_stats_.Alloc(1);
    stats_dev_.Alloc(cfg.pairs + 1);  // and FindPan
    stats_host_.Alloc(sizeof(PairStatsRaw) * (cfg.pairs + 1));
    follow_dev_.Alloc(1);
    follow_host_.Alloc(sizeof(FollowRaw));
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

    // After everything that interpolation cannot do without: if the video memory runs out, it is this level that is missing.
    if (fast) {
        try {
            InitLevel(levels_[1], cfg.second_res, builds[2], builds[3], log);
        } catch (const CoreError& e) {
            if (cfg.build.cancel && *cfg.build.cancel) throw;
            std::destroy_at(&levels_[1]);  // frees what it already has
            new (&levels_[1]) Level();
            cudaGetLastError();
            if (log) log(std::string("second network not loaded, dual network not used: ") + e.what());
        }
    }
    if (total > 0) {
        try {
            RemoveOldEngines(log);
        } catch (const std::exception& e) {  // the engines are loaded: a failed clean-up must not stop them
            if (log) log(std::string("old engines not removed: ") + e.what());
        }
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
    // So are flows of it that StartRepair found and no Repair took (a cut, for example).
    for (Pair& p : pairs_)
        if (p.second_a == slot || p.second_b == slot) p.second_a = p.second_b = -1;
    if (repair_last_ >= 0 && pairs_[repair_last_].b == slot) repair_last_ = -1;  // no pair follows that one any more
    // The slot may still be read by an earlier render.
    FILMFI_CUDA(cudaStreamWaitEvent(stream_, render_idle_, 0));
    FILMFI_CUDA(cudaStreamWaitEvent(stream_, second_done_, 0));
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

void FilmCore::Drain() noexcept {
    cudaStreamSynchronize(stream_);
    if (second_) cudaStreamSynchronize(second_);
}

bool PinHostMemory(void* p, size_t bytes) {
    if (cudaHostRegister(p, bytes, cudaHostRegisterDefault) == cudaSuccess) return true;
    cudaGetLastError();
    return false;
}

void UnpinHostMemory(void* p) {
    if (cudaHostUnregister(p) != cudaSuccess) cudaGetLastError();
}

void FilmCore::Prepare(int slot) { PrepareLevel(slot, 0); }

void FilmCore::PrepareLevel(int slot, int level) {
    Level& lv = levels_[level];
    const cudaStream_t stream = level ? second_ : stream_;
    if (level) FILMFI_CUDA(cudaStreamWaitEvent(second_, slot_ready_.at(slot), 0));
    NetSlot& n = lv.nets[lv.next_net];
    lv.next_net = (lv.next_net + 1) % kNetSlots;
    n.frame = slot;
    LaunchYuvToNet(slots_.at(slot).frame(), lv.geo, coeffs_, n.net.get(), stream);
    lv.enc.SetTensor("img", n.net.get());
    lv.enc.SetTensor("out", n.feat.get());
    lv.enc.Enqueue(stream);
    if (level) FILMFI_CUDA(cudaEventRecord(second_done_, second_));
}

bool FilmCore::HasNet(int slot, int level) const {
    for (const NetSlot& n : levels_[level].nets)
        if (n.frame == slot && slot >= 0) return true;
    return false;
}

const FilmCore::NetSlot& FilmCore::Net(int slot, int level) const {
    for (const NetSlot& n : levels_[level].nets)
        if (n.frame == slot && slot >= 0) return n;
    throw CoreError("FilmCore: frame slot " + std::to_string(slot) + " has no network input");
}

const float* FilmCore::net_input(int slot, int level) const { return Net(slot, level).net.get(); }

void FilmCore::PairDone(int a, int b, int pair, const PictureArea& common) {
    Pair& p = pairs_[pair];
    p.a = a;
    p.b = b;
    p.repaired = p.aligned = false;
    if (motion_pair_ == pair) motion_pair_ = -1;
    if (grain_pair_ == pair) grain_pair_ = -1;
    cam_done_[pair] = false;
    LaunchPairStats(Net(a, 0).net.get(), Net(b, 0).net.get(), p.fm05.get(), levels_[0].geo,
                    bars_.Get(levels_[0].geo), cam_scratch_.get(), stats_dev_.get() + pair, stream_, common);
    FILMFI_CUDA(cudaMemcpyAsync(static_cast<PairStatsRaw*>(stats_host_.get()) + pair, stats_dev_.get() + pair,
                                sizeof(PairStatsRaw), cudaMemcpyDeviceToHost, stream_));
    FILMFI_CUDA(cudaEventRecord(stats_ready_[pair], stream_));
    FILMFI_CUDA(cudaEventRecord(pair_ready_[pair], stream_));
}

void FilmCore::Analyze(int a, int b, int pair) {
    TrtEngine& flow = levels_[0].flow;
    flow.SetTensor("f0", Net(a, 0).feat.get());
    flow.SetTensor("f1", Net(b, 0).feat.get());
    flow.SetTensor("out", pairs_.at(pair).fm05.get());
    flow.Enqueue(stream_);
    PairDone(a, b, pair);
}

void FilmCore::SetPairFlow(int a, int b, const float* host_fm05, int pair) {
    if (a < 0 || b < 0 || a >= static_cast<int>(slots_.size()) || b >= static_cast<int>(slots_.size()))
        throw CoreError("FilmCore: invalid slot");
    Pair& p = pairs_.at(pair);
    FILMFI_CUDA(cudaMemcpyAsync(p.fm05.get(), host_fm05, p.fm05.bytes(), cudaMemcpyHostToDevice, stream_));
    PairDone(a, b, pair);
}

PairStats FilmCore::Stats(int pair) {
    if (pair < 0 || pair >= static_cast<int>(pairs_.size()) || pairs_[pair].a < 0)
        throw CoreError("FilmCore: no statistics for this pair");
    FILMFI_CUDA(cudaEventSynchronize(stats_ready_[pair]));
    const PairStatsRaw& raw = static_cast<const PairStatsRaw*>(stats_host_.get())[pair];
    bars_.Push(raw, levels_[0].geo);
    return FinishPairStats(raw);
}

double FilmCore::AnchorAcross(int first, int second) {
    for (int p : {first, second}) FILMFI_CUDA(cudaEventSynchronize(stats_ready_.at(p)));
    const PairStatsRaw* const raw = static_cast<const PairStatsRaw*>(stats_host_.get());
    if (raw[first].thumb_rows != raw[second].thumb_rows) return -1.0;
    return Anchor(raw[first].thumb[0], raw[second].thumb[1], kAnchorWidth, raw[second].thumb_rows);
}

PairStats FilmCore::FindPan(int a, int b, double overlap, double lead) {
    const size_t own = pairs_.size();  // behind those of the pairs
    PairStatsRaw* const host = static_cast<PairStatsRaw*>(stats_host_.get()) + own;
    LaunchSmallLuma(Net(a, 0).net.get(), Net(b, 0).net.get(), levels_[0].geo, stats_dev_.get() + own, stream_);
    FILMFI_CUDA(cudaMemcpyAsync(host, stats_dev_.get() + own, sizeof(PairStatsRaw), cudaMemcpyDeviceToHost, stream_));
    FILMFI_CUDA(cudaStreamSynchronize(stream_));
    PairStats st;
    st.pan = PanMatch(host->thumb[0], host->thumb[1], kAnchorWidth, host->thumb_rows, &st.pan_x, &st.pan_y, overlap, lead);
    return st;
}

PictureArea FilmCore::Area(const NetGeometry& g) const {
    PictureArea area{0, g.nw, 0, g.nh};
    // Black on all four sides is no bar, as in Bars (kernels.cu).
    const BlackEdges e = bars_.Get(g);
    if (e.left < kNoBars && (std::min(e.left, e.right) * 50 <= g.nw || std::min(e.top, e.bottom) * 50 <= g.nh))
        area = {e.left, g.nw - e.right, e.top, g.nh - e.bottom};
    return area;
}

double FilmCore::Followed(int a, int b, double* shift_x, double* shift_y) {
    const NetGeometry& g = levels_[0].geo;
    LaunchFollow(Net(a, 0).net.get(), Net(b, 0).net.get(), g, Area(g), cam_scratch_.get(), follow_dev_.get(), stream_);
    FILMFI_CUDA(cudaMemcpyAsync(follow_host_.get(), follow_dev_.get(), sizeof(FollowRaw), cudaMemcpyDeviceToHost, stream_));
    FILMFI_CUDA(cudaStreamSynchronize(stream_));
    const FollowRaw& r = *static_cast<const FollowRaw*>(follow_host_.get());
    unsigned int most = 0;  // of the same shift, give or take a step
    for (int y = 1; y < kFollowSide - 1; ++y) {
        for (int x = 1; x < kFollowSide - 1; ++x) {
            unsigned int sum = 0;
            double xx = 0, yy = 0, xy = 0;
            for (int i = -1; i <= 1; ++i) {
                for (int j = -1; j <= 1; ++j) {
                    const int at = (y + i) * kFollowSide + x + j;
                    sum += r.shift[at], xx += r.xx[at], yy += r.yy[at], xy += r.xy[at];
                }
            }
            if (sum > most) {
                const double mean = 0.5 * (xx + yy), spread = std::sqrt(0.25 * (xx - yy) * (xx - yy) + xy * xy);
                if (mean - spread < kFollowCorner * (mean + spread)) continue;
                most = sum;
                if (shift_x) *shift_x = (x - kFollowReach) / 960.0;
                if (shift_y) *shift_y = (y - kFollowReach) / 960.0;
            }
        }
    }
    return r.samples ? static_cast<double>(most) / r.samples : 0.0;
}

bool FilmCore::Align(int a, int b, int pair, double shift_x, double shift_y) {
    Pair& p = pairs_.at(pair);
    if (!align_error_.empty()) return false;
    Level& lv = levels_[0];
    const NetGeometry& g = lv.geo;
    try {
        if (!align_feat_[1].get()) {
            align_net_.Alloc(5 * static_cast<size_t>(g.pw) * g.ph);
            for (DeviceBuffer<unsigned char>& f : align_feat_) f.Alloc(lv.enc.Bytes("out"));
        }
    } catch (const CoreError& e) {  // too little video memory: interpolation goes on without this
        align_net_.Free();
        align_feat_[0].Free();
        cudaGetLastError();  // or the next kernel launch reports it
        align_error_ = e.what();
        return false;
    }
    PictureArea area = Area(g);
    const int dx = static_cast<int>(std::lround(shift_x * g.nw / 2)), dy = static_cast<int>(std::lround(shift_y * g.nw / 2));
    area.dx = dx, area.dy = dy;
    const int frames[2] = {a, b};
    for (int i = 0; i < 2; ++i) {
        LaunchShiftNet(Net(frames[i], 0).net.get(), g, area, i ? -dx : dx, i ? -dy : dy, align_net_.get(), stream_);
        lv.enc.SetTensor("img", align_net_.get());
        lv.enc.SetTensor("out", align_feat_[i].get());
        lv.enc.Enqueue(stream_);
    }
    lv.flow.SetTensor("f0", align_feat_[0].get());
    lv.flow.SetTensor("f1", align_feat_[1].get());
    lv.flow.SetTensor("out", align_net_.get());
    lv.flow.Enqueue(stream_);
    LaunchShiftFlow(align_net_.get(), g, area, dx, dy, p.fm05.get(), stream_);
    PairDone(a, b, pair, area);
    p.aligned = true;
    p.area = area;
    return true;
}

void FilmCore::CameraFit(int pair, bool apply) {
    Pair& p = pairs_.at(pair);
    if (p.a < 0) throw CoreError("FilmCore: CameraFit without Analyze");
    LaunchCameraFit(Net(p.a, 0).net.get(), Net(p.b, 0).net.get(), p.fm05.get(), levels_[0].geo, cfg_.camera, cam_dev_.get(),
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
    const NetGeometry& geo = levels_[0].geo;
    info.valid = s.valid != 0;
    info.inliers = s.inliers;
    info.used = info.valid ? s.used / (static_cast<double>(geo.nw) * geo.nh) : 0.0;
    return info;
}

bool FilmCore::RepairMemory() {
    if (!repair_error_.empty()) return false;
    const NetGeometry &geo = levels_[0].geo, &second = levels_[1].geo;
    try {
        if (!repair_scratch_.get()) {
            repair_geo_ = MakeRepairGeometry(geo);
            repair_dev_.Alloc(pairs_.size());
            repair_host_.Alloc(sizeof(RepairInfo) * pairs_.size());
            const size_t plane = static_cast<size_t>(second.pw) * second.ph;
            for (Pair& q : pairs_) {
                q.second05.Alloc(5 * plane);
                q.weight.Alloc(RepairWeightFloats(repair_geo_));
            }
            second_motion_.Alloc(2 * plane);
            weight_t_.Alloc(repair_geo_.samples());
            repair_scratch_.Alloc(test_fail_repair ? size_t{1} << 45 : RepairScratchFloats(repair_geo_));  // the last one: all are there
        }
    } catch (const CoreError& e) {  // too little video memory: interpolation goes on without this
        for (Pair& q : pairs_) {
            q.second05.Free();
            q.weight.Free();
        }
        second_motion_.Free();
        weight_t_.Free();
        cudaGetLastError();  // or the next kernel launch reports it
        repair_error_ = e.what();
        return false;
    }
    return true;
}

void FilmCore::StartRepair(int a, int b, int pair) {
    Pair& p = pairs_.at(pair);
    if (!has_second() || !RepairMemory()) return;
    for (const int slot : {a, b})
        if (!HasNet(slot, 1)) PrepareLevel(slot, 1);
    // The last frame of this pair slot may still be rendered with the old flows.
    FILMFI_CUDA(cudaStreamWaitEvent(second_, render_idle_, 0));
    TrtEngine& flow = levels_[1].flow;
    flow.SetTensor("f0", Net(a, 1).feat.get());
    flow.SetTensor("f1", Net(b, 1).feat.get());
    flow.SetTensor("out", p.second05.get());
    flow.Enqueue(second_);
    FILMFI_CUDA(cudaEventRecord(second_done_, second_));
    p.second_a = a;
    p.second_b = b;
}

void FilmCore::Repair(int pair) {
    Pair& p = pairs_.at(pair);
    if (p.a < 0 || !has_second()) throw CoreError("FilmCore: this pair cannot be repaired");
    if (p.second_a != p.a || p.second_b != p.b) StartRepair(p.a, p.b, pair);
    p.second_a = p.second_b = -1;
    if (!repair_error_.empty()) return;
    const NetGeometry &geo = levels_[0].geo, &second = levels_[1].geo;
    FILMFI_CUDA(cudaStreamWaitEvent(stream_, second_done_, 0));
    const Pair* const last = repair_last_ >= 0 && repair_last_ != pair ? &pairs_[repair_last_] : nullptr;
    const Pair* const before = last && last->repaired && last->b == p.a ? last : nullptr;
    LaunchRepairMask(Net(p.a, 0).net.get(), Net(p.b, 0).net.get(), p.fm05.get(), geo, p.second05.get(), second, repair_geo_,
                     before ? before->weight.get() : nullptr, repair_scratch_.get(), p.weight.get(), repair_dev_.get() + pair, stream_);
    FILMFI_CUDA(cudaMemcpyAsync(static_cast<RepairInfo*>(repair_host_.get()) + pair, repair_dev_.get() + pair, sizeof(RepairInfo),
                                cudaMemcpyDeviceToHost, stream_));
    FILMFI_CUDA(cudaEventRecord(repair_ready_[pair], stream_));
    FILMFI_CUDA(cudaEventRecord(pair_ready_[pair], stream_));
    if (motion_pair_ == pair) motion_pair_ = -1;
    p.repaired = true;
    repair_last_ = pair;
}

double FilmCore::Repaired(int pair) {
    if (!pairs_.at(pair).repaired) return 0.0;
    FILMFI_CUDA(cudaEventSynchronize(repair_ready_[pair]));
    return static_cast<const RepairInfo*>(repair_host_.get())[pair].taken / static_cast<double>(repair_geo_.samples());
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
    const NetGeometry& geo = levels_[0].geo;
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
    const NetGeometry& geo = levels_[0].geo;
    // Known by the time the pair can be rendered, and saves the work where nothing is repaired.
    const bool repaired = Repaired(pair) > 0.0;
    if (motion_pair_ != pair) {
        LaunchMotion(p.fm05.get(), geo, motion_.get(), render_);
        if (repaired) LaunchMotion(p.second05.get(), levels_[1].geo, second_motion_.get(), render_);
        motion_pair_ = pair;
    }
    const bool halfway = std::fabs(t - 0.5) <= 1e-6, past = t > 1.0;
    if (past) {
        motion_pair_ = -1;  // the motion at this time takes its place
        const auto on = [&](const float* fm05, float* motion, const NetGeometry& g) {
            LaunchMoveOn(fm05, motion, g, Area(g), t, cfg_.derive_iters, soft_fm_.get(), fm_t_.get(), on_stats_.get(), render_);
        };
        on(p.fm05.get(), motion_.get(), geo);
        if (repaired) on(p.second05.get(), second_motion_.get(), levels_[1].geo);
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
    const auto warp = [&](const float* fm05, const float* motion, const NetGeometry& g, const WarpPart& part) {
        const float* fm = fm05;
        if (!halfway) {
            if (past) LaunchMoveOnFlowMask(motion, g, Area(g), t, 1.0 + later, fm_t_.get(), render_);
            else LaunchDeriveFlowMask(fm05, motion, g, t, cfg_.derive_iters, fm_t_.get(), render_);
            fm = fm_t_.get();
        }
        if (p.aligned && t < 1.0) {
            LaunchPanMask(fm, g, p.area, fm_t_.get(), render_);
            fm = fm_t_.get();
        }
        float* mean = nullptr;
        if (soft != SoftEdges::Off) {
            mean = soft_fm_.get();
            LaunchSoftFlowMask(a, b, fm, g, soft, mean, render_, part);
        }
        LaunchWarpYuv(a, b, fm, g, out, render_, mean, soft, grain, part);
    };
    WarpPart part;
    if (repaired) {
        const float* weight = p.weight.get();
        if (!halfway) {
            LaunchMoveRepair(weight, repair_geo_, motion_.get(), geo, second_motion_.get(), levels_[1].geo, t, weight_t_.get(), render_);
            weight = weight_t_.get();
        }
        part = {weight, repair_geo_.w, repair_geo_.h, false};
    }
    warp(p.fm05.get(), motion_.get(), geo, part);
    if (repaired) {
        part.over = true;
        warp(p.second05.get(), second_motion_.get(), levels_[1].geo, part);
    }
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
    LaunchBlendYuv(a, b, static_cast<float>(w), coeffs_, curve, levels_[0].geo, out, render_);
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
    FILMFI_CUDA(cudaStreamSynchronize(second_));
    FILMFI_CUDA(cudaStreamSynchronize(render_));
}

namespace {
constexpr float kDark = 20.0f / 255.0f;  // up to here black bars

// The picture without black bars, and without their half covered edge samples: [left, right) x [top, bottom).
struct Area {
    int left = 0, right = 0, top = 0, bottom = 0;
};
Area Picture(const float* a, const float* b, int width, int rows) {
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
    Area r;
    range(per_col, &r.left, &r.right);
    range(per_row, &r.top, &r.bottom);
    return r;
}

// Gaussian over `radius` samples to each side, mirrored at the edges (radius below w and h).
std::vector<float> Smooth(const std::vector<float>& in, int w, int h, float sigma, int radius) {
    std::vector<float> gauss(radius + 1);
    float total = 0;
    for (int i = 0; i <= radius; ++i) total += (i ? 2.0f : 1.0f) * (gauss[i] = std::exp(-0.5f * static_cast<float>(i * i) / (sigma * sigma)));
    for (float& g : gauss) g /= total;
    auto mirror = [](int i, int n) { return i < 0 ? -i : i >= n ? 2 * n - 2 - i : i; };
    std::vector<float> tmp(in.size()), out(in.size());
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            float s = gauss[0] * in[y * w + x];
            for (int i = 1; i <= radius; ++i) s += gauss[i] * (in[y * w + mirror(x - i, w)] + in[y * w + mirror(x + i, w)]);
            tmp[y * w + x] = s;
        }
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            float s = gauss[0] * tmp[y * w + x];
            for (int i = 1; i <= radius; ++i) s += gauss[i] * (tmp[mirror(y - i, h) * w + x] + tmp[mirror(y + i, h) * w + x]);
            out[y * w + x] = s;
        }
    return out;
}

// How clearly the best shift of b against a stands out (see Anchor).
double ShiftMatch(const float* a, const float* b, int width, int rows) {
    constexpr int kFar = 4, kBlur = 4;
    constexpr float kFlat = 2.0f / 255.0f;
    const auto [left, right, top, bottom] = Picture(a, b, width, rows);
    const int w = right - left, h = bottom - top;
    if (w < 50 || h < 12) return -1.0;  // narrower, there are too few shifts to compare with
    // Each sample without its local mean and contrast (Gaussian, sigma 1 sample).
    const size_t n = static_cast<size_t>(w) * h;
    auto blur = [&](const std::vector<float>& in) { return Smooth(in, w, h, 1.0f, kBlur); };
    auto detail = [&, left = left, top = top](const float* in) {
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

double PanMatch(const float* a, const float* b, int width, int rows, double* shift_x, double* shift_y, double overlap, double lead) {
    constexpr int kFar = 8, kBroad = 18;
    constexpr double kFlat = 2.0 / 255.0;
    const Area r = Picture(a, b, width, rows);
    const int w = r.right - r.left, h = r.bottom - r.top;
    if (w < 50 || h <= kBroad) return -1.0;
    const size_t n = static_cast<size_t>(w) * h;
    // One picture without its broad differences in brightness, and with their sums over every rectangle from the corner.
    struct Part {
        std::vector<float> v;
        std::vector<double> sum, square;
    };
    const auto part = [&](const float* in) {
        Part p;
        p.v.resize(n);
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x) p.v[y * w + x] = in[(y + r.top) * width + x + r.left];
        const std::vector<float> broad = Smooth(p.v, w, h, 6.0f, kBroad);
        for (size_t i = 0; i < n; ++i) p.v[i] -= broad[i];
        p.v = Smooth(p.v, w, h, 1.0f, 3);
        p.sum.assign(static_cast<size_t>(w + 1) * (h + 1), 0.0);
        p.square = p.sum;
        for (int y = 0; y < h; ++y) {
            double s = 0, q = 0;
            for (int x = 0; x < w; ++x) {
                const double v = p.v[y * w + x];
                const size_t i = static_cast<size_t>(y + 1) * (w + 1) + x + 1;
                p.sum[i] = p.sum[i - w - 1] + (s += v);
                p.square[i] = p.square[i - w - 1] + (q += v * v);
            }
        }
        return p;
    };
    const auto over = [w](const std::vector<double>& s, int x, int y, int ww, int hh) {
        const size_t top = static_cast<size_t>(y) * (w + 1) + x, bottom = top + static_cast<size_t>(hh) * (w + 1);
        return s[bottom + ww] - s[bottom] - s[top + ww] + s[top];
    };
    const Part pa = part(a), pb = part(b);
    const int cols = 2 * w - 1, lines = 2 * h - 1;
    std::vector<double> score(static_cast<size_t>(cols) * lines, -1.0);
    size_t best = static_cast<size_t>(h - 1) * cols + w - 1;
    for (int dy = 1 - h; dy < h; ++dy) {
        for (int dx = 1 - w; dx < w; ++dx) {
            const int ww = w - std::abs(dx), hh = h - std::abs(dy);
            const double count = static_cast<double>(ww) * hh;
            if (count < overlap * static_cast<double>(n)) continue;
            const int ax = std::max(0, dx), ay = std::max(0, dy), bx = std::max(0, -dx), by = std::max(0, -dy);
            double ab = 0;
            for (int y = 0; y < hh; ++y) {
                const float* u = &pa.v[(y + ay) * w + ax];
                const float* v = &pb.v[(y + by) * w + bx];
                __m128 s = _mm_setzero_ps();
                int x = 0;
                for (; x + 4 <= ww; x += 4) s = _mm_add_ps(s, _mm_mul_ps(_mm_loadu_ps(u + x), _mm_loadu_ps(v + x)));
                alignas(16) float four[4];
                _mm_store_ps(four, s);
                float rest = four[0] + four[1] + four[2] + four[3];
                for (; x < ww; ++x) rest += u[x] * v[x];
                ab += rest;
            }
            const double sa = over(pa.sum, ax, ay, ww, hh), sb = over(pb.sum, bx, by, ww, hh), flat = kFlat * kFlat * count;
            const double aa = std::max(over(pa.square, ax, ay, ww, hh) - sa * sa / count, 0.0) + flat;
            const double bb = std::max(over(pb.square, bx, by, ww, hh) - sb * sb / count, 0.0) + flat;
            const size_t i = static_cast<size_t>(dy + h - 1) * cols + (dx + w - 1);
            score[i] = (ab - sa * sb / count) / std::sqrt(aa * bb);
            if (score[i] > score[best]) best = i;
        }
    }
    const int bx = static_cast<int>(best % cols), by = static_cast<int>(best / cols);
    if (std::hypot(bx - (w - 1), by - (h - 1)) < kPanLeast * w) return 0.0;
    if (shift_x) *shift_x = static_cast<double>(bx - (w - 1)) / width;
    if (shift_y) *shift_y = static_cast<double>(by - (h - 1)) / width;
    double other = -1.0;
    for (int y = 0; y < lines; ++y)
        for (int x = 0; x < cols; ++x)
            if (std::max(std::abs(y - by), std::abs(x - bx)) >= kFar) other = std::max(other, score[static_cast<size_t>(y) * cols + x]);
    return std::min(score[best], lead * (score[best] - other));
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
    st.held = r.held_n ? static_cast<double>(r.held) / r.held_n : 0.0;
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
    if (st.anchor >= 0 && st.warp_ratio > kPanRatio && st.motion_p50 >= kPanMotion) 
        st.pan = PanMatch(r.thumb[0], r.thumb[1], kAnchorWidth, r.thumb_rows, &st.pan_x, &st.pan_y);
    if (st.structure < kAnchorStructure && st.motion_p95 < 0.02 && SameButLight(r.thumb[0], r.thumb[1], kAnchorWidth, r.thumb_rows))
        st.structure = 1.0;
    return st;
}

}  // namespace filmfi
