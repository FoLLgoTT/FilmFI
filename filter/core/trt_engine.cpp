#include "trt_engine.h"

#include "cuda_util.h"

#include <NvInfer.h>
#include <NvOnnxParser.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <mutex>
#include <thread>
#include <utility>

namespace filmfi {

using namespace nvinfer1;

// TensorRT keeps the first logger it is given for the whole process, so there is exactly one.
struct TrtEngine::Logger : ILogger {
    std::mutex mutex;
    LogFn fn;
    void Set(const LogFn& f) {
        std::lock_guard<std::mutex> lock(mutex);
        fn = f;
    }
    void log(Severity severity, const AsciiChar* msg) noexcept override {
        if (severity > Severity::kWARNING) return;
        try {
            std::lock_guard<std::mutex> lock(mutex);
            if (fn) fn(std::string(severity <= Severity::kERROR ? "TensorRT error: " : "TensorRT: ") + msg);
        } catch (...) {
        }
    }
    static Logger& Get() {
        static Logger instance;
        return instance;
    }
};

template <typename T>
struct TrtDeleter {
    void operator()(T* p) const { delete p; }
};
template <typename T>
using TrtPtr = std::unique_ptr<T, TrtDeleter<T>>;

namespace {

bool IsFloat(DataType t) { return t == DataType::kFLOAT || t == DataType::kHALF; }

// Lets a running build be aborted (e.g. when the player closes during the first start) and reports
// its progress. TensorRT reports nested phases with step counts, but nearly all of the time goes into
// two of them (standard TensorRT, IFRNet on an RTX 3060 Ti; TensorRT for RTX builds in about a second
// without them, so its progress jumps to the end): "Timing graph nodes" (about 70 %, one step
// per layer group) and "Timing tensor reformats" (about 25 %). The progress follows their steps:
// 0-5 % before, 5-75 % and 75-95 % during them, then 95-99 %; 100 % once the engine is written.
class BuildMonitor : public IProgressMonitor {
public:
    BuildMonitor(const std::atomic<bool>* cancel, std::function<void(double)> progress, LogFn log)
        : cancel_(cancel), progress_(std::move(progress)), log_(std::move(log)) {}
    void phaseStart(const char* name, const char* parent, int32_t steps) noexcept override {
        try {
            std::lock_guard<std::mutex> lock(mu_);
            const std::string n = name;
            if (n == kNodes) Enter(1, steps);
            else if (n == kReformats) Enter(2, steps);
            else if (stage_ == 0 && !parent) Set(0.02);
            if (log_ && debug_ && n != "Measuring tactic time" && n != "Evaluating tactic times" &&
                n != "Computing reformatting costs")
                log_("TensorRT phase " + n + " in " + (parent ? parent : "-") + " (" + std::to_string(steps) +
                     " steps)");
        } catch (...) {
        }
    }
    bool stepComplete(const char* name, int32_t step) noexcept override {
        try {
            std::lock_guard<std::mutex> lock(mu_);
            const std::string n = name;
            const double f = steps_ > 0 ? (std::min)(1.0, (step + 1.0) / steps_) : 0.0;
            if (n == kNodes && stage_ == 1) Set(0.05 + 0.70 * f);
            else if (n == kReformats && stage_ == 2) Set(0.75 + 0.20 * f);
        } catch (...) {
        }
        return !(cancel_ && cancel_->load());
    }
    void phaseFinish(const char* name) noexcept override {
        try {
            std::lock_guard<std::mutex> lock(mu_);
            const std::string n = name;
            if (n == kNodes) Set(0.75);
            else if (n == kReformats) {
                stage_ = 3;
                Set(0.95);
            } else if (stage_ == 3) {
                Set((std::min)(0.99, best_ + 0.01));
            }
        } catch (...) {
        }
    }

private:
    static constexpr const char* kNodes = "Timing graph nodes";
    static constexpr const char* kReformats = "Timing tensor reformats";
    void Enter(int stage, int steps) {
        stage_ = (std::max)(stage_, stage);
        steps_ = steps > 0 ? steps : 1;
        Set(stage == 1 ? 0.05 : 0.75);
    }
    void Set(double f) {
        if (!progress_ || f <= best_) return;
        best_ = (std::min)(f, 0.99);
        if (debug_ && log_ && best_ >= logged_ + 0.05) {
            logged_ = best_;
            log_("TensorRT build progress " + std::to_string(static_cast<int>(best_ * 100)) + " %");
        }
        progress_(best_);
    }
    const std::atomic<bool>* cancel_;
    std::function<void(double)> progress_;
    LogFn log_;
#pragma warning(suppress : 4996)  // getenv: only read, never kept
    const bool debug_ = std::getenv("FILMFI_LOG_BUILD") != nullptr;
    std::mutex mu_;
    int stage_ = 0;  // 0 before timing, 1 graph nodes, 2 reformats, 3 after
    int steps_ = 1;
    double best_ = 0, logged_ = 0;
};

}  // namespace

TrtEngine::TrtEngine() = default;

TrtEngine::~TrtEngine() {
    for (auto& g : graphs_) cudaGraphExecDestroy(g.second);
    delete ctx_;
    delete cache_;
    delete engine_;
    delete runtime_;
}

static std::vector<char> ReadFile(const std::string& path) {
    std::ifstream f(PathFromUtf8(path), std::ios::binary);
    if (!f) throw CoreError("cannot read " + path);
    return std::vector<char>(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
}

// Own temp name per write: two builds of the same engine (the dialog's "build now" while a player
// builds, two players) wrote the same .tmp before and could interleave (review 21 Dec 2026).
static std::string TempName(const std::string& path) {
    return path + "." +
           std::to_string(std::hash<std::thread::id>{}(std::this_thread::get_id()) ^
                          static_cast<size_t>(std::chrono::steady_clock::now().time_since_epoch().count())) +
           ".tmp";
}

// The compiled GPU code next to the engine only saves time: no error here may stop the loading.
static void LoadCache(IRuntimeCache& cache, const std::string& path, const LogFn& log) {
    std::error_code ec;
    if (!std::filesystem::exists(PathFromUtf8(path), ec)) return;
    try {
        const std::vector<char> data = ReadFile(path);
        if (!data.empty() && cache.deserialize(data.data(), data.size())) return;
        if (log) log("GPU code in " + path + " does not fit, compiling it again");
    } catch (const std::exception& e) {
        if (log) log(std::string("GPU code not loaded, compiling it again: ") + e.what());
    }
}

// Through a temp file, so that no other player reads a half-written one.
static void SaveCache(IRuntimeCache& cache, const std::string& path, const LogFn& log) {
    try {
        const TrtPtr<IHostMemory> data(cache.serialize());
        if (!data) return;
        const std::filesystem::path tmp = PathFromUtf8(TempName(path));
        std::ofstream f(tmp, std::ios::binary);
        f.write(static_cast<const char*>(data->data()), static_cast<std::streamsize>(data->size()));
        f.close();  // the last block is written here
        std::error_code ec;
        if (f) std::filesystem::rename(tmp, PathFromUtf8(path), ec);
        if (f && !ec) return;
        std::filesystem::remove(tmp, ec);
        if (log) log("GPU code not saved: cannot write " + path);
    } catch (const std::exception& e) {
        if (log) log(std::string("GPU code not saved: ") + e.what());
    }
}

// The engine folder must take the engine: checked before the build.
static void CheckEngineFolder(const std::filesystem::path& dir, const std::string& temp_name) {
    constexpr uintmax_t kNeeded = 100u << 20;  // an engine has about 40 MB
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    const auto space = std::filesystem::space(dir, ec);
    if (!ec && space.available < kNeeded)
        throw CoreError(ErrorKind::Storage, "disk full: " + PathToUtf8(dir) + " (" + std::to_string(space.available >> 20) + " MB free)");
    const std::filesystem::path probe = PathFromUtf8(temp_name);
    std::ofstream f(probe, std::ios::binary);
    f << "test";
    f.close();
    const bool ok = !f.fail();
    std::filesystem::remove(probe, ec);
    if (!ok) throw CoreError(ErrorKind::Storage, "cannot write to " + PathToUtf8(dir));
}

void TrtEngine::Build(const std::string& onnx_path, const std::string& engine_path, const BuildOptions& opt,
                      const LogFn& log) {
    Logger& logger = Logger::Get();
    logger.Set(log);
    const std::filesystem::path engine_file = PathFromUtf8(engine_path);
    const std::string tmp = TempName(engine_path);
    CheckEngineFolder(engine_file.parent_path(), tmp);
    TrtPtr<IBuilder> builder(createInferBuilder(logger));
    if (!builder) throw CoreError(ErrorKind::Build, "TensorRT: createInferBuilder failed");
    // The network computes with the types in the ONNX file (export_onnx.py: fp16, flows and warping fp32).
    TrtPtr<INetworkDefinition> net(builder->createNetworkV2(0));
    TrtPtr<nvonnxparser::IParser> parser(nvonnxparser::createParser(*net, logger));
    const std::vector<char> model = ReadFile(onnx_path);  // parseFromFile takes no UTF-8 path
    if (!parser->parse(model.data(), model.size())) {
        std::string msg = "TensorRT: cannot parse " + onnx_path;
        for (int i = 0; i < parser->getNbErrors(); ++i) msg += std::string("\n  ") + parser->getError(i)->desc();
        throw CoreError(msg);
    }
    // The models leave width and height open (export_onnx.py). They are set here, so the engine has
    // a fixed size: no dynamic shapes at run time.
    for (int i = 0; i < net->getNbInputs(); ++i) {
        ITensor* in = net->getInput(i);
        const std::string name = in->getName();
        if (name == "t") continue;
        const int k = name == "img" ? 1 : 16;  // picture, or features at 1/16 of its size
        Dims d = in->getDimensions();
        if (d.nbDims != 4 || d.d[2] != -1 || d.d[3] != -1 || opt.net_w < 16 || opt.net_h < 16 || opt.net_w % 16 || opt.net_h % 16)
            throw CoreError("TensorRT: unexpected model or network size: " + onnx_path);
        d.d[2] = opt.net_h / k;
        d.d[3] = opt.net_w / k;
        in->setDimensions(d);
    }
    TrtPtr<IBuilderConfig> cfg(builder->createBuilderConfig());
    cfg->setMemoryPoolLimit(MemoryPoolType::kWORKSPACE, opt.workspace_bytes);
    // For this GPU only: smaller and possibly faster than the default (one engine for Ampere and later).
    cfg->setNbComputeCapabilities(1);
    cfg->setComputeCapability(ComputeCapability::kCURRENT, 0);
    cfg->setBuilderOptimizationLevel(opt.optimization_level);
    BuildMonitor monitor(opt.cancel, opt.progress, log);
    cfg->setProgressMonitor(&monitor);
    TrtPtr<IHostMemory> data(builder->buildSerializedNetwork(*net, *cfg));
    if (opt.cancel && opt.cancel->load()) throw CoreError("TensorRT: engine build cancelled");
    if (!data) {
        // TensorRT gives no reason; with little free video memory that is the likely one.
        size_t free_bytes = 0, total_bytes = 0;
        const bool low = cudaMemGetInfo(&free_bytes, &total_bytes) == cudaSuccess && free_bytes < (size_t(1) << 30);
        throw CoreError(low ? ErrorKind::Memory : ErrorKind::Build,
                        "TensorRT: engine build failed for " + onnx_path + " (" + std::to_string(free_bytes >> 20) + " MB video memory free)");
    }
    RemoveStaleTemps(engine_file.parent_path());
    {
        std::ofstream f(PathFromUtf8(tmp), std::ios::binary);
        f.write(static_cast<const char*>(data->data()), static_cast<std::streamsize>(data->size()));
        f.close();  // the last block is written here: check only afterwards (disk full)
        if (!f) {
            std::error_code ec;
            std::filesystem::remove(PathFromUtf8(tmp), ec);
            throw CoreError(ErrorKind::Storage, "cannot write " + tmp);
        }
    }
    std::error_code ec;
    std::filesystem::rename(PathFromUtf8(tmp), engine_file, ec);  // a half-written engine is never picked up
    if (ec) {
        // The other build finished first and its engine is in use: keep that one.
        std::filesystem::remove(PathFromUtf8(tmp), ec);
        if (!std::filesystem::exists(engine_file)) throw CoreError(ErrorKind::Storage, "cannot rename " + tmp + " to " + engine_path);
    }
    if (opt.progress) opt.progress(1.0);
}

// Temp files of builds that never finished (process killed while writing; the names are unique
// since 21 Dec 2026, so nothing overwrites them). Older than an hour: no build still writes them.
void TrtEngine::RemoveStaleTemps(const std::filesystem::path& dir) {
    std::error_code ec;
    const auto now = std::filesystem::file_time_type::clock::now();
    for (const auto& e : std::filesystem::directory_iterator(dir, ec)) {
        if (e.path().extension() != ".tmp") continue;
        std::error_code ec2;
        const auto t = std::filesystem::last_write_time(e.path(), ec2);
        if (!ec2 && now - t > std::chrono::hours(1)) std::filesystem::remove(e.path(), ec2);
    }
}

void TrtEngine::LoadOrBuild(const std::string& onnx_path, const std::string& engine_path, const BuildOptions& opt,
                            const LogFn& log) {
    Logger::Get().Set(log);
    const std::filesystem::path engine_file = PathFromUtf8(engine_path);
    if (!std::filesystem::exists(engine_file)) {
        if (log) log("building engine " + engine_path);
        Build(onnx_path, engine_path, opt, log);
    }
    if (!runtime_) runtime_ = createInferRuntime(Logger::Get());
    if (!runtime_) throw CoreError("TensorRT: createInferRuntime failed");
    for (int attempt = 0; attempt < 2 && !engine_; ++attempt) {
        if (attempt > 0) {
            // The file could not be loaded. Too little free video memory (e.g. next to the
            // renderer at 4K) is not the file's fault: keep it and fail this time. Otherwise it is
            // damaged or from another TensorRT version: it is kept as .bad and built again once,
            // without the progress display (its share of the progress bar is 0, it would stand
            // still). Second review, 21 Dec 2026.
            size_t free_bytes = 0, total_bytes = 0;
            const auto size = std::filesystem::file_size(engine_file);
            if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess || free_bytes < 2 * size + (size_t(512) << 20))
                throw CoreError(ErrorKind::Memory, "TensorRT: cannot load " + engine_path + " (" + std::to_string(free_bytes >> 20) +
                                " MB video memory free)");
            if (log) log("cannot load " + engine_path + ", keeping it as .bad and building it again");
            std::error_code ec;
            std::filesystem::rename(engine_file, PathFromUtf8(engine_path + ".bad"), ec);
            if (ec) std::filesystem::remove(engine_file, ec);
            BuildOptions quiet = opt;
            quiet.progress = nullptr;
            Build(onnx_path, engine_path, quiet, log);
        }
        const std::vector<char> data = ReadFile(engine_path);
        // An empty file (power loss after writing) is damaged like any other.
        if (!data.empty()) engine_ = runtime_->deserializeCudaEngine(data.data(), data.size());
    }
    if (!engine_) throw CoreError("TensorRT: cannot load " + engine_path);
    // The GPU code is compiled here (a few seconds), and kept next to the engine for the next start.
    TrtPtr<IRuntimeConfig> rt(engine_->createRuntimeConfig());
    if (!rt) throw CoreError("TensorRT: createRuntimeConfig failed");
    cache_ = rt->createRuntimeCache();
    if (cache_) {
        LoadCache(*cache_, engine_path + ".cache", log);
        rt->setRuntimeCache(*cache_);
    }
    rt->setCudaGraphStrategy(CudaGraphStrategy::kDISABLED);  // Enqueue captures its own graphs
    ctx_ = engine_->createExecutionContext(rt.get());
    if (ctx_ && cache_ && cache_->hasUnserializedChanges()) SaveCache(*cache_, engine_path + ".cache", log);
    if (!ctx_) throw CoreError(ErrorKind::Memory, "TensorRT: createExecutionContext failed");
}

size_t TrtEngine::Elements(const char* name) const {
    const Dims d = engine_->getTensorShape(name);
    if (d.nbDims < 0) throw CoreError(std::string("TensorRT: unknown tensor ") + name);
    size_t n = 1;
    for (int i = 0; i < d.nbDims; ++i) {
        if (d.d[i] < 0) throw CoreError(std::string("TensorRT: dynamic shape not supported: ") + name);
        n *= static_cast<size_t>(d.d[i]);
    }
    return n;
}

size_t TrtEngine::Bytes(const char* name) const {
    const DataType t = engine_->getTensorDataType(name);
    if (!IsFloat(t)) throw CoreError(std::string("TensorRT: tensor is not float32/float16: ") + name);
    return Elements(name) * (t == DataType::kHALF ? 2 : 4);
}

std::vector<long long> TrtEngine::Shape(const char* name) const {
    const Dims d = engine_->getTensorShape(name);
    if (d.nbDims < 0) throw CoreError(std::string("TensorRT: unknown tensor ") + name);
    return std::vector<long long>(d.d, d.d + d.nbDims);
}

bool TrtEngine::Has(const char* name) const {
    for (int i = 0; i < engine_->getNbIOTensors(); ++i)
        if (std::string(engine_->getIOTensorName(i)) == name) return true;
    return false;
}

std::vector<std::string> TrtEngine::TensorNames() const {
    std::vector<std::string> r;
    for (int i = 0; i < engine_->getNbIOTensors(); ++i) r.emplace_back(engine_->getIOTensorName(i));
    return r;
}

void TrtEngine::SetTensor(const char* name, void* device_ptr) {
    if (!IsFloat(engine_->getTensorDataType(name)))
        throw CoreError(std::string("TensorRT: tensor is not float32/float16: ") + name);
    if (!ctx_->setTensorAddress(name, device_ptr)) throw CoreError(std::string("TensorRT: cannot bind ") + name);
    bound_[name] = device_ptr;
}

void TrtEngine::Enqueue(cudaStream_t s) {
    if (!graphs_off_) {
        if (auto it = graphs_.find(bound_); it != graphs_.end()) {
            FILMFI_CUDA(cudaGraphLaunch(it->second, s));
            return;
        }
        // The first run with these addresses runs directly (TensorRT may allocate or initialise on
        // it); the second is captured.
        if (seen_[bound_]++ >= 1) {
            cudaGraph_t g = nullptr;
            cudaGraphExec_t exec = nullptr;
            bool ok = cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal) == cudaSuccess;
            const bool enq = ok && ctx_->enqueueV3(s);
            if (ok) ok = cudaStreamEndCapture(s, &g) == cudaSuccess && enq;
            if (ok) ok = cudaGraphInstantiate(&exec, g, 0) == cudaSuccess;
            if (g) cudaGraphDestroy(g);
            if (ok) {
                graphs_[bound_] = exec;
                FILMFI_CUDA(cudaGraphLaunch(exec, s));
                return;
            }
            // Not capturable: run directly from now on.
            cudaGetLastError();
            if (exec) cudaGraphExecDestroy(exec);
            graphs_off_ = true;
        }
    }
    if (!ctx_->enqueueV3(s)) throw CoreError("TensorRT: enqueueV3 failed");
}

std::string TrtEngine::Tag(int device) {
    cudaDeviceProp p{};
    FILMFI_CUDA(cudaGetDeviceProperties(&p, device));
    const int v = getInferLibVersion();  // e.g. 10802 = 1.8.2
    return "trt" + std::to_string(v / 10000) + "." + std::to_string(v / 100 % 100) + "." + std::to_string(v % 100) +
           "_sm" + std::to_string(p.major) + std::to_string(p.minor);
}

}  // namespace filmfi
