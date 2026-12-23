// TensorRT engine: build from ONNX on the user's machine (cached as a file), load, execute.
#pragma once

#include <cuda_runtime_api.h>

#include <atomic>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace nvinfer1 {
class IRuntime;
class ICudaEngine;
class IExecutionContext;
class IRuntimeCache;
}  // namespace nvinfer1

namespace filmfi {

// Receives TensorRT messages (warnings and errors) and core messages.
using LogFn = std::function<void(const std::string&)>;

struct BuildOptions {
    int optimization_level = 3;
    int net_w = 0, net_h = 0;  // network size (multiples of 16); the ONNX files leave it open
    size_t workspace_bytes = size_t(1) << 30;
    const std::atomic<bool>* cancel = nullptr;  // set to true to abort a running build
    // Called during a build with its progress, 0..1, never decreasing (from TensorRT's phases).
    std::function<void(double)> progress;
};

class TrtEngine {
public:
    TrtEngine();
    ~TrtEngine();
    TrtEngine(const TrtEngine&) = delete;
    TrtEngine& operator=(const TrtEngine&) = delete;

    // Builds a serialized engine from an ONNX file for the size in opt; throws CoreError on failure.
    static void RemoveStaleTemps(const std::filesystem::path& dir);
    static void Build(const std::string& onnx_path, const std::string& engine_path, const BuildOptions& opt,
                      const LogFn& log);

    // Loads an engine file, or builds it first if it does not exist.
    void LoadOrBuild(const std::string& onnx_path, const std::string& engine_path, const BuildOptions& opt,
                     const LogFn& log);

    // Number of elements of an I/O tensor (fixed shapes only).
    size_t Elements(const char* name) const;
    // Size in bytes of an I/O tensor (float32 or float16).
    size_t Bytes(const char* name) const;
    std::vector<long long> Shape(const char* name) const;
    std::vector<std::string> TensorNames() const;
    // Whether the engine has an I/O tensor of this name (ONNX export drops unused inputs).
    bool Has(const char* name) const;

    // Binds a float32 or float16 tensor.
    void SetTensor(const char* name, void* device_ptr);
    // Runs the engine. From the second run with the same tensor addresses on, the run is replayed
    // from a CUDA graph captured for those addresses (less launch overhead). Must not be called while another stream of the thread is being captured.
    void Enqueue(cudaStream_t s);

    // Engine file name tag: TensorRT version and GPU, e.g. "trt1.8.2_sm86".
    static std::string Tag(int device);

private:
    struct Logger;  // process-wide, see trt_engine.cpp
    nvinfer1::IRuntime* runtime_ = nullptr;
    nvinfer1::ICudaEngine* engine_ = nullptr;
    nvinfer1::IExecutionContext* ctx_ = nullptr;
    nvinfer1::IRuntimeCache* cache_ = nullptr;  // compiled GPU code, must outlive ctx_
    std::map<std::string, void*> bound_;                  // tensor name -> address
    std::map<std::map<std::string, void*>, int> seen_;    // runs per address set before capture
    std::map<std::map<std::string, void*>, cudaGraphExec_t> graphs_;
    bool graphs_off_ = false;
};

}  // namespace filmfi
