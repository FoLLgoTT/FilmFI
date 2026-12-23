// Checks before the core is loaded whether the GPU and its driver can run it.
#pragma once

#include <string>

// Oldest driver branch that runs CUDA 13 programs (NVIDIA's CUDA compatibility guide).
#define FILMFI_MIN_DRIVER "580"

namespace filmfi {

struct GpuInfo {
    bool driver = false;        // NVIDIA's CUDA driver (nvcuda.dll) is installed
    int init_error = 0;         // cuInit, 0: ok
    int cuda = 0;               // CUDA version of the driver, e.g. 13050
    int count = 0;              // GPUs
    int major = 0, minor = 0;   // compute capability of the GPU in use (the first one)
    std::string name;
};

// Empty if the GPU can be used, else the reason as one or two lines of UTF-8 text (it follows
// "FilmFI: no interpolation, " in the picture).
std::string GpuProblem(const GpuInfo& gpu);
// The same for this computer; asked once per process. Uses the driver itself, not the CUDA
// runtime, which gives no details with an old driver or GPU.
const std::string& GpuProblem();

}  // namespace filmfi
