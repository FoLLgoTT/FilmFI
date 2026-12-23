#include "gpu_check.h"

#include <windows.h>

#include "cuda_util.h"

namespace filmfi {

namespace {

// Driver API of nvcuda.dll (cuda.h), found at run time: the DLL is missing without an NVIDIA driver.
GpuInfo QueryGpu() {
    GpuInfo g;
    wchar_t test[32];
    // Tests: FILMFI_TEST_GPU simulates a computer that cannot interpolate.
    if (GetEnvironmentVariableW(L"FILMFI_TEST_GPU", test, 32)) {
        const std::wstring t = test;
        g.driver = t != L"nodriver";
        g.count = t != L"nogpu";
        g.init_error = t == L"nogpu" ? 100 : t == L"error" ? 999 : 0;
        g.cuda = t == L"olddriver" ? 12080 : CUDART_VERSION;
        g.major = t == L"newgpu" ? 99 : t == L"oldgpu" ? 6 : 8;
        g.minor = t == L"oldgpu" ? 1 : 0;
        g.name = t == L"oldgpu" ? "NVIDIA GeForce GTX 1070" : "NVIDIA Test GPU";
        return g;
    }
    const HMODULE dll = LoadLibraryExW(L"nvcuda.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);  // stays loaded
    if (!dll) return g;
    const auto init = reinterpret_cast<int(__stdcall*)(unsigned)>(GetProcAddress(dll, "cuInit"));
    const auto version = reinterpret_cast<int(__stdcall*)(int*)>(GetProcAddress(dll, "cuDriverGetVersion"));
    const auto count = reinterpret_cast<int(__stdcall*)(int*)>(GetProcAddress(dll, "cuDeviceGetCount"));
    const auto device = reinterpret_cast<int(__stdcall*)(int*, int)>(GetProcAddress(dll, "cuDeviceGet"));
    const auto name = reinterpret_cast<int(__stdcall*)(char*, int, int)>(GetProcAddress(dll, "cuDeviceGetName"));
    const auto attribute = reinterpret_cast<int(__stdcall*)(int*, int, int)>(GetProcAddress(dll, "cuDeviceGetAttribute"));
    if (!init || !version || !count || !device || !name || !attribute) return g;
    g.driver = true;
    version(&g.cuda);  // works without cuInit
    g.init_error = init(0);
    if (g.init_error) return g;
    int dev = 0;
    char buf[256] = {};
    if (count(&g.count) || g.count < 1 || device(&dev, 0)) return g;
    if (!name(buf, sizeof(buf) - 1, dev)) g.name = buf;
    attribute(&g.major, 75, dev);  // CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR
    attribute(&g.minor, 76, dev);  // ..._MINOR
    return g;
}

}  // namespace

std::string GpuProblem(const GpuInfo& g) {
    const std::string need = "\nAn NVIDIA GeForce GTX 16, RTX 20 or newer is needed";
    if (!g.driver) return "no NVIDIA GPU or driver found" + need;
    if (g.init_error == 100 || (!g.init_error && g.count < 1)) return "no NVIDIA GPU found" + need;  // CUDA_ERROR_NO_DEVICE
    // The GPU before the driver: a new driver does not help an old GPU.
    const std::string name = g.name.empty() ? "this GPU" : g.name;
    if (g.major && (g.major < 7 || (g.major == 7 && g.minor < 5))) return name + " is not supported" + need;
    // The runtime needs a driver of its own major version.
    if (g.cuda / 1000 < CUDART_VERSION / 1000)
        return "the NVIDIA driver is too old\nPlease install driver " FILMFI_MIN_DRIVER " or newer";
    if (g.init_error) return "the NVIDIA driver does not start (CUDA error " + std::to_string(g.init_error) + ")";
    // Kernels are built for 7.5, 8.x and 12.x (CMAKE_CUDA_ARCHITECTURES); they run on the same major version only.
    if (g.major && g.major != 7 && g.major != 8 && g.major != 12)
        return name + " is not supported\nThis version of FilmFI has no code for this GPU";
    return {};
}

const std::string& GpuProblem() {
    static const std::string problem = GpuProblem(QueryGpu());
    return problem;
}

}  // namespace filmfi
