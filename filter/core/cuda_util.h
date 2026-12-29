// Small CUDA helpers: error checks and owning device/host buffers.
#pragma once

#include <cuda_runtime_api.h>

#include <cstddef>
#include <filesystem>
#include <stdexcept>
#include <string>

namespace filmfi {

// Paths are passed as UTF-8 strings: a conversion to the ANSI code page throws for characters it
// does not have (e.g. a Cyrillic user name on a German Windows).
inline std::filesystem::path PathFromUtf8(const std::string& s) {
    return std::filesystem::u8path(s);
}
inline std::string PathToUtf8(const std::filesystem::path& p) {
    return p.u8string();
}

// What the user can do something about; the filter shows it in the picture.
enum class ErrorKind { Other, Memory, Storage, Build };  // video memory; engine folder not writable or full; engine build failed

struct CoreError : std::runtime_error {
    using std::runtime_error::runtime_error;
    CoreError(ErrorKind k, const std::string& msg) : std::runtime_error(msg), kind(k) {}
    ErrorKind kind = ErrorKind::Other;
};

inline void CudaCheck(cudaError_t e, const char* what, const char* file, int line) {
    if (e != cudaSuccess) {
        throw CoreError(e == cudaErrorMemoryAllocation ? ErrorKind::Memory : ErrorKind::Other,
                        std::string(what) + " failed: " + cudaGetErrorString(e) + " (" + file + ":" +
                        std::to_string(line) + ")");
    }
}

#ifndef FILMFI_FILE  // kernels.cu sets it: the CUDA compiler writes the full path of this computer
#define FILMFI_FILE __FILE__
#endif
#define FILMFI_CUDA(x) ::filmfi::CudaCheck((x), #x, FILMFI_FILE, __LINE__)

// Device memory for n elements of T (not initialised).
template <typename T>
class DeviceBuffer {
public:
    DeviceBuffer() = default;
    explicit DeviceBuffer(size_t n) { Alloc(n); }
    ~DeviceBuffer() { Free(); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    DeviceBuffer(DeviceBuffer&& o) noexcept : p_(o.p_), n_(o.n_) { o.p_ = nullptr; o.n_ = 0; }
    DeviceBuffer& operator=(DeviceBuffer&& o) noexcept {
        if (this != &o) {
            Free();
            p_ = o.p_; n_ = o.n_;
            o.p_ = nullptr; o.n_ = 0;
        }
        return *this;
    }

    void Alloc(size_t n) {
        Free();
        if (n) FILMFI_CUDA(cudaMalloc(reinterpret_cast<void**>(&p_), n * sizeof(T)));
        n_ = n;
    }
    void Free() {
        if (p_) cudaFree(p_);
        p_ = nullptr;
        n_ = 0;
    }
    T* get() const { return p_; }
    size_t size() const { return n_; }
    size_t bytes() const { return n_ * sizeof(T); }

private:
    T* p_ = nullptr;
    size_t n_ = 0;
};

// Pitched device memory for a 2D plane (width in bytes x rows).
class DevicePlane {
public:
    DevicePlane() = default;
    ~DevicePlane() { Free(); }
    DevicePlane(const DevicePlane&) = delete;
    DevicePlane& operator=(const DevicePlane&) = delete;
    DevicePlane(DevicePlane&& o) noexcept : p_(o.p_), pitch_(o.pitch_), width_bytes_(o.width_bytes_), rows_(o.rows_), tex_(o.tex_) {
        o.p_ = nullptr;
        o.tex_ = 0;
    }
    DevicePlane& operator=(DevicePlane&& o) noexcept {
        if (this != &o) {
            Free();
            p_ = o.p_; pitch_ = o.pitch_; width_bytes_ = o.width_bytes_; rows_ = o.rows_; tex_ = o.tex_;
            o.p_ = nullptr;
            o.tex_ = 0;
        }
        return *this;
    }

    void Alloc(size_t width_bytes, size_t rows) {
        Free();
        FILMFI_CUDA(cudaMallocPitch(&p_, &pitch_, width_bytes, rows));
        width_bytes_ = width_bytes;
        rows_ = rows;
    }
    // Also as a texture of 8 or 16 bit samples: bilinear, 0..1 (is_signed: -1..1), the border goes on outside.
    void AllocTexture(size_t width_bytes, size_t rows, int channels, int bits, bool is_signed = false) {
        Alloc(width_bytes, rows);
        cudaResourceDesc r{};
        r.resType = cudaResourceTypePitch2D;
        r.res.pitch2D.devPtr = p_;
        r.res.pitch2D.desc = cudaCreateChannelDesc(bits, channels > 1 ? bits : 0, channels > 2 ? bits : 0, channels > 2 ? bits : 0,
                                                     is_signed ? cudaChannelFormatKindSigned : cudaChannelFormatKindUnsigned);
        r.res.pitch2D.width = width_bytes / (static_cast<size_t>(channels) * bits / 8);
        r.res.pitch2D.height = rows;
        r.res.pitch2D.pitchInBytes = pitch_;
        cudaTextureDesc t{};
        t.addressMode[0] = t.addressMode[1] = cudaAddressModeClamp;
        t.filterMode = cudaFilterModeLinear;
        t.readMode = cudaReadModeNormalizedFloat;
        FILMFI_CUDA(cudaCreateTextureObject(&tex_, &r, &t, nullptr));
    }
    void Free() {
        if (tex_) cudaDestroyTextureObject(tex_);
        tex_ = 0;
        if (p_) cudaFree(p_);
        p_ = nullptr;
    }
    void* get() const { return p_; }
    cudaTextureObject_t texture() const { return tex_; }  // 0 without AllocTexture
    size_t pitch() const { return pitch_; }
    size_t width_bytes() const { return width_bytes_; }
    size_t rows() const { return rows_; }

private:
    void* p_ = nullptr;
    size_t pitch_ = 0, width_bytes_ = 0, rows_ = 0;
    cudaTextureObject_t tex_ = 0;
};

// Page-locked host memory (fast, asynchronous copies).
class PinnedBuffer {
public:
    PinnedBuffer() = default;
    explicit PinnedBuffer(size_t bytes) { Alloc(bytes); }
    ~PinnedBuffer() { Free(); }
    PinnedBuffer(const PinnedBuffer&) = delete;
    PinnedBuffer& operator=(const PinnedBuffer&) = delete;

    void Alloc(size_t bytes) {
        Free();
        if (bytes) FILMFI_CUDA(cudaMallocHost(&p_, bytes));
        bytes_ = bytes;
    }
    void Free() {
        if (p_) cudaFreeHost(p_);
        p_ = nullptr;
        bytes_ = 0;
    }
    void* get() const { return p_; }
    size_t bytes() const { return bytes_; }

private:
    void* p_ = nullptr;
    size_t bytes_ = 0;
};

}  // namespace filmfi
