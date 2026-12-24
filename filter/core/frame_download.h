// Copies finished frames from the GPU to ordinary host memory (the renderer's buffers).
//
// CUDA copies to ordinary memory at about a third of the speed of page-locked memory, and the
// renderer's buffers cannot be locked safely: they may be freed at any time. So the frame goes into a
// page-locked buffer of our own in slices, and a few threads copy each finished slice on while the
// next ones are still arriving.
#pragma once

#include <atomic>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <vector>

#include "cuda_util.h"

namespace filmfi {

class FrameDownload {
public:
    FrameDownload() = default;
    ~FrameDownload();
    FrameDownload(const FrameDownload&) = delete;
    FrameDownload& operator=(const FrameDownload&) = delete;

    struct Plane {
        const void* src;  // device
        size_t src_pitch;
        void* dst;  // host
        size_t dst_pitch;
        size_t width_bytes, rows;
    };
    // For frames of at most this size; throws CoreError.
    void Init(size_t frame_bytes);
    bool ready() const { return !threads_.empty(); }
    // Queues the copy on the stream and returns when the whole frame is in dst; throws CoreError.
    void Copy(const Plane (&planes)[2], cudaStream_t stream);

private:
    static constexpr int kThreads = 4;  // with the calling thread
    static constexpr size_t kSliceBytes = size_t(1) << 21;
    struct Slice {
        const unsigned char* src;
        unsigned char* dst;
        size_t dst_pitch, width_bytes, rows;
        cudaEvent_t done;
    };
    void Worker();
    void CopySlices();

    PinnedBuffer staging_;
    size_t bytes_ = 0;
    std::vector<cudaEvent_t> events_;
    std::vector<Slice> slices_;  // of the current frame; not changed while workers are active
    std::atomic<size_t> next_{0};
    std::atomic<int> error_{0};  // cudaError_t
    std::vector<std::thread> threads_;
    std::mutex mu_;
    std::condition_variable start_, idle_;
    uint64_t frame_ = 0;
    int active_ = 0;
    bool stop_ = false;
};

}  // namespace filmfi
