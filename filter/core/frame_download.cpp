#include "frame_download.h"

#include <algorithm>
#include <cstring>

namespace filmfi {

void FrameDownload::Init(size_t frame_bytes) {
    staging_.Alloc(frame_bytes);
    bytes_ = frame_bytes;
    for (int i = 1; i < kThreads; ++i) threads_.emplace_back([this] { Worker(); });
}

FrameDownload::~FrameDownload() {
    {
        std::lock_guard<std::mutex> lock(mu_);
        stop_ = true;
    }
    start_.notify_all();
    for (std::thread& t : threads_) t.join();
    for (cudaEvent_t e : events_) cudaEventDestroy(e);
}

void FrameDownload::Copy(const Plane (&planes)[2], cudaStream_t stream) {
    slices_.clear();
    size_t at = 0;
    for (const Plane& p : planes) {
        const size_t step = (std::max)(size_t(1), kSliceBytes / p.width_bytes);
        for (size_t row = 0; row < p.rows; row += step) {
            const size_t rows = (std::min)(step, p.rows - row);
            if (at + rows * p.width_bytes > bytes_) throw CoreError("FrameDownload: frame larger than at Init");
            if (slices_.size() == events_.size()) {
                cudaEvent_t e = nullptr;
                FILMFI_CUDA(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
                events_.push_back(e);
            }
            unsigned char* host = static_cast<unsigned char*>(staging_.get()) + at;
            const cudaEvent_t done = events_[slices_.size()];
            FILMFI_CUDA(cudaMemcpy2DAsync(host, p.width_bytes, static_cast<const unsigned char*>(p.src) + row * p.src_pitch,
                                          p.src_pitch, p.width_bytes, rows, cudaMemcpyDeviceToHost, stream));
            FILMFI_CUDA(cudaEventRecord(done, stream));
            slices_.push_back({host, static_cast<unsigned char*>(p.dst) + row * p.dst_pitch, p.dst_pitch, p.width_bytes, rows, done});
            at += rows * p.width_bytes;
        }
    }
    if (slices_.empty()) return;
    FILMFI_CUDA(cudaEventSynchronize(slices_[0].done));  // the frame is rendered: only now wake the others
    next_ = 0;
    error_ = 0;
    {
        std::lock_guard<std::mutex> lock(mu_);
        active_ = static_cast<int>(threads_.size());
        ++frame_;
    }
    start_.notify_all();
    CopySlices();
    {
        std::unique_lock<std::mutex> lock(mu_);
        idle_.wait(lock, [this] { return active_ == 0; });
    }
    FILMFI_CUDA(static_cast<cudaError_t>(error_.load()));
}

void FrameDownload::CopySlices() {
    for (size_t i; (i = next_.fetch_add(1)) < slices_.size();) {
        const Slice& s = slices_[i];
        if (const cudaError_t e = cudaEventSynchronize(s.done); e != cudaSuccess) {
            error_ = static_cast<int>(e);
            return;
        }
        if (s.dst_pitch == s.width_bytes) {
            std::memcpy(s.dst, s.src, s.width_bytes * s.rows);
        } else {
            for (size_t y = 0; y < s.rows; ++y) std::memcpy(s.dst + y * s.dst_pitch, s.src + y * s.width_bytes, s.width_bytes);
        }
    }
}

void FrameDownload::Worker() {
    uint64_t seen = 0;
    std::unique_lock<std::mutex> lock(mu_);
    for (;;) {
        start_.wait(lock, [&] { return stop_ || frame_ != seen; });
        if (stop_) return;
        seen = frame_;
        lock.unlock();
        CopySlices();
        lock.lock();
        if (--active_ == 0) idle_.notify_one();
    }
}

}  // namespace filmfi
