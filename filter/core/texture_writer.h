// Writes finished 4:2:0 frames (P010 or NV12) into D3D11 textures for the renderer, from CUDA memory
// without a detour through host memory, or from host memory.
//
// CUDA cannot write P010 textures: registering one gives access to the Y plane only, importing its
// shared handle ends in an illegal memory access. So CUDA writes two
// ordinary textures (Y: one channel, UV: two), and a pixel shader draws them into the target's planes.
//
// The writer works on a D3D11 device of its own and opens the targets by their shared handles. The
// device given to the renderer must be left alone: madVR draws with it, and a change to the state of
// its context stopped the playback after a few frames.
//
// Write and Upload return when the GPU has finished the texture: nothing makes the renderer's device
// wait, it would read the old picture. Used by one thread at a time.
#pragma once

#include <map>

#include "plane_device.h"

namespace filmfi {

class TextureWriter {
public:

    // For targets of this size on the GPU of `target_device`; throws TextureError, as all functions do.
    void Init(ID3D11Device* target_device, int width, int height, bool nv12);
    // Opens a target ahead of its first use. It needs D3D11_BIND_RENDER_TARGET and D3D11_RESOURCE_MISC_SHARED.
    void Prepare(ID3D11Texture2D* target) { Open(target); }

    // The frame from CUDA memory. `copied` is recorded on the stream after the last read of the planes.
    void Write(const void* y, size_t y_pitch, const void* uv, size_t uv_pitch, ID3D11Texture2D* target,
               cudaStream_t stream, cudaEvent_t copied);
    // The frame from host memory: Y rows, then UV rows at the same pitch.
    void Upload(const void* frame, size_t pitch, ID3D11Texture2D* target);
    // Only a part of it (even coordinates): luma rows of the part, then its chroma rows.
    void UploadPart(const void* part, size_t pitch, const RECT& where, ID3D11Texture2D* target);

    // The same as part of the next Write or Upload, without waiting for the GPU twice; `part` must stay until
    // then. nullptr: none.
    void SetPart(const void* part, size_t pitch, const RECT& where) { part_ = part, part_pitch_ = pitch, part_where_ = where; }

    // Write can take frames of this size (false after DisableCuda).
    bool Takes(int width, int height, bool nv12) const {
        return cuda_ && width == width_ && height == height_ && nv12 == nv12_;
    }
    void DisableCuda() { cuda_ = false; }

private:
    template <class T>
    using ComPtr = Microsoft::WRL::ComPtr<T>;
    struct Target {
        ComPtr<ID3D11Texture2D> original;  // keeps the address, our key, in use
        ComPtr<ID3D11Texture2D> opened;    // the same texture on our device
        ComPtr<ID3D11RenderTargetView> views[2];
    };
    Target& Open(ID3D11Texture2D* target);
    void CopyPart(Target& t, const void* part, size_t pitch, const RECT& where);
    void FinishFrame(Target& t);  // with the part, if one is set

    PlaneDevice planes_;
    int width_ = 0, height_ = 0;
    bool nv12_ = false;
    bool cuda_ = true;
    const void* part_ = nullptr;
    size_t part_pitch_ = 0;
    RECT part_where_{};
    std::map<ID3D11Texture2D*, Target> targets_;
};

// Where a finished frame goes: host memory, or a texture. For a texture, `data` is host memory for one
// frame, used if the texture cannot be written from CUDA.
struct FrameTarget {
    uint8_t* data = nullptr;
    int stride = 0;
    TextureWriter* writer = nullptr;
    ID3D11Texture2D* texture = nullptr;
};

}  // namespace filmfi
