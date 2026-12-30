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
// Write, Upload and DrawLayer do not wait for the GPU, so that it always has the next work at hand. Nothing makes the
// renderer's device wait, it would read the old picture: whoever hands on the texture waits for done() before.
// Used by one thread at a time.
#pragma once

#include <cstdint>
#include <map>
#include <vector>

#include "plane_device.h"

namespace filmfi {

// Something to draw over a frame: at `where` (even coordinates), one RGBA value of 16 bits per luma pixel (R: Y) and per
// chroma sample (R, G: Cb, Cr) on the scale 0..65535 of the frame's planes, multiplied by the alpha.
struct OverlayLayer {
    RECT where{};
    std::vector<uint16_t> luma, chroma;
};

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
    // Draws a layer over the picture in the target.
    void DrawLayer(const OverlayLayer& layer, ID3D11Texture2D* target);

    const GpuMark& done() const { return done_; }  // of everything so far

    // The same as part of the next Write or Upload, in one go; the layer must stay until
    // then. nullptr: none.
    void SetLayer(const OverlayLayer* layer) { layer_ = layer; }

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
    void Blend(Target& t, const OverlayLayer& layer);
    void FinishFrame(Target& t);  // with the layer, if one is set

    PlaneDevice planes_;
    GpuMark done_;
    int width_ = 0, height_ = 0;
    bool nv12_ = false;
    bool cuda_ = true;
    const OverlayLayer* layer_ = nullptr;
    // For Blend, made at the first layer; the textures have the size of the last one.
    ComPtr<ID3D11VertexShader> layer_vs_;
    ComPtr<ID3D11PixelShader> layer_ps_;
    ComPtr<ID3D11BlendState> blend_;
    ComPtr<ID3D11Texture2D> layer_planes_[2];
    ComPtr<ID3D11ShaderResourceView> layer_views_[2];
    LONG layer_width_ = 0, layer_height_ = 0;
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
