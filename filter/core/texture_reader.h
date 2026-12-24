// Reads decoded 4:2:0 frames from the decoder's D3D11 textures ("D3D11 native" of LAV Video): into CUDA
// memory, into a texture of the renderer, or into host memory.
//
// The decoder's textures are slices of an array on the decoder's device, larger than the picture
// (whole blocks), and are only good for decoding. So the picture is first copied into a texture of our
// own on that device, which our second device opens and splits into planes for CUDA.
//
// The decoder's context is shared with the decoder: every use is guarded by its mutex, and only copies
// run there, which leave its state alone. All functions return when the decoder's texture has been
// read, so the sample can go back; into CUDA the last step is still on the stream then: wait for it
// before the next call. Used by one thread at a time; functions throw TextureError.
#pragma once

#include <map>
#include <memory>
#include <vector>

#include "plane_device.h"

namespace filmfi {

class TextureReader {
public:
    ~TextureReader() { Release(); }
    // Before each frame: sets everything up anew if the decoder's device or the format changed.
    // width, height: the picture; mutex: guards the context of the texture's device, or null.
    void Prepare(ID3D11Texture2D* texture, int width, int height, HANDLE mutex);
    void Release();

    void Read(ID3D11Texture2D* texture, UINT slice, void* y, size_t y_pitch, void* uv, size_t uv_pitch, cudaStream_t stream);
    // Into a texture of the same size and format with D3D11_RESOURCE_MISC_SHARED.
    void CopyTo(ID3D11Texture2D* texture, UINT slice, ID3D11Texture2D* target);
    // Y rows, then UV rows, without padding; good until the next call.
    const uint8_t* ReadBack(ID3D11Texture2D* texture, UINT slice);

    bool cuda() const { return cuda_; }  // Read is possible
    void DisableCuda() { cuda_ = false; }
    bool direct() const { return direct_; }  // CopyTo is possible
    void DisableDirect() { direct_ = false; }

private:
    template <class T>
    using ComPtr = Microsoft::WRL::ComPtr<T>;
    void CopyPicture(ID3D11Texture2D* texture, UINT slice, ID3D11Resource* to);
    struct Target {
        ComPtr<ID3D11Texture2D> original;  // keeps the address, our key, in use
        ComPtr<ID3D11Texture2D> opened;    // on the decoder's device
    };

    ComPtr<ID3D11Device> device_;          // the decoder's
    ComPtr<ID3D11DeviceContext> context_;
    ComPtr<ID3D11Query> done_;
    HANDLE mutex_ = nullptr;
    DXGI_FORMAT format_ = DXGI_FORMAT_UNKNOWN;
    int width_ = 0, height_ = 0;
    bool cuda_ = true, direct_ = true;
    std::unique_ptr<PlaneDevice> planes_;  // made at the first Read
    ComPtr<ID3D11Texture2D> picture_;      // on the decoder's device, shared
    ComPtr<ID3D11ShaderResourceView> picture_views_[2];  // on ours
    ComPtr<ID3D11Texture2D> staging_;
    std::map<ID3D11Texture2D*, Target> targets_;
    std::vector<uint8_t> memory_;
};

// Where a source frame comes from: host memory (Y rows, UV rows at the same stride), or a texture.
struct FrameSource {
    const uint8_t* data = nullptr;
    int stride = 0;
    TextureReader* reader = nullptr;
    Microsoft::WRL::ComPtr<ID3D11Texture2D> texture;
    UINT slice = 0;
};

}  // namespace filmfi
