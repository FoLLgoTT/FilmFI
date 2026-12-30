// A D3D11 device of our own that copies between 4:2:0 textures (P010 or NV12) and two textures with one
// plane each, which CUDA can use. Shared by TextureReader and TextureWriter.
#pragma once

#include <d3d11_4.h>
#include <wrl/client.h>

#include <string>

#include "cuda_util.h"

struct cudaGraphicsResource;

namespace filmfi {

// A failure of the texture path: the core is still fine and can use host memory.
struct TextureError : CoreError {
    using CoreError::CoreError;
};

void CheckTexture(HRESULT hr, const char* what);
void CheckTexture(cudaError_t e, const char* what);

// Waits until the GPU has done all work given to the context so far. mutex: guards the context, or null.
void WaitForGpu(ID3D11DeviceContext* context, ID3D11Query* event, HANDLE mutex);

// The end of some GPU work, for a wait later and on any thread. Holds what it needs, the device may be gone.
struct GpuMark {
    Microsoft::WRL::ComPtr<ID3D11Fence> fence;
    UINT64 value = 0;
    void Wait() const;  // returns at once if the work is done or there is none
};

class PlaneDevice {
public:
    template <class T>
    using ComPtr = Microsoft::WRL::ComPtr<T>;

    PlaneDevice() = default;
    ~PlaneDevice();
    PlaneDevice(const PlaneDevice&) = delete;
    PlaneDevice& operator=(const PlaneDevice&) = delete;

    // On the GPU of `other`. to_cuda: the planes are drawn by us and read by CUDA, else the reverse.
    void Init(ID3D11Device* other, int width, int height, bool nv12, bool to_cuda);
    // Opens a texture of another device that has D3D11_RESOURCE_MISC_SHARED.
    ComPtr<ID3D11Texture2D> OpenShared(ID3D11Texture2D* texture);
    static DXGI_FORMAT PlaneFormat(int plane, bool nv12);
    // Draws from[i] to to[i], plane by plane.
    void Draw(ID3D11ShaderResourceView* const (&from)[2], ID3D11RenderTargetView* const (&to)[2]);
    // Hands the work so far to the GPU; the mark is reached when it is done. Without fences (before Windows 10 1703)
    // it waits here, and the mark is empty.
    GpuMark Submit();

    // Copies between CUDA memory and the plane textures, on the stream. The first call registers them:
    // CUDA must be on the same GPU. `copied` (may be null) is recorded after the last copy.
    void CopyPlanes(void* const (&mem)[2], const size_t (&pitch)[2], cudaStream_t stream, cudaEvent_t copied);

    ID3D11Device* device() const { return device_.Get(); }
    ID3D11DeviceContext* context() const { return context_.Get(); }
    ID3D11ShaderResourceView* plane_view(int i) const { return plane_views_[i].Get(); }
    ID3D11RenderTargetView* plane_target(int i) const { return plane_targets_[i].Get(); }

private:
    void InitCuda();

    ComPtr<ID3D11Device> device_;
    ComPtr<ID3D11DeviceContext> context_;
    ComPtr<ID3D11Query> done_;             // without fences
    ComPtr<ID3D11DeviceContext4> signal_;  // with them
    GpuMark last_;
    int width_ = 0, height_ = 0;
    bool nv12_ = false, to_cuda_ = false;
    ComPtr<ID3D11Texture2D> planes_[2];
    ComPtr<ID3D11ShaderResourceView> plane_views_[2];
    ComPtr<ID3D11RenderTargetView> plane_targets_[2];
    cudaGraphicsResource* resources_[2] = {};
    ComPtr<ID3D11VertexShader> vs_;
    ComPtr<ID3D11PixelShader> ps_;
};

}  // namespace filmfi
