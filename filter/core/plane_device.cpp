#include "plane_device.h"

#include <d3dcompiler.h>

#include <cuda_d3d11_interop.h>

#include <cstdio>

namespace filmfi {

namespace {

// One triangle that covers the target; every pixel is copied from the same place.
constexpr char kShader[] =
    "Texture2D<float4> plane : register(t0);\n"
    "float4 vs(uint i : SV_VertexID) : SV_Position { return float4(i == 1 ? 3 : -1, i == 2 ? -3 : 1, 0, 1); }\n"
    "float4 ps(float4 p : SV_Position) : SV_Target { return plane.Load(int3(p.xy, 0)); }\n";

}  // namespace

void CheckTexture(HRESULT hr, const char* what) {
    if (SUCCEEDED(hr)) return;
    char code[16];
    sprintf_s(code, "0x%08lx", static_cast<unsigned long>(hr));
    throw TextureError(std::string("textures: ") + what + " failed: " + code);
}

void CheckTexture(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw TextureError(std::string("textures: ") + what + " failed: " + cudaGetErrorString(e));
}

void WaitForGpu(ID3D11DeviceContext* context, ID3D11Query* event, HANDLE mutex) {
    const auto locked = [&](auto&& call) {
        if (mutex) WaitForSingleObject(mutex, INFINITE);
        const HRESULT hr = call();
        if (mutex) ReleaseMutex(mutex);
        return hr;
    };
    locked([&] {
        context->End(event);
        context->Flush();
        return S_OK;
    });
    BOOL ready = FALSE;
    HRESULT hr;
    while ((hr = locked([&] { return context->GetData(event, &ready, sizeof(ready), 0); })) == S_FALSE) SwitchToThread();
    CheckTexture(hr, "GetData");
}

void GpuMark::Wait() const {
    if (!fence || fence->GetCompletedValue() >= value) return;  // a lost device counts as done: the value is then UINT64_MAX
    CheckTexture(fence->SetEventOnCompletion(value, nullptr), "SetEventOnCompletion");  // without an event it blocks
}

GpuMark PlaneDevice::Submit() {
    if (!signal_) {
        WaitForGpu(context_.Get(), done_.Get(), nullptr);
        return {};
    }
    CheckTexture(signal_->Signal(last_.fence.Get(), ++last_.value), "Signal");
    context_->Flush();
    return last_;
}

PlaneDevice::~PlaneDevice() {
    try {
        last_.Wait();  // the planes may still be in use
    } catch (const TextureError&) {
    }
    for (cudaGraphicsResource* r : resources_)
        if (r) cudaGraphicsUnregisterResource(r);
}

DXGI_FORMAT PlaneDevice::PlaneFormat(int plane, bool nv12) {
    if (plane == 0) return nv12 ? DXGI_FORMAT_R8_UNORM : DXGI_FORMAT_R16_UNORM;
    return nv12 ? DXGI_FORMAT_R8G8_UNORM : DXGI_FORMAT_R16G16_UNORM;
}

void PlaneDevice::Init(ID3D11Device* other, int width, int height, bool nv12, bool to_cuda) {
    width_ = width;
    height_ = height;
    nv12_ = nv12;
    to_cuda_ = to_cuda;
    ComPtr<IDXGIDevice> dxgi;
    ComPtr<IDXGIAdapter> adapter;
    CheckTexture(other->QueryInterface(IID_PPV_ARGS(&dxgi)), "IDXGIDevice");
    CheckTexture(dxgi->GetAdapter(&adapter), "GetAdapter");
    CheckTexture(D3D11CreateDevice(adapter.Get(), D3D_DRIVER_TYPE_UNKNOWN, nullptr, 0, nullptr, 0, D3D11_SDK_VERSION,
                                   &device_, nullptr, &context_),
                 "D3D11CreateDevice");
    const D3D11_QUERY_DESC q{D3D11_QUERY_EVENT, 0};
    CheckTexture(device_->CreateQuery(&q, &done_), "CreateQuery");
    ComPtr<ID3D11Device5> device5;
    if (FAILED(device_.As(&device5)) || FAILED(context_.As(&signal_)) ||
        FAILED(device5->CreateFence(0, D3D11_FENCE_FLAG_NONE, IID_PPV_ARGS(&last_.fence))))
        signal_.Reset();
    for (int i = 0; i < 2; ++i) {
        const CD3D11_TEXTURE2D_DESC d(PlaneFormat(i, nv12_), width_ >> i, height_ >> i, 1, 1,
                                      D3D11_BIND_SHADER_RESOURCE | (to_cuda_ ? D3D11_BIND_RENDER_TARGET : 0));
        CheckTexture(device_->CreateTexture2D(&d, nullptr, &planes_[i]), "CreateTexture2D");
        CheckTexture(device_->CreateShaderResourceView(planes_[i].Get(), nullptr, &plane_views_[i]), "CreateShaderResourceView");
        if (to_cuda_)
            CheckTexture(device_->CreateRenderTargetView(planes_[i].Get(), nullptr, &plane_targets_[i]), "CreateRenderTargetView");
    }
    ComPtr<ID3DBlob> code;
    CheckTexture(D3DCompile(kShader, sizeof(kShader) - 1, nullptr, nullptr, nullptr, "vs", "vs_4_0", 0, 0, &code, nullptr), "D3DCompile");
    CheckTexture(device_->CreateVertexShader(code->GetBufferPointer(), code->GetBufferSize(), nullptr, &vs_), "CreateVertexShader");
    CheckTexture(D3DCompile(kShader, sizeof(kShader) - 1, nullptr, nullptr, nullptr, "ps", "ps_4_0", 0, 0,
                            code.ReleaseAndGetAddressOf(), nullptr), "D3DCompile");
    CheckTexture(device_->CreatePixelShader(code->GetBufferPointer(), code->GetBufferSize(), nullptr, &ps_), "CreatePixelShader");
}

PlaneDevice::ComPtr<ID3D11Texture2D> PlaneDevice::OpenShared(ID3D11Texture2D* texture) {
    ComPtr<IDXGIResource> dxgi;
    ComPtr<ID3D11Texture2D> opened;
    HANDLE handle = nullptr;
    CheckTexture(texture->QueryInterface(IID_PPV_ARGS(&dxgi)), "IDXGIResource");
    CheckTexture(dxgi->GetSharedHandle(&handle), "GetSharedHandle");
    CheckTexture(device_->OpenSharedResource(handle, IID_PPV_ARGS(&opened)), "OpenSharedResource");
    return opened;
}

void PlaneDevice::Draw(ID3D11ShaderResourceView* const (&from)[2], ID3D11RenderTargetView* const (&to)[2]) {
    ID3D11DeviceContext* c = context_.Get();
    c->ClearState();
    c->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    c->VSSetShader(vs_.Get(), nullptr, 0);
    c->PSSetShader(ps_.Get(), nullptr, 0);
    for (int i = 0; i < 2; ++i) {
        const CD3D11_VIEWPORT viewport(0.0f, 0.0f, static_cast<float>(width_ >> i), static_cast<float>(height_ >> i));
        c->RSSetViewports(1, &viewport);
        c->OMSetRenderTargets(1, &to[i], nullptr);
        c->PSSetShaderResources(0, 1, &from[i]);
        c->Draw(3, 0);
    }
    c->ClearState();  // CUDA maps the plane textures: they must not stay bound
}

// At the first copy, on the thread that uses the core.
void PlaneDevice::InitCuda() {
    ComPtr<IDXGIDevice> dxgi;
    ComPtr<IDXGIAdapter> adapter;
    CheckTexture(device_.As(&dxgi), "IDXGIDevice");
    CheckTexture(dxgi->GetAdapter(&adapter), "GetAdapter");
    int wanted = -1, current = -1;
    CheckTexture(cudaD3D11GetDevice(&wanted, adapter.Get()), "cudaD3D11GetDevice");
    CheckTexture(cudaGetDevice(&current), "cudaGetDevice");
    if (wanted != current) throw TextureError("textures: they are on another GPU than CUDA");
    for (int i = 0; i < 2; ++i)
        CheckTexture(cudaGraphicsD3D11RegisterResource(&resources_[i], planes_[i].Get(), cudaGraphicsRegisterFlagsNone),
                     "cudaGraphicsD3D11RegisterResource");
}

void PlaneDevice::CopyPlanes(void* const (&mem)[2], const size_t (&pitch)[2], cudaStream_t stream, cudaEvent_t copied) {
    if (!resources_[1]) InitCuda();
    // The stream waits for our D3D11 work before, and D3D11 work after the unmapping for the stream.
    CheckTexture(cudaGraphicsMapResources(2, resources_, stream), "cudaGraphicsMapResources");
    const size_t width_bytes = static_cast<size_t>(width_) * (nv12_ ? 1 : 2);
    for (int i = 0; i < 2; ++i) {
        cudaArray_t array = nullptr;
        CheckTexture(cudaGraphicsSubResourceGetMappedArray(&array, resources_[i], 0, 0), "cudaGraphicsSubResourceGetMappedArray");
        CheckTexture(to_cuda_ ? cudaMemcpy2DFromArrayAsync(mem[i], pitch[i], array, 0, 0, width_bytes, height_ >> i,
                                                           cudaMemcpyDeviceToDevice, stream)
                              : cudaMemcpy2DToArrayAsync(array, 0, 0, mem[i], pitch[i], width_bytes, height_ >> i,
                                                         cudaMemcpyDeviceToDevice, stream),
                     "copy between CUDA and a texture");
    }
    if (copied) CheckTexture(cudaEventRecord(copied, stream), "cudaEventRecord");
    CheckTexture(cudaGraphicsUnmapResources(2, resources_, stream), "cudaGraphicsUnmapResources");
}

}  // namespace filmfi
