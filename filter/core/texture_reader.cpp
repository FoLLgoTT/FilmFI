#include "texture_reader.h"

#include <cstring>

namespace filmfi {

namespace {

struct Lock {
    explicit Lock(HANDLE m) : mutex(m) {
        if (mutex) WaitForSingleObject(mutex, INFINITE);
    }
    ~Lock() {
        if (mutex) ReleaseMutex(mutex);
    }
    HANDLE mutex;
};

}  // namespace

void TextureReader::Release() {
    planes_.reset();
    for (auto& v : picture_views_) v.Reset();
    picture_.Reset();
    staging_.Reset();
    targets_.clear();
    done_.Reset();
    context_.Reset();
    device_.Reset();
    memory_.clear();
    format_ = DXGI_FORMAT_UNKNOWN;
    width_ = height_ = 0;
    cuda_ = direct_ = true;
}

void TextureReader::Prepare(ID3D11Texture2D* texture, int width, int height, HANDLE mutex) {
    mutex_ = mutex;
    ComPtr<ID3D11Device> device;
    texture->GetDevice(&device);
    D3D11_TEXTURE2D_DESC d{};
    texture->GetDesc(&d);
    if (device == device_ && d.Format == format_ && width == width_ && height == height_) return;
    Release();
    if (d.Format != DXGI_FORMAT_NV12 && d.Format != DXGI_FORMAT_P010 && d.Format != DXGI_FORMAT_P016)
        throw TextureError("textures: unknown format of the decoder " + std::to_string(d.Format));
    if (static_cast<int>(d.Width) < width || static_cast<int>(d.Height) < height || width % 2 || height % 2)
        throw TextureError("textures: the decoder's are too small for the picture");
    device->GetImmediateContext(&context_);
    const D3D11_QUERY_DESC q{D3D11_QUERY_EVENT, 0};
    CheckTexture(device->CreateQuery(&q, &done_), "CreateQuery");
    device_ = device;
    format_ = d.Format;
    width_ = width;
    height_ = height;
}

void TextureReader::CopyPicture(ID3D11Texture2D* texture, UINT slice, ID3D11Resource* to) {
    const D3D11_BOX box{0, 0, 0, static_cast<UINT>(width_), static_cast<UINT>(height_), 1};
    {
        Lock lock(mutex_);
        context_->CopySubresourceRegion(to, 0, 0, 0, 0, texture, slice, &box);  // decoder textures have one mip level
    }
    WaitForGpu(context_.Get(), done_.Get(), mutex_);  // also for the decoding itself
}

void TextureReader::Read(ID3D11Texture2D* texture, UINT slice, void* y, size_t y_pitch, void* uv, size_t uv_pitch,
                         cudaStream_t stream) {
    if (!planes_) {
        const bool nv12 = format_ == DXGI_FORMAT_NV12;
        auto planes = std::make_unique<PlaneDevice>();
        planes->Init(device_.Get(), width_, height_, nv12, true);
        CD3D11_TEXTURE2D_DESC d(format_, width_, height_, 1, 1, D3D11_BIND_SHADER_RESOURCE);
        d.MiscFlags = D3D11_RESOURCE_MISC_SHARED;
        CheckTexture(device_->CreateTexture2D(&d, nullptr, picture_.ReleaseAndGetAddressOf()), "CreateTexture2D");
        const ComPtr<ID3D11Texture2D> opened = planes->OpenShared(picture_.Get());
        for (int i = 0; i < 2; ++i) {
            const CD3D11_SHADER_RESOURCE_VIEW_DESC v(D3D11_SRV_DIMENSION_TEXTURE2D, PlaneDevice::PlaneFormat(i, nv12), 0, 1);
            CheckTexture(planes->device()->CreateShaderResourceView(opened.Get(), &v, picture_views_[i].ReleaseAndGetAddressOf()),
                         "CreateShaderResourceView");
        }
        planes_ = std::move(planes);
    }
    CopyPicture(texture, slice, picture_.Get());
    planes_->Draw({picture_views_[0].Get(), picture_views_[1].Get()}, {planes_->plane_target(0), planes_->plane_target(1)});
    planes_->CopyPlanes({y, uv}, {y_pitch, uv_pitch}, stream, nullptr);
}

void TextureReader::CopyTo(ID3D11Texture2D* texture, UINT slice, ID3D11Texture2D* target) {
    Target& t = targets_[target];
    if (!t.opened) {
        ComPtr<IDXGIResource> dxgi;
        HANDLE handle = nullptr;
        CheckTexture(target->QueryInterface(IID_PPV_ARGS(&dxgi)), "IDXGIResource");
        CheckTexture(dxgi->GetSharedHandle(&handle), "GetSharedHandle");
        CheckTexture(device_->OpenSharedResource(handle, IID_PPV_ARGS(&t.opened)), "OpenSharedResource");
        t.original = target;
    }
    CopyPicture(texture, slice, t.opened.Get());
}

const uint8_t* TextureReader::ReadBack(ID3D11Texture2D* texture, UINT slice) {
    if (!staging_) {
        const CD3D11_TEXTURE2D_DESC d(format_, width_, height_, 1, 1, 0, D3D11_USAGE_STAGING, D3D11_CPU_ACCESS_READ);
        CheckTexture(device_->CreateTexture2D(&d, nullptr, &staging_), "CreateTexture2D");
    }
    CopyPicture(texture, slice, staging_.Get());
    const size_t row = static_cast<size_t>(width_) * (format_ == DXGI_FORMAT_NV12 ? 1 : 2), rows = height_ * 3 / 2;
    memory_.resize(row * rows);
    D3D11_MAPPED_SUBRESOURCE m{};
    {
        Lock lock(mutex_);
        CheckTexture(context_->Map(staging_.Get(), 0, D3D11_MAP_READ, 0, &m), "Map");
    }
    for (size_t y = 0; y < rows; ++y) memcpy(memory_.data() + y * row, static_cast<const uint8_t*>(m.pData) + y * m.RowPitch, row);
    Lock lock(mutex_);
    context_->Unmap(staging_.Get(), 0);
    return memory_.data();
}

}  // namespace filmfi
