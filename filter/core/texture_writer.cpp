#include "texture_writer.h"

namespace filmfi {

void TextureWriter::Init(ID3D11Device* target_device, int width, int height, bool nv12) {
    width_ = width;
    height_ = height;
    nv12_ = nv12;
    planes_.Init(target_device, width, height, nv12, false);
}

TextureWriter::Target& TextureWriter::Open(ID3D11Texture2D* target) {
    auto it = targets_.find(target);
    if (it != targets_.end()) return it->second;
    Target t;
    t.original = target;
    t.opened = planes_.OpenShared(target);
    for (int i = 0; i < 2; ++i) {
        // the format of the view selects the plane
        const CD3D11_RENDER_TARGET_VIEW_DESC d(D3D11_RTV_DIMENSION_TEXTURE2D, PlaneDevice::PlaneFormat(i, nv12_));
        CheckTexture(planes_.device()->CreateRenderTargetView(t.opened.Get(), &d, &t.views[i]), "CreateRenderTargetView");
    }
    return targets_[target] = std::move(t);
}

void TextureWriter::Write(const void* y, size_t y_pitch, const void* uv, size_t uv_pitch, ID3D11Texture2D* target,
                          cudaStream_t stream, cudaEvent_t copied) {
    Target& t = Open(target);
    planes_.CopyPlanes({const_cast<void*>(y), const_cast<void*>(uv)}, {y_pitch, uv_pitch}, stream, copied);
    planes_.Draw({planes_.plane_view(0), planes_.plane_view(1)}, {t.views[0].Get(), t.views[1].Get()});
    planes_.Finish();
    // Errors of the CUDA work before; the stream is done.
    CheckTexture(cudaStreamSynchronize(stream), "CUDA work");
}

void TextureWriter::Upload(const void* frame, size_t pitch, ID3D11Texture2D* target) {
    Target& t = Open(target);
    planes_.context()->UpdateSubresource(t.opened.Get(), 0, nullptr, frame, static_cast<UINT>(pitch), 0);
    planes_.Finish();
}

}  // namespace filmfi
