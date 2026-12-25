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
    FinishFrame(t);
    // Errors of the CUDA work before; the stream is done.
    CheckTexture(cudaStreamSynchronize(stream), "CUDA work");
}

void TextureWriter::Upload(const void* frame, size_t pitch, ID3D11Texture2D* target) {
    Target& t = Open(target);
    planes_.context()->UpdateSubresource(t.opened.Get(), 0, nullptr, frame, static_cast<UINT>(pitch), 0);
    FinishFrame(t);
}

void TextureWriter::UploadPart(const void* part, size_t pitch, const RECT& where, ID3D11Texture2D* target) {
    CopyPart(Open(target), part, pitch, where);
    planes_.Finish();
}

void TextureWriter::FinishFrame(Target& t) {
    if (part_) CopyPart(t, part_, part_pitch_, part_where_);
    planes_.Finish();
    part_ = nullptr;
}

void TextureWriter::CopyPart(Target& t, const void* part, size_t pitch, const RECT& where) {
    const D3D11_BOX box{static_cast<UINT>(where.left), static_cast<UINT>(where.top), 0,
                        static_cast<UINT>(where.right), static_cast<UINT>(where.bottom), 1};
    planes_.context()->UpdateSubresource(t.opened.Get(), 0, &box, part, static_cast<UINT>(pitch), 0);
}

}  // namespace filmfi
