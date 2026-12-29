#include "texture_writer.h"

#include <d3dcompiler.h>

namespace filmfi {

namespace {

// One triangle that covers the viewport; the texture has its size.
constexpr char kLayerShader[] =
    "Texture2D<float4> layer : register(t0);\n"
    "struct V { float4 p : SV_Position; float2 at : TEXCOORD0; };\n"
    "V vs(uint i : SV_VertexID) { V v; v.at = float2(i == 1 ? 2 : 0, i == 2 ? 2 : 0); v.p = float4(v.at.x * 2 - 1, 1 - v.at.y * 2, 0, 1); return v; }\n"
    "float4 ps(V v) : SV_Target { float2 size; layer.GetDimensions(size.x, size.y); return layer.Load(int3(v.at * size, 0)); }\n";

}  // namespace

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

void TextureWriter::DrawLayer(const OverlayLayer& layer, ID3D11Texture2D* target) {
    Blend(Open(target), layer);
    planes_.Finish();
}

void TextureWriter::FinishFrame(Target& t) {
    if (layer_) Blend(t, *layer_);
    layer_ = nullptr;
    planes_.Finish();
}

void TextureWriter::Blend(Target& t, const OverlayLayer& layer) {
    ID3D11Device* const d = planes_.device();
    ID3D11DeviceContext* const c = planes_.context();
    if (!blend_) {
        ComPtr<ID3DBlob> code;
        CheckTexture(D3DCompile(kLayerShader, sizeof(kLayerShader) - 1, nullptr, nullptr, nullptr, "vs", "vs_4_0", 0, 0, &code, nullptr),
                     "D3DCompile");
        CheckTexture(d->CreateVertexShader(code->GetBufferPointer(), code->GetBufferSize(), nullptr, &layer_vs_), "CreateVertexShader");
        CheckTexture(D3DCompile(kLayerShader, sizeof(kLayerShader) - 1, nullptr, nullptr, nullptr, "ps", "ps_4_0", 0, 0,
                                code.ReleaseAndGetAddressOf(), nullptr), "D3DCompile");
        CheckTexture(d->CreatePixelShader(code->GetBufferPointer(), code->GetBufferSize(), nullptr, &layer_ps_), "CreatePixelShader");
        CD3D11_BLEND_DESC b{CD3D11_DEFAULT()};
        b.RenderTarget[0].BlendEnable = TRUE;
        b.RenderTarget[0].SrcBlend = D3D11_BLEND_ONE;
        b.RenderTarget[0].DestBlend = D3D11_BLEND_INV_SRC_ALPHA;
        CheckTexture(d->CreateBlendState(&b, &blend_), "CreateBlendState");
    }
    const LONG w = layer.where.right - layer.where.left, h = layer.where.bottom - layer.where.top;
    if (w != layer_width_ || h != layer_height_) {
        layer_width_ = layer_height_ = 0;
        for (int i = 0; i < 2; ++i) {
            const CD3D11_TEXTURE2D_DESC desc(DXGI_FORMAT_R16G16B16A16_UNORM, w >> i, h >> i, 1, 1, D3D11_BIND_SHADER_RESOURCE);
            CheckTexture(d->CreateTexture2D(&desc, nullptr, layer_planes_[i].ReleaseAndGetAddressOf()), "CreateTexture2D");
            CheckTexture(d->CreateShaderResourceView(layer_planes_[i].Get(), nullptr, layer_views_[i].ReleaseAndGetAddressOf()),
                         "CreateShaderResourceView");
        }
        layer_width_ = w;
        layer_height_ = h;
    }
    c->ClearState();
    c->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    c->VSSetShader(layer_vs_.Get(), nullptr, 0);
    c->PSSetShader(layer_ps_.Get(), nullptr, 0);
    c->OMSetBlendState(blend_.Get(), nullptr, 0xffffffff);
    for (int i = 0; i < 2; ++i) {
        c->UpdateSubresource(layer_planes_[i].Get(), 0, nullptr, (i ? layer.chroma : layer.luma).data(), static_cast<UINT>((w >> i) * 8), 0);
        const CD3D11_VIEWPORT viewport(static_cast<float>(layer.where.left >> i), static_cast<float>(layer.where.top >> i),
                                       static_cast<float>(w >> i), static_cast<float>(h >> i));
        c->RSSetViewports(1, &viewport);
        c->OMSetRenderTargets(1, t.views[i].GetAddressOf(), nullptr);
        c->PSSetShaderResources(0, 1, layer_views_[i].GetAddressOf());
        c->Draw(3, 0);
    }
    c->ClearState();
}

}  // namespace filmfi
