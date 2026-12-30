// Output as D3D11 textures instead of host memory ("D3D11 native" of LAV Video), for renderers that
// take them (madVR, MPC Video Renderer). Saves the copy of every output frame from the GPU to host
// memory and back.
//
// The renderer's input pin offers ID3D11DecoderConfiguration; it gets our D3D11 device. The samples
// come from our own allocator and hand out their texture through IMediaSampleD3D11; they have no
// memory pointer. HDR side data works as on other samples.
#pragma once

#include <streams.h>

#include <d3d11.h>
#include <wrl/client.h>

#include <memory>
#include <set>
#include <vector>

#include "side_data.h"
#include "texture_writer.h"

// The interfaces between decoder and renderer, declared by their binary layout.
struct __declspec(uuid("2BB66002-46B7-4F13-9036-7053328742BE")) ID3D11DecoderConfiguration : public IUnknown {
    virtual HRESULT STDMETHODCALLTYPE ActivateD3D11Decoding(ID3D11Device* device, ID3D11DeviceContext* context,
                                                            HANDLE mutex, UINT flags) = 0;
    virtual UINT STDMETHODCALLTYPE GetD3D11AdapterIndex() = 0;  // for IDXGIFactory1::EnumAdapters1
};
struct __declspec(uuid("1F084C92-2A5A-472C-BFA9-D30E40B80C00")) ID3D11DecoderTextureConfiguration : public IUnknown {
    virtual UINT STDMETHODCALLTYPE GetD3D11TextureBindFlags() = 0;
    virtual UINT STDMETHODCALLTYPE GetD3D11TextureMiscFlags() = 0;
};
struct __declspec(uuid("BC8753F5-0AC8-4806-8E5F-A12B2AFE153E")) IMediaSampleD3D11 : public IUnknown {
    virtual HRESULT STDMETHODCALLTYPE GetD3D11Texture(int view, ID3D11Texture2D** texture, UINT* slice) = 0;
};

namespace filmfi {

struct FrameFormat;

// Finished frames that may wait for the renderer, in buffers beyond those it asks for, and the most
// buffers in all (25 MB each in 4K).
constexpr long kFramesAhead = 8, kMaxOutputBuffers = 16;

// Index of the first NVIDIA adapter for IDXGIFactory1::EnumAdapters1, -1: none.
int NvidiaAdapterIndex();

class NativeSample : public SideDataSample, public IMediaSampleD3D11 {
public:
    NativeSample(CBaseAllocator* allocator, HRESULT* hr, ID3D11Texture2D* texture)
        : SideDataSample(allocator, hr, nullptr, 0), texture_(texture) {}
    STDMETHODIMP QueryInterface(REFIID riid, void** ppv) override;
    STDMETHODIMP_(ULONG) AddRef() override { return SideDataSample::AddRef(); }
    STDMETHODIMP_(ULONG) Release() override { return SideDataSample::Release(); }
    STDMETHODIMP GetPointer(BYTE** buffer) override;
    STDMETHODIMP GetD3D11Texture(int view, ID3D11Texture2D** texture, UINT* slice) override;
    ID3D11Texture2D* texture() const { return texture_.Get(); }

private:
    Microsoft::WRL::ComPtr<ID3D11Texture2D> texture_;
};

// The samples. The textures are kept while the graph is stopped; a new frame format replaces them at
// once, also while the renderer still holds old ones (those are freed when they come back).
class NativeAllocator : public CBaseAllocator {
public:
    explicit NativeAllocator(HRESULT* hr) : CBaseAllocator(NAME("FilmFI texture allocator"), nullptr, hr) {}
    ~NativeAllocator() override;

    void Replace(const std::vector<Microsoft::WRL::ComPtr<ID3D11Texture2D>>& textures, long frame_bytes);

    // The properties are ours: requests are answered with the current ones.
    STDMETHODIMP SetProperties(ALLOCATOR_PROPERTIES* request, ALLOCATOR_PROPERTIES* actual) override;
    STDMETHODIMP GetBuffer(IMediaSample** sample, REFERENCE_TIME* start, REFERENCE_TIME* end, DWORD flags) override;
    STDMETHODIMP ReleaseBuffer(IMediaSample* sample) override;

protected:
    HRESULT Alloc() override { return m_lAllocated > 0 ? S_OK : E_OUTOFMEMORY; }
    void Free() override {}

private:
    std::set<CMediaSample*> current_;
};

class NativeOutput {
public:
    ~NativeOutput();
    // Sets up texture output for a connection to `renderer`; null if that is not possible (the reason
    // goes to the log), then the output uses memory.
    static std::unique_ptr<NativeOutput> Create(IMemInputPin* renderer, const FrameFormat& f);

    static bool Supports(const FrameFormat& f);  // NV12 and P010
    IMemAllocator* allocator() const { return allocator_; }
    bool Fits(const FrameFormat& f) const;
    // Textures of a format; keeps the current ones if they fit. false: failed, no output possible.
    bool SetFormat(const FrameFormat& f);
    // Where to put the picture of a sample of our allocator; the memory in it is good for one frame.
    FrameTarget Target(IMediaSample* sample);
    const GpuMark& done() const { return writer_->done(); }  // when the last frame written is finished

private:
    NativeOutput() = default;
    void MakeTextures(const FrameFormat& f);  // throws TextureError

    Microsoft::WRL::ComPtr<ID3D11Device> device_;  // given to the renderer; not used by us but to make textures
    Microsoft::WRL::ComPtr<ID3D11DeviceContext> context_;
    HANDLE mutex_ = nullptr;                       // guards the context, for the renderer; closed with the device
    UINT bind_flags_ = 0, misc_flags_ = 0;
    static constexpr long kMinBuffers = 4;
    long count_ = 0;
    int width_ = 0, height_ = 0, bytes_per_px_ = 0;
    NativeAllocator* allocator_ = nullptr;
    std::unique_ptr<TextureWriter> writer_;
    std::vector<BYTE> memory_;
};

}  // namespace filmfi
