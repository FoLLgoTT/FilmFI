#include "native_output.h"

#include <d3d10_1.h>
#include <dxgi1_2.h>

#include <algorithm>
#include <atomic>
#include <utility>

#include "filmfi_filter.h"

namespace filmfi {

using Microsoft::WRL::ComPtr;

int NvidiaAdapterIndex() {
    ComPtr<IDXGIFactory1> factory;
    if (FAILED(CreateDXGIFactory1(IID_PPV_ARGS(&factory)))) return -1;
    ComPtr<IDXGIAdapter1> adapter;
    for (UINT i = 0; SUCCEEDED(factory->EnumAdapters1(i, adapter.ReleaseAndGetAddressOf())); ++i) {
        DXGI_ADAPTER_DESC1 d{};
        if (SUCCEEDED(adapter->GetDesc1(&d)) && d.VendorId == 0x10DE) return static_cast<int>(i);
    }
    return -1;
}

// ---------------------------------------------------------------------------------------------
// NativeSample

STDMETHODIMP NativeSample::QueryInterface(REFIID riid, void** ppv) {
    if (!ppv) return E_POINTER;
    if (riid == __uuidof(IMediaSampleD3D11)) {
        *ppv = static_cast<IMediaSampleD3D11*>(this);
        AddRef();
        return S_OK;
    }
    return SideDataSample::QueryInterface(riid, ppv);
}

STDMETHODIMP NativeSample::GetPointer(BYTE** buffer) {
    if (buffer) *buffer = nullptr;
    return E_NOTIMPL;
}

STDMETHODIMP NativeSample::GetD3D11Texture(int view, ID3D11Texture2D** texture, UINT* slice) {
    if (!texture || !slice) return E_POINTER;
    if (view != 0) return E_INVALIDARG;
    *slice = 0;
    return texture_.CopyTo(texture);
}

// ---------------------------------------------------------------------------------------------
// NativeAllocator

NativeAllocator::~NativeAllocator() {
    // Every sample in use holds a reference on the allocator: all are on the free list.
    while (CMediaSample* s = m_lFree.RemoveHead()) delete s;
}

void NativeAllocator::Replace(const std::vector<ComPtr<ID3D11Texture2D>>& textures, long frame_bytes) {
    bool release = false;
    {
        CAutoLock lock(this);
        while (CMediaSample* s = m_lFree.RemoveHead()) delete s;
        current_.clear();  // what the renderer still holds is deleted when it comes back
        m_lAllocated = 0;
        for (const auto& t : textures) {
            HRESULT hr = S_OK;
            auto* s = new NativeSample(this, &hr, t.Get());
            current_.insert(s);
            m_lFree.Add(s);
            ++m_lAllocated;
        }
        m_lCount = m_lAllocated;
        m_lSize = frame_bytes;
        m_lAlignment = 1;
        m_lPrefix = 0;
        // Stopped meanwhile: no old sample is waited for any more. Releases the reference of Commit().
        if (m_bDecommitInProgress) {
            m_bDecommitInProgress = FALSE;
            release = true;
        }
    }
    if (release) Release();
}

STDMETHODIMP NativeAllocator::SetProperties(ALLOCATOR_PROPERTIES* request, ALLOCATOR_PROPERTIES* actual) {
    if (!request || !actual) return E_POINTER;
    return GetProperties(actual);
}

STDMETHODIMP NativeAllocator::GetBuffer(IMediaSample** sample, REFERENCE_TIME* start, REFERENCE_TIME* end, DWORD flags) {
    HRESULT hr = CBaseAllocator::GetBuffer(sample, start, end, flags);
    if (FAILED(hr)) return hr;
    AddRef();  // until ReleaseBuffer
    static_cast<NativeSample*>(static_cast<CMediaSample*>(*sample))->ClearSideData();
    return hr;
}

STDMETHODIMP NativeAllocator::ReleaseBuffer(IMediaSample* sample) {
    auto* s = static_cast<CMediaSample*>(sample);
    {
        // One lock for both steps: Replace in between would let an old sample into the new free list.
        CAutoLock lock(this);
        if (current_.count(s)) CBaseAllocator::ReleaseBuffer(sample);
        else delete s;
    }
    Release();  // may delete the allocator
    return S_OK;
}

// ---------------------------------------------------------------------------------------------
// NativeOutput

namespace {

// Attached to the device given to the renderer: closes the mutex when the device is destroyed. The
// renderer may use both after our pin is disconnected, the order is up to the player.
class MutexCloser : public IUnknown {
public:
    explicit MutexCloser(HANDLE mutex) : mutex_(mutex) {}
    STDMETHODIMP QueryInterface(REFIID riid, void** ppv) override {
        if (!ppv) return E_POINTER;
        *ppv = riid == __uuidof(IUnknown) ? this : nullptr;
        if (!*ppv) return E_NOINTERFACE;
        AddRef();
        return S_OK;
    }
    STDMETHODIMP_(ULONG) AddRef() override { return ++refs_; }
    STDMETHODIMP_(ULONG) Release() override {
        const ULONG n = --refs_;
        if (!n) delete this;
        return n;
    }

private:
    virtual ~MutexCloser() { CloseHandle(mutex_); }
    HANDLE mutex_;
    std::atomic<ULONG> refs_{0};
};

// {B1D0C2B4-6C0B-4F0E-8E0B-3C1C5C0F7A52}
constexpr GUID kMutexCloser = {0xb1d0c2b4, 0x6c0b, 0x4f0e, {0x8e, 0x0b, 0x3c, 0x1c, 0x5c, 0x0f, 0x7a, 0x52}};

}  // namespace

NativeOutput::~NativeOutput() {
    writer_.reset();
    if (allocator_) allocator_->Release();
}

bool NativeOutput::Supports(const FrameFormat& f) {
    return f.valid && !f.planar_420_vu && f.width % 2 == 0 &&
           (f.subtype.Data1 == MAKEFOURCC('N', 'V', '1', '2') || f.subtype.Data1 == MAKEFOURCC('P', '0', '1', '0'));
}

std::unique_ptr<NativeOutput> NativeOutput::Create(IMemInputPin* renderer, const FrameFormat& f) {
    ComPtr<ID3D11DecoderConfiguration> config;
    if (FAILED(renderer->QueryInterface(__uuidof(ID3D11DecoderConfiguration), &config))) {
        Log("output: memory, the renderer does not take D3D11 textures");
        return nullptr;
    }
    if (!Supports(f)) {
        Log("output: memory, no textures for this format");
        return nullptr;
    }
    const auto no = [](const char* what, HRESULT hr) {
        Log("output: memory, %s: 0x%08lx", what, static_cast<unsigned long>(hr));
        return nullptr;
    };
    ComPtr<IDXGIFactory1> factory;
    ComPtr<IDXGIAdapter1> adapter;
    HRESULT hr = CreateDXGIFactory1(IID_PPV_ARGS(&factory));
    if (SUCCEEDED(hr)) hr = factory->EnumAdapters1(config->GetD3D11AdapterIndex(), &adapter);
    if (FAILED(hr)) return no("graphics adapter", hr);
    DXGI_ADAPTER_DESC1 desc{};
    adapter->GetDesc1(&desc);
    if (desc.VendorId != 0x10DE) {  // the frames are on an NVIDIA GPU, if at all: textures would save nothing
        Log("output: memory, the renderer uses a GPU without CUDA");
        return nullptr;
    }

    std::unique_ptr<NativeOutput> out(new NativeOutput);
    const D3D_FEATURE_LEVEL levels[] = {D3D_FEATURE_LEVEL_11_1, D3D_FEATURE_LEVEL_11_0};
    hr = D3D11CreateDevice(adapter.Get(), D3D_DRIVER_TYPE_UNKNOWN, nullptr,
                           D3D11_CREATE_DEVICE_VIDEO_SUPPORT | D3D11_CREATE_DEVICE_BGRA_SUPPORT, levels, 2, D3D11_SDK_VERSION,
                           &out->device_, nullptr, &out->context_);
    if (FAILED(hr)) return no("D3D11 device", hr);
    ComPtr<ID3D10Multithread> mt;
    if (SUCCEEDED(out->device_.As(&mt))) mt->SetMultithreadProtected(TRUE);
    out->mutex_ = CreateMutexW(nullptr, FALSE, nullptr);
    if (!out->mutex_) return no("mutex", HRESULT_FROM_WIN32(GetLastError()));
    const ComPtr<IUnknown> closer = new MutexCloser(out->mutex_);
    hr = out->device_->SetPrivateDataInterface(kMutexCloser, closer.Get());
    if (FAILED(hr)) return no("mutex", hr);

    out->bind_flags_ = D3D11_BIND_SHADER_RESOURCE;
    ComPtr<ID3D11DecoderTextureConfiguration> flags;
    if (SUCCEEDED(renderer->QueryInterface(__uuidof(ID3D11DecoderTextureConfiguration), &flags))) {
        out->bind_flags_ = flags->GetD3D11TextureBindFlags();
        out->misc_flags_ = flags->GetD3D11TextureMiscFlags();
    }
    // What the writer needs, see texture_writer.h.
    out->bind_flags_ |= D3D11_BIND_RENDER_TARGET;
    out->misc_flags_ |= D3D11_RESOURCE_MISC_SHARED;

    out->count_ = kMinBuffers;
    hr = S_OK;
    out->allocator_ = new NativeAllocator(&hr);
    out->allocator_->AddRef();
    if (FAILED(hr)) return no("allocator", hr);
    if (!out->SetFormat(f)) return nullptr;
    // From here on the renderer expects textures, so everything that can fail comes before.
    hr = config->ActivateD3D11Decoding(out->device_.Get(), out->context_.Get(), out->mutex_, 0);
    if (FAILED(hr)) return no("the renderer refused the device", hr);
    // madVR tells only now how many buffers it wants (16). With fewer it works, too.
    ALLOCATOR_PROPERTIES wanted{};
    renderer->GetAllocatorRequirements(&wanted);
    if (const long n = std::min(std::max(wanted.cBuffers, kMinBuffers) + kFramesAhead, kMaxOutputBuffers); n > out->count_) {
        const long before = std::exchange(out->count_, n);
        try {
            out->MakeTextures(f);
        } catch (const std::exception& e) {
            Log("output: %s", e.what());
            out->count_ = before;
        }
    }
    hr = renderer->NotifyAllocator(out->allocator_, FALSE);
    if (FAILED(hr)) return no("the renderer refused the allocator", hr);
    Log("output: D3D11 textures, %ld buffers, %S", out->count_, desc.Description);
    return out;
}

void NativeOutput::MakeTextures(const FrameFormat& f) {
    const bool nv12 = f.bytes_per_px == 1;
    auto writer = std::make_unique<TextureWriter>();
    writer->Init(device_.Get(), f.width, f.height, nv12);
    D3D11_TEXTURE2D_DESC d{};
    d.Width = f.width;
    d.Height = f.height;
    d.MipLevels = 1;
    d.ArraySize = 1;
    d.Format = nv12 ? DXGI_FORMAT_NV12 : DXGI_FORMAT_P010;
    d.SampleDesc.Count = 1;
    d.Usage = D3D11_USAGE_DEFAULT;
    d.BindFlags = bind_flags_;
    d.MiscFlags = misc_flags_;
    // Tests: FILMFI_TEST_MAX_TEXTURES=n lets only n textures be made after a change of the frame size.
    wchar_t buf[32];
    const long most = width_ && !Fits(f) && GetEnvironmentVariableW(L"FILMFI_TEST_MAX_TEXTURES", buf, 32) ? _wtol(buf) : count_;
    std::vector<ComPtr<ID3D11Texture2D>> textures;
    for (long i = 0; i < count_; ++i) {
        ComPtr<ID3D11Texture2D> t;
        const HRESULT hr = i < most ? device_->CreateTexture2D(&d, nullptr, &t) : E_OUTOFMEMORY;
        if (FAILED(hr)) {
            char text[80];
            sprintf_s(text, "texture %ld of %ld failed: 0x%08lx", i + 1, count_, static_cast<unsigned long>(hr));
            throw TextureError(text);
        }
        writer->Prepare(t.Get());
        textures.push_back(std::move(t));
    }
    memory_.assign(static_cast<size_t>(FrameSize(f)), 0);
    allocator_->Replace(textures, FrameSize(f));
    writer_ = std::move(writer);
    width_ = f.width;
    height_ = f.height;
    bytes_per_px_ = f.bytes_per_px;
}

bool NativeOutput::Fits(const FrameFormat& f) const {
    return width_ == f.width && height_ == f.height && bytes_per_px_ == f.bytes_per_px;
}

bool NativeOutput::SetFormat(const FrameFormat& f) {
    if (Fits(f)) return true;
    if (!Supports(f)) return false;
    const auto make = [&](long count) {
        const long before = std::exchange(count_, count);
        bool ok = true;
        try {
            MakeTextures(f);
        } catch (const std::exception& e) {
            Log("output: %ld textures %dx%d: %s", count, f.width, f.height, e.what());
            ok = false;
        }
        count_ = before;  // the next size tries the full number again
        return ok;
    };
    if (make(count_)) return true;
    // Not enough video memory for the frames that wait for the renderer: better few than none.
    if (count_ <= kMinBuffers) return false;
    // D3D11 frees the textures of the failed attempt only at a flush. The renderer uses the context, too.
    WaitForSingleObject(mutex_, INFINITE);
    context_->Flush();
    ReleaseMutex(mutex_);
    if (!make(kMinBuffers)) return false;
    Log("output: only %ld textures for this size", kMinBuffers);
    return true;
}

FrameTarget NativeOutput::Target(IMediaSample* sample) {
    FrameTarget t;
    t.data = memory_.data();
    t.stride = width_ * bytes_per_px_;
    t.writer = writer_.get();
    t.texture = static_cast<NativeSample*>(static_cast<CMediaSample*>(sample))->texture();
    return t;
}

}  // namespace filmfi
