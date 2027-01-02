// filmfi_graphtest: builds LAV Splitter -> LAV Video -> [FilmFI] -> sink and checks the pass-through.
//
//   filmfi_graphtest compare <file> [--start s] [--frames n]
//       Runs the graph once without and once with FilmFI (forced to pass-through) into a checking sink and compares
//       media type, timestamps, flags, pixel checksums and side data (HDR10, HDR10+, Dolby
//       Vision) frame by frame.
//   filmfi_graphtest rate <file> [--start s] [--frames n] [--fps r] [--mode high]
//       Checks the rate conversion: spacing and duration of the output frames, which source
//       frame each one shows, side data. Output frames between source frames are interpolated
//       or show one of the two source frames (cuts, failed pairs); in every mode except off at
//       least 90 % must be interpolated (unless FILMFI_FAST_BLEND=1; else the test turns that blend
//       off). Mode off: at most one new picture per source frame (the even blend), none if the output
//       rate is a multiple of the source rate.
//
// --mode sets FILMFI_MODE (off, 1-5, custom) for every command; rate defaults to 5. The debugging switches
// (FILMFI_SHOW_KIND, FILMFI_TINT_CUTS) are off unless their variables are set; play and madvr use the stored ones.
//   filmfi_graphtest half <file of 24 or 23.976 fps> [--start s] [--frames n]
//       Spacing::Half: every output frame at 60 fps and strength 50 % is the picture at its place in the output at 120 fps and
//       full strength: the even ones bit for bit, the odd ones (their place differs by the rounding of the film's times) closer to it than to
//       the ones before and after. An odd one right after a cut would differ: it shows the new shot already.
//   filmfi_graphtest seek <file> [--start s] [--fps r]
//       Seeks while running and cycles stop/run; checks that nothing hangs and the output
//       restarts at the new position.
//   filmfi_graphtest play <file> [--start s] [--seconds n] [--without] [--fullscreen] [--fps display|r] [--audio] [--shot bmp]
//   filmfi_graphtest madvr <file> [the same] [--renderer ax]
//       Plays into FrankyRenderer (play) or madVR in a window so the picture can be checked by eye. The output rate
//       follows the display unless --fps forces one. --fullscreen covers the primary display.
//       Prints the renderer's drawn and dropped frames.
//
// LAV is loaded directly from its DLLs (default: the copy shipped with MPC-HC), so it does not
// have to be registered; FilmFI is loaded from filmfi.ax next to this program.
#include <streams.h>

#include <dvdmedia.h>
#include <initguid.h>

#include <psapi.h>
#include <dbghelp.h>

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <cwchar>
#include <string>
#include <unordered_set>
#include <vector>

#include "../src/filmfi_filter.h"
#include "../src/interpolator.h"
#include "../src/settings.h"
#include "../src/side_data.h"

// {B98D13E7-55DB-4385-A33D-09FD1BA26338}
DEFINE_GUID(CLSID_LAVSplitterSource, 0xb98d13e7, 0x55db, 0x4385, 0xa3, 0x3d, 0x09, 0xfd, 0x1b, 0xa2, 0x63, 0x38);
// {EE30215D-164F-4A92-A4EB-9D4C13390F9F}
DEFINE_GUID(CLSID_LAVVideo, 0xee30215d, 0x164f, 0x4a92, 0xa4, 0xeb, 0x9d, 0x4c, 0x13, 0x39, 0x0f, 0x9f);
// {E1A8B82A-32CE-4B0D-BE0D-AA68C772E423}
DEFINE_GUID(CLSID_madVR, 0xe1a8b82a, 0x32ce, 0x4b0d, 0xbe, 0x0d, 0xaa, 0x68, 0xc7, 0x72, 0xe4, 0x23);
// {71F080AA-8661-4093-B15E-4F6903E77D0A}
DEFINE_GUID(CLSID_MPCVR, 0x71f080aa, 0x8661, 0x4093, 0xb1, 0x5e, 0x4f, 0x69, 0x03, 0xe7, 0x7d, 0x0a);
// {B864E92A-1BDF-4DA1-9004-CBF467DF239A}
DEFINE_GUID(CLSID_FrankyRenderer, 0xb864e92a, 0x1bdf, 0x4da1, 0x90, 0x04, 0xcb, 0xf4, 0x67, 0xdf, 0x23, 0x9a);

// BaseClasses expects these when linked into an executable.
CFactoryTemplate g_Templates[1] = {};
int g_cTemplates = 0;

namespace {

#define CHECK(expr)                                                                       \
    do {                                                                                  \
        HRESULT hr_ = (expr);                                                             \
        if (FAILED(hr_)) {                                                                \
            fwprintf(stderr, L"failed (0x%08lx): %hs\n", static_cast<unsigned long>(hr_), #expr); \
            exit(2);                                                                      \
        }                                                                                 \
    } while (0)

template <class T>
struct ComPtr {
    T* p = nullptr;
    ~ComPtr() { if (p) p->Release(); }
    T** operator&() { return &p; }
    T* operator->() const { return p; }
    operator T*() const { return p; }
};

bool g_samples = false;     // FrameRecord::luma
bool g_checksums = true;  // off in the speed test: the byte-wise CRC of a 4K frame takes ~30 ms

uint32_t Crc32(const BYTE* data, size_t n, uint32_t crc) {
    static uint32_t table[256];
    static bool init = false;
    if (!init) {
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) c = (c & 1) ? 0xEDB88320u ^ (c >> 1) : c >> 1;
            table[i] = c;
        }
        init = true;
    }
    crc = ~crc;
    for (size_t i = 0; i < n; ++i) crc = table[(crc ^ data[i]) & 0xFF] ^ (crc >> 8);
    return ~crc;
}

HRESULT LoadFromDll(const std::wstring& path, REFCLSID clsid, IBaseFilter** out) {
    HMODULE dll = LoadLibraryExW(path.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
    if (!dll) return HRESULT_FROM_WIN32(GetLastError());
    using GetClassObject = HRESULT(STDAPICALLTYPE*)(REFCLSID, REFIID, void**);
    auto get = reinterpret_cast<GetClassObject>(GetProcAddress(dll, "DllGetClassObject"));
    if (!get) return E_NOINTERFACE;
    ComPtr<IClassFactory> factory;
    HRESULT hr = get(clsid, IID_IClassFactory, reinterpret_cast<void**>(&factory));
    if (FAILED(hr)) return hr;
    return factory->CreateInstance(nullptr, IID_IBaseFilter, reinterpret_cast<void**>(out));
}

IPin* FindPin(IBaseFilter* f, PIN_DIRECTION dir, bool video_only) {
    ComPtr<IEnumPins> pins;
    if (FAILED(f->EnumPins(&pins))) return nullptr;
    IPin* pin = nullptr;
    while (pins->Next(1, &pin, nullptr) == S_OK) {
        PIN_DIRECTION d;
        pin->QueryDirection(&d);
        bool ok = d == dir;
        if (ok && video_only) {
            ok = false;
            ComPtr<IEnumMediaTypes> types;
            AM_MEDIA_TYPE* mt = nullptr;
            if (SUCCEEDED(pin->EnumMediaTypes(&types))) {
                while (!ok && types->Next(1, &mt, nullptr) == S_OK) {
                    ok = mt->majortype == MEDIATYPE_Video;
                    DeleteMediaType(mt);
                }
            }
        }
        if (ok) return pin;
        pin->Release();
    }
    return nullptr;
}

// ---------------------------------------------------------------------------------------------
// Checking sink

struct FrameRecord {
    REFERENCE_TIME start = 0, stop = 0;
    bool time_valid = false;
    DWORD flags = 0;  // sync point, discontinuity
    uint32_t crc = 0;
    std::vector<uint8_t> luma;  // every eighth pixel of every eighth row, if g_samples
    // side data: size and checksum per type (0 = absent)
    size_t hdr = 0, cll = 0, hdr10p = 0, dovi_rpu = 0, dovi_meta = 0;
    uint32_t side_crc = 0;
};

struct StreamInfo {
    GUID subtype{};
    LONG width = 0, height = 0;
    REFERENCE_TIME avg_time = 0;
    DWORD control_flags = 0;  // DXVA_ExtendedFormat bits from VIDEOINFOHEADER2
    // Field by field: memcmp would also compare the uninitialised padding at the end.
    bool operator==(const StreamInfo& o) const {
        return subtype == o.subtype && width == o.width && height == o.height && avg_time == o.avg_time &&
               control_flags == o.control_flags;
    }
};

// --native: the sink takes D3D11 textures like madVR and reads them back for the checks.
bool g_native = false;
std::atomic<int> g_native_frames{0};

class SinkPin : public CRendererInputPin, public ID3D11DecoderConfiguration {
public:
    SinkPin(CBaseRenderer* r, HRESULT* hr) : CRendererInputPin(r, hr, L"In") {}
    DECLARE_IUNKNOWN
    STDMETHODIMP NonDelegatingQueryInterface(REFIID riid, void** ppv) override {
        if (g_native && offer_native && riid == __uuidof(ID3D11DecoderConfiguration))
            return GetInterface(static_cast<ID3D11DecoderConfiguration*>(this), ppv);
        return CRendererInputPin::NonDelegatingQueryInterface(riid, ppv);
    }
    HRESULT STDMETHODCALLTYPE ActivateD3D11Decoding(ID3D11Device* device, ID3D11DeviceContext* context, HANDLE mutex,
                                                    UINT) override {
        device_ = device;
        context_ = context;
        mutex_ = mutex;
        return S_OK;
    }
    UINT STDMETHODCALLTYPE GetD3D11AdapterIndex() override { return 0; }
    HRESULT BreakConnect() override {
        device_.Reset();
        context_.Reset();
        mutex_ = nullptr;
        return CRendererInputPin::BreakConnect();
    }
    bool offer_native = true;  // not to LAV Video, which would decode into textures itself

    // The texture's picture in host memory, rows without padding.
    bool Read(IMediaSample* s, std::vector<BYTE>* out, int* w, int* h) {
        Microsoft::WRL::ComPtr<IMediaSampleD3D11> native;
        Microsoft::WRL::ComPtr<ID3D11Texture2D> tex, copy;
        UINT slice = 0;
        if (!device_ || FAILED(s->QueryInterface(__uuidof(IMediaSampleD3D11), &native)) ||
            FAILED(native->GetD3D11Texture(0, &tex, &slice)))
            return false;
        D3D11_TEXTURE2D_DESC d{};
        tex->GetDesc(&d);
        const int bpp = d.Format == DXGI_FORMAT_P010 ? 2 : 1;
        *w = static_cast<int>(d.Width);
        *h = static_cast<int>(d.Height);
        d.Usage = D3D11_USAGE_STAGING;
        d.BindFlags = d.MiscFlags = 0;
        d.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
        if (FAILED(device_->CreateTexture2D(&d, nullptr, &copy))) return false;
        WaitForSingleObject(mutex_, INFINITE);
        context_->CopyResource(copy.Get(), tex.Get());
        D3D11_MAPPED_SUBRESOURCE m{};
        const bool ok = SUCCEEDED(context_->Map(copy.Get(), 0, D3D11_MAP_READ, 0, &m));
        if (ok) {
            const size_t row = static_cast<size_t>(d.Width) * bpp, rows = d.Height * 3 / 2;
            out->resize(row * rows);
            for (size_t y = 0; y < rows; ++y)
                memcpy(out->data() + y * row, static_cast<const BYTE*>(m.pData) + y * m.RowPitch, row);
            context_->Unmap(copy.Get(), 0);
        }
        ReleaseMutex(mutex_);
        ++g_native_frames;
        return ok;
    }

private:
    Microsoft::WRL::ComPtr<ID3D11Device> device_;
    Microsoft::WRL::ComPtr<ID3D11DeviceContext> context_;
    HANDLE mutex_ = nullptr;

public:
    STDMETHODIMP GetAllocator(IMemAllocator** allocator) override {
        if (!allocator) return E_POINTER;
        CAutoLock lock(m_pLock);
        if (!m_pAllocator) {
            HRESULT hr = S_OK;
            auto* a = new filmfi::SideDataAllocator(&hr);
            a->AddRef();
            m_pAllocator = a;
        }
        m_pAllocator->AddRef();
        *allocator = m_pAllocator;
        return S_OK;
    }
};

// typeseek --lose: the sink refuses samples that carry a type of another height than this one
// (S_FALSE, as a renderer that is being flushed); 0: off.
std::atomic<long> g_lose_not{0};
std::atomic<int> g_lost{0};

class CheckSink : public CBaseRenderer {
public:
    HRESULT Receive(IMediaSample* s) override {
        AM_MEDIA_TYPE* type = nullptr;
        if (g_lose_not && s->GetMediaType(&type) == S_OK && type) {
            const int h = filmfi::ParseFormat(CMediaType(*type)).height;
            DeleteMediaType(type);
            if (h != g_lose_not) {
                ++g_lost;
                return S_FALSE;
            }
        }
        return CBaseRenderer::Receive(s);
    }
    CheckSink(HRESULT* hr, int max_frames)
        : CBaseRenderer(GUID_NULL, NAME("check sink"), nullptr, hr), max_frames_(max_frames) {
        done_ = CreateEvent(nullptr, TRUE, FALSE, nullptr);
    }
    ~CheckSink() override { CloseHandle(done_); }

    CBasePin* GetPin(int n) override {
        CAutoLock lock(&m_InterfaceLock);
        if (n != 0) return nullptr;
        if (!m_pInputPin) {
            HRESULT hr = S_OK;
            m_pInputPin = new SinkPin(this, &hr);
        }
        return m_pInputPin;
    }

    HRESULT CheckMediaType(const CMediaType* mt) override {
        // typeseek --reject: refuses a new frame size, but only with the output frame rate (what the
        // filter sends), not with the source's (its input pin asks first and would end the stream).
        if (reject_size && info_.height && *mt->FormatType() == FORMAT_VideoInfo2) {
            auto* v = reinterpret_cast<const VIDEOINFOHEADER2*>(mt->Format());
            if (v->bmiHeader.biHeight != info_.height && v->AvgTimePerFrame < 300'000) {
                ++rejected;
                return VFW_E_TYPE_NOT_ACCEPTED;
            }
        }
        return filmfi::ParseFormat(*mt).valid ? S_OK : VFW_E_TYPE_NOT_ACCEPTED;
    }

    HRESULT SetMediaType(const CMediaType* mt) override {
        mt_ = *mt;
        fmt_ = filmfi::ParseFormat(*mt);
        info_.subtype = *mt->Subtype();
        if (*mt->FormatType() == FORMAT_VideoInfo2) {
            auto* v = reinterpret_cast<const VIDEOINFOHEADER2*>(mt->Format());
            info_.width = v->bmiHeader.biWidth;
            info_.height = v->bmiHeader.biHeight;
            info_.avg_time = v->AvgTimePerFrame;
            info_.control_flags = v->dwControlFlags;
            visible_w_ = v->rcSource.right > v->rcSource.left ? v->rcSource.right - v->rcSource.left : v->bmiHeader.biWidth;
            visible_h_ = v->rcSource.bottom > v->rcSource.top ? v->rcSource.bottom - v->rcSource.top : std::abs(v->bmiHeader.biHeight);
        }
        return S_OK;
    }

    // Records up to `limit` frames in total; done() is signalled when they are there.
    void SetLimit(int limit) {
        CAutoLock lock(&records_lock_);
        max_frames_ = limit;
        if (static_cast<int>(frames.size()) >= max_frames_) SetEvent(done_); else ResetEvent(done_);
    }
    std::vector<FrameRecord> Snapshot() {
        CAutoLock lock(&records_lock_);
        return frames;
    }

    HRESULT DoRenderSample(IMediaSample* s) override {
        CAutoLock lock(&records_lock_);
        ++total;
        if (static_cast<int>(frames.size()) >= max_frames_) return S_OK;
        AM_MEDIA_TYPE* changed = nullptr;
        if (s->GetMediaType(&changed) == S_OK && changed) {
            CMediaType mt(*changed);
            DeleteMediaType(changed);
            SetMediaType(&mt);
            ++type_changes;
        }
        FrameRecord r;
        r.time_valid = s->GetTime(&r.start, &r.stop) == S_OK;
        r.flags = (s->IsSyncPoint() == S_OK ? 1 : 0) | (s->IsDiscontinuity() == S_OK ? 2 : 0);
        BYTE* p = nullptr;
        std::vector<BYTE> from_texture;
        int tex_w = 0, tex_h = 0;
        if (FAILED(s->GetPointer(&p)) && static_cast<SinkPin*>(m_pInputPin)->Read(s, &from_texture, &tex_w, &tex_h) &&
            from_texture.size() == static_cast<size_t>(filmfi::FrameSize(fmt_)) && tex_h == fmt_.height) {
            p = from_texture.data();
        }
        if (!p) {
            wprintf(L"  frame %zu: no picture (texture %dx%d, type %dx%d)\n", frames.size(), tex_w, tex_h, fmt_.width, fmt_.height);
            ExitProcess(4);
        }
        // Checksum over the visible area only, so different strides compare equal.
        const size_t row = static_cast<size_t>(visible_w_) * fmt_.bytes_per_px;
        uint32_t crc = 0;
        if (g_checksums) {
            for (int y = 0; y < visible_h_; ++y) crc = Crc32(p + static_cast<size_t>(y) * fmt_.stride, row, crc);
            const BYTE* uv = p + static_cast<size_t>(fmt_.stride) * fmt_.height;
            for (int y = 0; y < visible_h_ / 2; ++y) crc = Crc32(uv + static_cast<size_t>(y) * fmt_.stride, row, crc);
        }
        r.crc = crc;
        if (g_samples)
            for (int y = 4; y < visible_h_; y += 8)
                for (int x = 4; x < visible_w_; x += 8) r.luma.push_back(p[static_cast<size_t>(y) * fmt_.stride + (x + 1) * fmt_.bytes_per_px - 1]);
        // GRAPHTEST_DUMP=<dir>: writes output frames 20-24 as raw files (visible area, Y then CbCr).
        // GRAPHTEST_DUMP_RANGE=first,count changes the frames; GRAPHTEST_DUMP_Y8=1 writes only the
        // luma plane as 8 bit (for long motion measurements).
        size_t dump_first = 20, dump_count = 5;
        if (const char* r = getenv("GRAPHTEST_DUMP_RANGE")) sscanf_s(r, "%zu,%zu", &dump_first, &dump_count);
        const char* y8 = getenv("GRAPHTEST_DUMP_Y8");
        if (const char* dir = getenv("GRAPHTEST_DUMP"); dir && y8 && frames.size() >= dump_first &&
                                                       frames.size() < dump_first + dump_count) {
            char name[MAX_PATH];
            sprintf_s(name, "%s\\frame_%04zu.y8", dir, frames.size());
            FILE* f = nullptr;
            if (fopen_s(&f, name, "wb") == 0 && f) {
                const int w = visible_w_;
                const bool eight = fmt_.bytes_per_px == 1;
                std::vector<BYTE> line(w);
                for (int y = 0; y < visible_h_; ++y) {
                    const BYTE* src = p + static_cast<size_t>(y) * fmt_.stride;
                    for (int x = 0; x < w; ++x)
                        line[x] = eight ? src[x] : static_cast<BYTE>(reinterpret_cast<const uint16_t*>(src)[x] >> 8);
                    fwrite(line.data(), 1, w, f);
                }
                fclose(f);
            }
        } else if (const char* dir = getenv("GRAPHTEST_DUMP"); dir && frames.size() >= dump_first &&
                                                              frames.size() < dump_first + dump_count) {
            char name[MAX_PATH];
            sprintf_s(name, "%s\\frame_%03zu.yuv", dir, frames.size());
            FILE* f = nullptr;
            if (fopen_s(&f, name, "wb") == 0 && f) {
                for (int y = 0; y < visible_h_; ++y) fwrite(p + static_cast<size_t>(y) * fmt_.stride, 1, row, f);
                const BYTE* uvp = p + static_cast<size_t>(fmt_.stride) * fmt_.height;
                for (int y = 0; y < visible_h_ / 2; ++y) fwrite(uvp + static_cast<size_t>(y) * fmt_.stride, 1, row, f);
                fclose(f);
            }
        }

        ComPtr<IMediaSideData> sd;
        if (SUCCEEDED(s->QueryInterface(__uuidof(IMediaSideData), reinterpret_cast<void**>(&sd)))) {
            struct { const GUID* g; size_t* n; } types[] = {
                {&IID_MediaSideDataHDR, &r.hdr}, {&IID_MediaSideDataHDRContentLightLevel, &r.cll},
                {&IID_MediaSideDataHDR10Plus, &r.hdr10p}, {&IID_MediaSideDataDOVIRPU, &r.dovi_rpu},
                {&IID_MediaSideDataDOVIMetadataV2, &r.dovi_meta}};
            for (auto& t : types) {
                const BYTE* d = nullptr;
                size_t n = 0;
                if (SUCCEEDED(sd->GetSideData(*t.g, &d, &n)) && d) {
                    *t.n = n;
                    r.side_crc = Crc32(d, n, r.side_crc);
                }
            }
            if (frames.empty() && r.hdr == sizeof(SideDataMasteringDisplay)) {
                const BYTE* d = nullptr; size_t n = 0;
                sd->GetSideData(IID_MediaSideDataHDR, &d, &n);
                hdr_first = *reinterpret_cast<const SideDataMasteringDisplay*>(d);
                have_hdr_first = true;
            }
            if (frames.empty() && r.cll == sizeof(SideDataLightLevel)) {
                const BYTE* d = nullptr; size_t n = 0;
                sd->GetSideData(IID_MediaSideDataHDRContentLightLevel, &d, &n);
                cll_first = *reinterpret_cast<const SideDataLightLevel*>(d);
                have_cll_first = true;
            }
        }
        frames.push_back(r);
        if (static_cast<int>(frames.size()) >= max_frames_) SetEvent(done_);
        return S_OK;
    }

    HANDLE done() const { return done_; }
    bool reject_size = false;
    std::atomic<int> rejected{0};

    std::vector<FrameRecord> frames;
    std::atomic<uint64_t> total{0};  // all frames received, also beyond the record limit
    StreamInfo info_;
    int type_changes = 0;
    SideDataMasteringDisplay hdr_first{};
    SideDataLightLevel cll_first{};
    bool have_hdr_first = false, have_cll_first = false;

private:
    int max_frames_;
    HANDLE done_;
    CCritSec records_lock_;
    CMediaType mt_;
    filmfi::FrameFormat fmt_;
    int visible_w_ = 0, visible_h_ = 0;
};

// ---------------------------------------------------------------------------------------------

struct Options {
    std::wstring mode, file;
    std::wstring lav_dir = L"C:\\Program Files\\MPC-HC\\LAVFilters64";
    std::wstring filmfi_path;
    double start = 0;
    int frames = 240;
    double seconds = 20;
    bool without = false;
    bool fullscreen = false;           // madvr: borderless on the whole primary display
    std::wstring fps = L"60000/1001";  // forced output rate for the rate/seek tests; madvr: "display"
    std::wstring filmfi_mode;          // FILMFI_MODE, empty: the filter's default (rate test: high)
    double seek_every = 0;             // soak: random seek every n seconds (wall time), 0 = none
    long fail_after = 0;               // FILMFI_TEST_FAIL_AFTER: simulated GPU error after n frames
    double change = 0;                 // typeseek: time of the frame size change in the file
    bool lose = false;                 // typeseek: the renderer refuses the first sample of the new size
    bool reject = false;               // typeseek: the renderer refuses the new size
    std::wstring shot;                 // madvr: file for the picture at the end (BMP)
    bool audio = false;                // madvr: plays the sound as well, on the default device
    std::wstring renderer;             // madvr: path of MpcVideoRenderer64.ax to play into MPC Video Renderer instead
    double apply_at = 0;               // soak: at n s switch the stored network resolution and apply it (as the property page)
};

struct Graph {
    ComPtr<IGraphBuilder> graph;
    ComPtr<IBaseFilter> source, decoder, filmfi, renderer;
};

void BuildChain(const Options& o, Graph& g, IBaseFilter* renderer, bool with_filmfi) {
    CHECK(CoCreateInstance(CLSID_FilterGraph, nullptr, CLSCTX_INPROC_SERVER, IID_IGraphBuilder, reinterpret_cast<void**>(&g.graph)));
    CHECK(LoadFromDll(o.lav_dir + L"\\LAVSplitter.ax", CLSID_LAVSplitterSource, &g.source));
    CHECK(LoadFromDll(o.lav_dir + L"\\LAVVideo.ax", CLSID_LAVVideo, &g.decoder));
    CHECK(g.graph->AddFilter(g.source, L"LAV Splitter Source"));
    ComPtr<IFileSourceFilter> fs;
    CHECK(g.source->QueryInterface(IID_IFileSourceFilter, reinterpret_cast<void**>(&fs)));
    CHECK(fs->Load(o.file.c_str(), nullptr));
    CHECK(g.graph->AddFilter(g.decoder, L"LAV Video Decoder"));
    CHECK(g.graph->AddFilter(renderer, L"Renderer"));

    ComPtr<IPin> src_out, dec_in, dec_out, rend_in;
    src_out.p = FindPin(g.source, PINDIR_OUTPUT, true);
    dec_in.p = FindPin(g.decoder, PINDIR_INPUT, false);
    dec_out.p = FindPin(g.decoder, PINDIR_OUTPUT, false);
    rend_in.p = FindPin(renderer, PINDIR_INPUT, false);
    if (auto* check = dynamic_cast<CheckSink*>(renderer)) static_cast<SinkPin*>(check->GetPin(0))->offer_native = with_filmfi;
    if (!src_out || !dec_in || !dec_out || !rend_in) {
        fwprintf(stderr, L"pins not found\n");
        exit(2);
    }
    CHECK(g.graph->ConnectDirect(src_out, dec_in, nullptr));
    if (with_filmfi) {
        CHECK(LoadFromDll(o.filmfi_path, filmfi::CLSID_FilmFI, &g.filmfi));
        CHECK(g.graph->AddFilter(g.filmfi, L"FilmFI"));
        ComPtr<IPin> f_in, f_out;
        f_in.p = FindPin(g.filmfi, PINDIR_INPUT, false);
        f_out.p = FindPin(g.filmfi, PINDIR_OUTPUT, false);
        CHECK(g.graph->ConnectDirect(dec_out, f_in, nullptr));
        CHECK(g.graph->ConnectDirect(f_out, rend_in, nullptr));
    } else {
        CHECK(g.graph->ConnectDirect(dec_out, rend_in, nullptr));
    }
    if (o.start > 0) {
        ComPtr<IMediaSeeking> seek;
        CHECK(g.graph->QueryInterface(IID_IMediaSeeking, reinterpret_cast<void**>(&seek)));
        REFERENCE_TIME pos = static_cast<REFERENCE_TIME>(o.start * 1e7);
        CHECK(seek->SetPositions(&pos, AM_SEEKING_AbsolutePositioning, nullptr, AM_SEEKING_NoPositioning));
    }
}

const wchar_t* SubtypeName(const GUID& g) {
    if (g.Data1 == 0x3231564E) return L"NV12";
    if (g.Data1 == 0x30313050) return L"P010";
    if (g.Data1 == 0x36313050) return L"P016";
    if (g.Data1 == 0x32315659) return L"YV12";
    return L"other";
}

struct RunResult {
    std::vector<FrameRecord> frames;
    StreamInfo info;
    int type_changes = 0;
    SideDataMasteringDisplay hdr{};
    SideDataLightLevel cll{};
    bool have_hdr = false, have_cll = false;
    DWORD ms = 0;  // run time from start to the last frame
};

RunResult RunToSink(const Options& o, bool with_filmfi) {
    HRESULT hr = S_OK;
    auto* sink = new CheckSink(&hr, o.frames);
    sink->AddRef();
    RunResult res;
    {
        Graph g;
        BuildChain(o, g, sink, with_filmfi);
        ComPtr<IMediaFilter> mf;
        CHECK(g.graph->QueryInterface(IID_IMediaFilter, reinterpret_cast<void**>(&mf)));
        CHECK(mf->SetSyncSource(nullptr));  // no clock: render as fast as possible
        ComPtr<IMediaControl> ctl;
        ComPtr<IMediaEvent> ev;
        CHECK(g.graph->QueryInterface(IID_IMediaControl, reinterpret_cast<void**>(&ctl)));
        CHECK(g.graph->QueryInterface(IID_IMediaEvent, reinterpret_cast<void**>(&ev)));
        HANDLE ev_handle = nullptr;
        ev->GetEventHandle(reinterpret_cast<OAEVENT*>(&ev_handle));
        CHECK(ctl->Run());
        HANDLE handles[2] = {sink->done(), ev_handle};
        DWORD start = GetTickCount();
        // GRAPHTEST_WAIT_MS: longest wait without progress (default 120 s; engine builds take longer)
        DWORD wait_ms = 120000;
        if (const char* w = getenv("GRAPHTEST_WAIT_MS")) wait_ms = static_cast<DWORD>(atol(w));
        for (;;) {
            DWORD w = WaitForMultipleObjects(2, handles, FALSE, wait_ms);
            if (w == WAIT_OBJECT_0) break;
            if (w == WAIT_OBJECT_0 + 1) {
                long code;
                LONG_PTR p1, p2;
                bool end = false;
                while (ev->GetEvent(&code, &p1, &p2, 0) == S_OK) {
                    if (code == EC_COMPLETE || code == EC_ERRORABORT || code == EC_USERABORT) end = true;
                    if (code == EC_ERRORABORT) fwprintf(stderr, L"graph error 0x%08lx\n", static_cast<unsigned long>(p1));
                    ev->FreeEventParams(code, p1, p2);
                }
                if (end) break;
                continue;
            }
            fwprintf(stderr, L"timeout\n");
            break;
        }
        DWORD ms = GetTickCount() - start;
        res.ms = ms;
        ctl->Stop();
        res.frames = sink->frames;
        res.info = sink->info_;
        res.type_changes = sink->type_changes;
        res.hdr = sink->hdr_first;
        res.have_hdr = sink->have_hdr_first;
        res.cll = sink->cll_first;
        res.have_cll = sink->have_cll_first;
        wprintf(L"  %-8s %zu frames in %lu ms (%.1f fps)\n", with_filmfi ? L"FilmFI" : L"direct", res.frames.size(),
                ms, ms ? res.frames.size() * 1000.0 / ms : 0.0);
    }
    sink->Release();
    return res;
}

int Compare(const Options& o) {
    wprintf(L"Decoding %zu frames from %.1f s (FilmFI forced to pass-through)\n", static_cast<size_t>(o.frames), o.start);
    SetEnvironmentVariableW(L"FILMFI_TARGET_FPS", L"1");  // below the source rate -> pass-through
    RunResult a = RunToSink(o, false);
    RunResult b = RunToSink(o, true);

    auto print_info = [](const wchar_t* name, const RunResult& r) {
        wprintf(L"  %-8s %s %ldx%ld, AvgTimePerFrame %lld, dwControlFlags 0x%08lx, type changes %d\n", name,
                SubtypeName(r.info.subtype), r.info.width, r.info.height, r.info.avg_time,
                static_cast<unsigned long>(r.info.control_flags), r.type_changes);
    };
    print_info(L"direct", a);
    print_info(L"FilmFI", b);
    if (b.have_hdr) {
        wprintf(L"  HDR10 mastering: R %.4f,%.4f G %.4f,%.4f B %.4f,%.4f WP %.4f,%.4f L %.4f-%.0f cd/m2\n",
                b.hdr.primary_x[2], b.hdr.primary_y[2], b.hdr.primary_x[0],
                b.hdr.primary_y[0], b.hdr.primary_x[1], b.hdr.primary_y[1],
                b.hdr.white_x, b.hdr.white_y, b.hdr.min_luminance,
                b.hdr.max_luminance);
    }
    if (b.have_cll) wprintf(L"  MaxCLL %u, MaxFALL %u\n", b.cll.max_cll, b.cll.max_fall);

    int errors = 0;
    auto fail = [&](size_t i, const wchar_t* what) {
        if (errors < 10) wprintf(L"  frame %zu: %s differs\n", i, what);
        ++errors;
    };
    if (a.frames.size() != b.frames.size()) {
        wprintf(L"  frame count differs: %zu vs %zu\n", a.frames.size(), b.frames.size());
        ++errors;
    }
    if (!(a.info == b.info)) {
        wprintf(L"  media type differs\n");
        ++errors;
    }
    size_t with_hdr = 0, with_cll = 0, with_rpu = 0, with_meta = 0, with_hdr10p = 0;
    for (size_t i = 0; i < std::min(a.frames.size(), b.frames.size()); ++i) {
        const FrameRecord &x = a.frames[i], &y = b.frames[i];
        if (x.time_valid != y.time_valid || x.start != y.start || x.stop != y.stop) fail(i, L"timestamp");
        if (x.flags != y.flags) fail(i, (L"sample flags (" + std::to_wstring(x.flags) + L", FilmFI " + std::to_wstring(y.flags) + L")").c_str());
        if (x.crc != y.crc) fail(i, L"pixel checksum");
        if (x.hdr != y.hdr || x.cll != y.cll || x.hdr10p != y.hdr10p || x.dovi_rpu != y.dovi_rpu ||
            x.dovi_meta != y.dovi_meta || x.side_crc != y.side_crc)
            fail(i, L"side data");
        with_hdr += y.hdr > 0;
        with_cll += y.cll > 0;
        with_rpu += y.dovi_rpu > 0;
        with_meta += y.dovi_meta > 0;
        with_hdr10p += y.hdr10p > 0;
    }
    size_t direct_hdr = 0, direct_rpu = 0;
    size_t direct_hdr10p = 0;
    for (auto& x : a.frames) { direct_hdr += x.hdr > 0; direct_rpu += x.dovi_rpu > 0; direct_hdr10p += x.hdr10p > 0; }
    wprintf(L"  side data on direct output: HDR10 %zu, HDR10+ %zu, DoVi RPU %zu of %zu frames\n", direct_hdr, direct_hdr10p,
            direct_rpu, a.frames.size());
    wprintf(L"  side data on FilmFI output: HDR10 %zu, CLL %zu, HDR10+ %zu, DoVi RPU %zu, DoVi metadata %zu of %zu frames\n",
            with_hdr, with_cll, with_hdr10p, with_rpu, with_meta, b.frames.size());
    wprintf(errors ? L"RESULT: %d differences\n" : L"RESULT: identical (%d differences)\n", errors);
    return errors ? 1 : 0;
}

bool WaitForSink(IMediaEvent* ev, CheckSink* sink, DWORD timeout_ms) {
    HANDLE ev_handle = nullptr;
    ev->GetEventHandle(reinterpret_cast<OAEVENT*>(&ev_handle));
    HANDLE handles[2] = {sink->done(), ev_handle};
    for (;;) {
        DWORD w = WaitForMultipleObjects(2, handles, FALSE, timeout_ms);
        if (w == WAIT_OBJECT_0) return true;
        if (w != WAIT_OBJECT_0 + 1) return false;
        long code;
        LONG_PTR p1, p2;
        bool end = false;
        while (ev->GetEvent(&code, &p1, &p2, 0) == S_OK) {
            if (code == EC_COMPLETE || code == EC_ERRORABORT || code == EC_USERABORT) end = true;
            if (code == EC_ERRORABORT) wprintf(L"  graph error 0x%08lx\n", static_cast<unsigned long>(p1));
            ev->FreeEventParams(code, p1, p2);
        }
        if (end) return WaitForSingleObject(sink->done(), 0) == WAIT_OBJECT_0;
    }
}

// Speed: source frames per second through the chain, without checksums, with and without FilmFI.
int SpeedTest(const Options& o) {
    g_checksums = false;
    SetEnvironmentVariableW(L"FILMFI_TARGET_FPS", o.fps.c_str());
    SetEnvironmentVariableW(L"FILMFI_WAIT_ENGINES", L"1");
    filmfi::Rational out = filmfi::CapRate(filmfi::ParseRate(o.fps), filmfi::Settings::Load().max_fps);
    wprintf(L"Speed test: %d source frames from %.1f s -> %u/%u fps\n", o.frames, o.start, out.num, out.den);
    RunResult ref = RunToSink(o, false);
    if (ref.frames.size() < 3) { wprintf(L"RESULT: no frames\n"); return 1; }
    const double src_fps = 1e7 / ref.info.avg_time;
    Options o2 = o;
    o2.frames = static_cast<int>((ref.frames.back().start - ref.frames.front().start) * out.value() / 1e7);
    RunResult res = RunToSink(o2, true);
    const double need = src_fps;  // source frames per second needed for real time
    const double got = res.ms > 0 ? ref.frames.size() * 1000.0 / res.ms : 0;
    wprintf(L"  decoder alone %.1f source fps, with FilmFI %.1f source fps (%.1f output fps); real time needs %.1f\n",
            ref.ms > 0 ? ref.frames.size() * 1000.0 / ref.ms : 0, got, res.ms > 0 ? res.frames.size() * 1000.0 / res.ms : 0,
            need);
    wprintf(got >= need ? L"RESULT: faster than real time\n" : L"RESULT: slower than real time\n");
    return got >= need ? 0 : 1;
}

// Rate conversion: output spacing, count, chosen source frame, side data.
int RateTest(const Options& o) {
    filmfi::Rational out = filmfi::CapRate(filmfi::ParseRate(o.fps), filmfi::Settings::Load().max_fps);  // as the filter does
    SetEnvironmentVariableW(L"FILMFI_TARGET_FPS", o.fps.c_str());
    // Interpolate from the first frame on; GRAPHTEST_NO_WAIT=1 keeps the filter's behaviour during an
    // engine build (source frames with the progress display).
    if (!getenv("GRAPHTEST_NO_WAIT")) SetEnvironmentVariableW(L"FILMFI_WAIT_ENGINES", L"1");
    // The even blend on very fast motion does not interpolate on purpose: off unless FILMFI_FAST_BLEND
    // is set, and with it the 90 % rule below does not apply.
    const bool fast_blend = GetEnvironmentVariableW(L"FILMFI_FAST_BLEND", nullptr, 0) > 0 && filmfi::Settings::Load().fast_blend;
    if (GetEnvironmentVariableW(L"FILMFI_FAST_BLEND", nullptr, 0) == 0) SetEnvironmentVariableW(L"FILMFI_FAST_BLEND", L"0");
    wprintf(L"Rate test: %d source frames from %.1f s -> %u/%u fps\n", o.frames, o.start, out.num, out.den);
    RunResult ref = RunToSink(o, false);  // source frames as reference
    if (ref.frames.size() < 3) { wprintf(L"RESULT: no reference frames\n"); return 1; }
    const double src_fps = 1e7 / ref.info.avg_time;
    if (out.value() <= src_fps * 1.05) {
        // Display not faster than the source: FilmFI must pass the frames through unchanged.
        RunResult res = RunToSink(o, true);
        int errors = 0;
        for (size_t i = 0; i < std::min(res.frames.size(), ref.frames.size()); ++i) {
            const FrameRecord &x = ref.frames[i], &y = res.frames[i];
            if (x.start != y.start || x.stop != y.stop || x.crc != y.crc || x.side_crc != y.side_crc) ++errors;
        }
        if (res.frames.size() != ref.frames.size() || res.info.avg_time != ref.info.avg_time) ++errors;
        wprintf(L"  %.3f fps display is not faster than the %.3f fps source: pass-through, %zu frames\n", out.value(),
                src_fps, res.frames.size());
        wprintf(errors ? L"RESULT: %d errors\n" : L"RESULT: ok, identical to the source (%d errors)\n", errors);
        return errors ? 1 : 0;
    }
    const int expected = static_cast<int>((ref.frames.back().start - ref.frames.front().start) * out.value() / 1e7);
    Options o2 = o;
    o2.frames = expected;
    RunResult res = RunToSink(o2, true);

    int errors = 0;
    auto fail = [&](const wchar_t* what, size_t i) { if (errors < 10) wprintf(L"  output %zu: %s\n", i, what); ++errors; };
    const int64_t period = 10'000'000LL * out.den / out.num;
    wprintf(L"  source %.3f fps, output AvgTimePerFrame %lld (expected %lld), %zu output frames\n", src_fps,
            res.info.avg_time, period, res.frames.size());
    if (res.info.avg_time < period - 1 || res.info.avg_time > period + 1) fail(L"AvgTimePerFrame", 0);
    if (static_cast<int>(res.frames.size()) < expected) fail(L"too few output frames", res.frames.size());
    // Spacing::Half: every second output frame lies before its time, so it can miss the film frame at its time and show the next one.
    const filmfi::Settings set = filmfi::Settings::Load();
    const bool half = set.spacing == filmfi::Spacing::Half && set.mode != filmfi::Mode::Off && filmfi::ModeStrength(set.mode, set.custom) < 1.0 &&
                      !filmfi::WholeRatio(src_fps, out.value());
    size_t n = 0, repeats = 0, with_side = 0, interpolated = 0, between = 0, as_source = 0;
    std::wstring cadence;
    for (size_t i = 0; i < res.frames.size(); ++i) {
        const FrameRecord& f = res.frames[i];
        if (i > 0) {
            const int64_t d = f.start - res.frames[i - 1].start;
            if (d < period - 1 || d > period + 1) fail(L"irregular spacing", i);
        }
        if (f.stop - f.start < period - 1 || f.stop - f.start > period + 1) fail(L"wrong duration", i);
        if ((f.flags & 2) != (i == 0 ? 2 : 0)) fail(L"discontinuity flag", i);
        // expected content: nearer source frame
        // Within 1 ms of a source frame, before or after, the output shows that frame: source
        // times are rounded to milliseconds.
        while (n + 1 < ref.frames.size() && ref.frames[n + 1].start <= f.start + 10'000) ++n;
        if (n + 1 >= ref.frames.size()) break;
        const double phase = static_cast<double>(f.start - ref.frames[n].start) / (ref.frames[n + 1].start - ref.frames[n].start);
        // Output frames on a source frame show it exactly. All others are interpolated, or show one
        // of the two source frames (cut, mode), with that frame's side data; interpolated frames
        // carry the side data of one of the two.
        const FrameRecord &a = ref.frames[n], &b = ref.frames[n + 1];
        if (f.start - a.start <= 10'000) {
            if (f.crc != a.crc && !(half && i % 2)) fail(L"shows the wrong source frame", i);
        } else if (phase < 0.05 || phase > 0.95) {
            // Close to a source frame: that frame or an intermediate one.
        } else {
            ++between;
            if (f.crc != a.crc && f.crc != b.crc) ++interpolated;
            else if (a.crc != b.crc) ++as_source;
        }
        cadence += f.crc == a.crc ? L'=' : f.crc == b.crc ? L'>' : L'*';
        if (n + 1 < ref.frames.size() && i + 1 < res.frames.size() && res.frames[i + 1].start + 10'000 >= ref.frames[n + 1].start) cadence += L'|';
        if (f.crc == a.crc || (f.crc != b.crc && f.side_crc == a.side_crc)) {
            if (f.side_crc != a.side_crc) fail(L"side data not from the frame shown", i);
        } else if (f.side_crc != b.side_crc) {
            fail(L"side data not from the frame shown", i);
        }
        if (i > 0 && f.crc == res.frames[i - 1].crc) ++repeats;
        with_side += f.hdr > 0;
    }
    // = the pair's earlier source frame, > the later one, * new picture (interpolated or blended), | next pair.
    const bool off = o.filmfi_mode == L"off";
    wprintf(L"  cadence %s\n", cadence.c_str());
    wprintf(L"  %zu of %zu output frames lie between source frames: %zu interpolated, %zu show a source frame "
            L"(cuts, failed pairs; mode %s); %zu repeat the previous output frame; HDR side data on %zu\n",
            between, res.frames.size(), interpolated, as_source, o.filmfi_mode.c_str(), repeats, with_side);
    // Every mode except off interpolates every shot (fixed strength); only cuts and failed pairs show a source frame.
    if (o.filmfi_mode != L"off" && !fast_blend && !half && filmfi::ModeStrength(set.mode, set.custom) > 0.41 && between && interpolated * 10 < between * 9) fail(L"less than 90 % interpolated", 0);
    if (off) {
        filmfi::FrameRateMeter meter;  // as the filter: the header's rate can be wrong
        for (const FrameRecord& f : ref.frames) meter.Push(f.start);
        const double fps = meter.fps() > 0 ? meter.fps() : 1e7 / static_cast<double>(ref.info.avg_time);
        const bool whole = filmfi::WholeRatio(fps, out.value());
        if (whole && interpolated) fail(L"mode off: new pictures at a whole ratio", 0);
        if (whole && cadence.find(L'>') != std::wstring::npos) fail(L"mode off: uneven repeats at a whole ratio", 0);
        if (!whole && between && !interpolated) fail(L"mode off: nothing blended", 0);
        if (interpolated > ref.frames.size()) fail(L"mode off: more than one blend per source frame", 0);
    }
    wprintf(errors ? L"RESULT: %d errors\n" : L"RESULT: ok (%d errors)\n", errors);
    return errors ? 1 : 0;
}

// Spacing::Half against the output at twice the rate and full strength, which has a picture at every place it uses.
int HalfTest(const Options& o) {
    SetEnvironmentVariableW(L"FILMFI_WAIT_ENGINES", L"1");
    // What depends on the pictures made before, or on the strength.
    for (const wchar_t* name : {L"FILMFI_FAST_BLEND", L"FILMFI_KEEP_GRAIN"}) SetEnvironmentVariableW(name, L"0");
    SetEnvironmentVariableW(L"FILMFI_MAX_FPS", L"120");
    SetEnvironmentVariableW(L"FILMFI_MODE", L"custom");
    const auto run = [&](const wchar_t* fps, const wchar_t* strength, const wchar_t* spacing, int frames) {
        SetEnvironmentVariableW(L"FILMFI_TARGET_FPS", fps);
        SetEnvironmentVariableW(L"FILMFI_CUSTOM", strength);
        SetEnvironmentVariableW(L"FILMFI_SPACING", spacing);
        Options x = o;
        x.frames = frames;
        return RunToSink(x, true).frames;
    };
    g_samples = true;
    const auto full = run(L"119.88", L"1", L"0", o.frames * 5), half = run(L"59.94", L"0.5", L"2", o.frames * 5 / 2);
    const auto diff = [](const FrameRecord& a, const FrameRecord& b) {
        double sum = 0;
        for (size_t i = 0; i < a.luma.size() && i < b.luma.size(); ++i) sum += std::abs(a.luma[i] - b.luma[i]);
        return sum / std::max<size_t>(1, a.luma.size());
    };
    double off = 0, next = 0;
    size_t wrong = 0, compared = 0, same = 0;
    for (size_t k = 0; k < half.size(); ++k) {
        const size_t at = 2 * k - k % 2;  // 0.4 film frames each, the odd ones 0.2 earlier
        if (at >= full.size()) break;
        ++compared;
        // The times of both runs differ in the last bit, which can round a few samples to the next code value.
        bool ok = half[k].crc == full[at].crc || diff(half[k], full[at]) < 0.001;
        if (!ok && k % 2 && at + 1 < full.size()) {
            const double here = diff(half[k], full[at]), around = std::min(diff(half[k], full[at - 1]), diff(half[k], full[at + 1]));
            ok = here < 0.5 * around;
            off += here;
            next += around;
            if (!ok) wprintf(L"  output %zu: %.2f / 255 off, %.2f from the nearest neighbour\n", k, here, around);
        }
        if (!ok && ++wrong <= 10) wprintf(L"  output %zu is not the picture at %.1f film frames\n", k, at * 0.2);
        if (k && half[k].crc == half[k - 1].crc) ++same;
    }
    const bool ok = compared >= static_cast<size_t>(o.frames) && !wrong;
    wprintf(L"  odd ones: %.3f / 255 off their place, %.3f off its neighbours (mean)\n", 2 * off / std::max<size_t>(1, compared), 2 * next / std::max<size_t>(1, compared));
    wprintf(L"  %zu output frames compared, %zu differ, %zu repeat the one before\nRESULT: %s\n", compared, wrong, same, ok ? L"ok" : L"FAILED");
    return ok ? 0 : 1;
}

// Seeking while running, stop/run cycles: no hang, output restarts at the new position.
int SeekTest(const Options& o) {
    SetEnvironmentVariableW(L"FILMFI_TARGET_FPS", o.fps.c_str());
    wprintf(L"Seek test from %.1f s at %s fps\n", o.start, o.fps.c_str());
    HRESULT hr = S_OK;
    auto* sink = new CheckSink(&hr, 60);
    sink->AddRef();
    int errors = 0;
    {
        Graph g;
        BuildChain(o, g, sink, true);
        ComPtr<IMediaFilter> mf;
        ComPtr<IMediaControl> ctl;
        ComPtr<IMediaEvent> ev;
        ComPtr<IMediaSeeking> seek;
        CHECK(g.graph->QueryInterface(IID_IMediaFilter, reinterpret_cast<void**>(&mf)));
        CHECK(mf->SetSyncSource(nullptr));
        CHECK(g.graph->QueryInterface(IID_IMediaControl, reinterpret_cast<void**>(&ctl)));
        CHECK(g.graph->QueryInterface(IID_IMediaEvent, reinterpret_cast<void**>(&ev)));
        CHECK(g.graph->QueryInterface(IID_IMediaSeeking, reinterpret_cast<void**>(&seek)));

        struct Step { const wchar_t* what; double target; bool stop_first; };
        const Step steps[] = {{L"start", -1, false},
                              {L"seek forward while running", o.start + 300, false},
                              {L"seek back while running", o.start + 30, false},
                              {L"stop, seek, run", o.start + 600, true},
                              {L"stop, run again (same position)", -1, true},
                              {L"seek while running", o.start + 120, false}};
        int total = 0;
        for (const Step& st : steps) {
            if (st.stop_first) CHECK(ctl->Stop());
            if (st.target >= 0) {
                REFERENCE_TIME pos = static_cast<REFERENCE_TIME>(st.target * 1e7);
                CHECK(seek->SetPositions(&pos, AM_SEEKING_AbsolutePositioning, nullptr, AM_SEEKING_NoPositioning));
            }
            const size_t before = sink->Snapshot().size();
            total = static_cast<int>(before) + 60;
            sink->SetLimit(total);
            DWORD t0 = GetTickCount();
            if (st.stop_first || &st == &steps[0]) CHECK(ctl->Run());
            const bool ok = WaitForSink(ev, sink, 30000);
            auto frames = sink->Snapshot();
            const FrameRecord* first = frames.size() > before ? &frames[before] : nullptr;
            wprintf(L"  %-32s %s, %zu frames in %lu ms, first at %.3f s%s\n", st.what, ok ? L"ok" : L"TIMEOUT",
                    frames.size() - before, GetTickCount() - t0, first ? first->start / 1e7 : -1.0,
                    first && (first->flags & 2) ? L" (discontinuity)" : L"");
            if (!ok) ++errors;
            // after a seek the output starts near the target, relative to the new segment (0 = target)
            if (first && st.target >= 0 && (first->start < -5'000'000 || first->start > 20'000'000)) {
                wprintf(L"    first output not at the seek target\n");
                ++errors;
            }
        }
        DWORD t0 = GetTickCount();
        ctl->Stop();
        wprintf(L"  final stop in %lu ms\n", GetTickCount() - t0);
    }
    sink->Release();
    wprintf(errors ? L"RESULT: %d errors\n" : L"RESULT: ok (%d errors)\n", errors);
    return errors ? 1 : 0;
}

// Frame copy between formats, as when the renderer keeps its old format.
int CopyTest() {
    int errors = 0;
    const auto format = [](int w, int h, int stride_px, int bytes) {
        filmfi::FrameFormat f;
        f.width = stride_px;
        f.height = h;
        f.bytes_per_px = bytes;
        f.stride = stride_px * bytes;
        f.valid = w > 0;
        return f;
    };
    const auto get = [](const std::vector<BYTE>& b, const filmfi::FrameFormat& f, int x, int row) {
        const BYTE* p = b.data() + static_cast<size_t>(row) * f.stride;  // chroma rows follow the luma rows
        return f.bytes_per_px == 2 ? static_cast<int>(reinterpret_cast<const uint16_t*>(p)[x]) : static_cast<int>(p[x]);
    };
    for (int in_b : {1, 2}) for (int out_b : {1, 2}) for (int out_h : {8, 12, 16}) for (int out_w : {16, 24}) {
        const filmfi::FrameFormat in = format(16, 12, 16, in_b), out = format(out_w, out_h, out_w, out_b);
        std::vector<BYTE> src(filmfi::FrameSize(in)), dst(filmfi::FrameSize(out) + 64, 0xAA);
        for (size_t i = 0; i < src.size(); ++i) src[i] = static_cast<BYTE>(i * 37 + 11);
        filmfi::CopyFrame(src.data(), in, dst.data(), out);
        bool ok = true;
        for (size_t i = dst.size() - 64; i < dst.size(); ++i) ok &= dst[i] == 0xAA;  // nothing behind the frame
        const bool filled = in.height != out.height || in_b != out_b;
        for (int plane = 0; plane < 2; ++plane) {
            const int rows = plane ? out.height / 2 : out.height, in_rows = plane ? in.height / 2 : in.height;
            for (int y = 0; y < rows; ++y) for (int x = 0; x < out.width; ++x) {
                const int v = get(dst, out, x, (plane ? out.height : 0) + y);
                if (y < in_rows && x < in.width) {
                    const int s = get(src, in, x, (plane ? in.height : 0) + y);
                    ok &= v == (in_b == out_b ? s : in_b == 1 ? s << 8 : s >> 8);
                } else if (filled) {
                    ok &= v == (plane ? 128 : 16) << (out_b == 2 ? 8 : 0);
                }
            }
        }
        if (!ok) { wprintf(L"  %d -> %d bytes, 16x12 -> %dx%d: wrong\n", in_b, out_b, out_w, out_h); ++errors; }
    }
    wprintf(errors ? L"RESULT: %d errors\n" : L"RESULT: ok (%d errors)\n", errors);
    return errors ? 1 : 0;
}

// Output rate changes during playback (FILMFI_TARGET_FPS changed while running).
int SwitchTest(const Options& o) {
    SetEnvironmentVariableW(L"FILMFI_WAIT_ENGINES", L"1");
    const wchar_t* rates[] = {L"60000/1001", L"24", L"60", L"50", L"60000/1001", L"24"};
    SetEnvironmentVariableW(L"FILMFI_TARGET_FPS", rates[0]);
    HRESULT hr = S_OK;
    auto* sink = new CheckSink(&hr, 400);
    sink->AddRef();
    int errors = 0;
    {
        Graph g;
        BuildChain(o, g, sink, true);
        ComPtr<IMediaFilter> mf;
        ComPtr<IMediaControl> ctl;
        ComPtr<IMediaEvent> ev;
        CHECK(g.graph->QueryInterface(IID_IMediaFilter, reinterpret_cast<void**>(&mf)));
        CHECK(mf->SetSyncSource(nullptr));
        CHECK(g.graph->QueryInterface(IID_IMediaControl, reinterpret_cast<void**>(&ctl)));
        CHECK(g.graph->QueryInterface(IID_IMediaEvent, reinterpret_cast<void**>(&ev)));
        CHECK(ctl->Run());
        // Changes the rate after every 50 outputs; the sink records all of them without a pause.
        for (size_t r = 1; r < std::size(rates); ++r) {
            const DWORD t0 = GetTickCount();
            while (sink->total < 50 * r && GetTickCount() - t0 < 30000) Sleep(1);
            SetEnvironmentVariableW(L"FILMFI_TARGET_FPS", rates[r]);
        }
        if (!WaitForSink(ev, sink, 30000)) { wprintf(L"  TIMEOUT\n"); ++errors; }
        ctl->Stop();
        const auto f = sink->Snapshot();
        // Every spacing is that of the current rate, in the order of `rates`. The first one after a
        // change still has the old spacing; only from a faster rate to pass-through (24 fps, source
        // times) it is shorter. A lost or additional output frame does not fit anywhere.
        size_t r = 0;
        const auto fits = [&](size_t k, int64_t d) {
            const filmfi::Rational q = filmfi::ParseRate(rates[k]);
            if (q.value() < 25) return d >= 405'000 && d <= 430'000;  // source times in ms
            return std::llabs(d - 10'000'000LL * q.den / q.num) <= 1;
        };
        for (size_t i = 1; i < f.size(); ++i) {
            const int64_t d = f[i].start - f[i - 1].start;
            if (d > 405'000 && f[i].crc == f[i - 1].crc) {
                wprintf(L"  output %zu: source frame shown twice\n", i);
                ++errors;
            }
            if (fits(r, d)) continue;
            if (r + 1 < std::size(rates)) {
                const filmfi::Rational q = filmfi::ParseRate(rates[r]);
                const bool to_pass = filmfi::ParseRate(rates[r + 1]).value() < 25;
                const bool shorter = to_pass && d > 0 && d <= 10'000'000LL * q.den / q.num + 11'000;
                if (shorter ? i + 1 < f.size() && fits(r + 1, f[i + 1].start - f[i].start) : fits(r + 1, d)) {
                    ++r;
                    wprintf(L"  %.4f s: now %s fps (spacing %.2f ms)\n", f[i].start / 1e7, rates[r], d / 1e4);
                    continue;
                }
            }
            wprintf(L"  output %zu: %.4f ms after the previous one at %s fps\n", i, d / 1e4, rates[r]);
            ++errors;
        }
        wprintf(L"  %zu output frames, %zu of %zu rate changes\n", f.size(), r, std::size(rates) - 1);
        if (r + 1 != std::size(rates)) ++errors;
    }
    sink->Release();
    wprintf(errors ? L"RESULT: %d errors\n" : L"RESULT: ok (%d errors)\n", errors);
    return errors ? 1 : 0;
}

// Seeks from just before a frame size change to just after it and back, after a varying number of
// frames, so that the flush discards the frame with the new type at different places. Every time
// the output must go on, in the size of the new position (--reject: in the first size).
int TypeSeekTest(const Options& o) {
    // The source frames of the whole clip, for the picture content.
    std::unordered_set<uint32_t> source;
    {
        Options all = o;
        all.start = 0;
        all.frames = 100000;
        for (const FrameRecord& f : RunToSink(all, false).frames) source.insert(f.crc);
    }
    SetEnvironmentVariableW(L"FILMFI_WAIT_ENGINES", L"1");
    SetEnvironmentVariableW(L"FILMFI_TARGET_FPS", o.fps.c_str());
    HRESULT hr = S_OK;
    auto* sink = new CheckSink(&hr, 5);
    sink->AddRef();
    int errors = 0;
    {
        Graph g;
        BuildChain(o, g, sink, true);
        ComPtr<IMediaFilter> mf;
        ComPtr<IMediaControl> ctl;
        ComPtr<IMediaEvent> ev;
        ComPtr<IMediaSeeking> seek;
        CHECK(g.graph->QueryInterface(IID_IMediaFilter, reinterpret_cast<void**>(&mf)));
        CHECK(mf->SetSyncSource(nullptr));
        CHECK(g.graph->QueryInterface(IID_IMediaControl, reinterpret_cast<void**>(&ctl)));
        CHECK(g.graph->QueryInterface(IID_IMediaEvent, reinterpret_cast<void**>(&ev)));
        CHECK(g.graph->QueryInterface(IID_IMediaSeeking, reinterpret_cast<void**>(&seek)));
        CHECK(ctl->Run());
        if (!WaitForSink(ev, sink, 60000)) { wprintf(L"  TIMEOUT at the start\n"); ++errors; }
        const long first = sink->info_.height;
        long second = 0;
        sink->reject_size = o.reject;
        // At 24 -> 60 fps one in five output frames shows a source frame exactly, in its full size.
        auto content = [&](int round, const wchar_t* where) {
            const auto f = sink->Snapshot();
            int same = 0;
            for (size_t i = f.size() - std::min<size_t>(f.size(), 15); i < f.size(); ++i) same += static_cast<int>(source.count(f[i].crc));
            if (same) return;
            wprintf(L"  round %d: no source frame among the pictures %s the change\n", round, where);
            ++errors;
        };
        auto go = [&](double t, int frames) {
            REFERENCE_TIME pos = static_cast<REFERENCE_TIME>(t * 1e7);
            CHECK(seek->SetPositions(&pos, AM_SEEKING_AbsolutePositioning, nullptr, AM_SEEKING_NoPositioning));
            sink->SetLimit(static_cast<int>(sink->Snapshot().size()) + frames);
            if (WaitForSink(ev, sink, 20000)) return true;
            wprintf(L"  no output after the seek to %.2f s\n", t);
            ++errors;
            return false;
        };
        const int rounds = o.lose ? 8 : 24;
        for (int i = 0; i < rounds && errors < 5; ++i) {
            if (o.lose) {
                // plays into the change until the renderer has refused the sample with the new type
                const int lost = g_lost;
                g_lose_not = first;
                REFERENCE_TIME pos = static_cast<REFERENCE_TIME>((o.change - 0.4) * 1e7);
                CHECK(seek->SetPositions(&pos, AM_SEEKING_AbsolutePositioning, nullptr, AM_SEEKING_NoPositioning));
                for (int w = 0; w < 1000 && g_lost == lost; ++w) Sleep(10);
                g_lose_not = 0;
                if (g_lost == lost) { wprintf(L"  no sample with the new type\n"); ++errors; }
            } else if (!go(o.change - 0.4, 12 + i)) {     // stops around the change (24 frames), before or after
                continue;
            }
            if (i % 3 == 2) {                             // stop and run instead of a flush alone
                CHECK(ctl->Stop());
                CHECK(ctl->Run());
            }
            if (!go(o.change + 1.0, 15)) continue;
            const long h = sink->info_.height;
            if (!second) second = h;
            if (h != second || (h == first) != o.reject) {
                wprintf(L"  round %d: height %ld after the change (before it %ld)\n", i, h, first);
                ++errors;
            }
            if (!o.reject) content(i, L"after");
            if (!go(0.5, 15)) continue;
            content(i, L"before");
            if (sink->info_.height != first) {
                wprintf(L"  round %d: height %ld before the change instead of %ld\n", i, sink->info_.height, first);
                ++errors;
            }
        }
        ctl->Stop();
        wprintf(L"  %d rounds, height %ld before and %ld after the change, %d types refused\n", rounds, first, second,
                sink->rejected.load());
        if (o.reject && !sink->rejected) { wprintf(L"  no type was refused\n"); ++errors; }
    }
    sink->Release();
    wprintf(errors ? L"RESULT: %d errors\n" : L"RESULT: ok (%d errors)\n", errors);
    return errors ? 1 : 0;
}

double PrivateMB() {
    PROCESS_MEMORY_COUNTERS_EX pmc{};
    GetProcessMemoryInfo(GetCurrentProcess(), reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&pmc), sizeof(pmc));
    return pmc.PrivateUsage / 1048576.0;
}

// Long run: plays the file as fast as possible (no clock) for --seconds (0: to the end), with
// optional random seeks. Fails on graph errors, a stall of 30 s, a slow stop or memory growth.
int SoakTest(const Options& o) {
    g_checksums = false;
    SetEnvironmentVariableW(L"FILMFI_TARGET_FPS", o.fps.c_str());
    if (o.fail_after > 0) SetEnvironmentVariableW(L"FILMFI_TEST_FAIL_AFTER", std::to_wstring(o.fail_after).c_str());
    HRESULT hr = S_OK;
    auto* sink = new CheckSink(&hr, 0);  // counts frames, keeps no records
    sink->AddRef();
    int errors = 0;
    {
        Graph g;
        BuildChain(o, g, sink, !o.without);
        ComPtr<IMediaFilter> mf;
        ComPtr<IMediaControl> ctl;
        ComPtr<IMediaEvent> ev;
        ComPtr<IMediaSeeking> seek;
        ComPtr<filmfi::IFilmFIStatus> status;
        CHECK(g.graph->QueryInterface(IID_IMediaFilter, reinterpret_cast<void**>(&mf)));
        CHECK(mf->SetSyncSource(nullptr));
        CHECK(g.graph->QueryInterface(IID_IMediaControl, reinterpret_cast<void**>(&ctl)));
        CHECK(g.graph->QueryInterface(IID_IMediaEvent, reinterpret_cast<void**>(&ev)));
        CHECK(g.graph->QueryInterface(IID_IMediaSeeking, reinterpret_cast<void**>(&seek)));
        if (g.filmfi) g.filmfi->QueryInterface(filmfi::IID_IFilmFIStatus, reinterpret_cast<void**>(&status));
        REFERENCE_TIME duration = 0;
        seek->GetDuration(&duration);
        if (o.start > 0) {
            REFERENCE_TIME pos = static_cast<REFERENCE_TIME>(o.start * 1e7);
            CHECK(seek->SetPositions(&pos, AM_SEEKING_AbsolutePositioning, nullptr, AM_SEEKING_NoPositioning));
        }
        wprintf(L"Soak test: %s, %.0f min file from %.0f s, %s, %s fps%s%s\n", o.without ? L"without FilmFI" : L"with FilmFI",
                duration / 6e8, o.start, o.seconds > 0 ? (std::to_wstring(static_cast<int>(o.seconds)) + L" s").c_str() : L"to the end",
                o.fps.c_str(), o.seek_every > 0 ? L", random seeks" : L"", o.fail_after > 0 ? L", simulated GPU error" : L"");
        std::mt19937 rng(12345);
        CHECK(ctl->Run());
        const DWORD t0 = GetTickCount();
        DWORD last_progress = t0, last_print = t0, last_seek = t0;
        uint64_t last_count = 0;
        double mem_ref = -1, mem_max = 0;
        int seeks = 0;
        bool complete = false;
        bool o_apply_done = false;
        HANDLE ev_handle = nullptr;
        ev->GetEventHandle(reinterpret_cast<OAEVENT*>(&ev_handle));
        auto print = [&](const wchar_t* tag) {
            const double el = (GetTickCount() - t0) / 1000.0;
            REFERENCE_TIME pos = 0;
            seek->GetCurrentPosition(&pos);
            filmfi::FilmFIStatus st;
            if (status) status->GetStatus(&st);
            wprintf(L"  %s %6.0f s: position %7.1f s, %llu output frames (%.1f/s), interpolated %llu, engine %d, "
                    L"%.0f MB%s%s\n", tag, el, pos / 1e7, static_cast<unsigned long long>(sink->total.load()),
                    el > 0 ? sink->total.load() / el : 0.0, static_cast<unsigned long long>(st.interpolated), st.engine,
                    PrivateMB(), st.message[0] ? L", error: " : L"", st.message);
        };
        for (;;) {
            if (WaitForSingleObject(ev_handle, 500) == WAIT_OBJECT_0) {
                long code;
                LONG_PTR p1, p2;
                while (ev->GetEvent(&code, &p1, &p2, 0) == S_OK) {
                    if (code == EC_COMPLETE) complete = true;
                    if (code == EC_ERRORABORT || code == EC_USERABORT) {
                        wprintf(L"  graph error 0x%08lx\n", static_cast<unsigned long>(p1));
                        ++errors;
                        complete = true;
                    }
                    ev->FreeEventParams(code, p1, p2);
                }
            }
            const DWORD now = GetTickCount();
            const uint64_t count = sink->total.load();
            if (count != last_count) {
                last_count = count;
                last_progress = now;
            } else if (now - last_progress > 30000) {
                wprintf(L"  STALL: no output frame for 30 s\n");
                ++errors;
                break;
            }
            const double mem = PrivateMB();
            if (mem_ref < 0 && now - t0 > 60000) mem_ref = mem;  // after warm-up (engines, buffers)
            mem_max = std::max(mem_max, mem);
            if (now - last_print >= 60000) {
                print(L"at");
                last_print = now;
            }
            if (complete) break;
            if (o.seconds > 0 && now - t0 >= o.seconds * 1000) break;
            if (o.apply_at > 0 && !o_apply_done && status && now - t0 >= o.apply_at * 1000) {
                filmfi::Settings st = filmfi::Settings::LoadStored();
                const double old = st.network_res;
                st.network_res = old == 0.25 ? 0.1875 : 0.25;
                st.Save();
                const HRESULT ahr = status->ApplySettings();
                st.network_res = old;
                st.Save();  // restored; the running filter has read the switched value already
                wprintf(L"  applied network %.3f from the stored settings: 0x%08lx\n", old == 0.5 ? 0.375 : 0.5,
                        static_cast<unsigned long>(ahr));
                if (FAILED(ahr)) ++errors;
                o_apply_done = true;
            }
            if (o.seek_every > 0 && now - last_seek >= o.seek_every * 1000 && duration > 1200000000LL) {
                std::uniform_real_distribution<double> d(0, duration / 1e7 - 60);
                REFERENCE_TIME pos = static_cast<REFERENCE_TIME>(d(rng) * 1e7);
                if (FAILED(seek->SetPositions(&pos, AM_SEEKING_AbsolutePositioning, nullptr, AM_SEEKING_NoPositioning))) {
                    wprintf(L"  seek failed\n");
                    ++errors;
                }
                ++seeks;
                last_seek = now;
                last_progress = now;
            }
        }
        print(complete ? L"end" : L"stop");
        // Stop must finish promptly even in the middle of interpolation.
        struct StopArgs { IMediaControl* ctl; } args{ctl.p};
        HANDLE th = CreateThread(nullptr, 0, [](void* p) -> DWORD { static_cast<StopArgs*>(p)->ctl->Stop(); return 0; },
                                 &args, 0, nullptr);
        const DWORD s0 = GetTickCount();
        const bool stopped = WaitForSingleObject(th, 15000) == WAIT_OBJECT_0;
        wprintf(L"  stop %s in %lu ms; %d seeks; memory after warm-up %.0f MB, peak %.0f MB, end %.0f MB\n",
                stopped ? L"done" : L"HANGS", GetTickCount() - s0, seeks, mem_ref, mem_max, PrivateMB());
        if (!stopped) {
            ++errors;
            wprintf(L"RESULT: stop hangs\n");
            fflush(stdout);
            TerminateProcess(GetCurrentProcess(), 3);
        }
        CloseHandle(th);
        if (mem_ref > 0 && mem_max > mem_ref + 512) {
            wprintf(L"  memory grew by %.0f MB\n", mem_max - mem_ref);
            ++errors;
        }
        if (o.fail_after <= 0 && status) {
            filmfi::FilmFIStatus st;
            status->GetStatus(&st);
            if (st.engine == 3) {
                wprintf(L"  interpolation failed: %s\n", st.message);
                ++errors;
            }
        }
    }
    sink->Release();
    wprintf(errors ? L"RESULT: %d errors\n" : L"RESULT: ok (%d errors)\n", errors);
    return errors ? 1 : 0;
}

// Processor time of this process so far.
double ProcessorSeconds() {
    FILETIME created, ended, kernel{}, user{};
    GetProcessTimes(GetCurrentProcess(), &created, &ended, &kernel, &user);
    const auto s = [](const FILETIME& t) { return ((static_cast<uint64_t>(t.dwHighDateTime) << 32) | t.dwLowDateTime) / 1e7; };
    return s(kernel) + s(user);
}

// LAV Audio with its default settings (no bitstreaming) and the default sound device.
struct __declspec(uuid("4158A22B-6553-45D0-8069-24716F8FF171")) ILAVAudioSettings : public IUnknown {
    STDMETHOD(SetRuntimeConfig)(BOOL runtime) = 0;  // the first method; the others are not used
};

void AddAudio(const Options& o, Graph& g) {
    static const GUID kLavAudio = {0xe8e73b6b, 0x4cb3, 0x44a4, {0xbe, 0x99, 0x4f, 0x7b, 0xcb, 0x96, 0xe4, 0x91}};
    ComPtr<IBaseFilter> decoder, sound;
    CHECK(LoadFromDll(o.lav_dir + L"\\LAVAudio.ax", kLavAudio, &decoder));
    ComPtr<ILAVAudioSettings> settings;
    CHECK(decoder->QueryInterface(__uuidof(ILAVAudioSettings), reinterpret_cast<void**>(&settings)));
    CHECK(settings->SetRuntimeConfig(TRUE));
    CHECK(CoCreateInstance(CLSID_DSoundRender, nullptr, CLSCTX_INPROC_SERVER, IID_IBaseFilter, reinterpret_cast<void**>(&sound)));
    CHECK(g.graph->AddFilter(decoder, L"LAV Audio Decoder"));
    CHECK(g.graph->AddFilter(sound, L"Sound"));
    ComPtr<IEnumPins> pins;
    CHECK(g.source->EnumPins(&pins));
    ComPtr<IPin> from;
    for (IPin* p = nullptr; !from && pins->Next(1, &p, nullptr) == S_OK; p->Release()) {
        IPin* other = nullptr;
        if (SUCCEEDED(p->ConnectedTo(&other))) { other->Release(); continue; }
        IEnumMediaTypes* types = nullptr;
        AM_MEDIA_TYPE* mt = nullptr;
        if (FAILED(p->EnumMediaTypes(&types))) continue;
        if (types->Next(1, &mt, nullptr) == S_OK) {
            if (mt->majortype == MEDIATYPE_Audio) { from.p = p; p->AddRef(); }
            DeleteMediaType(mt);
        }
        types->Release();
    }
    if (!from) throw std::runtime_error("the file has no sound");
    ComPtr<IPin> in, out, play;
    in.p = FindPin(decoder, PINDIR_INPUT, false);
    CHECK(g.graph->ConnectDirect(from, in, nullptr));
    out.p = FindPin(decoder, PINDIR_OUTPUT, false);
    play.p = FindPin(sound, PINDIR_INPUT, false);
    CHECK(g.graph->ConnectDirect(out, play, nullptr));
}

int Play(const Options& o) {
    const bool franky = o.renderer.empty() && o.mode == L"play", madvr = o.renderer.empty() && !franky;
    if (!o.fps.empty() && o.fps != L"display") SetEnvironmentVariableW(L"FILMFI_TARGET_FPS", o.fps.c_str());
    ComPtr<IBaseFilter> renderer;
    if (o.renderer.empty()) {
        CHECK(CoCreateInstance(franky ? CLSID_FrankyRenderer : CLSID_madVR, nullptr, CLSCTX_INPROC_SERVER, IID_IBaseFilter,
                               reinterpret_cast<void**>(&renderer)));
    } else {  // from the file, as MPC-HC does: it need not be registered
        const HMODULE dll = LoadLibraryExW(o.renderer.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
        const auto get = dll ? reinterpret_cast<LPFNGETCLASSOBJECT>(GetProcAddress(dll, "DllGetClassObject")) : nullptr;
        if (!get) throw std::runtime_error("the renderer cannot be loaded");
        ComPtr<IClassFactory> factory;
        CHECK(get(CLSID_MPCVR, IID_IClassFactory, reinterpret_cast<void**>(&factory)));
        CHECK(factory->CreateInstance(nullptr, IID_IBaseFilter, reinterpret_cast<void**>(&renderer)));
    }
    Graph g;
    BuildChain(o, g, renderer, !o.without);
    if (o.audio) AddAudio(o, g);
    ComPtr<IVideoWindow> vw;
    if (SUCCEEDED(g.graph->QueryInterface(IID_IVideoWindow, reinterpret_cast<void**>(&vw)))) {
        vw->put_Caption(const_cast<BSTR>(o.without ? L"graphtest: LAV -> renderer" : L"graphtest: LAV -> FilmFI -> renderer"));
        if (o.fullscreen) {
            vw->put_WindowStyle(WS_POPUP | WS_CLIPCHILDREN | WS_CLIPSIBLINGS);
            vw->put_WindowStyleEx(WS_EX_TOPMOST);
            vw->SetWindowPosition(0, 0, GetSystemMetrics(SM_CXSCREEN), GetSystemMetrics(SM_CYSCREEN));
        } else {
            vw->SetWindowPosition(40, 40, 1600, 900);
            if (o.audio) vw->put_WindowStyleEx(WS_EX_TOPMOST);  // measured from the screen: nothing may cover it
        }
        if (!madvr) {  // the others get a window of the player, as in MPC-HC; MPC Video Renderer shows nothing without
            const int w = o.fullscreen ? GetSystemMetrics(SM_CXSCREEN) : 1600, h = o.fullscreen ? GetSystemMetrics(SM_CYSCREEN) : 900;
            WNDCLASSW wc{};
            wc.lpfnWndProc = DefWindowProcW;
            wc.hInstance = GetModuleHandleW(nullptr);
            wc.lpszClassName = L"filmfi_graphtest";
            RegisterClassW(&wc);
            HWND host = CreateWindowExW(o.audio || o.fullscreen ? WS_EX_TOPMOST : 0, wc.lpszClassName,
                                        o.without ? L"graphtest: LAV -> renderer" : L"graphtest: LAV -> FilmFI -> renderer",
                                        WS_POPUP | WS_VISIBLE | WS_CLIPCHILDREN, o.fullscreen ? 0 : 40, o.fullscreen ? 0 : 40, w, h,
                                        nullptr, nullptr, wc.hInstance, nullptr);
            CHECK(vw->put_Owner(reinterpret_cast<OAHWND>(host)));
            vw->put_WindowStyle(WS_CHILD | WS_CLIPSIBLINGS | WS_CLIPCHILDREN);
            vw->SetWindowPosition(0, 0, w, h);
            ComPtr<IBasicVideo> video;
            if (SUCCEEDED(g.graph->QueryInterface(IID_IBasicVideo, reinterpret_cast<void**>(&video))))
                video->SetDestinationPosition(0, 0, w, h);
        }
    }
    ComPtr<IMediaControl> ctl;
    CHECK(g.graph->QueryInterface(IID_IMediaControl, reinterpret_cast<void**>(&ctl)));
    CHECK(ctl->Run());
    wprintf(L"Playing for %.0f s\n", o.seconds);
    if (o.fullscreen && vw) vw->SetWindowForeground(OATRUE);
    const DWORD begin = GetTickCount();
    DWORD end = begin + static_cast<DWORD>(o.seconds * 1000);
    // Renderer statistics after a warm-up of 5 s (loading the engines, filling the renderer's queues).
    ComPtr<IQualProp> qual;
    renderer->QueryInterface(IID_IQualProp, reinterpret_cast<void**>(&qual));
    double cpu0 = 0;
    int drawn0 = 0, dropped0 = 0;
    DWORD warm = 0;
    // --seek-every: seeks while running, seeks while stopped, stop/run, pause/run and seeks while paused in turn; the
    // renderer must draw new frames after each of them.
    ComPtr<IMediaSeeking> seek;
    CHECK(g.graph->QueryInterface(IID_IMediaSeeking, reinterpret_cast<void**>(&seek)));
    REFERENCE_TIME duration = 0;
    seek->GetDuration(&duration);
    std::mt19937 rng(12345);
    int seeks = 0, errors = 0, drawn_last = 0;
    DWORD last_seek = begin;
    while (GetTickCount() < end) {
        if (o.seek_every > 0 && qual && GetTickCount() - last_seek > o.seek_every * 1000) {
            int drawn = 0;
            qual->get_FramesDrawn(&drawn);
            // The counter starts again at 0 with every run.
            const int since = drawn >= drawn_last ? drawn - drawn_last : drawn;
            if (since < 5 && (madvr || franky)) {  // MPC Video Renderer resets its counter at other times, too
                wprintf(L"  %.1f s: only %d frames drawn since step %d\n", (GetTickCount() - begin) / 1000.0, since, seeks);
                ++errors;
            }
            REFERENCE_TIME pos = static_cast<REFERENCE_TIME>(
                std::uniform_real_distribution<double>(0, std::max(0.0, duration / 1e7 - o.seek_every - 1))(rng) * 1e7);
            const int step = seeks++ % 5;
            const DWORD s0 = GetTickCount();
            if (step == 1 || step == 2) CHECK(ctl->Stop());
            if (step >= 3) CHECK(ctl->Pause());
            // Seeks while paused: the renderer holds a frame, all buffers are full.
            for (int i = 0; step == 4 && i < 3; ++i) {
                OAFilterState state = 0;
                ctl->GetState(2000, &state);
                Sleep(300);
                const DWORD p0 = GetTickCount();
                CHECK(seek->SetPositions(&pos, AM_SEEKING_AbsolutePositioning, nullptr, AM_SEEKING_NoPositioning));
                const HRESULT shr = ctl->GetState(2000, &state);
                wprintf(L"  seek while paused: %lu ms, state 0x%08lx\n", GetTickCount() - p0, shr);
                pos = pos / 2;
            }
            if (step <= 1) CHECK(seek->SetPositions(&pos, AM_SEEKING_AbsolutePositioning, nullptr, AM_SEEKING_NoPositioning));
            if (step != 0) CHECK(ctl->Run());
            if (GetTickCount() - s0 > 3000) {
                wprintf(L"  step %d took %lu ms\n", seeks, GetTickCount() - s0);
                ++errors;
            }
            qual->get_FramesDrawn(&drawn_last);
            last_seek = GetTickCount();
        }
        MSG msg;
        while (PeekMessage(&msg, nullptr, 0, 0, PM_REMOVE)) {
            TranslateMessage(&msg);
            DispatchMessage(&msg);
        }
        if (qual && !warm && GetTickCount() - begin > 5000) {
            warm = GetTickCount();
            cpu0 = ProcessorSeconds();
            qual->get_FramesDrawn(&drawn0);
            qual->get_FramesDroppedInRenderer(&dropped0);
        }
        Sleep(10);
    }
    if (warm) {
        int drawn = 0, dropped = 0;
        const HRESULT h1 = qual->get_FramesDrawn(&drawn), h2 = qual->get_FramesDroppedInRenderer(&dropped);
        const double sec = (GetTickCount() - warm) / 1000.0;
        wprintf(L"renderer: %.2f frames/s drawn (0x%08lx), %d dropped (0x%08lx) in %.1f s\n", (drawn - drawn0) / sec,
                static_cast<unsigned long>(h1), dropped - dropped0, static_cast<unsigned long>(h2), sec);
        wprintf(L"processor time: %.2f cores\n", (ProcessorSeconds() - cpu0) / sec);
    } else {
        wprintf(L"no renderer statistics\n");
    }
    if (o.seek_every > 0) wprintf(errors ? L"RESULT: %d errors\n" : L"RESULT: ok (%d errors)\n", errors);
    ComPtr<filmfi::IFilmFIStatus> status;
    if (g.filmfi && SUCCEEDED(g.filmfi->QueryInterface(filmfi::IID_IFilmFIStatus, reinterpret_cast<void**>(&status)))) {
        filmfi::FilmFIStatus st;
        status->GetStatus(&st);
        wprintf(L"FilmFI: output %s, %llu frames, %llu interpolated, %dx%d; %.2f ms per film frame\n",
                st.native_output ? L"D3D11 textures" : L"memory", st.delivered, st.interpolated, st.width, st.height, st.ms_film);
    }
    // --shot: the picture at the end as BMP.
    if (!o.shot.empty()) {
        ctl->Pause();
        Sleep(500);
        ComPtr<IBasicVideo> video;
        long size = 0;
        if (SUCCEEDED(renderer->QueryInterface(IID_IBasicVideo, reinterpret_cast<void**>(&video))) &&
            SUCCEEDED(video->GetCurrentImage(&size, nullptr)) && size > 0) {
            std::vector<BYTE> dib(size);
            FILE* f = nullptr;
            if (SUCCEEDED(video->GetCurrentImage(&size, reinterpret_cast<long*>(dib.data()))) &&
                _wfopen_s(&f, o.shot.c_str(), L"wb") == 0 && f) {
                BITMAPFILEHEADER h{0x4D42, static_cast<DWORD>(sizeof(h) + dib.size()), 0, 0,
                                   sizeof(h) + reinterpret_cast<const BITMAPINFOHEADER*>(dib.data())->biSize};
                fwrite(&h, sizeof(h), 1, f);
                fwrite(dib.data(), 1, dib.size(), f);
                fclose(f);
            }
        } else {
            wprintf(L"no picture from the renderer\n");
        }
    }
    ctl->Stop();
    if (vw) {
        vw->put_Visible(OAFALSE);
        if (!madvr) vw->put_Owner(0);
    }
    return errors ? 1 : 0;
}

}  // namespace

// Prints the call stack of an unhandled exception (needs the PDBs next to the binaries).
LONG WINAPI CrashReport(EXCEPTION_POINTERS* ep) {
    HANDLE process = GetCurrentProcess(), thread = GetCurrentThread();
    fwprintf(stderr, L"CRASH: exception 0x%08lx at %p\n", ep->ExceptionRecord->ExceptionCode,
             ep->ExceptionRecord->ExceptionAddress);
    SymSetOptions(SYMOPT_LOAD_LINES | SYMOPT_UNDNAME | SYMOPT_DEFERRED_LOADS);
    SymInitialize(process, nullptr, TRUE);
    CONTEXT ctx = *ep->ContextRecord;
    STACKFRAME64 f{};
    f.AddrPC.Offset = ctx.Rip;
    f.AddrPC.Mode = AddrModeFlat;
    f.AddrFrame.Offset = ctx.Rbp;
    f.AddrFrame.Mode = AddrModeFlat;
    f.AddrStack.Offset = ctx.Rsp;
    f.AddrStack.Mode = AddrModeFlat;
    for (int i = 0; i < 40 && StackWalk64(IMAGE_FILE_MACHINE_AMD64, process, thread, &f, &ctx, nullptr,
                                          SymFunctionTableAccess64, SymGetModuleBase64, nullptr); ++i) {
        char buf[sizeof(SYMBOL_INFO) + 256] = {};
        auto* sym = reinterpret_cast<SYMBOL_INFO*>(buf);
        sym->SizeOfStruct = sizeof(SYMBOL_INFO);
        sym->MaxNameLen = 255;
        DWORD64 disp = 0;
        IMAGEHLP_LINE64 line{sizeof(line)};
        DWORD ldisp = 0;
        const bool has_sym = SymFromAddr(process, f.AddrPC.Offset, &disp, sym);
        const bool has_line = SymGetLineFromAddr64(process, f.AddrPC.Offset, &ldisp, &line);
        char mod[MAX_PATH] = "?";
        if (DWORD64 base = SymGetModuleBase64(process, f.AddrPC.Offset))
            GetModuleFileNameA(reinterpret_cast<HMODULE>(base), mod, MAX_PATH);
        fprintf(stderr, "  %s!%s  %s:%lu\n", strrchr(mod, '\\') ? strrchr(mod, '\\') + 1 : mod,
                has_sym ? sym->Name : "?", has_line ? line.FileName : "", has_line ? line.LineNumber : 0);
    }
    fflush(stderr);
    return EXCEPTION_EXECUTE_HANDLER;
}

int wmain(int argc, wchar_t** argv) {
    if (argc == 2 && std::wstring(argv[1]) == L"copytest") return CopyTest();
    SetUnhandledExceptionFilter(CrashReport);
    if (argc < 3) {
        fwprintf(stderr,
                 L"usage: filmfi_graphtest compare <file> [--start s] [--frames n] [--lav dir]\n"
                 L"       filmfi_graphtest rate <file> [--start s] [--frames n] [--fps 60000/1001] [--mode high]\n"
                 L"       filmfi_graphtest speed <file> [--start s] [--frames n] [--fps 60000/1001]\n"
                 L"       filmfi_graphtest seek <file> [--start s] [--fps 60000/1001]\n"
                 L"       filmfi_graphtest switch <file> [--start s]\n"
                 L"       --native: the checking renderer takes D3D11 textures\n"
                 L"       filmfi_graphtest typeseek <file> --change s [--reject|--lose]\n"
                 L"       filmfi_graphtest copytest\n"
                 L"       filmfi_graphtest soak <file> [--start s] [--seconds n|0] [--seek-every s] [--fail-after n] [--without]\n"
                 L"       filmfi_graphtest play|madvr <file> [--start s] [--seconds n] [--without] [--fullscreen] [--fps display|rate]\n");
        return 2;
    }
    // prebuild <setting> [<dual network 0|1>, default 1] [<double FHD 0|1>, default 1]: builds the engines
    // ahead of playback (FILMFI_ENGINES applies).
    if (std::wstring(argv[1]) == L"prebuild") {
        const double res = _wtof(argv[2]);
        const bool dual = argc <= 3 || _wtoi(argv[3]) != 0;
        if (!filmfi::Interpolator::StartPrebuild(res, argc <= 4 || _wtoi(argv[4]) != 0, dual, 0, 0)) {
            wprintf(L"RESULT: not started\n");
            return 1;
        }
        std::string last;
        for (;;) {
            const auto st = filmfi::Interpolator::PrebuildState();
            char line[256];
            sprintf_s(line, "%d of %d done, %s %d %%", st.done, st.total, st.current.c_str(),
                      static_cast<int>(st.progress * 100));
            if (line != last) {
                last = line;
                printf("%s\n", line);
                fflush(stdout);
            }
            if (!st.running) {
                printf("RESULT: %s\n", st.error.empty() ? "ok" : st.error.c_str());
                return st.error.empty() ? 0 : 1;
            }
            Sleep(2000);
        }
    }
    Options o;
    o.mode = argv[1];
    o.file = argv[2];
    bool fps_given = false;
    for (int i = 3; i < argc; ++i) {
        std::wstring a = argv[i];
        if (a == L"--start" && i + 1 < argc) o.start = _wtof(argv[++i]);
        else if (a == L"--frames" && i + 1 < argc) o.frames = _wtoi(argv[++i]);
        else if (a == L"--seconds" && i + 1 < argc) o.seconds = _wtof(argv[++i]);
        else if (a == L"--lav" && i + 1 < argc) o.lav_dir = argv[++i];
        else if (a == L"--without") o.without = true;
        else if (a == L"--native") g_native = true;
        else if (a == L"--fullscreen") o.fullscreen = true;
        else if (a == L"--reject") o.reject = true;
        else if (a == L"--lose") o.lose = true;
        else if (a == L"--change" && i + 1 < argc) o.change = _wtof(argv[++i]);
        else if (a == L"--fps" && i + 1 < argc) { o.fps = argv[++i]; fps_given = true; }
        else if (a == L"--shot" && i + 1 < argc) o.shot = argv[++i];
        else if (a == L"--audio") o.audio = true;
        else if (a == L"--renderer" && i + 1 < argc) o.renderer = argv[++i];
        else if (a == L"--mode" && i + 1 < argc) o.filmfi_mode = argv[++i];
        else if (a == L"--seek-every" && i + 1 < argc) o.seek_every = _wtof(argv[++i]);
        else if (a == L"--fail-after" && i + 1 < argc) o.fail_after = _wtol(argv[++i]);
        else if (a == L"--apply-at" && i + 1 < argc) o.apply_at = _wtof(argv[++i]);
    }
    if (o.filmfi_mode.empty() && o.mode == L"rate") o.filmfi_mode = L"high";
    if (!o.filmfi_mode.empty()) SetEnvironmentVariableW(L"FILMFI_MODE", o.filmfi_mode.c_str());
    // The debugging switches change the picture: off for the checks, whatever the property page has stored.
    const bool plays = o.mode == L"play" || o.mode == L"madvr";
    if (!plays)
        for (const wchar_t* name : {L"FILMFI_SHOW_KIND", L"FILMFI_TINT_CUTS"})
            if (GetEnvironmentVariableW(name, nullptr, 0) == 0) SetEnvironmentVariableW(name, L"0");
    if (plays && !fps_given) o.fps = L"display";  // follow the display by default
    wchar_t exe[MAX_PATH];
    GetModuleFileNameW(nullptr, exe, MAX_PATH);
    o.filmfi_path = exe;
    o.filmfi_path = o.filmfi_path.substr(0, o.filmfi_path.find_last_of(L'\\') + 1) + L"filmfi.ax";

    CHECK(CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED));
    int rc = plays ? Play(o)
             : o.mode == L"rate" ? RateTest(o)
             : o.mode == L"half" ? HalfTest(o)
             : o.mode == L"speed" ? SpeedTest(o)
             : o.mode == L"seek" ? SeekTest(o)
             : o.mode == L"switch" ? SwitchTest(o)
             : o.mode == L"typeseek" ? TypeSeekTest(o)
             : o.mode == L"soak" ? SoakTest(o)
                                 : Compare(o);
    if (g_native) wprintf(L"  %d frames read from textures\n", g_native_frames.load());
    CoUninitialize();
    return rc;
}
