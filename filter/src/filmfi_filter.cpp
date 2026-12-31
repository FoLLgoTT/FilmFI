#include "filmfi_filter.h"

#include <dvdmedia.h>
#include <initguid.h>  // defines the subtype GUIDs below

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <functional>

#include "native_output.h"
#include "side_data.h"
#include "version.h"

// Subtypes not in older SDK headers.
// {3231564E-0000-0010-8000-00AA00389B71}
DEFINE_GUID(FILMFI_SUBTYPE_NV12, 0x3231564E, 0x0000, 0x0010, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71);
// {30313050-0000-0010-8000-00AA00389B71}
DEFINE_GUID(FILMFI_SUBTYPE_P010, 0x30313050, 0x0000, 0x0010, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71);
// {36313050-0000-0010-8000-00AA00389B71}
DEFINE_GUID(FILMFI_SUBTYPE_P016, 0x36313050, 0x0000, 0x0010, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71);
// {32315659-0000-0010-8000-00AA00389B71}
DEFINE_GUID(FILMFI_SUBTYPE_YV12, 0x32315659, 0x0000, 0x0010, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71);

namespace filmfi {

// ---------------------------------------------------------------------------------------------
// Output pin that gives the output thread access to the downstream allocator and input pin, and sets
// up the output as textures.
class FilmFIOutputPin : public CTransformOutputPin {
public:
    FilmFIOutputPin(FilmFIFilter* filter, HRESULT* hr)
        : CTransformOutputPin(NAME("FilmFI output pin"), filter, hr, L"Out"), filter_(filter) {}
    IMemAllocator* allocator() const { return m_pAllocator; }
    IMemInputPin* downstream_input() const { return m_pInputPin; }
    NativeOutput* native() const { return native_.get(); }  // null: the output uses memory

    HRESULT DecideAllocator(IMemInputPin* pin, IMemAllocator** allocator) override {
        native_ = filter_->MakeNativeOutput(pin);
        if (!native_) return CTransformOutputPin::DecideAllocator(pin, allocator);
        *allocator = native_->allocator();
        (*allocator)->AddRef();
        return S_OK;
    }
    HRESULT BreakConnect() override {
        const HRESULT hr = CTransformOutputPin::BreakConnect();
        native_.reset();
        return hr;
    }

private:
    FilmFIFilter* filter_;
    std::unique_ptr<NativeOutput> native_;
};

static FilmFIOutputPin* Out(CTransformOutputPin* pin) { return static_cast<FilmFIOutputPin*>(pin); }

// Input pin that offers the side data allocator, so the decoder can attach HDR metadata.

// To LAV Video it looks like a renderer that takes D3D11 textures (ID3D11DecoderConfiguration); a
// decoder that does not ask, or decodes in software, delivers in memory as ever.
class FilmFIInputPin : public CTransformInputPin, public ID3D11DecoderConfiguration {
public:
    FilmFIInputPin(CTransformFilter* filter, HRESULT* hr)
        : CTransformInputPin(NAME("FilmFI input pin"), filter, hr, L"In") {}

    DECLARE_IUNKNOWN
    STDMETHODIMP NonDelegatingQueryInterface(REFIID riid, void** ppv) override {
        CheckPointer(ppv, E_POINTER);
        if (riid == __uuidof(ID3D11DecoderConfiguration) && Settings::Load().native_input && NvidiaAdapterIndex() >= 0)
            return GetInterface(static_cast<ID3D11DecoderConfiguration*>(this), ppv);
        return CTransformInputPin::NonDelegatingQueryInterface(riid, ppv);
    }
    HRESULT STDMETHODCALLTYPE ActivateD3D11Decoding(ID3D11Device* device, ID3D11DeviceContext*, HANDLE mutex, UINT) override {
        return static_cast<FilmFIFilter*>(m_pTransformFilter)->ActivateNativeInput(device, mutex);
    }
    UINT STDMETHODCALLTYPE GetD3D11AdapterIndex() override {  return static_cast<UINT>((std::max)(NvidiaAdapterIndex(), 0)); }

    // The base class checks a new input type against the current output type (same height),
    // which rejects a frame size change mid-stream. The filter passes a new input type on to
    // the renderer with the next output frame, so the renderer decides.
    HRESULT CheckMediaType(const CMediaType* mt) override {
        HRESULT hr = m_pTransformFilter->CheckInputType(mt);
        if (hr != S_OK) return hr;
        CBasePin* out = m_pTransformFilter->GetPin(1);
        if (out && out->IsConnected()) {
            if (static_cast<FilmFIOutputPin*>(out)->native() && !NativeOutput::Supports(ParseFormat(*mt))) {
                Log("no output textures for the new input type");
                return VFW_E_TYPE_NOT_ACCEPTED;
            }
            CMediaType o(*mt);
            if (out->GetConnected()->QueryAccept(&o) != S_OK) {
                Log("renderer does not accept the new input type");
                return VFW_E_TYPE_NOT_ACCEPTED;
            }
        }
        return S_OK;
    }

    STDMETHODIMP Receive(IMediaSample* sample) override {
        auto* filter = static_cast<FilmFIFilter*>(m_pTransformFilter);
        filter->BeforeReceive();
        const HRESULT hr = CTransformInputPin::Receive(sample);
        filter->AfterReceive(sample, hr);
        return hr;
    }

    // Offered to the decoder. The allocator must honour the requested properties exactly
    // (including alignment), otherwise LAV falls back to its own allocator, whose samples
    // cannot carry side data.
    STDMETHODIMP GetAllocator(IMemAllocator** allocator) override {
        // LAV takes the pin's allocator before its own, but only its own has the textures.
        if (static_cast<FilmFIFilter*>(m_pTransformFilter)->NativeInputActive()) return VFW_E_NO_ALLOCATOR;
        if (!allocator) return E_POINTER;
        CAutoLock lock(m_pLock);
        if (!m_pAllocator) {
            HRESULT hr = S_OK;
            auto* a = new SideDataAllocator(&hr);
            if (FAILED(hr)) {
                delete a;
                return hr;
            }
            a->AddRef();
            m_pAllocator = a;
        }
        m_pAllocator->AddRef();
        *allocator = m_pAllocator;
        return S_OK;
    }
};


// ---------------------------------------------------------------------------------------------
// Formats

bool IsSupportedSubtype(const GUID& s) {
    return s == FILMFI_SUBTYPE_NV12 || s == FILMFI_SUBTYPE_P010 || s == FILMFI_SUBTYPE_P016 ||
           s == FILMFI_SUBTYPE_YV12;
}

FrameFormat ParseFormat(const CMediaType& mt) {
    FrameFormat f;
    if (*mt.Type() != MEDIATYPE_Video || !IsSupportedSubtype(*mt.Subtype()) || !mt.Format()) return f;
    const BITMAPINFOHEADER* bih = nullptr;
    if (*mt.FormatType() == FORMAT_VideoInfo2 && mt.FormatLength() >= sizeof(VIDEOINFOHEADER2)) {
        bih = &reinterpret_cast<const VIDEOINFOHEADER2*>(mt.Format())->bmiHeader;
    } else if (*mt.FormatType() == FORMAT_VideoInfo && mt.FormatLength() >= sizeof(VIDEOINFOHEADER)) {
        bih = &reinterpret_cast<const VIDEOINFOHEADER*>(mt.Format())->bmiHeader;
    } else {
        return f;
    }
    f.subtype = *mt.Subtype();
    f.bytes_per_px = (f.subtype == FILMFI_SUBTYPE_P010 || f.subtype == FILMFI_SUBTYPE_P016) ? 2 : 1;
    f.planar_420_vu = f.subtype == FILMFI_SUBTYPE_YV12;
    // biWidth is the allocated row length in pixels (the stride). The visible area (rcTarget) is
    // left to the renderer; planes are copied over the full allocated size.
    const int alloc_w = bih->biWidth;
    const int alloc_h = std::abs(bih->biHeight);
    f.width = alloc_w;
    f.height = alloc_h;
    f.stride = alloc_w * f.bytes_per_px;
    f.valid = alloc_w > 0 && alloc_h > 0 && (alloc_h % 2) == 0;
    return f;
}

LONG FrameSize(const FrameFormat& f) {
    // All supported formats are 4:2:0 with 1.5 * stride * height bytes.
    return static_cast<LONG>(static_cast<LONGLONG>(f.stride) * f.height * 3 / 2);
}

static void FillBlack(BYTE* dst, const FrameFormat& f) {
    const size_t luma = static_cast<size_t>(f.stride) * f.height;
    if (f.bytes_per_px == 2) {
        auto* p = reinterpret_cast<uint16_t*>(dst);
        std::fill(p, p + luma / 2, static_cast<uint16_t>(0x1000));
        std::fill(p + luma / 2, p + luma / 2 + luma / 4, static_cast<uint16_t>(0x8000));
    } else {
        memset(dst, 16, luma);
        memset(dst + luma, 128, luma / 2);
    }
}

void CopyFrame(const BYTE* src, const FrameFormat& in, BYTE* dst, const FrameFormat& out) {
    if (in.height != out.height || in.bytes_per_px != out.bytes_per_px) FillBlack(dst, out);
    const int h = std::min(in.height, out.height);
    if (in.bytes_per_px != out.bytes_per_px && !in.planar_420_vu && !out.planar_420_vu) {
        // The renderer refused a change of the bit depth: NV12 <-> P010/P016 (upper 8 bits).
        const int n = std::min(in.width, out.width);
        const bool widen = out.bytes_per_px == 2;
        auto plane = [&](const BYTE* s, BYTE* d, int rows) {
            for (int y = 0; y < rows; ++y, s += in.stride, d += out.stride)
                for (int x = 0; x < n; ++x) {
                    if (widen) reinterpret_cast<uint16_t*>(d)[x] = static_cast<uint16_t>(s[x] << 8);
                    else d[x] = static_cast<BYTE>(reinterpret_cast<const uint16_t*>(s)[x] >> 8);
                }
        };
        plane(src, dst, h);
        plane(src + static_cast<size_t>(in.stride) * in.height, dst + static_cast<size_t>(out.stride) * out.height, h / 2);
        return;
    }
    const int row = std::min(in.stride, out.stride);
    // Luma
    for (int y = 0; y < h; ++y) memcpy(dst + static_cast<size_t>(y) * out.stride, src + static_cast<size_t>(y) * in.stride, row);
    const BYTE* s = src + static_cast<size_t>(in.stride) * in.height;
    BYTE* d = dst + static_cast<size_t>(out.stride) * out.height;
    if (!in.planar_420_vu) {
        // Interleaved chroma (NV12, P010, P016): height/2 rows at full stride.
        for (int y = 0; y < h / 2; ++y) memcpy(d + static_cast<size_t>(y) * out.stride, s + static_cast<size_t>(y) * in.stride, row);
    } else {
        // YV12: V then U, each height/2 rows at half stride.
        const int is = in.stride / 2, os = out.stride / 2, r = row / 2;
        for (int p = 0; p < 2; ++p) {
            const BYTE* sp = s + static_cast<size_t>(p) * is * (in.height / 2);
            BYTE* dp = d + static_cast<size_t>(p) * os * (out.height / 2);
            for (int y = 0; y < h / 2; ++y) memcpy(dp + static_cast<size_t>(y) * os, sp + static_cast<size_t>(y) * is, r);
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Diagnostics

static double NowMs() {
    static const double freq = [] {
        LARGE_INTEGER f;
        QueryPerformanceFrequency(&f);
        return static_cast<double>(f.QuadPart);
    }();
    LARGE_INTEGER c;
    QueryPerformanceCounter(&c);
    return static_cast<double>(c.QuadPart) * 1000.0 / freq;
}

namespace {
std::mutex g_log_mu;
FILE* g_log_file = nullptr;
std::wstring g_log_path;
long g_log_lines = 0;
constexpr long long kLogMaxBytes = 20LL << 20;  // then the file is moved to .old and started anew

void OpenLog() {
    if (g_log_file) fclose(g_log_file);
    g_log_file = nullptr;
    if (g_log_path.empty()) return;
    const size_t slash = g_log_path.find_last_of(L"\\/");
    if (slash != std::wstring::npos) CreateDirectoryW(g_log_path.substr(0, slash).c_str(), nullptr);
    WIN32_FILE_ATTRIBUTE_DATA a{};
    if (GetFileAttributesExW(g_log_path.c_str(), GetFileExInfoStandard, &a) &&
        ((static_cast<long long>(a.nFileSizeHigh) << 32) | a.nFileSizeLow) > kLogMaxBytes)
        MoveFileExW(g_log_path.c_str(), (g_log_path + L".old").c_str(), MOVEFILE_REPLACE_EXISTING);
    _wfopen_s(&g_log_file, g_log_path.c_str(), L"a");
}
}  // namespace

void SetLogPath(const std::wstring& path) {
    std::lock_guard<std::mutex> lock(g_log_mu);
    if (path == g_log_path && (g_log_file || path.empty())) return;
    g_log_path = path;
    OpenLog();
}

void Log(const char* fmt, ...) {
    std::lock_guard<std::mutex> lock(g_log_mu);
    FILE* file = g_log_file;
    if (!file) return;
    if (++g_log_lines % 1000 == 0 && ftell(file) > kLogMaxBytes) {
        OpenLog();
        file = g_log_file;
        if (!file) return;
    }
    SYSTEMTIME t;
    GetLocalTime(&t);
    fprintf(file, "%02d:%02d:%02d.%03d ", t.wHour, t.wMinute, t.wSecond, t.wMilliseconds);
    va_list ap;
    va_start(ap, fmt);
    vfprintf(file, fmt, ap);
    va_end(ap);
    fputc('\n', file);
    fflush(file);
}

// ---------------------------------------------------------------------------------------------
// SourceFrame

SourceFrame& SourceFrame::operator=(SourceFrame&& o) noexcept {
    if (this != &o) {
        Release();
        sample = o.sample;
        o.sample = nullptr;
        start = o.start;
        stop = o.stop;
        seq = o.seq;
        fmt = o.fmt;
        type = std::move(o.type);
    }
    return *this;
}

void SourceFrame::Release() {
    if (sample) sample->Release();
    sample = nullptr;
}

// ---------------------------------------------------------------------------------------------
// Filter: connection

CUnknown* WINAPI FilmFIFilter::CreateInstance(LPUNKNOWN outer, HRESULT* hr) {
    auto* f = new FilmFIFilter(outer, hr);
    if (!f && hr) *hr = E_OUTOFMEMORY;
    return f;
}

FilmFIFilter::FilmFIFilter(LPUNKNOWN outer, HRESULT* hr) : CTransformFilter(NAME("FilmFI"), outer, CLSID_FilmFI) {
    if (hr) *hr = S_OK;
}

FilmFIFilter::~FilmFIFilter() {
    StopStreaming();
    ForgetDecoderDevices();
}

STDMETHODIMP FilmFIFilter::NonDelegatingQueryInterface(REFIID riid, void** ppv) {
    CheckPointer(ppv, E_POINTER);
    if (riid == IID_ISpecifyPropertyPages) return GetInterface(static_cast<ISpecifyPropertyPages*>(this), ppv);
    if (riid == IID_IFilmFIStatus) return GetInterface(static_cast<IFilmFIStatus*>(this), ppv);
    return CTransformFilter::NonDelegatingQueryInterface(riid, ppv);
}

// Players that load the filter from its file (MPC-HC "External Filters") create the page from the
// same module. Other hosts create it by CLSID, so the page is registered for the current user
// (HKCU, no admin rights), pointing at this module.
static void RegisterPageForUser() {
    if (!g_hInst) return;
    wchar_t path[MAX_PATH];
    if (!GetModuleFileNameW(g_hInst, path, MAX_PATH)) return;
    wchar_t key[128];
    StringFromGUID2(CLSID_FilmFIPropertyPage, key + 0, 64);
    const std::wstring sub = std::wstring(L"Software\\Classes\\CLSID\\") + key + L"\\InprocServer32";
    wchar_t current[MAX_PATH] = {};
    DWORD size = sizeof(current);
    if (RegGetValueW(HKEY_CURRENT_USER, sub.c_str(), nullptr, RRF_RT_REG_SZ, nullptr, current, &size) == ERROR_SUCCESS &&
        _wcsicmp(current, path) == 0)
        return;
    HKEY k = nullptr;
    if (RegCreateKeyExW(HKEY_CURRENT_USER, sub.c_str(), 0, nullptr, 0, KEY_WRITE, nullptr, &k, nullptr) != ERROR_SUCCESS) return;
    RegSetValueExW(k, nullptr, 0, REG_SZ, reinterpret_cast<const BYTE*>(path), static_cast<DWORD>((wcslen(path) + 1) * 2));
    const wchar_t model[] = L"Both";
    RegSetValueExW(k, L"ThreadingModel", 0, REG_SZ, reinterpret_cast<const BYTE*>(model), sizeof(model));
    RegCloseKey(k);
}

STDMETHODIMP FilmFIFilter::GetPages(CAUUID* pages) {
    CheckPointer(pages, E_POINTER);
    RegisterPageForUser();
    pages->cElems = 1;
    pages->pElems = static_cast<GUID*>(CoTaskMemAlloc(sizeof(GUID)));
    if (!pages->pElems) {
        pages->cElems = 0;
        return E_OUTOFMEMORY;
    }
    pages->pElems[0] = CLSID_FilmFIPropertyPage;
    return S_OK;
}

STDMETHODIMP FilmFIFilter::GetStatus(FilmFIStatus* status) {
    CheckPointer(status, E_POINTER);
    std::lock_guard<std::mutex> lock(status_mu_);
    *status = status_;
    status->engine = static_cast<int>(interp_.state());
    status->net_width = interp_.network_width();
    status->net_height = interp_.network_height();
    status->build_progress = interp_.BuildProgress();
    const std::string err = interp_.last_error();
    MultiByteToWideChar(CP_UTF8, 0, err.c_str(), -1, status->message, 255);
    return S_OK;
}

STDMETHODIMP FilmFIFilter::ApplySettings() {
    if (m_State == State_Stopped || !m_pGraph) return S_FALSE;  // read at the next start anyway
    IMediaSeeking* seeking = nullptr;
    if (FAILED(m_pGraph->QueryInterface(IID_IMediaSeeking, reinterpret_cast<void**>(&seeking)))) return S_FALSE;
    LONGLONG pos = 0;
    // Graphs without a clock cannot report a position: then the last output frame's (segment
    // start + stream time).
    if (FAILED(seeking->GetCurrentPosition(&pos))) pos = seg_start_.load() + last_out_start_.load();
    HRESULT hr = seeking->SetPositions(&pos, AM_SEEKING_AbsolutePositioning, nullptr, AM_SEEKING_NoPositioning);
    seeking->Release();
    Log("settings applied from the property page (seek to %.3f s): 0x%08lx", pos / 1e7, static_cast<unsigned long>(hr));
    return hr;
}

// Called on the output thread after each source frame, and at start/stop.
void FilmFIFilter::PublishStatus() {
    std::lock_guard<std::mutex> lock(status_mu_);
    status_.mode = static_cast<int>(settings_.mode);
    status_.strength = ModeStrength(settings_.mode, settings_.custom);
    status_.network_res = FrameNetworkRes(in_fmt_.width, in_fmt_.height, settings_.network_res, settings_.double_fhd);
    status_.fast_res = interp_.fast_res();
    status_.pairs = interp_.pair_count();
    status_.fast_pairs = interp_.fast_pair_count();
    status_.width = in_fmt_.width;
    status_.height = in_fmt_.height;
    status_.delivered = delivered_;
    status_.interpolated = interpolated_;
    status_.blended = blended_;
    status_.held_back = held_back_;
    status_.ms_film = load_ms_;
}

CBasePin* FilmFIFilter::GetPin(int n) {
    if (!m_pInput) {
        HRESULT hr = S_OK;
        m_pInput = new FilmFIInputPin(this, &hr);
        m_pOutput = new FilmFIOutputPin(this, &hr);
    }
    if (n == 0) return m_pInput;
    if (n == 1) return m_pOutput;
    return nullptr;
}

HRESULT FilmFIFilter::CheckInputType(const CMediaType* in) {
    FrameFormat f = ParseFormat(*in);
    if (!f.valid) return VFW_E_TYPE_NOT_ACCEPTED;
    // Interlaced material is not handled.
    if (*in->FormatType() == FORMAT_VideoInfo2) {
        auto* v = reinterpret_cast<const VIDEOINFOHEADER2*>(in->Format());
        if (v->dwInterlaceFlags & AMINTERLACE_IsInterlaced) return VFW_E_TYPE_NOT_ACCEPTED;
    }
    return S_OK;
}

HRESULT FilmFIFilter::CheckTransform(const CMediaType* in, const CMediaType* out) {
    FrameFormat a = ParseFormat(*in), b = ParseFormat(*out);
    if (!a.valid || !b.valid) return VFW_E_TYPE_NOT_ACCEPTED;
    if (a.subtype != b.subtype || a.height != b.height || b.stride < a.width * a.bytes_per_px)
        return VFW_E_TYPE_NOT_ACCEPTED;
    return S_OK;
}

// YCbCr matrix of the stream. LAV puts DXVA2 extended format information into dwControlFlags
// (matrix in bits 15-17 with its own values 4/5 for BT.2020, primaries in bits 22-26, 9 = BT.2020).
static Matrix DetectMatrix(const CMediaType& mt, const FrameFormat& f) {
    if (*mt.FormatType() == FORMAT_VideoInfo2 && mt.FormatLength() >= sizeof(VIDEOINFOHEADER2)) {
        const DWORD flags = reinterpret_cast<const VIDEOINFOHEADER2*>(mt.Format())->dwControlFlags;
        if (flags & AMCONTROL_COLORINFO_PRESENT) {
            switch ((flags >> 15) & 7) {
                case 1: case 3: return Matrix::BT709;  // 3 = SMPTE 240M, close to BT.709
                case 2: return Matrix::BT601;
                case 4: case 5: return Matrix::BT2020;
                default: break;
            }
            if (((flags >> 22) & 0x1F) == 9) return Matrix::BT2020;
        }
    }
    // No information: the usual choice by size and bit depth.
    if (f.bytes_per_px == 2 && f.width > 1920) return Matrix::BT2020;
    return f.height > 576 ? Matrix::BT709 : Matrix::BT601;
}

// Transfer function from the colour information (DXVA extended format, bits 27-31: 15 = SMPTE ST
// 2084 (PQ), 16 = HLG); without it, 10-bit BT.2020 sources are taken as PQ.
static Transfer DetectTransfer(const CMediaType& mt, const FrameFormat& f) {
    if (*mt.FormatType() == FORMAT_VideoInfo2 && mt.FormatLength() >= sizeof(VIDEOINFOHEADER2)) {
        const DWORD flags = reinterpret_cast<const VIDEOINFOHEADER2*>(mt.Format())->dwControlFlags;
        if (flags & AMCONTROL_COLORINFO_PRESENT) {
            const DWORD tf = (flags >> 27) & 0x1F;
            if (tf == 15) return Transfer::PQ;
            if (tf == 16) return Transfer::HLG;
            if (tf != 0) return Transfer::SDR;
        }
    }
    return f.bytes_per_px == 2 && DetectMatrix(mt, f) == Matrix::BT2020 ? Transfer::PQ : Transfer::SDR;
}

static REFERENCE_TIME* AvgTimePerFrame(CMediaType* mt) {
    if (*mt->FormatType() == FORMAT_VideoInfo2 && mt->FormatLength() >= sizeof(VIDEOINFOHEADER2))
        return &reinterpret_cast<VIDEOINFOHEADER2*>(mt->Format())->AvgTimePerFrame;
    if (*mt->FormatType() == FORMAT_VideoInfo && mt->FormatLength() >= sizeof(VIDEOINFOHEADER))
        return &reinterpret_cast<VIDEOINFOHEADER*>(mt->Format())->AvgTimePerFrame;
    return nullptr;
}

HRESULT FilmFIFilter::GetMediaType(int position, CMediaType* mt) {
    if (!m_pInput->IsConnected()) return E_UNEXPECTED;
    if (position < 0) return E_INVALIDARG;
    if (position > 0) return VFW_S_NO_MORE_ITEMS;
    *mt = m_pInput->CurrentMediaType();  // same format; only the frame rate differs
    ReloadSettings();
    bool pass = true;
    Rational rate = ChooseOutputRate(&pass);
    if (!pass) {
        if (REFERENCE_TIME* avg = AvgTimePerFrame(mt)) *avg = 10'000'000LL * rate.den / rate.num;
    }
    return S_OK;
}

HRESULT FilmFIFilter::SetMediaType(PIN_DIRECTION dir, const CMediaType* mt) {
    if (dir == PINDIR_INPUT) {
        in_fmt_ = ParseFormat(*mt);
    } else {
        out_fmt_ = ParseFormat(*mt);
    }
    return S_OK;
}

HRESULT FilmFIFilter::CompleteConnect(PIN_DIRECTION dir, IPin* pin) {
    if (dir == PINDIR_OUTPUT) {
        // Negotiated from the input's current type: nothing left to send.
        pending_type_.reset();
        seen_type_ = in_type_;
    }
    return CTransformFilter::CompleteConnect(dir, pin);
}

HRESULT FilmFIFilter::ActivateNativeInput(ID3D11Device* device, HANDLE mutex) {
    CheckPointer(device, E_POINTER);
    SetLogPath(Settings::Load().LogPath());  // the input is connected before the settings are read
    DecoderDevice d;
    d.device = device;
    // A handle of our own: the decoder may close its one while its frames still wait here.
    if (mutex && !DuplicateHandle(GetCurrentProcess(), mutex, GetCurrentProcess(), &d.mutex, 0, FALSE, DUPLICATE_SAME_ACCESS))
        return E_FAIL;
    Log("input: the decoder offers D3D11 textures");
    std::lock_guard<std::mutex> lock(decoder_mu_);
    decoder_devices_.push_back(std::move(d));
    return S_OK;
}

void FilmFIFilter::ForgetDecoderDevices() {
    reader_.Release();
    std::lock_guard<std::mutex> lock(decoder_mu_);
    for (DecoderDevice& d : decoder_devices_)
        if (d.mutex) CloseHandle(d.mutex);
    decoder_devices_.clear();
}

bool FilmFIFilter::Picture(const SourceFrame& frame, FrameSource* src) {
    *src = FrameSource{};
    src->stride = frame.fmt.stride;
    Microsoft::WRL::ComPtr<IMediaSampleD3D11> native;
    const bool texture = SUCCEEDED(frame.sample->QueryInterface(__uuidof(IMediaSampleD3D11), &native));
    if (input_kind_ != static_cast<int>(texture)) {
        input_kind_ = texture;
        Log("input: %s", texture ? "D3D11 textures" : "memory");
        std::lock_guard<std::mutex> lock(status_mu_);
        status_.native_input = texture;
    }
    if (!texture) {
        BYTE* data = nullptr;
        if (FAILED(frame.sample->GetPointer(&data))) return false;
        src->data = data;
        return true;
    }
    try {
        CheckTexture(native->GetD3D11Texture(0, &src->texture, &src->slice), "GetD3D11Texture");
        Microsoft::WRL::ComPtr<ID3D11Device> device;
        src->texture->GetDevice(&device);
        HANDLE mutex = nullptr;
        {
            std::lock_guard<std::mutex> lock(decoder_mu_);
            for (const DecoderDevice& d : decoder_devices_)
                if (d.device == device) mutex = d.mutex;
        }
        reader_.Prepare(src->texture.Get(), frame.fmt.width, frame.fmt.height, mutex);
        src->reader = &reader_;
        return true;
    } catch (const TextureError& e) {
        Log("input: %s", e.what());
        return false;
    }
}

std::unique_ptr<NativeOutput> FilmFIFilter::MakeNativeOutput(IMemInputPin* renderer) {
    ReloadSettings();
    if (settings_.native_output) return NativeOutput::Create(renderer, out_fmt_);
    Log("output: memory (setting)");
    return nullptr;
}

HRESULT FilmFIFilter::BreakConnect(PIN_DIRECTION dir) {
    if (dir == PINDIR_INPUT) {
        in_type_.reset();
        late_type_.reset();
        pending_type_.reset();
        seen_type_.reset();
        ForgetDecoderDevices();
    }
    return CTransformFilter::BreakConnect(dir);
}

HRESULT FilmFIFilter::DecideBufferSize(IMemAllocator* allocator, ALLOCATOR_PROPERTIES* props) {
    if (!m_pInput->IsConnected()) return E_UNEXPECTED;
    LONG size = std::max<LONG>(FrameSize(out_fmt_), static_cast<LONG>(m_pOutput->CurrentMediaType().GetSampleSize()));
    props->cbBuffer = std::max(props->cbBuffer, size);
    // More than the renderer asks for, so that finished frames can wait for it.
    const long least = std::max<long>(props->cBuffers, 4);
    props->cBuffers = std::max(least, std::min(least + kFramesAhead, kMaxOutputBuffers));
    if (props->cbAlign < 1) props->cbAlign = 1;
    ALLOCATOR_PROPERTIES actual{};
    HRESULT hr = allocator->SetProperties(props, &actual);
    if (FAILED(hr) && props->cBuffers > least) {
        props->cBuffers = least;
        hr = allocator->SetProperties(props, &actual);
    }
    if (FAILED(hr)) return hr;
    if (actual.cbBuffer < size || actual.cBuffers < 1) return E_FAIL;
    Log("output buffers: %ld", actual.cBuffers);
    return S_OK;
}

// ---------------------------------------------------------------------------------------------
// Output rate

FilmFIFilter::RenderTarget FilmFIFilter::FindRenderTarget() {
    // The renderer's window: owned by the player (child window) or its own top-level window.
    RenderTarget target;
    IPin* pin = m_pOutput ? m_pOutput->GetConnected() : nullptr;
    PIN_INFO info{};
    if (pin && SUCCEEDED(pin->QueryPinInfo(&info)) && info.pFilter) {
        IVideoWindow* vw = nullptr;
        if (SUCCEEDED(info.pFilter->QueryInterface(IID_IVideoWindow, reinterpret_cast<void**>(&vw)))) {
            OAHWND owner = 0;
            long l = 0, t = 0, w = 0, h = 0;
            if (SUCCEEDED(vw->get_Owner(&owner)) && owner) {
                target.window = reinterpret_cast<HWND>(owner);
            } else if (SUCCEEDED(vw->GetWindowPosition(&l, &t, &w, &h)) && w > 0 && h > 0) {
                target.rect = RECT{l, t, l + w, t + h};
            }
            vw->Release();
        }
        info.pFilter->Release();
    }
    return target;
}

void FilmFIFilter::UpdateRenderTarget() {
    const RenderTarget target = FindRenderTarget();
    std::lock_guard<std::mutex> lock(rate_mu_);
    target_ = target;
}

HMONITOR FilmFIFilter::MonitorOf(const RenderTarget& target, bool* from_target) {
    HMONITOR monitor = nullptr;
    if (target.window) monitor = MonitorFromWindow(target.window, MONITOR_DEFAULTTONULL);
    else if (!IsRectEmpty(&target.rect)) monitor = MonitorFromRect(&target.rect, MONITOR_DEFAULTTONULL);
    if (from_target) *from_target = monitor != nullptr;
    if (!monitor) monitor = MonitorFromWindow(GetForegroundWindow(), MONITOR_DEFAULTTONULL);
    if (!monitor) monitor = MonitorFromPoint(POINT{0, 0}, MONITOR_DEFAULTTOPRIMARY);
    return monitor;
}

Rational FilmFIFilter::TargetRefresh(bool* from_target) {
    RenderTarget target;
    {
        std::lock_guard<std::mutex> lock(rate_mu_);
        target = target_;
    }
    return QueryRefreshRate(MonitorOf(target, from_target));
}

void FilmFIFilter::ReloadSettings() {
    {
        // Under the lock, so that a key pressed meanwhile is not lost.
        std::lock_guard<std::mutex> lock(keys_mu_);
        settings_ = Settings::Load();
        key_mode_ = settings_.mode;
        key_custom_ = settings_.custom;
    }
    // Ctrl+J holds until the setting itself changes.
    if (settings_.show_kind != show_kind_set_) show_kind_ = show_kind_set_ = settings_.show_kind;
    clock_sync_ = settings_.clock_sync;
    SetLogPath(settings_.LogPath());
}

Rational FilmFIFilter::ChooseOutputRate(bool* pass_through, const CMediaType* in_type, const Rational* known) {
    Rational refresh;
    wchar_t forced[64];
    const bool is_forced = GetEnvironmentVariableW(L"FILMFI_TARGET_FPS", forced, 64) > 0;
    refresh = is_forced ? ParseRate(forced) : known ? *known : QueryRefreshRate(MonitorOf(FindRenderTarget()));
    const Rational out = CapRate(refresh, settings_.max_fps);
    last_refresh_ = refresh.reduced();
    refresh_forced_ = is_forced;

    double src_fps = 0;
    if (in_type || (m_pInput && m_pInput->IsConnected())) {
        CMediaType in = in_type ? *in_type : m_pInput->CurrentMediaType();
        if (REFERENCE_TIME* avg = AvgTimePerFrame(&in); avg && *avg > 0) src_fps = 1e7 / static_cast<double>(*avg);
    }
    source_fps_ = src_fps;
    // Convert only if it adds frames: output clearly above the source rate, normal playback speed.
    *pass_through = !out.valid() || src_fps <= 0 || out.value() <= src_fps * 1.05 || segment_rate_ != 1.0;
    {
        std::lock_guard<std::mutex> lock(status_mu_);
        status_.display_hz = refresh.valid() ? refresh.value() : 0;
        status_.output_fps = *pass_through ? src_fps : out.value();
        status_.source_fps = src_fps;
        status_.film_fps = 0;
        status_.converting = *pass_through ? 0 : 1;
    }
    Log("output rate: display %u/%u%s -> %u/%u (%.3f fps), source %.3f fps, %s, spacing %d", refresh.num, refresh.den,
        is_forced ? " (FILMFI_TARGET_FPS)" : "", out.num, out.den, out.value(), src_fps,
        *pass_through ? "pass-through" : "converting", static_cast<int>(settings_.spacing));
    return out;
}

// ---------------------------------------------------------------------------------------------
// Streaming thread side

bool FilmFIFilter::Enqueue(QueueItem&& item) {
    std::unique_lock<std::mutex> lock(mu_);
    const bool control = item.kind != QueueItem::Kind::Frame;
    cv_.wait(lock, [&] { return stopping_ || flushing_ || control || queue_.size() < kInputQueueSize; });
    if (stopping_ || flushing_) return false;
    queue_.push_back(std::move(item));
    cv_.notify_all();
    return true;
}

void FilmFIFilter::ClearQueue() {
    std::deque<QueueItem> old;
    {
        std::lock_guard<std::mutex> lock(mu_);
        old.swap(queue_);
        cv_.notify_all();
    }
    // released outside the lock: releasing a sample may call into the decoder's allocator
}

void FilmFIFilter::AfterReceive(IMediaSample* sample, HRESULT hr) {
    // S_FALSE: flushing; VFW_E_WRONG_STATE: stopped. Other errors refuse the type itself.
    if (type_read_ || (hr != S_FALSE && hr != VFW_E_WRONG_STATE)) return;
    AM_MEDIA_TYPE* type = nullptr;
    if (sample->GetMediaType(&type) == S_OK && type) {
        late_type_ = std::make_shared<CMediaType>(*type);
        DeleteMediaType(type);
    }
}

HRESULT FilmFIFilter::Receive(IMediaSample* sample) {
    AM_SAMPLE2_PROPERTIES* const props = m_pInput->SampleProps();
    if (props->dwStreamId != AM_STREAM_MEDIA) return Out(m_pOutput)->downstream_input()->Receive(sample);

    QueueItem item;
    SourceFrame& f = item.frame;
    // The decoder attached a new media type (LAV does this on the first frame to add colour
    // information). BaseClasses only check it, so apply it here and forward it with the frames.
    // First of all, also for a frame that is then discarded: the decoder attaches it only once.
    AM_MEDIA_TYPE* type = nullptr;
    std::shared_ptr<CMediaType> mt = std::move(late_type_);
    late_type_.reset();
    type_read_ = true;
    if (sample->GetMediaType(&type) == S_OK && type) {
        mt = std::make_shared<CMediaType>(*type);
        DeleteMediaType(type);
    }
    if (mt) {
        HRESULT hr = m_pInput->SetMediaType(mt.get());
        if (FAILED(hr)) {
            Log("input type change rejected: 0x%08lx", static_cast<unsigned long>(hr));
            return hr;
        }
        in_type_ = std::move(mt);
    }
    if (HRESULT hr = delivery_hr_.load(); hr != S_OK) return hr;
    f.type = in_type_;
    f.fmt = in_fmt_;
    Microsoft::WRL::ComPtr<IMediaSampleD3D11> native;  // has a texture instead of data
    if (!f.fmt.valid || (sample->GetActualDataLength() < FrameSize(f.fmt) &&
                         FAILED(sample->QueryInterface(__uuidof(IMediaSampleD3D11), &native)))) {
        Log("input sample rejected: %ld bytes, format %dx%d needs %ld", sample->GetActualDataLength(), f.fmt.width,
            f.fmt.height, FrameSize(f.fmt));
        return E_UNEXPECTED;
    }

    REFERENCE_TIME start = 0, stop = 0;
    HRESULT th = sample->GetTime(&start, &stop);
    if (FAILED(th)) {
        // No timestamp: continue from the previous frame with the nominal frame duration.
        CMediaType in = m_pInput->CurrentMediaType();
        REFERENCE_TIME* avg = AvgTimePerFrame(&in);
        start = last_stop_;
        stop = start + (avg && *avg > 0 ? *avg : 417083);
    } else if (th == VFW_S_NO_STOP_TIME || stop <= start) {
        CMediaType in = m_pInput->CurrentMediaType();
        REFERENCE_TIME* avg = AvgTimePerFrame(&in);
        stop = start + (avg && *avg > 0 ? *avg : 417083);
    }
    last_stop_ = stop;
    f.start = start;
    f.stop = stop;
    f.seq = ++next_seq_;
    f.sample = sample;
    sample->AddRef();
    item.kind = QueueItem::Kind::Frame;
    if (!Enqueue(std::move(item))) return S_OK;  // flushing or stopping: frame discarded
    return S_OK;
}

HRESULT FilmFIFilter::EndOfStream() {
    QueueItem item;
    item.kind = QueueItem::Kind::EndOfStream;
    if (!worker_.joinable()) return m_pOutput->DeliverEndOfStream();
    Enqueue(std::move(item));
    return S_OK;
}

HRESULT FilmFIFilter::NewSegment(REFERENCE_TIME start, REFERENCE_TIME stop, double rate) {
    seg_start_ = start;
    last_out_start_ = 0;
    if (!worker_.joinable()) {
        segment_rate_ = rate;
        return m_pOutput->DeliverNewSegment(start, stop, rate);
    }
    QueueItem item;
    item.kind = QueueItem::Kind::NewSegment;
    item.seg_start = start;
    item.seg_stop = stop;
    item.seg_rate = rate;
    item.seg_type = std::make_shared<CMediaType>(m_pInput->CurrentMediaType());
    item.seg_fmt = in_fmt_;
    Enqueue(std::move(item));
    return S_OK;
}

HRESULT FilmFIFilter::BeginFlush() {
    {
        std::lock_guard<std::mutex> lock(mu_);
        flushing_ = true;
        ++flush_gen_;
        cv_.notify_all();
    }
    ClearQueue();
    ClearOutbox();
    Log("flush");
    // Unblocks the output thread if it waits in the renderer.
    return m_pOutput->DeliverBeginFlush();
}

HRESULT FilmFIFilter::EndFlush() {
    {
        // Wait until the output thread has dropped everything from before the flush.
        std::unique_lock<std::mutex> lock(mu_);
        cv_.wait(lock, [&] { return worker_gen_.load() == flush_gen_.load() || worker_done_ || !worker_.joinable(); });
    }
    // The output thread is idle now (queue empty, Receive rejects frames until flushing ends).
    ReloadSettings();  // changes from the property page apply from here on
    bool pass = true;
    UpdateRenderTarget();
    const Rational refresh = TargetRefresh();
    Rational rate = ChooseOutputRate(&pass, nullptr, &refresh);  // the display may have changed since the start
    sched_.Configure(rate, pass);
    sched_.Reset();
    worker_type_ = std::make_shared<CMediaType>(m_pInput->CurrentMediaType());  // worker idle here
    if (!pass) ConfigureInterpolator(*worker_type_, in_fmt_);
    last_stop_ = 0;
    delivery_hr_ = S_OK;
    display_clock_.Restart();
    {
        std::lock_guard<std::mutex> lock(mu_);
        flushing_ = false;
    }
    return m_pOutput->DeliverEndFlush();
}

HRESULT FilmFIFilter::StartStreaming() {
    StopStreaming();
    ReloadSettings();
    Log("start: FilmFI " FILMFI_VERSION_STRING ", mode %s, network setting %.5g%s, max %.0f fps",
        ModeName(settings_.mode), settings_.network_res, settings_.double_fhd ? " (FHD doubled)" : "", settings_.max_fps);
    bool pass = true;
    UpdateRenderTarget();
    const Rational refresh = TargetRefresh();
    Rational rate = ChooseOutputRate(&pass, nullptr, &refresh);
    sched_.Configure(rate, pass);
    sched_.Reset();
    worker_type_ = std::make_shared<CMediaType>(m_pInput->CurrentMediaType());  // worker not running yet
    if (!pass) ConfigureInterpolator(*worker_type_, in_fmt_);
    prev_.reset();
    source_rate_.Seek();
    last_stop_ = 0;
    delivered_ = 0;
    start_wait_ = true;
    start_ms_ = NowMs();
    interpolated_ = 0;
    blended_ = 0;
    held_back_ = 0;
    t_push_ = t_rest_ = t_render_ = t_copy_ = t_source_ = t_receive_ = StepTime{};
    load_frames_ = 0;
    load_ms_ = -1;
    delivery_hr_ = S_OK;
    {
        std::lock_guard<std::mutex> lock(mu_);
        stopping_ = false;
        flushing_ = false;
        worker_done_ = false;
        worker_gen_ = flush_gen_.load();
    }
    {
        std::lock_guard<std::mutex> lock(status_mu_);
        status_.streaming = 1;
        status_.native_output = Out(m_pOutput)->native() ? 1 : 0;
    }
    PublishStatus();
    polled_refresh_ = 0;
    clock_.Reset();
    GetSyncSource(&clock_);  // the filter is locked here; the rate thread must not ask for the clock
    display_clock_.Start(clock_sync_ ? clock_.Get() : nullptr);
    clock_phase_ = -1;
    clock_logged_ms_ = 0;
    {
        std::lock_guard<std::mutex> lock(rate_mu_);
        rate_stop_ = false;
    }
    key_stop_ = false;
    key_thread_ = std::thread(&FilmFIFilter::KeyLoop, this);
    if (!refresh_forced_) rate_thread_ = std::thread(&FilmFIFilter::RateLoop, this);
    {
        std::lock_guard<std::mutex> lock(send_mu_);
        send_stop_ = false;
    }
    sender_ = std::thread(&FilmFIFilter::SendLoop, this);
    worker_ = std::thread(&FilmFIFilter::WorkerLoop, this);
    return S_OK;
}

STDMETHODIMP FilmFIFilter::Run(REFERENCE_TIME start) {
    const HRESULT hr = CTransformFilter::Run(start);
    run_start_ = start;
    display_clock_.Restart();
    running_ = SUCCEEDED(hr);
    return hr;
}

STDMETHODIMP FilmFIFilter::Stop() {
    running_ = false;
    {
        // Wake a Receive() blocked on a full queue before the base class waits for it.
        std::lock_guard<std::mutex> lock(mu_);
        stopping_ = true;
        cv_.notify_all();
    }
    return CTransformFilter::Stop();
}

HRESULT FilmFIFilter::StopStreaming() {
    {
        std::lock_guard<std::mutex> lock(mu_);
        stopping_ = true;
        cv_.notify_all();
    }
    {
        std::lock_guard<std::mutex> lock(send_mu_);
        send_stop_ = true;
        send_cv_.notify_all();
    }
    StopRateThread();
    key_stop_ = true;
    if (key_thread_.joinable()) key_thread_.join();
    if (worker_.joinable()) worker_.join();
    clock_.Reset();
    if (sender_.joinable()) sender_.join();
    ClearOutbox();
    last_done_ = {};
    ClearQueue();
    prev_.reset();
    reader_.Release();
    input_kind_ = -1;
    PublishStatus();
    {
        std::lock_guard<std::mutex> lock(status_mu_);
        status_.streaming = 0;
    }
    if (delivered_) {
        Log("stopped after %llu output frames, %llu interpolated, %llu blended, %llu between source frames shown as a "
            "source frame (mode, cuts)",
            static_cast<unsigned long long>(delivered_), static_cast<unsigned long long>(interpolated_),
            static_cast<unsigned long long>(blended_), static_cast<unsigned long long>(held_back_));
        Log("mean times: %.2f ms per source frame; upload+analysis %.2f ms (%llu), interpolated frame %.2f ms (%llu), source frame "
            "from GPU %.2f ms (%llu), copy %.2f ms (%llu), renderer %.2f ms (%llu)%s",
            t_push_.n ? (t_push_.ms + t_render_.ms + t_source_.ms + t_rest_.ms) / static_cast<double>(t_push_.n) : 0.0,
            t_push_.avg(), static_cast<unsigned long long>(t_push_.n), t_render_.avg(),
            static_cast<unsigned long long>(t_render_.n), t_source_.avg(), static_cast<unsigned long long>(t_source_.n),
            t_copy_.avg(), static_cast<unsigned long long>(t_copy_.n), t_receive_.avg(),
            static_cast<unsigned long long>(t_receive_.n),
            Out(m_pOutput)->native() ? "; output as textures: the GPU's part of the frames is in the next analysis" : "");
    }
    return S_OK;
}

// ---------------------------------------------------------------------------------------------
// Output thread

void FilmFIFilter::WorkerLoop() {
    for (;;) {
        QueueItem item;
        bool idle = false;
        {
            std::lock_guard<std::mutex> lock(mu_);
            idle = queue_.empty();
        }
        if (idle) WaitRest();
        {
            std::unique_lock<std::mutex> lock(mu_);
            cv_.wait(lock, [&] { return stopping_ || !queue_.empty() || worker_gen_.load() != flush_gen_.load(); });
            if (stopping_) break;
            if (worker_gen_.load() != flush_gen_.load()) {
                // A flush started: drop the held frame and start over at the next frame.
                lock.unlock();
                ResetStream();
                WaitSent();  // no old frame may reach the renderer after EndFlush
                lock.lock();
                worker_gen_ = flush_gen_.load();
                cv_.notify_all();
                continue;
            }
            item = std::move(queue_.front());
            queue_.pop_front();
            cv_.notify_all();
        }
        switch (item.kind) {
            case QueueItem::Kind::Frame:
                ProcessFrame(std::move(item.frame));
                CheckDisplayRate();
                CheckSourceRate();
                ApplyClock();
                // The engines could not be loaded, e.g. for lack of video memory: try again.
                if (!sched_.pass_through() && worker_type_ && !Aborted() && interp_.LoadRetryDue())
                    ConfigureInterpolator(*worker_type_, worker_fmt_);
                PublishStatus();
                break;
            case QueueItem::Kind::EndOfStream: ProcessEndOfStream(); break;
            case QueueItem::Kind::NewSegment: ProcessNewSegment(item); break;
        }
    }
    ResetStream();
    {
        // An EndFlush on another thread may still wait for this one.
        std::lock_guard<std::mutex> lock(mu_);
        worker_done_ = true;
        cv_.notify_all();
    }
}

void FilmFIFilter::ResetStream() {
    source_rate_.Seek();
    pending_.clear();
    last_held_.reset();
    prev_.reset();
    sched_.Reset();
    interp_.Reset();
    after_cut_ = false;
    motion_pair_ = motion_before_cut_ = back_pair_ = -1;
    shown_seq_ = UINT64_MAX;
    cadence_.clear();
    cadence_shown_.clear();
    load_frames_ = 0;
    load_ms_ = -1;
}

void FilmFIFilter::ConfigureInterpolator(const CMediaType& mt, const FrameFormat& f) {
    fit_released_ = false;
    StreamFormat sf;
    sf.width = f.width;
    sf.height = f.height;
    if (f.subtype == FILMFI_SUBTYPE_NV12) {
        sf.nv12 = true;
    } else if (f.subtype == FILMFI_SUBTYPE_P010 || f.subtype == FILMFI_SUBTYPE_P016) {
        sf.nv12 = false;  // P016 (12-bit sources) is interpolated at 10-bit precision
    } else {
        Log("interpolation off: format not supported (YV12)");
        interp_.Release();
        return;
    }
    // Mode off blends the film frames evenly; the core finds the cuts, which must not be blended (the
    // network tells them from fast motion). At a whole ratio repeating is even already: no core needed.
    if (settings_.mode == Mode::Off && !keys_used_ && FilmFramesFit()) {
        Log("interpolation off: mode off, the film frames are repeated evenly");
        interp_.Release();  // also when switched to off during playback
        fit_released_ = true;
        return;
    }
    sf.matrix = DetectMatrix(mt, f);
    transfer_ = DetectTransfer(mt, f);
    sf.network_res = settings_.network_res;
    sf.double_fhd = settings_.double_fhd;
    sf.fast_res = settings_.adaptive_res ? kFastNetworkRes : 0.0;
    interp_.Configure(sf, settings_);
}

void FilmFIFilter::ProcessFrame(SourceFrame&& frame) {
    slots_.clear();
    bool pushed = false, in_order = true;
    if (frame.type && frame.type != seen_type_) {
        // Format change mid-stream: output the held frames with the old core and format first;
        // a new size rebuilds the core (the direct path shows source frames meanwhile).
        if (!pending_.empty() || last_held_) {
            EmitPending(true);
            pending_.clear();
            // The last frame of the old format stays until the new one is due.
            if (last_held_ && !Aborted()) {
                in_order = sched_.Push(frame.start, slots_);
                pushed = true;
                for (const OutputSlot& slot : slots_) {
                    if (Aborted()) break;
                    DeliverHeld(slot, *last_held_, L"Original: format change");
                }
                slots_.clear();
            }
            last_held_.reset();
            interp_.Reset();
        }
        Log("format change: %dx%d", frame.fmt.width, frame.fmt.height);
        source_rate_.Reset();
        if (CMediaType mt(*frame.type); REFERENCE_TIME* avg = AvgTimePerFrame(&mt)) source_fps_ = *avg > 0 ? 1e7 / static_cast<double>(*avg) : 0;
        seen_type_ = frame.type;
        pending_type_ = frame.type;
        pending_type_seq_ = frame.seq;
        worker_type_ = frame.type;
        if (!sched_.pass_through()) ConfigureInterpolator(*frame.type, frame.fmt);
    }
    // Delivery failed (the renderer refused a frame, the graph is stopping) or a flush started:
    // nothing is output any more, so the frame does not go to the core either (it would fill the
    // look-ahead slots; review 21 Dec 2026).
    if (Aborted()) return;
    worker_fmt_ = frame.fmt;
    ApplyKeys(frame.seq);
    source_rate_.Push(frame.start);
    if (!pushed) in_order = sched_.Push(frame.start, slots_);
    if (!in_order) return;  // timestamp not after the previous frame: drop

    if (!sched_.pass_through()) {
        // Tests: FILMFI_WAIT_ENGINES=1 waits for the engines instead of repeating frames meanwhile.
        static const bool wait = GetEnvironmentVariableW(L"FILMFI_WAIT_ENGINES", nullptr, 0) > 0;
        if (wait) interp_.WaitReady(15 * 60 * 1000);
        else if (start_wait_ && !WaitForStart()) return;
    }
    start_wait_ = false;

    // Look-ahead path: the frame goes to the GPU core, its output frames wait for the decision.
    // Not if the renderer refused the frames' format: the direct path adapts the frames.
    if (!sched_.pass_through() && interp_.Ready() &&
        (pending_type_ || OutputFits(frame.fmt.width, frame.fmt.height, frame.fmt.bytes_per_px))) {
        // Coming from the direct path: the previous frame starts the sequence, so the output
        // frames between it and this one are complete.
        if (prev_ && !last_held_ && prev_->type == frame.type) PushToCore(*prev_);
        std::shared_ptr<HeldFrame> before = last_held_;
        const int64_t pair = PushToCore(frame);
        if (pair >= -1) {
            PendingPair e;
            e.a = pair >= 0 ? std::move(before) : nullptr;
            e.b = last_held_;
            e.slots = slots_;
            e.pair = pair;
            pending_.push_back(std::move(e));
            prev_.reset();
            EmitPending(false);
            TrackLoad();
            return;  // the decoder's sample is released with `frame`
        }
    }
    // Direct path (pass-through, core not ready or failed): output frames show the nearest frame
    // (at a whole ratio the earlier one).
    // Coming from the look-ahead path, the previous frame is only on the GPU (last_held_).
    if (!pending_.empty()) {
        EmitPending(true);
        pending_.clear();
    }
    const bool pass = sched_.pass_through();
    // At a whole ratio always the earlier frame: with the nearest one, source times rounded to
    // milliseconds would tip the middle output frame (24 -> 48) to the later frame now and then.
    const bool earlier = FilmFramesFit();
    for (const OutputSlot& slot : slots_) {
        if (Aborted()) break;
        if (slot.phase >= 0.5 && !earlier) {
            Deliver(slot, frame);
        } else if (prev_) {
            Deliver(slot, *prev_);
        } else if (!(last_held_ && DeliverHeld(slot, *last_held_, L"Original: not interpolating")) && !pass) {
            Deliver(slot, frame);  // in pass-through it would come twice: it has its own slot
        }
    }
    last_held_.reset();
    interp_.Reset();  // the frames from here on are not in its history
    prev_ = std::move(frame);
}

int64_t FilmFIFilter::PushToCore(const SourceFrame& frame) {
    FrameSource src;
    const double t0 = NowMs();
    if (!Picture(frame, &src)) return -2;
    if (interp_.Ready() && src.data) PinSample(frame.sample);
    const int64_t pair = interp_.Push(frame.seq, src, frame.fmt.width, frame.fmt.height);
    if (pair < -1) return pair;
    t_push_.Add(NowMs() - t0);
    auto held = std::make_shared<HeldFrame>();
    held->start = frame.start;
    held->stop = frame.stop;
    held->seq = frame.seq;
    held->preroll = frame.sample->IsPreroll() == S_OK;
    held->side = TakeSideData(frame.sample);
    last_held_ = std::move(held);
    return pair;
}

bool FilmFIFilter::OutputFits(int width, int height, int bytes_per_px) const {
    return out_fmt_.height == height && out_fmt_.bytes_per_px == bytes_per_px && out_fmt_.width >= width &&
           out_fmt_.stride >= width * bytes_per_px;
}

// Output frames at the display's measured rate instead of the nominal one.
void FilmFIFilter::ApplyClock() {
    clock_phase_ = -1;
    if (sched_.pass_through()) return;
    if (refresh_forced_ || !clock_sync_) {
        sched_.SetCorrection(0, 0);
        return;
    }
    DisplayClock::Result m{};
    const bool known = display_clock_.Measure(last_refresh_.value(), (run_start_.load() + sched_.next_due()) / 1e7, &m);
    const bool measured = known && running_ && m.phase >= 0;  // paused, the time the frames are due is not known
    if (!measured) m.steer = 0;
    clock_correction_ = known ? m.correction : 0;
    clock_phase_ = measured ? m.phase : -1;
    // The film's rate from the frame times: the header's one can be wrong (soft telecine, 23.976 for 24). It counts
    // only for the first seconds, and not if the frame times contradict it clearly.
    double film = source_rate_.exact_fps(source_fps_);
    if (film <= 0) {
        const double fps = source_rate_.fps();
        film = fps <= 0 || std::fabs(fps / std::max(source_fps_, 1.0) - 1) < 0.005 ? source_fps_ : 0;
    }
    sched_.SetCorrection(clock_correction_, film, m.steer, settings_.mode == Mode::Off && FilmFramesFit());
    if (measured && NowMs() - clock_logged_ms_ > 30'000) {
        clock_logged_ms_ = NowMs();
        Log("display clock: output rate %.5f fps (%+.4f %%), due at %.2f of a refresh, film time %+.2f ms",
            sched_.rate().value() * (1 + clock_correction_), clock_correction_ * 100, m.phase, sched_.film_offset() / 1e4);
    }
}

// Rate thread: once a second the refresh rate of the renderer's monitor, and four times a second a sample for
// the display's measured rate. Not when the monitor is only a guess: the foreground window's monitor
// changes with Alt+Tab (second review, 21 Dec 2026).
void FilmFIFilter::RateLoop() {
    std::unique_lock<std::mutex> lock(rate_mu_);
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);  // the samples are taken right after a refresh
    Rational r{0, 1};
    HMONITOR monitor = nullptr;
    for (unsigned turn = 1; !rate_cv_.wait_for(lock, std::chrono::milliseconds(250), [&] { return rate_stop_; }); ++turn) {
        const RenderTarget target = target_;
        lock.unlock();
        if (turn % 4 == 1) {
            bool from_renderer = false;
            monitor = MonitorOf(target, &from_renderer);
            r = from_renderer ? QueryRefreshRate(monitor).reduced() : Rational{0, 1};
            if (r.valid()) polled_refresh_ = (static_cast<uint64_t>(r.num) << 32) | r.den;
        }
        if (clock_sync_ && r.valid()) {
            display_clock_.SetDisplay(monitor, r.value());
            if (running_) display_clock_.Sample(clock_.Get());
        }
        lock.lock();
    }
}

void FilmFIFilter::StopRateThread() {
    {
        std::lock_guard<std::mutex> lock(rate_mu_);
        rate_stop_ = true;
    }
    rate_cv_.notify_all();
    if (rate_thread_.joinable()) rate_thread_.join();
}

// Of the thread that installed the hook, which is also the one it is called on.
static thread_local std::atomic<bool>* t_switch = nullptr;
static thread_local const std::function<void(StrengthKey)>* t_strength = nullptr;
static thread_local bool t_key_down = false;
static thread_local DWORD t_strength_down = 0;       // the strength key that is held
static thread_local ULONGLONG t_strength_at = 0;     // when it last counted

static bool PlayerInFront() {
    DWORD process = 0;
    GetWindowThreadProcessId(GetForegroundWindow(), &process);
    return process == GetCurrentProcessId();
}

// Ctrl+Shift+Page Up / Page Down / End. Held, the first two repeat slowly enough to stop at a value.
static void StrengthKeys(DWORD key, WPARAM message) {
    constexpr ULONGLONG kRepeatMs = 200;
    if (key != VK_PRIOR && key != VK_NEXT && key != VK_END) return;
    if (message != WM_KEYDOWN) {
        if (key == t_strength_down) t_strength_down = 0;
        return;
    }
    const auto down = [](int k) { return (GetAsyncKeyState(k) & 0x8000) != 0; };
    if (!down(VK_CONTROL) || !down(VK_SHIFT) || down(VK_MENU) || down(VK_LWIN) || down(VK_RWIN) || !PlayerInFront()) return;
    const ULONGLONG now = GetTickCount64();
    if (key == t_strength_down && (key == VK_END || now - t_strength_at < kRepeatMs)) return;
    t_strength_down = key;
    t_strength_at = now;
    (*t_strength)(key == VK_PRIOR ? StrengthKey::Up : key == VK_NEXT ? StrengthKey::Down : StrengthKey::Toggle);
}

static LRESULT CALLBACK KeyHook(int code, WPARAM message, LPARAM data) {
    if (code == HC_ACTION && reinterpret_cast<const KBDLLHOOKSTRUCT*>(data)->vkCode == 'J') {
        const auto down = [](int key) { return (GetAsyncKeyState(key) & 0x8000) != 0; };
        const bool pressed = message == WM_KEYDOWN, repeated = pressed && t_key_down;
        t_key_down = pressed;
        if (pressed && !repeated && down(VK_CONTROL) && !down(VK_MENU) && !down(VK_SHIFT) && !down(VK_LWIN) && !down(VK_RWIN) &&
            PlayerInFront()) {
            const bool on = !*t_switch;
            *t_switch = on;
            Log("frame display switched %s (Ctrl+J)", on ? "on" : "off");
        }
    }
    if (code == HC_ACTION) StrengthKeys(reinterpret_cast<const KBDLLHOOKSTRUCT*>(data)->vkCode, message);
    return CallNextHookEx(nullptr, code, message, data);
}

void FilmFIFilter::PressKey(StrengthKey key) {
    std::lock_guard<std::mutex> lock(keys_mu_);
    Settings s;
    s.mode = key_mode_;
    s.custom = key_custom_;
    PressStrengthKey(key, &s.mode, &s.custom);
    key_pressed_ = true;
    if (s.mode == key_mode_ && s.custom == key_custom_) return;  // at the end of the range
    key_mode_ = s.mode;
    key_custom_ = s.custom;
    if (!s.SaveStrength()) Log("the strength could not be saved");
}

// Output thread, before each source frame.
void FilmFIFilter::ApplyKeys(uint64_t seq) {
    // Tests: FILMFI_TEST_KEYS=100u,200d,300t presses a key (up, down, toggle) at these source frames.
    static const std::string test = [] {
        char buf[256];
        const DWORD n = GetEnvironmentVariableA("FILMFI_TEST_KEYS", buf, 256);
        return n < 256 ? "," + std::string(buf, n) + "," : std::string();
    }();
    if (test.size() > 2)
        for (const auto& [letter, key] : {std::pair{'u', StrengthKey::Up}, {'d', StrengthKey::Down}, {'t', StrengthKey::Toggle}})
            if (test.find("," + std::to_string(seq) + letter + ",") != std::string::npos) PressKey(key);
    {
        std::lock_guard<std::mutex> lock(keys_mu_);
        if (!key_pressed_) return;
        key_pressed_ = false;
        strength_until_ = GetTickCount64() + kStrengthShownMs;
        if (settings_.mode == key_mode_ && settings_.custom == key_custom_) return;
        settings_.mode = key_mode_;
        settings_.custom = key_custom_;
    }
    keys_used_ = true;
    if (sched_.pass_through() || !worker_type_) return;
    // Switched off, the core stays loaded, so that switching on again takes effect at once.
    if (fit_released_ && settings_.mode != Mode::Off) ConfigureInterpolator(*worker_type_, worker_fmt_);
    else interp_.SetStrength(settings_.mode, settings_.custom);
}

std::wstring FilmFIFilter::StrengthText() const {
    const double s = ModeStrength(settings_.mode, settings_.custom);
    std::wstring text = settings_.mode == Mode::Off ? L"Off" : s >= 1.0 ? L"Maximum" : std::to_wstring(std::lround(s * 100)) + L" %";
    if (sched_.pass_through()) text += L", no effect";
    return L"Strength:\t" + text;
}

void FilmFIFilter::KeyLoop() {
    t_switch = &show_kind_;
    const std::function<void(StrengthKey)> strength = [this](StrengthKey key) { PressKey(key); };
    t_strength = &strength;
    HHOOK hook = nullptr;
    do {
        // Hooks installed later are asked first, and the renderer may install its own at any time: so again and again.
        HHOOK next = PlayerInFront() ? SetWindowsHookExW(WH_KEYBOARD_LL, KeyHook, g_hInst, 0) : nullptr;
        if (hook) UnhookWindowsHookEx(hook);
        hook = next;
        const ULONGLONG until = GetTickCount64() + 500;
        for (ULONGLONG now; !key_stop_ && (now = GetTickCount64()) < until;) {
            MsgWaitForMultipleObjects(0, nullptr, FALSE, static_cast<DWORD>((std::min)(until - now, 50ULL)), QS_ALLINPUT);
            MSG msg;  // the hook is called in here
            while (PeekMessageW(&msg, nullptr, 0, 0, PM_REMOVE)) DispatchMessageW(&msg);
        }
    } while (!key_stop_);
    if (hook) UnhookWindowsHookEx(hook);
}

// After each source frame: has the display changed its refresh rate (a player or the renderer
// switched the mode after the start)? Before 21 Dec 2026 the rate was only read at start, seek and
// Apply, and a later switch stuttered until the next seek. Only a different output rate changes
// anything (120 -> 60 Hz stays 60 fps with max 60); then the new grid starts at the next output
// time of the old one, so no output frame is lost and the held pairs stay (second review, 21 Dec 2026).
void FilmFIFilter::CheckDisplayRate() {
    const uint64_t polled = polled_refresh_.exchange(0);
    if (!worker_type_ || Aborted()) return;
    Rational r{static_cast<uint32_t>(polled >> 32), static_cast<uint32_t>(polled & 0xffffffffu)};
    if (refresh_forced_) {  // tests change the variable during playback
        wchar_t forced[64];
        r = GetEnvironmentVariableW(L"FILMFI_TARGET_FPS", forced, 64) > 0 ? ParseRate(forced).reduced() : Rational{0, 1};
    }
    if (!r.valid()) return;
    if (r.num == last_refresh_.num && r.den == last_refresh_.den) return;
    const Rational old_refresh = last_refresh_;
    const Rational old_rate = sched_.rate().reduced();
    const bool old_pass = sched_.pass_through();
    bool pass = true;
    const Rational rate = ChooseOutputRate(&pass, worker_type_.get(), &r).reduced();  // sets last_refresh_
    if (pass == old_pass && (pass || (rate.num == old_rate.num && rate.den == old_rate.den))) {
        Log("display rate changed during playback: %u/%u -> %u/%u, output unchanged", old_refresh.num,
            old_refresh.den, r.num, r.den);
        return;
    }
    Log("display rate changed during playback: %u/%u -> %u/%u, output restarts", old_refresh.num, old_refresh.den,
        r.num, r.den);
    sched_.Reanchor(rate, pass);
    if (!pass) ConfigureInterpolator(*worker_type_, worker_fmt_);
}

double FilmFIFilter::SourceRate() {
    const double fps = source_rate_.fps();
    if (fps > 0) return fps;
    std::lock_guard<std::mutex> lock(status_mu_);
    return status_.source_fps;
}

bool FilmFIFilter::FilmFramesFit() { return WholeRatio(SourceRate(), sched_.rate().value()); }

void FilmFIFilter::CheckSourceRate() {
    if (!fit_released_ || sched_.pass_through() || !worker_type_ || Aborted() || FilmFramesFit()) return;
    Log("source rate measured from the frame times: %.3f fps, not as in the header", source_rate_.fps());
    ConfigureInterpolator(*worker_type_, worker_fmt_);
}

bool FilmFIFilter::LoadingAtStart() const {
    // Not while engines are built: that takes long, and the picture shows the progress.
    return m_State == State_Paused && interp_.state() == Interpolator::State::Loading && interp_.BuildProgress() < 0 &&
           NowMs() - start_ms_.load() < kStartWaitMs;
}

STDMETHODIMP FilmFIFilter::Pause() {
    running_ = false;
    const HRESULT hr = CTransformFilter::Pause();
    return hr == S_OK && LoadingAtStart() ? S_FALSE : hr;  // S_FALSE: not finished, see GetState
}

STDMETHODIMP FilmFIFilter::GetState(DWORD timeout_ms, FILTER_STATE* state) {
    const HRESULT hr = CTransformFilter::GetState(timeout_ms, state);
    if (hr != S_OK) return hr;
    const double t0 = NowMs();
    while (LoadingAtStart()) {
        if (NowMs() - t0 >= timeout_ms) return VFW_S_STATE_INTERMEDIATE;
        Sleep(5);
    }
    return hr;
}

bool FilmFIFilter::WaitForStart() {
    const double t0 = NowMs();
    bool waited = false;
    while (LoadingAtStart()) {
        {
            std::lock_guard<std::mutex> lock(mu_);
            if (stopping_) return false;
        }
        if (Aborted()) return false;
        waited = true;
        Sleep(5);
    }
    if (waited) Log("start: first frame held for %.0f ms until the network was loaded%s", NowMs() - t0,
                    interp_.Ready() ? "" : " (not ready)");
    return true;
}

// Intermediate frames this close to a source frame show it (as the prototype), and blends this close to a film frame.
static constexpr double kNear = 0.01, kNearBlend = 0.02;
// At whole ratios nothing is blended: the nearer film frame instead, halfway the earlier one.
static double Nearer(double w) { return w <= 0.5 + 1e-6 ? 0.0 : 1.0; }

void FilmFIFilter::DeliverMovingOn(const OutputSlot& slot, const PendingPair& e, const ShareLevel& level, const wchar_t* original,
                                   const wchar_t* kind) {
    const double time = SharedTime(slot.phase, level), moved = motion_strength_ * time;
    if (time > 1.0 - kNear) DeliverHeld(slot, *e.b, L"Original: fast scene");
    else if (moved >= kNear) DeliverHeld(slot, *e.a, kind, e.pair, 1.0 + moved);
    else DeliverHeld(slot, *e.a, slot.phase <= 1e-3 ? original : L"Original: fast scene");
}

void FilmFIFilter::DeliverMovingBlend(const OutputSlot& slot, const PendingPair& e, const ShareLevel& level, double step, bool whole,
                                      const wchar_t* original) {
    const double s = FastMotion();
    const bool shared = level.share < 1.0;
    const double time = shared ? SharedTime(slot.phase, level) : slot.phase;
    const double ta = s * time, tb = 1.0 - s * (1.0 - time);
    double w = shared ? time : BlendWeight(slot.phase, step, false);
    if (whole && tb - ta >= kNear) w = Nearer(w);
    const wchar_t* const film = slot.phase <= 1e-3 ? original : L"Original: fast scene";
    const wchar_t* const moved = L"Moved a little: fast scene";
    if (shared && (time < kNear || time > 1.0 - kNear)) {
        DeliverHeld(slot, time < 0.5 ? *e.a : *e.b, film);
    } else if (w > kNearBlend && w < 1.0 - kNearBlend && tb - ta < kNear) {
        DeliverHeld(slot, w < 0.5 ? *e.a : *e.b, L"Interpolated: fast scene", e.pair, time);  // both at the same place
    } else if (w < kNearBlend) {
        if (ta >= kNear) DeliverHeld(slot, *e.a, moved, e.pair, ta);
        else DeliverHeld(slot, *e.a, film);
    } else if (w > 1.0 - kNearBlend) {
        if (tb <= 1.0 - kNear) DeliverHeld(slot, *e.b, moved, e.pair, tb);
        else DeliverHeld(slot, *e.b, film);
    } else {
        DeliverHeld(slot, w < 0.5 ? *e.a : *e.b, L"Blend: fast scene", e.pair, w, true, ta, tb);
    }
}

void FilmFIFilter::EmitPending(bool final) {
    constexpr double kExact = 1e-3;  // phases this close to a source frame show the source frame
    const bool whole = FilmFramesFit();
    const double film_fps = SourceRate(), film_step = film_fps / sched_.rate().value();
    {
        std::lock_guard<std::mutex> lock(status_mu_);
        status_.film_fps = film_fps;
    }
    if (final) interp_.Finish();
    const bool uneven = !whole && film_step <= 0.5;  // the ratios for Settings::spacing
    while (!pending_.empty() && !Aborted()) {
        PendingPair& e = pending_.front();
        Decision d;
        const bool decided = e.pair >= 0 && interp_.Decided(e.pair, &d);
        if (e.pair >= 0 && !decided && !final && interp_.Ready()) break;  // waits for the look-ahead
        // Very fast motion with all frames made is shown as every other scene, only less strongly, if nothing has to be
        // blended: at a whole ratio, at the full strength, or where Settings::spacing places the frames. There a level below "all" is
        // Spacing::Swing at a strength at which so many film frames are left.
        const bool fast = decided && d.blend && settings_.mode != Mode::Off;
        const ShareLevel level = PickShare(settings_.BlendShare(film_step), film_step);
        if (fast && FastMotion() > 0 && level.share >= 1.0 && (whole || uneven || settings_.blend_motion >= 1.0)) {
            d.blend = false;
            d.strength = FastMotion();
        }
        const bool swings = fast && FastMotion() > 0 && level.share < 1.0 && uneven;
        if (swings) {
            d.blend = false;
            d.strength = SharedStrength(FastMotion(), level.share, film_step);
        }
        // Debugging: the frames from the earlier film frame of the pair on, until the later one.
        if (settings_.tint_events && decided)
            interp_.SetMarks(d.cut ? Tint::Red : d.jump ? Tint::Yellow : d.veto ? Tint::Blue : Tint::None, d.very_fast);
        if (decided && d.back) {  // no cut after all
            motion_pair_ = motion_before_cut_;
            after_cut_ = false;
        }
        // Not at a cut out of very fast motion: the errors of its flow would show as a distorted picture.
        const double carry = decided && !d.fast_cut && motion_pair_ >= 0 && motion_pair_ < e.pair && e.pair - motion_pair_ <= Interpolator::kMaxCarry ? motion_strength_ : 0.0;
        // Also after it, while its last film frame moves on.
        const bool shared = swings || (uneven && motion_shared_ && carry > 0 && d.strength < 1e-9 && !d.blend);
        const Spacing spacing = !uneven ? Spacing::Steps : shared ? Spacing::Swing : settings_.spacing;
        bool first = true;  // first output frame of the pair
        for (const OutputSlot& slot : e.slots) {
            if (Aborted()) break;
            const bool repeat = !first;
            first = false;
            const wchar_t* const original = after_cut_ ? L"Original: first after cut" : L"Original";
            if (!e.a) {
                DeliverHeld(slot, *e.b, L"Original: start");
            } else if (!decided) {
                DeliverHeld(slot, slot.phase < 0.5 ? *e.a : *e.b, L"Original: not interpolating");
            } else {
                // The intermediate frame moves by t * strength from the earlier frame (Medium:
                // residual judder); strength 0 (cut, veto) shows the earlier frame.
                // Very fast motion and mode off: the film frames, each equally long, the output frame in which
                // they change blended (BlendWeight; no blend at whole ratios such as 24 -> 120).
                // At other ratios Settings::spacing can place it differently (PlaceFrame).
                const bool off = settings_.mode == Mode::Off;
                const double step = static_cast<double>(slot.stop - slot.start) / static_cast<double>(e.b->start - e.a->start);
                const bool repeats = whole && slot.step < 0;
                const double phase = shared ? NearestPhase(slot.phase, film_step) : slot.phase;
                const double mean = spacing == Spacing::Swing ? film_step : step;
                const double t = PlaceFrame(spacing, phase, mean, d.strength, slot.odd);
                const double on = PlaceFrame(spacing, phase, mean, carry, slot.odd);  // the last film frame moving on
                const double place = d.strength > 0 ? t : on;
                // Close to a film frame: that one, with Swing from farther away. There by the place in the pattern, as the frames
                // can lie right on the limit.
                const bool wide = spacing == Spacing::Swing;
                const double at = wide ? PlaceFrame(spacing, PatternPhase(phase, film_step), film_step, d.strength > 0 ? d.strength : carry, slot.odd) : place;
                const double limit = wide ? kSwingNear : kNear;
                if (d.blend && !off && FastMotion() > 0) {  // standing still, the film frames need the even blend at every level
                    DeliverMovingBlend(slot, e, level, step, whole, original);
                } else if (!uneven && motion_shared_ && level.share < 1.0 && carry > 0 && d.strength < 1e-9 && !d.blend && !(d.black && repeat)) {
                    // As "No usable motion" below, but also here only some of the output frames are made.
                    DeliverMovingOn(slot, e, level, original, d.cut ? L"Continued before cut" : d.jump ? L"Continued: abrupt change" : L"Continued: motion unclear");
                } else if (at <= -limit && !d.blend && back_pair_ >= 0 && back_pair_ == e.pair - 1) {
                    DeliverHeld(slot, *e.a, L"Interpolated", back_pair_, std::min(1.0 + place, 1.0 - kNear));
                } else if (slot.phase <= kExact) {
                    DeliverHeld(slot, *e.a, original);
                } else if (d.black && repeat) {
                    // Cut to black: nobody sees black start a few milliseconds early, but the picture
                    // standing still before it.
                    DeliverHeld(slot, *e.b, L"Black, early at cut");
                } else if (d.strength < 1e-9 && !d.blend && at >= limit) {
                    // No usable motion to the next film frame (cut, flash or jump, veto): the last one goes on until then.
                    DeliverHeld(slot, *e.a, d.cut ? L"Continued before cut" : d.jump ? L"Continued: abrupt change" : L"Continued: motion unclear",
                                e.pair, 1.0 + on);
                } else if (d.blend) {
                    const double weight = BlendWeight(slot.phase, step, repeats), w = whole && !off ? Nearer(weight) : weight;
                    const wchar_t* const film = off ? L"Original: mode off" : L"Original: fast scene";
                    if (w < kNearBlend) DeliverHeld(slot, *e.a, film);
                    else if (w > 1.0 - kNearBlend) DeliverHeld(slot, *e.b, film);
                    else DeliverHeld(slot, w < 0.5 ? *e.a : *e.b, off ? L"Blend: mode off" : L"Blend: fast scene", e.pair, w, true);
                } else if (d.strength < 1e-9 || at < limit) {
                    if (d.strength < 1e-9) ++held_back_;
                    DeliverHeld(slot, *e.a, d.cut ? L"Held before cut" : d.jump ? L"Held: abrupt change" : d.strength < 1e-9 ? L"Held: motion unclear" : fast ? L"Original: fast scene" : original);
                } else if (at > 1.0 - limit) {
                    DeliverHeld(slot, *e.b, fast ? L"Original: fast scene" : L"Original");
                } else {
                    DeliverHeld(slot, t < 0.5 ? *e.a : *e.b, fast ? L"Interpolated: fast scene" : L"Interpolated", e.pair, std::clamp(t, kNear, 1.0 - kNear));
                }
            }
        }
        interp_.SetMarks(Tint::None, false);
        if (e.pair >= 0) {
            motion_before_cut_ = decided && d.cut ? motion_pair_ : -1;
            if (decided && d.blend && FastMotion() > 0) {
                motion_pair_ = e.pair;
                motion_strength_ = FastMotion();
                motion_shared_ = level.share < 1.0;
            } else if (!decided || d.cut || d.blend) {
                motion_pair_ = -1;
            } else if (d.strength > 0) {
                motion_pair_ = e.pair;
                motion_strength_ = d.strength;
                motion_shared_ = swings;
            }
            after_cut_ = decided && d.cut;
            back_pair_ = decided && d.strength > 0 ? e.pair : -1;
            interp_.Done(uneven ? e.pair - 1 : e.pair);
        } else {
            motion_pair_ = motion_before_cut_ = back_pair_ = -1;  // first frame after a reset of the core: its pairs count from 0 again
        }
        pending_.pop_front();
    }
}

void FilmFIFilter::ProcessEndOfStream() {
    if (!pending_.empty() || last_held_) {
        EmitPending(true);
        if (last_held_ && !Aborted()) {
            slots_.clear();
            sched_.Finish(last_held_->stop, slots_);
            for (const OutputSlot& slot : slots_) {
                if (Aborted()) break;
                DeliverHeld(slot, *last_held_, L"Original: end of the film");
            }
        }
    } else if (prev_) {
        slots_.clear();
        sched_.Finish(prev_->stop, slots_);
        for (const OutputSlot& slot : slots_) {
            if (Aborted()) break;
            Deliver(slot, *prev_);
        }
    }
    ResetStream();
    WaitSent();
    if (flush_gen_.load() == worker_gen_.load()) m_pOutput->DeliverEndOfStream();
}

void FilmFIFilter::ProcessNewSegment(const QueueItem& item) {
    // A new segment starts a new timeline; frames of the old one are not shown any more.
    ResetStream();
    segment_rate_ = item.seg_rate;
    ReloadSettings();
    bool pass = true;
    worker_type_ = item.seg_type;
    const Rational refresh = TargetRefresh();
    Rational rate = ChooseOutputRate(&pass, item.seg_type.get(), &refresh);
    sched_.Configure(rate, pass);
    if (!pass) ConfigureInterpolator(*item.seg_type, item.seg_fmt);
    WaitSent();
    m_pOutput->DeliverNewSegment(item.seg_start, item.seg_stop, item.seg_rate);
}

HRESULT FilmFIFilter::GetOutputBuffer(IMediaSample** out, REFERENCE_TIME* start, REFERENCE_TIME* stop) {
    // The usual answer for "none free" is VFW_E_TIMEOUT, but the allocator may be the renderer's own and
    // answer otherwise: any failure is tried again until the filter is stopped or flushed.
    HRESULT logged = VFW_E_TIMEOUT;
    for (bool first = true;; first = false) {
        const HRESULT hr = Out(m_pOutput)->allocator()->GetBuffer(out, start, stop, AM_GBF_NOWAIT);
        if (SUCCEEDED(hr) || hr == VFW_E_NOT_COMMITTED || Aborted()) return hr;
        {
            std::lock_guard<std::mutex> lock(mu_);
            if (stopping_) return hr;
        }
        if (hr != logged) Log("no output buffer: 0x%08lx, trying again", static_cast<unsigned long>(hr));
        logged = hr;
        if (first) WaitRest();
        else Sleep(1);
    }
}

IMediaSample* FilmFIFilter::NewOutput(const OutputSlot& slot, uint64_t src_seq, REFERENCE_TIME start,
                                     REFERENCE_TIME stop, FrameTarget* dst) {
    (void)slot;
    type_attached_ = false;
    const bool pass = sched_.pass_through();
    NativeOutput* const native = Out(m_pOutput)->native();
    IMediaSample* out = nullptr;
    HRESULT hr = GetOutputBuffer(&out, &start, &stop);
    if (FAILED(hr) || !out) return nullptr;  // allocator decommitted: stopping; or a flush

    // A media type change from the decoder goes to the renderer with the first output frame
    // that shows a source frame of the new type.
    if (pending_type_ && src_seq >= pending_type_seq_) {
        WaitSent();  // the frames before it still have the old type and the old buffers
        CMediaType mt(*pending_type_);
        if (!pass) {
            if (REFERENCE_TIME* avg = AvgTimePerFrame(&mt)) *avg = sched_.period();
        }
        IPin* downstream = m_pOutput->GetConnected();
        if (downstream && downstream->QueryAccept(&mt) == S_OK) {
            // A larger frame needs larger buffers: re-size the renderer's allocator (as LAV does).
            const FrameFormat fmt = ParseFormat(mt);
            const LONG need = FrameSize(fmt);
            ALLOCATOR_PROPERTIES props{};
            IMemAllocator* alloc = Out(m_pOutput)->allocator();
            if (native) {
                // Textures have exactly the size of the frame. The sample in hand is an old one then.
                if (!native->Fits(fmt)) {
                    const double t0 = NowMs();
                    out->Release();
                    out = nullptr;
                    if (!native->SetFormat(fmt)) {
                        delivery_hr_ = E_FAIL;
                        return nullptr;
                    }
                    Log("output textures now %dx%d, made in %.0f ms", fmt.width, fmt.height, NowMs() - t0);
                    hr = GetOutputBuffer(&out, &start, &stop);
                    if (FAILED(hr) || !out) return nullptr;
                }
            } else if (SUCCEEDED(alloc->GetProperties(&props)) && props.cbBuffer < need) {
                out->Release();
                out = nullptr;
                Log("output buffers %ld -> %ld bytes", props.cbBuffer, need);
                props.cbBuffer = need;
                ALLOCATOR_PROPERTIES actual{};
                alloc->Decommit();
                HRESULT shr = alloc->SetProperties(&props, &actual);
                HRESULT chr = alloc->Commit();
                if (FAILED(shr) || FAILED(chr) || actual.cbBuffer < need) {
                    Log("output buffers could not be enlarged (0x%08lx, 0x%08lx)", shr, chr);
                    delivery_hr_ = E_FAIL;
                    return nullptr;
                }
                hr = GetOutputBuffer(&out, &start, &stop);
                if (FAILED(hr) || !out) return nullptr;
            }
            if (SUCCEEDED(out->SetMediaType(&mt))) {
                m_pOutput->SetMediaType(&mt);
                type_attached_ = true;  // stays pending until the renderer has taken the sample
            }
        }
        if (!type_attached_) {
            Log("renderer rejected the new media type");
            pending_type_.reset();
        }
    }
    // The renderer may ask for a different stride by attaching a media type to the buffer.
    AM_MEDIA_TYPE* changed = nullptr;
    if (out->GetMediaType(&changed) == S_OK && changed) {
        CMediaType mt(*changed);
        DeleteMediaType(changed);
        m_pOutput->SetMediaType(&mt);
    }
    if (native) {
        // The host memory in the target has the size of the textures.
        if (!NativeOutput::Supports(out_fmt_) || !native->Fits(out_fmt_)) {
            Log("output format %dx%d does not fit the textures", out_fmt_.width, out_fmt_.height);
            out->Release();
            delivery_hr_ = E_FAIL;
            return nullptr;
        }
        *dst = native->Target(out);
    } else {
        *dst = FrameTarget{};
        dst->stride = out_fmt_.stride;
        if (FAILED(out->GetPointer(&dst->data)) || !out_fmt_.valid || out->GetSize() < FrameSize(out_fmt_)) {
            out->Release();
            return nullptr;
        }
    }
    out->SetActualDataLength(FrameSize(out_fmt_));
    out->SetTime(&start, &stop);
    last_out_start_ = start;
    out->SetMediaTime(nullptr, nullptr);
    return out;
}

void FilmFIFilter::SendOutput(IMediaSample* out) {
    if (const NativeOutput* native = Out(m_pOutput)->native()) last_done_ = native->done();
    {
        std::lock_guard<std::mutex> lock(send_mu_);
        sent_hr_ = S_FALSE;
        if (!send_stop_) {
            outbox_.push_back({out, worker_gen_.load(), last_done_});
            out = nullptr;
            send_cv_.notify_all();
        }
    }
    if (out) out->Release();
    if (!type_attached_) return;
    // The next frame must know whether the renderer has the new type.
    WaitSent();
    std::lock_guard<std::mutex> lock(send_mu_);
    if (sent_hr_ == S_OK) pending_type_.reset();
}

static void WaitDone(const GpuMark& done) {
    try {
        done.Wait();
    } catch (const TextureError& e) {
        Log("%s", e.what());
    }
}

// The output thread is about to be idle: until the GPU is done with the last frame that still counts as work.
void FilmFIFilter::WaitRest() {
    const double t0 = NowMs();
    WaitDone(last_done_);
    t_rest_.Add(NowMs() - t0);
}

void FilmFIFilter::SendLoop() {
    std::unique_lock<std::mutex> lock(send_mu_);
    for (;;) {
        send_cv_.wait(lock, [&] { return send_stop_ || !outbox_.empty(); });
        if (send_stop_) return;  // StopStreaming releases the rest
        const Finished f = outbox_.front();
        outbox_.pop_front();
        sending_ = true;
        lock.unlock();
        HRESULT hr = S_FALSE;
        // Also for a frame that is dropped: its texture must be finished before anyone else gets it.
        WaitDone(f.done);
        if (f.gen == flush_gen_.load() && delivery_hr_.load() == S_OK) {
            const double t = NowMs();
            hr = Out(m_pOutput)->downstream_input()->Receive(f.sample);
            t_receive_.Add(NowMs() - t);
            ++delivered_;
            if (hr != S_OK) {
                // S_FALSE: the renderer wants no more data until the next flush; errors stop the stream.
                delivery_hr_ = hr;
                if (FAILED(hr)) Log("renderer returned 0x%08lx", static_cast<unsigned long>(hr));
            }
        }
        f.sample->Release();
        lock.lock();
        sending_ = false;
        sent_hr_ = hr;
        send_cv_.notify_all();
    }
}

void FilmFIFilter::WaitSent() {
    std::unique_lock<std::mutex> lock(send_mu_);
    send_cv_.wait(lock, [&] { return !sending_ && (outbox_.empty() || send_stop_); });
}

void FilmFIFilter::ClearOutbox() {
    std::deque<Finished> old;
    {
        std::lock_guard<std::mutex> lock(send_mu_);
        old.swap(outbox_);
        send_cv_.notify_all();
    }
    for (const Finished& f : old) {  // outside the lock: calls into the allocator
        WaitDone(f.done);
        f.sample->Release();
    }
}

bool FilmFIFilter::OverlayDue() const {
    if (interp_.BuildProgress() >= 0) return true;
    const uint64_t id = interp_.NoticeId();
    return id && (id != notice_id_ || GetTickCount64() < notice_until_);
}

// Source frames show the progress while an engine is being built, and for some seconds
// why there is no interpolation after an error.
void FilmFIFilter::DrawOverlay(BYTE* frame) {
    if (const double progress = interp_.BuildProgress(); progress >= 0) {
        wchar_t buf[160];
        swprintf_s(buf, L"FilmFI: preparing the motion network for this video size (first use only)  %d %%",
                   static_cast<int>((std::clamp)(progress, 0.0, 1.0) * 100.0));
        overlay_.Draw(frame, out_fmt_, out_fmt_.height, transfer_, buf, progress);
    } else if (const uint64_t id = interp_.NoticeId()) {
        if (id != notice_id_) {
            const std::string s = interp_.Notice();
            notice_.resize(s.size());
            notice_.resize(MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), notice_.data(),
                                               static_cast<int>(notice_.size())));
            notice_id_ = id;
            notice_until_ = GetTickCount64() + kNoticeMs;
        }
        if (GetTickCount64() < notice_until_)
            overlay_.Draw(frame, out_fmt_, out_fmt_.height, transfer_, notice_, -1.0);
    }
}

void FilmFIFilter::AddFilmOffset(const OutputSlot& slot) {
    constexpr int64_t kSpacing = 2'500'000, kKept = 300LL * 10'000'000;  // 0.25 s, 5 min
    if (slot.discontinuity || (!film_offsets_.empty() && slot.start < film_offsets_.back().time)) film_offsets_.clear();
    const FilmOffset now{slot.start, slot.film_offset, slot.step >= 0};
    // The last one is always the current frame.
    const size_t n = film_offsets_.size();
    if (n >= 2 && film_offsets_[n - 1].time - film_offsets_[n - 2].time < kSpacing && film_offsets_[n - 1].moving == now.moving)
        film_offsets_.back() = now;
    else film_offsets_.push_back(now);
    while (film_offsets_.front().time < slot.start - kKept) film_offsets_.pop_front();
}

void FilmFIFilter::TrackLoad() {
    const double busy = t_push_.ms + t_render_.ms + t_source_.ms + t_rest_.ms;
    if (load_frames_++ == 0) {  // the first one only starts the measurement
        load_from_ = busy;
        return;
    }
    if (load_frames_ <= SourceRate()) return;  // about a second
    load_ms_ = (busy - load_from_) / (load_frames_ - 1);
    load_from_ = busy;
    load_frames_ = 1;
}

std::wstring FilmFIFilter::RateText() {
    double film_fps = source_rate_.exact_fps(source_fps_);
    if (film_fps <= 0) film_fps = SourceRate();
    if (film_fps <= 0) return {};
    wchar_t buf[96];
    swprintf_s(buf, L"\nFPS:\t%.3f \u2192 %.3f (\u00d7 %.4g)", film_fps, sched_.rate().value(), sched_.rate().value() / film_fps);
    std::wstring text = buf;
    if (!interp_.Ready()) return text;
    const double res = settings_.network_res;
    const bool doubled = settings_.double_fhd && FrameNetworkRes(worker_fmt_.width, worker_fmt_.height, res, true) !=
                                                     FrameNetworkRes(worker_fmt_.width, worker_fmt_.height, res, false);
    swprintf_s(buf, L"\nNetwork:\t%s%.5g", doubled ? L"2 \u00d7 " : L"", res);
    text += buf;
    return text;
}

std::wstring FilmFIFilter::LoadText() {
    const double film_fps = SourceRate();
    if (film_fps <= 0 || !interp_.Ready()) return {};
    if (load_ms_ < 0) return L"\n\nLoad:\tmeasuring";
    const double budget = 1000 / film_fps;
    wchar_t buf[96];
    swprintf_s(buf, L"\n\nLoad:\t%.1f of %.1f ms (%.0f %%)", load_ms_, budget, 100 * load_ms_ / budget);
    return buf;
}

void FilmFIFilter::TrackFilmOffset(const OutputSlot& slot) {
    if (sched_.pass_through()) film_offsets_.clear();
    else AddFilmOffset(slot);
}

void FilmFIFilter::TrackCadence(const OutputSlot& slot, wchar_t kind) {
    const double film_fps = SourceRate(), ratio = film_fps > 0 ? sched_.rate().value() / film_fps : 0;
    size_t round = 0;
    for (int q = 1; q <= 5 && !round; ++q) {
        const double p = std::round(ratio * q);
        if (p >= 1 && p <= 12 && std::fabs(ratio * q / p - 1) < 2e-3) round = static_cast<size_t>(p);
    }
    // Every second output frame stands differently: an odd number of them repeats only after two rounds.
    const bool half = settings_.spacing == Spacing::Half && round % 2 && !FilmFramesFit();
    if (half) round = round <= 6 ? 2 * round : 0;
    if (round != cadence_round_ || slot.discontinuity) {
        cadence_.clear();
        cadence_shown_.clear();
        cadence_round_ = round;
    }
    if (!round) {  // the shares in the last frames
        constexpr size_t kFrames = 120;
        cadence_ += kind;
        if (cadence_.size() > kFrames) cadence_.erase(0, 1);
        if (cadence_.size() == kFrames) cadence_shown_ = cadence_;
        return;
    }
    // A round begins on a film frame's time, if the output frames meet any.
    const bool on_film = slot.phase <= 1e-3 && !(half && slot.odd);
    if (on_film && !cadence_.empty() && !cadence_on_film_) cadence_.clear();
    if (cadence_.empty()) cadence_on_film_ = on_film;
    cadence_ += kind;
    if (cadence_.size() == round) {
        cadence_shown_ = cadence_;
        cadence_.clear();
    }
}

std::wstring FilmFIFilter::CadenceText() const {
    std::wstring text = L"\nCadence:\t";
    if (cadence_shown_.empty()) return text + L"measuring";
    if (cadence_round_) {
        for (const wchar_t c : cadence_shown_) (text += c) += L' ';
        return text;
    }
    wchar_t buf[64];
    const wchar_t* before = L"";
    for (const wchar_t c : {L'O', L'I', L'B'}) {
        const auto n = std::count(cadence_shown_.begin(), cadence_shown_.end(), c);
        if (!n) continue;
        swprintf_s(buf, L"%s%.0f %% %c", before, 100.0 * n / cadence_shown_.size(), c);
        text += buf;
        before = L", ";
    }
    return text;
}

int FilmFIFilter::FilmOffsetGraph(OverlayGraph* graph) const {
    // A whole round of holding and moving on fits in, but not at very small corrections.
    const double step = sched_.align_step(), drift = std::fabs(clock_correction_);
    int minutes = 1;
    if (step > 0)
        for (const int m : {2, 3, 5})
            if (1.2 * step > drift * minutes * 60 * 1e7) minutes = m;
    const double range = step > 0 ? step / 2 : 50'000;  // 5 ms where the film follows evenly and stays near 0
    const int64_t length = minutes * 60LL * 10'000'000, end = film_offsets_.back().time;
    const int64_t begin = (std::max)(film_offsets_.front().time, end - length);
    for (const FilmOffset& o : film_offsets_)
        if (o.time >= begin) graph->points.push_back({static_cast<double>(o.time - begin) / length, o.offset / range, o.moving});
    wchar_t buf[32];
    swprintf_s(buf, L"+%.1f ms", range / 1e4);
    graph->top = buf;
    swprintf_s(buf, L"\u2212%.1f ms", range / 1e4);
    graph->bottom = buf;
    return minutes;
}

void FilmFIFilter::DrawKind(Osd osd, const FrameTarget& dst, const OutputSlot& slot, const wchar_t* kind, uint64_t seq, double offset, bool with_next) {
    const bool source = offset < 0;
    std::wstring what = kind;
    if (const size_t colon = what.find(L':'); colon != std::wstring::npos) what[colon] = L',';
    wchar_t buf[128];
    if (source) swprintf_s(buf, L"Picture:\t%s\nFrame:\t%llu%s", what.c_str(), static_cast<unsigned long long>(seq), seq == shown_seq_ ? L" (repeated)" : L"");
    else swprintf_s(buf, L"Picture:\t%s\nFrame:\t%llu + %.2f", what.c_str(), static_cast<unsigned long long>(seq), offset);
    shown_seq_ = source ? seq : UINT64_MAX;
    const bool all = osd == Osd::All, converting = all && !sched_.pass_through();
    std::wstring text = all ? std::wstring(buf) + L"\n" + StrengthText() : StrengthText();
    if (converting) text += CadenceText() + RateText();
    if (settings_.keep_grain && converting) {
        switch (grain_) {
        case Interpolator::Grain::Unknown: text += L"\nGrain:\tmeasuring"; break;
        case Interpolator::Grain::Unused: text += L"\nGrain:\tnot separated"; break;
        case Interpolator::Grain::Little: text += L"\nGrain:\ttoo little"; break;
        case Interpolator::Grain::Fine: text += L"\nGrain:\tdetected"; break;
        case Interpolator::Grain::Coarse: text += L"\nGrain:\tdetected, coarse"; break;
        }
    }
    if (settings_.camera && converting) {
        if (camera_used_ >= 0.01) swprintf_s(buf, L"\nCamera:\tactive, %.0f %% of the picture", camera_used_ * 100);
        else swprintf_s(buf, L"\nCamera:\tnot active");
        text += buf;
    }
    OverlayGraph graph;
    if (converting) {
        if (refresh_forced_ || !clock_sync_) {
            text += L"\n\nClock:\tsync off";
        } else if (clock_phase_ < 0 && clock_correction_ == 0) {
            text += L"\n\nClock:\tmeasuring";
        } else {
            if (clock_phase_ < 0) swprintf_s(buf, L"\n\nClock:\t%+.4f %%, measuring", clock_correction_ * 100);
            else swprintf_s(buf, L"\n\nClock:\t%+.4f %%, phase %.2f", clock_correction_ * 100, clock_phase_);
            text += buf;
            swprintf_s(buf, L"\nA/V sync:\t%d min", FilmOffsetGraph(&graph));
            text += buf;
            graph.line = 1 + static_cast<int>(std::count(text.begin(), text.end(), L'\n'));
        }
        text += LoadText();
    }
    // Measured to about a network pixel: smaller changes do not move the text.
    if (const double bars = sched_.pass_through() ? 0 : interp_.SideBars(); bars == 0 || std::fabs(bars - side_bars_) > 0.004) side_bars_ = bars;
    const OverlayLayer* layer = kind_overlay_.Render(out_fmt_, transfer_, text, graph.points.empty() ? nullptr : &graph, side_bars_);
    if (!layer) return;
    if (!dst.texture) KindOverlay::Blend(dst.data, out_fmt_, *layer);
    else if (with_next) dst.writer->SetLayer(layer);
    else dst.writer->DrawLayer(*layer, dst.texture);
}

void FilmFIFilter::Deliver(const OutputSlot& slot, const SourceFrame& src) {
    const bool pass = sched_.pass_through();
    // Pass-through keeps the source frame's own times and flags unchanged.
    FrameTarget dst;
    FrameSource picture;
    if (!Picture(src, &picture)) {
        delivery_hr_ = E_FAIL;
        return;
    }
    IMediaSample* out = NewOutput(slot, src.seq, pass ? src.start : slot.start, pass ? src.stop : slot.stop, &dst);
    if (!out) return;
    const double t0 = NowMs();
    // Nothing to draw into the picture: straight from the decoder's buffer or texture to the texture.
    const bool overlay = !pass && OverlayDue();
    const Osd osd = OsdNow();
    TrackFilmOffset(slot);
    const bool direct = dst.texture && !overlay && src.fmt.subtype == out_fmt_.subtype && src.fmt.width == out_fmt_.width &&
                        src.fmt.height == out_fmt_.height;
    try {
        bool copied = false;
        if (direct && picture.texture && reader_.direct()) {
            try {
                // Tests: FILMFI_TEST_FAIL_COPY=n makes the n-th copy fail.
                static int copies = 0;
                wchar_t buf[32];
                if (GetEnvironmentVariableW(L"FILMFI_TEST_FAIL_COPY", buf, 32) && ++copies == _wtol(buf))
                    throw TextureError("test failure (FILMFI_TEST_FAIL_COPY)");
                reader_.CopyTo(picture.texture.Get(), picture.slice, dst.texture);
                copied = true;
            } catch (const TextureError& e) {
                Log("%s; the decoder's frames go to the output textures through memory from here on", e.what());
                reader_.DisableDirect();
            }
        }
        if (!copied) {
            const uint8_t* data = picture.texture ? reader_.ReadBack(picture.texture.Get(), picture.slice) : picture.data;
            if (!direct) CopyFrame(data, src.fmt, dst.data, out_fmt_);
            if (overlay) DrawOverlay(dst.data);
            if (dst.texture) dst.writer->Upload(direct ? data : dst.data, direct ? src.fmt.stride : dst.stride, dst.texture);
        }
        if (osd != Osd::None) DrawKind(osd, dst, slot, pass ? L"Original: not converted" : L"Original: not interpolating", src.seq, -1.0);
    } catch (const TextureError& e) {
        Log("%s", e.what());
        out->Release();
        delivery_hr_ = E_FAIL;
        return;
    }
    t_copy_.Add(NowMs() - t0);
    CopySideData(src.sample, out);
    if (pass) {
        // LAV leaves the flag out on samples with textures; every decoded frame is a complete picture.
        out->SetSyncPoint(picture.texture || src.sample->IsSyncPoint() == S_OK ? TRUE : FALSE);
        out->SetDiscontinuity(src.sample->IsDiscontinuity() == S_OK ? TRUE : FALSE);
    } else {
        out->SetSyncPoint(TRUE);  // every output frame is a complete picture
        out->SetDiscontinuity(slot.discontinuity ? TRUE : FALSE);
    }
    out->SetPreroll(src.sample->IsPreroll() == S_OK ? TRUE : FALSE);
    if (!pass) TrackCadence(slot, L'O');
    SendOutput(out);
}

bool FilmFIFilter::DeliverHeld(const OutputSlot& slot, const HeldFrame& src, const wchar_t* kind, int64_t pair, double interp_t,
                               bool blend, double ta, double tb) {
    FrameTarget dst;
    IMediaSample* out = NewOutput(slot, src.seq, slot.start, slot.stop, &dst);
    if (!out) return false;
    const double t0 = NowMs();
    bool ok = false;
    wchar_t shown = L'O';  // for TrackCadence
    const Osd osd = OsdNow();
    TrackFilmOffset(slot);
    // A new picture is named by the pair's earlier frame; src is the nearer one.
    const auto name = [&](bool source, bool before) {
        if (osd == Osd::None || before != (dst.texture != nullptr)) return;
        const bool later = !source && interp_t >= 0.5 && interp_t <= 1.0;
        if (!source) {
            // Only where the picture is moved between its two frames: not in plain blends and not past the pair.
            const bool moved = blend ? ta > 0.0 || tb < 1.0 : interp_t < 1.0;
            grain_ = moved ? interp_.GrainUse(pair) : Interpolator::Grain::Unused;
            camera_used_ = moved ? interp_.CameraUse(pair) : 0;
        }
        DrawKind(osd, dst, slot, source && interp_t >= 0 ? L"Original: rendering failed" : kind, later ? src.seq - 1 : src.seq,
                 source ? -1.0 : interp_t > 1.0 ? interp_t - 1.0 : interp_t, before);
    };
    if (interp_t >= 0) name(false, true);
    // The output buffer must hold the core's frame: same height, rows at least as long, same bit
    // depth. Before, only the height was compared; after a format change the renderer refused
    // (other width or NV12 <-> P010 at the same height) the core wrote past the buffer's rows
    // (review 21 Dec 2026).
    const StreamFormat& cf = interp_.format();
    const int bpp = cf.nv12 ? 1 : 2;
    const bool fits = OutputFits(cf.width, cf.height, bpp);
    if (fits && blend) {
        const Curve curve = transfer_ == Transfer::PQ ? Curve::PQ : transfer_ == Transfer::HLG ? Curve::HLG : Curve::Gamma;
        ok = interp_.RenderBlend(pair, interp_t, curve, dst, ta, tb);
        if (ok) {
            ++blended_;
            shown = L'B';
            t_render_.Add(NowMs() - t0);
            name(false, false);
        }
    }
    if (ok) {
    } else if (fits && !blend && interp_t >= 0 && interp_.Render(pair, interp_t, dst, motion_pair_)) {
        ++interpolated_;
        shown = L'I';
        t_render_.Add(NowMs() - t0);
        ok = true;
        name(false, false);
    } else if (fits) {
        name(true, true);
        if (interp_.RenderSource(src.seq, dst)) {
            t_source_.Add(NowMs() - t0);
            ok = true;
            name(true, false);
        }
    }
    if (!ok) {
        // The picture is gone (core failed): no output frame, the renderer keeps the last one.
        if (dst.texture) dst.writer->SetLayer(nullptr);
        out->Release();
        return false;
    }
    ApplySideData(src.side, out);
    out->SetSyncPoint(TRUE);
    out->SetDiscontinuity(slot.discontinuity ? TRUE : FALSE);
    out->SetPreroll(src.preroll ? TRUE : FALSE);
    if (!sched_.pass_through()) TrackCadence(slot, shown);
    SendOutput(out);
    return true;
}

}  // namespace filmfi
