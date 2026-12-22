#include <initguid.h>  // defines the side data GUIDs from media_side_data.h in this translation unit

#include "side_data.h"

#include "filmfi_filter.h"  // Log

#include <malloc.h>

namespace filmfi {

// ---------------------------------------------------------------------------------------------
// SideDataSample

SideDataSample::SideDataSample(CBaseAllocator* allocator, HRESULT* hr, BYTE* buffer, LONG size)
    : CMediaSample(NAME("FilmFI side data sample"), allocator, hr, buffer, size) {}

STDMETHODIMP SideDataSample::QueryInterface(REFIID riid, void** ppv) {
    if (!ppv) return E_POINTER;
    if (riid == __uuidof(IMediaSideData)) {
        *ppv = static_cast<IMediaSideData*>(this);
        AddRef();
        return S_OK;
    }
    return CMediaSample::QueryInterface(riid, ppv);
}

STDMETHODIMP SideDataSample::SetSideData(GUID type, const BYTE* data, size_t size) {
    if (!data && size) return E_POINTER;
    CAutoLock lock(&lock_);
    entries_[type].assign(data, data + size);
    return S_OK;
}

STDMETHODIMP SideDataSample::GetSideData(GUID type, const BYTE** data, size_t* size) {
    if (!data || !size) return E_POINTER;
    CAutoLock lock(&lock_);
    auto it = entries_.find(type);
    if (it == entries_.end()) {
        *data = nullptr;
        *size = 0;
        return E_FAIL;
    }
    *data = it->second.data();
    *size = it->second.size();
    return S_OK;
}

void SideDataSample::ClearSideData() {
    CAutoLock lock(&lock_);
    entries_.clear();
}

// ---------------------------------------------------------------------------------------------
// SideDataAllocator

SideDataAllocator::SideDataAllocator(HRESULT* hr)
    : CBaseAllocator(NAME("FilmFI side data allocator"), nullptr, hr) {}

SideDataAllocator::~SideDataAllocator() {
    Decommit();
    ReallyFree();
}

STDMETHODIMP SideDataAllocator::SetProperties(ALLOCATOR_PROPERTIES* request, ALLOCATOR_PROPERTIES* actual) {
    if (!request || !actual) return E_POINTER;
    ALLOCATOR_PROPERTIES p = *request;
    if (p.cbAlign < 1) p.cbAlign = 1;
    bool release = false;
    {
        CAutoLock lock(this);
        if (m_bCommitted) return VFW_E_ALREADY_COMMITTED;
        const long outstanding = m_lAllocated - m_lFree.GetCount();
        const bool same = p.cbBuffer == m_lSize && p.cBuffers == m_lCount && p.cbPrefix == m_lPrefix;
        if (outstanding > 0 && same) {
            // Nothing to change, and the base class would refuse (VFW_E_BUFFERS_OUTSTANDING). LAV asks
            // for the size it already has when a frame size returns; after a refusal it drops every
            // further frame, up to the end of the stream.
            actual->cbBuffer = m_lSize;
            actual->cBuffers = m_lCount;
            actual->cbAlign = m_lAlignment;
            actual->cbPrefix = m_lPrefix;
            return S_OK;
        }
        if (outstanding > 0) {
            ReallyFree();  // the free ones now
            for (auto& e : mem_) retired_.insert(e.first);
            m_lAllocated = 0;
            // Decommit() left a decommit in progress (buffers outstanding); it is complete now,
            // so the next Commit() allocates the new buffers. Releases the reference of Commit().
            if (m_bDecommitInProgress) {
                m_bDecommitInProgress = FALSE;
                release = true;
            }
            Log("input buffers %ld -> %ld bytes, %ld old buffers still in use", m_lSize, p.cbBuffer, outstanding);
        }
    }
    if (release) Release();
    return CBaseAllocator::SetProperties(&p, actual);
}

HRESULT SideDataAllocator::Alloc() {
    CAutoLock lock(this);
    HRESULT hr = CBaseAllocator::Alloc();
    if (FAILED(hr)) return hr;
    if (hr == S_FALSE) return S_OK;  // properties unchanged, buffers still valid

    ReallyFree();
    if (m_lSize <= 0 || m_lCount <= 0 || m_lPrefix < 0) return E_OUTOFMEMORY;

    // Buffers start on 64-byte boundaries regardless of the requested alignment (useful for SIMD and pinned copies).
    const size_t align = m_lAlignment > 64 ? static_cast<size_t>(m_lAlignment) : 64;
    for (; m_lAllocated < m_lCount; m_lAllocated++) {
        BYTE* mem = static_cast<BYTE*>(_aligned_malloc(static_cast<size_t>(m_lSize) + m_lPrefix + align, align));
        if (!mem) return E_OUTOFMEMORY;
        HRESULT shr = S_OK;
        auto* sample = new SideDataSample(this, &shr, mem + m_lPrefix, m_lSize);
        if (FAILED(shr)) {
            delete sample;
            _aligned_free(mem);
            return shr;
        }
        mem_[sample] = mem;
        m_lFree.Add(sample);
    }
    m_bChanged = FALSE;
    return S_OK;
}

void SideDataAllocator::Delete(CMediaSample* s) {
    auto it = mem_.find(s);
    BYTE* mem = it != mem_.end() ? it->second : nullptr;
    if (it != mem_.end()) mem_.erase(it);
    delete s;
    if (mem) _aligned_free(mem);
}

void SideDataAllocator::ReallyFree() {
    while (CMediaSample* s = m_lFree.RemoveHead()) Delete(s);
    m_lAllocated = 0;
}

STDMETHODIMP SideDataAllocator::ReleaseBuffer(IMediaSample* sample) {
    bool retired = false;
    {
        CAutoLock lock(this);
        auto* s = static_cast<CMediaSample*>(sample);
        auto it = retired_.find(s);
        if (it != retired_.end()) {
            retired_.erase(it);
            Delete(s);
            retired = true;
        }
    }
    // The base class may release the last reference and delete the allocator: no lock held here.
    if (!retired) return CBaseAllocator::ReleaseBuffer(sample);
    // (samples hold no reference on the allocator; only Commit() does)
    return S_OK;
}

STDMETHODIMP SideDataAllocator::GetBuffer(IMediaSample** sample, REFERENCE_TIME* start, REFERENCE_TIME* end,
                                          DWORD flags) {
    HRESULT hr = CBaseAllocator::GetBuffer(sample, start, end, flags);
    if (SUCCEEDED(hr) && *sample) static_cast<SideDataSample*>(static_cast<CMediaSample*>(*sample))->ClearSideData();
    return hr;
}

// ---------------------------------------------------------------------------------------------

#pragma warning(push)
#pragma warning(disable : 4996)  // deprecated GUIDs are still forwarded for older renderers
static const GUID* const kSideDataTypes[] = {
    &IID_MediaSideDataHDR,          &IID_MediaSideDataHDRContentLightLevel,
    &IID_MediaSideDataHDR10Plus,    &IID_MediaSideDataHDR10PlusOld,
    &IID_MediaSideDataDOVIRPU,      &IID_MediaSideDataDOVIMetadata,
    &IID_MediaSideDataDOVIMetadataV2, &IID_MediaSideData3DOffset,
    &IID_MediaSideDataEIA608CC,     &IID_MediaSideDataControlFlags,
};
#pragma warning(pop)

void CopySideData(IMediaSample* from, IMediaSample* to) {
    IMediaSideData* src = nullptr;
    IMediaSideData* dst = nullptr;
    if (SUCCEEDED(from->QueryInterface(__uuidof(IMediaSideData), reinterpret_cast<void**>(&src))) &&
        SUCCEEDED(to->QueryInterface(__uuidof(IMediaSideData), reinterpret_cast<void**>(&dst)))) {
        for (const GUID* type : kSideDataTypes) {
            const BYTE* data = nullptr;
            size_t size = 0;
            if (SUCCEEDED(src->GetSideData(*type, &data, &size)) && data && size) dst->SetSideData(*type, data, size);
        }
    }
    if (src) src->Release();
    if (dst) dst->Release();
}

SideDataSnapshot TakeSideData(IMediaSample* from) {
    SideDataSnapshot s;
    IMediaSideData* src = nullptr;
    if (SUCCEEDED(from->QueryInterface(__uuidof(IMediaSideData), reinterpret_cast<void**>(&src)))) {
        for (const GUID* type : kSideDataTypes) {
            const BYTE* data = nullptr;
            size_t size = 0;
            if (SUCCEEDED(src->GetSideData(*type, &data, &size)) && data && size)
                s.entries.emplace_back(*type, std::vector<BYTE>(data, data + size));
        }
        src->Release();
    }
    return s;
}

void ApplySideData(const SideDataSnapshot& s, IMediaSample* to) {
    if (s.entries.empty()) return;
    IMediaSideData* dst = nullptr;
    if (SUCCEEDED(to->QueryInterface(__uuidof(IMediaSideData), reinterpret_cast<void**>(&dst)))) {
        for (const auto& [type, data] : s.entries) dst->SetSideData(type, data.data(), data.size());
        dst->Release();
    }
}

}  // namespace filmfi
