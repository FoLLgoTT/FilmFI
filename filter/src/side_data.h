// Media samples that carry LAV-style side data (IMediaSideData), and an allocator that hands them out.
//
// LAV Video attaches HDR10 mastering data, content light levels, HDR10+ and Dolby Vision
// metadata to every output sample through IMediaSideData, provided the sample implements it.
// The default DirectShow memory allocator's samples do not, so the filter's input pin offers
// this allocator instead. On the output side the samples come from the renderer's allocator
// (madVR's samples implement IMediaSideData), and the filter copies the entries across.
#pragma once

#include <streams.h>

#include <map>
#include <set>
#include <vector>

#include "media_side_data.h"

namespace filmfi {

class SideDataSample : public CMediaSample, public IMediaSideData {
public:
    SideDataSample(CBaseAllocator* allocator, HRESULT* hr, BYTE* buffer, LONG size);
    ~SideDataSample() override;

    // IUnknown: CMediaSample keeps the reference count and returns the sample to the
    // allocator when it drops to zero.
    STDMETHODIMP QueryInterface(REFIID riid, void** ppv) override;
    STDMETHODIMP_(ULONG) AddRef() override { return CMediaSample::AddRef(); }
    STDMETHODIMP_(ULONG) Release() override { return CMediaSample::Release(); }

    // IMediaSideData
    STDMETHODIMP SetSideData(GUID type, const BYTE* data, size_t size) override;
    STDMETHODIMP GetSideData(GUID type, const BYTE** data, size_t* size) override;

    void ClearSideData();
    // Page-locks the buffer at the first call, for faster copies to the GPU.
    void Pin();

private:
    struct GuidLess {
        bool operator()(const GUID& a, const GUID& b) const { return memcmp(&a, &b, sizeof(GUID)) < 0; }
    };
    CCritSec lock_;
    std::map<GUID, std::vector<BYTE>, GuidLess> entries_;
    bool pin_tried_ = false, pinned_ = false;
};

class SideDataAllocator : public CBaseAllocator {
public:
    explicit SideDataAllocator(HRESULT* hr);
    ~SideDataAllocator() override;

    // Clears side data left over from the previous use of the sample.
    STDMETHODIMP GetBuffer(IMediaSample** sample, REFERENCE_TIME* start, REFERENCE_TIME* end,
                           DWORD flags) override;

    // A new buffer size (frame size change mid-stream) is accepted even while samples are still
    // held by the filter (queue, look-ahead): those are retired and freed when they come back.
    // The current size is accepted at any time.
    STDMETHODIMP SetProperties(ALLOCATOR_PROPERTIES* request, ALLOCATOR_PROPERTIES* actual) override;
    STDMETHODIMP ReleaseBuffer(IMediaSample* sample) override;

protected:
    HRESULT Alloc() override;
    void Free() override {}  // memory is kept until the properties change or the allocator dies

private:
    void ReallyFree();  // frees the samples on the free list
    void Delete(CMediaSample* s);
    std::map<CMediaSample*, BYTE*> mem_;  // every sample and its memory
    std::set<CMediaSample*> retired_;     // old-size samples still outstanding
};

// SideDataSample::Pin if the sample is one of ours; nothing for samples of other allocators.
void PinSample(IMediaSample* sample);

// All side data types defined by LAV; copied from input to output samples.
void CopySideData(IMediaSample* from, IMediaSample* to);

// A copy of a sample's side data, for frames whose sample is released before output.
struct SideDataSnapshot {
    std::vector<std::pair<GUID, std::vector<BYTE>>> entries;
};
SideDataSnapshot TakeSideData(IMediaSample* from);
void ApplySideData(const SideDataSnapshot& s, IMediaSample* to);

}  // namespace filmfi
