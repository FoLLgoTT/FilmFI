// Side data attached to DirectShow media samples (HDR metadata, Dolby Vision RPU, closed captions).
//
// Decoders such as LAV Video attach this data to their output samples, and renderers such as
// madVR read it, through a COM interface with two methods that the sample object implements. This
// file declares that interface and the type GUIDs by their binary values only, so the filter can
// pass the data on from the decoder's samples to its own. FilmFI never interprets the data
// itself; the struct layouts below are only used by the graph test to print the HDR values.
#pragma once

#include <guiddef.h>
#include <unknwn.h>

#include <cstddef>

// Sample interface: one block of bytes per type GUID; GetSideData returns a pointer that stays
// valid while the sample exists.
struct __declspec(uuid("F940AE7F-48EB-4377-806C-8FC48CAB2292")) IMediaSideData : public IUnknown {
    virtual HRESULT STDMETHODCALLTYPE SetSideData(GUID type, const BYTE* data, size_t size) = 0;
    virtual HRESULT STDMETHODCALLTYPE GetSideData(GUID type, const BYTE** data, size_t* size) = 0;
};

// Type GUIDs FilmFI forwards.
DEFINE_GUID(IID_MediaSideDataHDR, 0x53820dbc, 0xa7b8, 0x49c4, 0xb1, 0x7b, 0xe5, 0x11, 0x59, 0x1a, 0x79, 0x0c);
DEFINE_GUID(IID_MediaSideDataHDRContentLightLevel, 0xed6ae576, 0x7cbe, 0x41a6, 0x9d, 0xc3, 0x07, 0xc3, 0x5d, 0xc1,
            0x3e, 0xf9);
DEFINE_GUID(IID_MediaSideDataHDR10Plus, 0x6ff47d98, 0x3ef9, 0x4335, 0xa6, 0x5e, 0xe7, 0x18, 0x80, 0xc1, 0x5b, 0xd9);
DEFINE_GUID(IID_MediaSideDataHDR10PlusOld, 0x183ed511, 0x8910, 0x4262, 0x88, 0xf6, 0x49, 0x46, 0xbc, 0x79, 0x9c, 0x84);
DEFINE_GUID(IID_MediaSideDataDOVIRPU, 0xbae40e6c, 0x5b93, 0x4170, 0x90, 0xcc, 0x5d, 0x5f, 0x02, 0xa2, 0x96, 0x38);
DEFINE_GUID(IID_MediaSideDataDOVIMetadata, 0x277ee779, 0x13f4, 0x434e, 0xbd, 0xec, 0x3d, 0x6f, 0x8c, 0x0e, 0x15, 0xd2);
DEFINE_GUID(IID_MediaSideDataDOVIMetadataV2, 0xf1949f1c, 0x7474, 0x4f0f, 0xb1, 0x10, 0xfb, 0x73, 0x4c, 0x08, 0x85,
            0x1d);
DEFINE_GUID(IID_MediaSideData3DOffset, 0xf169b76c, 0x75a3, 0x49e6, 0xa2, 0x3a, 0x14, 0x98, 0x3e, 0xbf, 0x43, 0x70);
DEFINE_GUID(IID_MediaSideDataEIA608CC, 0x40fefd7f, 0x85dd, 0x4335, 0xa8, 0x04, 0x8a, 0x33, 0xb0, 0xbf, 0x7b, 0x81);
DEFINE_GUID(IID_MediaSideDataControlFlags, 0xb5411ce3, 0x3b21, 0x4fd6, 0x80, 0xa8, 0xce, 0x68, 0x29, 0x69, 0xf7,
            0x95);

// Layouts of the two static HDR10 blocks (SMPTE ST 2086 mastering display, CTA-861.3 light levels),
// packed. Primaries in the order green, blue, red.
#pragma pack(push, 1)
struct SideDataMasteringDisplay {
    double primary_x[3];
    double primary_y[3];
    double white_x;
    double white_y;
    double max_luminance;  // cd/m2
    double min_luminance;  // cd/m2
};
struct SideDataLightLevel {
    unsigned int max_cll;   // cd/m2
    unsigned int max_fall;  // cd/m2
};
#pragma pack(pop)
