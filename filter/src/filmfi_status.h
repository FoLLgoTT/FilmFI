// Status interface of the filter, used by the property page (and available to other tools).
#pragma once

#include <unknwn.h>

namespace filmfi {

// {BC56C800-55EC-470A-9C24-9D52E15ACB4F}
DEFINE_GUID(IID_IFilmFIStatus, 0xbc56c800, 0x55ec, 0x470a, 0x9c, 0x24, 0x9d, 0x52, 0xe1, 0x5a, 0xcb, 0x4f);
// {E2A60431-ABC9-4CA2-8C91-94F8FBC56815}
DEFINE_GUID(CLSID_FilmFIPropertyPage, 0xe2a60431, 0xabc9, 0x4ca2, 0x8c, 0x91, 0x94, 0xf8, 0xfb, 0xc5, 0x68, 0x15);

struct FilmFIStatus {
    int streaming = 0;       // 1 while the filter is running or paused with a stream
    int converting = 0;      // 1 if the output rate is converted, 0 pass-through
    int engine = 0;          // 0 idle, 1 loading/building, 2 ready, 3 failed
    int mode = 0;            // Mode (0 off, 1-5 levels, 6 custom) in use
    double strength = 0;     // of this mode, 0..1
    double network_res = 0;
    double film_fps = 0;     // source rate measured from the frame times, or the header's; 0: no frame yet
    double source_fps = 0, output_fps = 0, display_hz = 0;
    int width = 0, height = 0, net_width = 0, net_height = 0;
    unsigned long long delivered = 0, interpolated = 0, held_back = 0;
    double ms_film = -1;     // time for one film frame with all its output frames, mean of about a second; -1: not measured
    wchar_t message[256] = {};                          // last error, or empty
    double build_progress = -1;                         // engine build running: 0..1, else -1
    double fast_res = 0;                                // network resolution for very fast motion, 0: off
    unsigned long long pairs = 0, fast_pairs = 0;       // analysed pairs, of these at fast_res
    unsigned long long blended = 0;                     // output frames blended from two film frames
    int native_output = 0;                              // 1: D3D11 textures to the renderer, 0: memory
    int native_input = 0;                               // 1: D3D11 textures from the decoder, 0: memory
};

DECLARE_INTERFACE_(IFilmFIStatus, IUnknown) {
    STDMETHOD(GetStatus)(FilmFIStatus* status) PURE;
    // Applies the stored settings now: while playing, the graph seeks to the current position,
    // which flushes the filter; it reads the settings again when the stream restarts.
    STDMETHOD(ApplySettings)() PURE;
};

}  // namespace filmfi
