// User settings of the filter, stored in the registry under HKCU\Software\FilmFI.
// Environment variables override the stored values (tests, diagnostics):
//   FILMFI_MODE (off/1-5/custom), FILMFI_CUSTOM (strength 0.05-1), FILMFI_NETWORK_RES, FILMFI_MAX_FPS, FILMFI_LOG (log file path),
//   FILMFI_LOG_PAIRS, FILMFI_CAMERA (0/1), FILMFI_ADAPTIVE_RES (0/1), FILMFI_DOUBLE_FHD (0/1),
//   FILMFI_FAST_BLEND (0/1), FILMFI_SHOW_KIND (0/1), FILMFI_TINT_CUTS (0/1),
//   FILMFI_NATIVE_INPUT (0/1), FILMFI_NATIVE_OUTPUT (0/1), FILMFI_CLOCK_SYNC (0/1).
// The motion network is always IFRNet-L.
// The filter reads the settings at every playback start, seek and new segment; the property page
// writes them.
#pragma once

#include <string>

#include "policy.h"     // Mode

namespace filmfi {

// Choices of the maximum output rate (since 21 Dec 2026; before 60, 50, 48). With 60 a 24 fps
// source gets at least 48 fps at every refresh rate from 48 Hz up.
constexpr double kMaxFpsChoices[] = {60.0, 120.0, 144.0};
constexpr int kMaxFpsCount = 3;

struct Settings {
    Mode mode = Mode::Level3;
    double network_res = 0.25; // network size relative to UHD, or to FHD for FHD and smaller: 0.5, 0.375, 0.25 or 0.1875
    bool double_fhd = true;    // twice network_res for FHD and smaller: the same network as UHD
    bool adaptive_res = true;  // very fast motion at kFastNetworkRes (fewer smears), see ResolutionSwitch
    double max_fps = 60.0;     // cap of the output rate: kMaxFpsChoices (the refresh rate divided by the smallest
                               // integer that keeps it at or below the cap, see CapRate)
    bool camera = true;        // camera-motion fit: steady slow pans at reduced network resolution
    bool fast_blend = true;    // scenes that move very fast: film frames, evenly blended, instead of interpolation
    bool show_kind = false;    // debugging: name what each output frame shows, in the picture at the top right
    bool tint_cuts = false;    // debugging: the last film frame before every detected cut in red
    bool native_input = true;  // decoded frames as D3D11 textures, if the decoder has them (read at the connection)
    bool native_output = true; // finished frames as D3D11 textures, if the renderer takes them (read at the connection)
    bool clock_sync = true;    // output frames at the display's measured rate instead of the nominal one (clock_sync.h)
    double custom = 0.6;       // Custom: fixed strength, kCustomMin..kCustomMax
    bool log = false;          // write %LOCALAPPDATA%\FilmFI\filmfi.log
    bool log_pairs = false;    // with log: statistics and decision of every pair

    // Registry values, then environment overrides.
    static Settings Load();
    // Registry values only (what the property page edits).
    static Settings LoadStored();
    bool Save() const;

    // Log file: FILMFI_LOG if set, else the default file if `log`, else empty (no log).
    std::wstring LogPath() const;
    // Folder of the default log file (%LOCALAPPDATA%\FilmFI).
    static std::wstring DataDir();
};

// Order of the dialog's list. 0.375 and 0.5 need a strong GPU at 4K. 0.125 is only the fast level of the
// adaptive resolution (21 Dec 2026: no longer a setting of its own; a stored 0.125 becomes 0.1875).
constexpr double kNetworkResolutions[] = {0.5, 0.375, 0.25, 0.1875};
constexpr int kNetworkResolutionCount = 4;
// Network resolution for very fast motion (adaptive_res): relative to UHD width for every
// format, i.e. 480 pixels wide. Only used if the set network is larger.
constexpr double kFastNetworkRes = 0.125;

}  // namespace filmfi
