// User settings of the filter, stored in the registry under HKCU\Software\FilmFI.
// Environment variables override the stored values (tests, diagnostics):
//   FILMFI_MODE (off/1-5/custom), FILMFI_CUSTOM (strength 0.05-1), FILMFI_NETWORK_RES, FILMFI_MAX_FPS, FILMFI_LOG (log file path),
//   FILMFI_LOG_PAIRS, FILMFI_CAMERA (0/1), FILMFI_ADAPTIVE_RES (0/1), FILMFI_DOUBLE_FHD (0/1),
//   FILMFI_FAST_BLEND (0/1), FILMFI_SHOW_KIND (0/1), FILMFI_TINT_CUTS (0/1),
//   FILMFI_NATIVE_INPUT (0/1), FILMFI_NATIVE_OUTPUT (0/1), FILMFI_CLOCK_SYNC (0/1),
//   FILMFI_SOFT_EDGES (0/1), FILMFI_KEEP_GRAIN (0/1), FILMFI_BLEND_MOTION (0-1), FILMFI_BLEND_SHARE (0-1, for every ratio of the rates),
//   FILMFI_SPACING (base rate: 1 film rate, 2 half output rate).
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

constexpr double kBlendMotionMax = 1.0;

struct Settings {
    Mode mode = Mode::Level5;
    Spacing spacing = Spacing::Swing;  // where the intermediate frames stand at ratios like 24 -> 60, below full strength
    double network_res = 0.25; // network size relative to UHD, or to FHD for FHD and smaller: kNetworkResolutions
    bool double_fhd = true;    // twice network_res for FHD and smaller: the same network as UHD
    bool adaptive_res = false; // very fast motion at kFastNetworkRes: fewer smears, but parts of objects flicker; see ResolutionSwitch
    bool soft_edges = true;    // edges between two motions are softened on fast motion (ResolutionSwitch; also
                               // without adaptive_res)
    bool keep_grain = true;    // film grain stays in place in intermediate frames instead of moving along (FilmCore::SetGrain)
    double max_fps = 60.0;     // cap of the output rate: kMaxFpsChoices (the refresh rate divided by the smallest
                               // integer that keeps it at or below the cap, see CapRate)
    bool camera = true;        // camera-motion fit: steady slow pans at reduced network resolution
    bool fast_blend = true;    // scenes that move very fast: film frames, evenly blended, instead of interpolation
    double blend_motion = 1.0; // with fast_blend: these film frames move at this share of the strength,
                               // 0 (stand still)..kBlendMotionMax (as far as in other scenes)
    RatioShares blend_shares;  // with fast_blend: share of the output frames that are made, the others are
                               // untouched film frames; one for each ratio of the rates, rounded to its levels (PickShare)
    double blend_share_all = 0;  // tests (FILMFI_BLEND_SHARE): for every ratio, 0: blend_shares
    double BlendShare(double step) const { return blend_share_all > 0 ? blend_share_all : blend_shares.Get(step); }
    bool show_kind = false;    // debugging: name what each output frame shows, in the picture at the right
    bool tint_events = false;  // debugging: cuts, abrupt changes and unclear motion coloured, very fast scenes with a border
    bool native_input = true;  // decoded frames as D3D11 textures, if the decoder has them (read at the connection)
    bool native_output = true; // finished frames as D3D11 textures, if the renderer takes them (read at the connection)
    bool clock_sync = true;    // output frames at the display's measured rate instead of the nominal one (clock_sync.h)
    double custom = 1.0;       // Custom: fixed strength, kCustomMin..kCustomMax
    bool log = false;          // write %LOCALAPPDATA%\FilmFI\filmfi.log
    bool log_pairs = false;    // with log: statistics and decision of every pair

    // Registry values, then environment overrides.
    static Settings Load();
    // Registry values only (what the property page edits).
    static Settings LoadStored();
    bool Save() const;
    // Only mode and custom, for the keys in the player. Not while environment variables set them (tests).
    bool SaveStrength() const;

    // Log file: FILMFI_LOG if set, else the default file if `log`, else empty (no log).
    std::wstring LogPath() const;
    // Folder of the default log file (%LOCALAPPDATA%\FilmFI).
    static std::wstring DataDir();
};

// Order of the dialog's list. Above 0.25 a stronger GPU is needed at 4K. 0.125 is only the fast level of the
// adaptive resolution (21 Dec 2026: no longer a setting of its own; a stored 0.125 becomes 0.1875).
constexpr double kNetworkResolutions[] = {0.5, 0.4375, 0.375, 0.3125, 0.28125, 0.25, 0.21875, 0.1875};
constexpr int kNetworkResolutionCount = 8;
// Network resolution for very fast motion (adaptive_res): relative to UHD width for every
// format, i.e. 480 pixels wide. Only used if the set network is larger.
constexpr double kFastNetworkRes = 0.125;

}  // namespace filmfi
