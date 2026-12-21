// Output frame rate from the Windows display refresh rate.
#pragma once

#include <windows.h>

#include <cstdint>
#include <string>

namespace filmfi {

struct Rational {
    uint32_t num = 0;
    uint32_t den = 1;
    double value() const { return den ? static_cast<double>(num) / den : 0.0; }
    bool valid() const { return num > 0 && den > 0; }
    // Lowest terms: drivers report rates like 148500000/2475000 (= 60/1); 21 Dec 2026.
    Rational reduced() const {
        uint32_t a = num, b = den;
        while (b) { const uint32_t r = a % b; a = b; b = r; }
        return a > 1 ? Rational{num / a, den / a} : *this;
    }
};

// Exact refresh rate of the display showing the given monitor (e.g. 60000/1001), via
// QueryDisplayConfig. Returns an invalid Rational if it cannot be determined.
Rational QueryRefreshRate(HMONITOR monitor);

// Largest integer divisor of the refresh rate that does not exceed max_fps, so every output
// frame is shown for the same number of refreshes (120 Hz -> 60, 144 Hz -> 48 with max 60).
Rational CapRate(Rational refresh, double max_fps);

// Parses "60000/1001", "59.94" or "60"; returns an invalid Rational on error.
Rational ParseRate(const std::wstring& text);

}  // namespace filmfi
