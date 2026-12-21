#include "display_rate.h"

#include <cmath>
#include <cwchar>
#include <vector>

namespace filmfi {

Rational QueryRefreshRate(HMONITOR monitor) {
    MONITORINFOEXW mi{};
    mi.cbSize = sizeof(mi);
    if (!monitor || !GetMonitorInfoW(monitor, &mi)) return {};

    UINT32 num_paths = 0, num_modes = 0;
    std::vector<DISPLAYCONFIG_PATH_INFO> paths;
    std::vector<DISPLAYCONFIG_MODE_INFO> modes;
    LONG rc;
    do {
        if (GetDisplayConfigBufferSizes(QDC_ONLY_ACTIVE_PATHS, &num_paths, &num_modes) != ERROR_SUCCESS) return {};
        paths.resize(num_paths);
        modes.resize(num_modes);
        rc = QueryDisplayConfig(QDC_ONLY_ACTIVE_PATHS, &num_paths, paths.data(), &num_modes, modes.data(), nullptr);
    } while (rc == ERROR_INSUFFICIENT_BUFFER);
    if (rc != ERROR_SUCCESS) return {};
    paths.resize(num_paths);

    for (const auto& path : paths) {
        DISPLAYCONFIG_SOURCE_DEVICE_NAME source{};
        source.header.type = DISPLAYCONFIG_DEVICE_INFO_GET_SOURCE_NAME;
        source.header.size = sizeof(source);
        source.header.adapterId = path.sourceInfo.adapterId;
        source.header.id = path.sourceInfo.id;
        if (DisplayConfigGetDeviceInfo(&source.header) != ERROR_SUCCESS) continue;
        if (wcscmp(source.viewGdiDeviceName, mi.szDevice) != 0) continue;
        const auto& r = path.targetInfo.refreshRate;
        if (r.Numerator && r.Denominator) return Rational{r.Numerator, r.Denominator}.reduced();
    }
    return {};
}

Rational CapRate(Rational refresh, double max_fps) {
    refresh = refresh.reduced();
    if (!refresh.valid() || max_fps <= 0) return refresh;
    const double hz = refresh.value();
    // Small tolerance so 60.000x Hz is not divided because of rounding.
    const uint32_t divisor = static_cast<uint32_t>(std::ceil(hz / max_fps - 1e-3));
    if (divisor <= 1) return refresh;
    return Rational{refresh.num, refresh.den * divisor}.reduced();
}

Rational ParseRate(const std::wstring& text) {
    if (text.empty()) return {};
    const size_t slash = text.find(L'/');
    if (slash != std::wstring::npos) {
        const unsigned long num = wcstoul(text.c_str(), nullptr, 10);
        const unsigned long den = wcstoul(text.c_str() + slash + 1, nullptr, 10);
        return {static_cast<uint32_t>(num), static_cast<uint32_t>(den)};
    }
    const double v = _wtof(text.c_str());
    if (v <= 0) return {};
    // Common NTSC rates as exact fractions.
    for (double base : {24.0, 30.0, 60.0, 120.0}) {
        if (std::fabs(v - base * 1000.0 / 1001.0) < 0.005)
            return {static_cast<uint32_t>(base * 1000), 1001};
    }
    return {static_cast<uint32_t>(std::lround(v * 1000)), 1000};
}

}  // namespace filmfi
