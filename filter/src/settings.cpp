#include "settings.h"

#include <windows.h>

#include <algorithm>
#include <cmath>
#include <cwchar>
#include <string>

namespace filmfi {

namespace {

constexpr wchar_t kKey[] = L"Software\\FilmFI";

std::wstring Env(const wchar_t* name) {
    wchar_t buf[MAX_PATH];
    const DWORD n = GetEnvironmentVariableW(name, buf, MAX_PATH);
    return n && n < MAX_PATH ? std::wstring(buf) : std::wstring();
}

bool ReadString(HKEY key, const wchar_t* name, std::wstring* out) {
    wchar_t buf[512];
    DWORD size = sizeof(buf), type = 0;
    if (RegQueryValueExW(key, name, nullptr, &type, reinterpret_cast<BYTE*>(buf), &size) != ERROR_SUCCESS ||
        type != REG_SZ)
        return false;
    buf[std::min<size_t>(size / sizeof(wchar_t), 511)] = 0;
    *out = buf;
    return true;
}

bool ReadDword(HKEY key, const wchar_t* name, DWORD* out) {
    DWORD size = sizeof(DWORD), type = 0;
    return RegQueryValueExW(key, name, nullptr, &type, reinterpret_cast<BYTE*>(out), &size) == ERROR_SUCCESS &&
           type == REG_DWORD;
}

// Custom strength: kCustomMin..kCustomMax.
double ValidCustom(double v, double fallback) { return v >= kCustomMin && v <= kCustomMax ? v : fallback; }

// 0..max, else the fallback
double ValidRange(double v, double max, double fallback) { return v >= 0.0 && v <= max ? v : fallback; }

Spacing ValidSpacing(DWORD v, Spacing fallback) { return v > static_cast<DWORD>(Spacing::Steps) && v < kSpacingCount ? static_cast<Spacing>(v) : fallback; }


double ValidRes(double r, double fallback) {
    for (double v : kNetworkResolutions)
        if (std::fabs(r - v) < 1e-6) return v;
    return r >= 0.1 && r <= 1.0 ? r : fallback;  // other values for tests
}

std::wstring Format(double v) {
    wchar_t buf[32];
    swprintf_s(buf, L"%g", v);
    return buf;
}

bool PutString(HKEY key, const wchar_t* name, const std::wstring& v) {
    return RegSetValueExW(key, name, 0, REG_SZ, reinterpret_cast<const BYTE*>(v.c_str()),
                          static_cast<DWORD>((v.size() + 1) * sizeof(wchar_t))) == ERROR_SUCCESS;
}

bool PutStrength(HKEY key, const Settings& s) {
    const std::string mode = ModeName(s.mode);
    const bool ok = PutString(key, L"Mode", std::wstring(mode.begin(), mode.end()));
    return PutString(key, L"CustomStrength", Format(s.custom)) && ok;
}

}  // namespace

Settings Settings::LoadStored() {
    Settings s;
    HKEY key = nullptr;
    if (RegOpenKeyExW(HKEY_CURRENT_USER, kKey, 0, KEY_READ, &key) != ERROR_SUCCESS) return s;
    std::wstring v;
    DWORD d = 0;
    Mode m;
    bool medium = false;
    if (ReadString(key, L"Mode", &v) && ParseMode(v, &m, &medium)) s.mode = m;
    if (ReadDword(key, L"FrameSpacing", &d)) s.spacing = ValidSpacing(d, s.spacing);
    if (ReadString(key, L"NetworkResolution", &v)) {
        double r = _wtof(v.c_str());
        // stored by versions with RIFE (0.5 / 0.375; IFRNet ran at half of them); since
        // SettingsVersion 2 (20 Dec 2026) 0.5 and 0.375 are network settings of their own
        DWORD version = 0;
        ReadDword(key, L"SettingsVersion", &version);
        if (version < 2) {
            if (std::fabs(r - 0.5) < 1e-6) r = 0.25;
            else if (std::fabs(r - 0.375) < 1e-6) r = 0.1875;
        }
        if (std::fabs(r - 0.125) < 1e-6) r = 0.1875;   // dialog choice until 21 Dec 2026
        s.network_res = ValidRes(r, s.network_res);
    }
    if (ReadString(key, L"MaxFps", &v)) {
        // one of kMaxFpsChoices; others (50 and 48 of earlier versions) become 60
        const double f = _wtof(v.c_str());
        s.max_fps = 60.0;
        for (double c : kMaxFpsChoices)
            if (std::fabs(f - c) < 0.01) s.max_fps = c;
    }
    if (ReadDword(key, L"Log", &d)) s.log = d != 0;
    if (ReadDword(key, L"LogPairs", &d)) s.log_pairs = d != 0;
    if (ReadDword(key, L"SoftEdges", &d)) s.soft_edges = d != 0;
    if (ReadDword(key, L"RepairObjects", &d)) s.repair = d != 0;
    if (ReadDword(key, L"KeepGrain", &d)) s.keep_grain = d != 0;
    if (ReadString(key, L"BlendMotion", &v)) s.blend_motion = ValidRange(_wtof(v.c_str()), kBlendMotionMax, s.blend_motion);
    if (ReadString(key, L"BlendShares", &v)) s.blend_shares = RatioShares::Parse(v);
    if (ReadDword(key, L"DoubleFhdNetwork", &d)) s.double_fhd = d != 0;
    if (ReadDword(key, L"CameraFit", &d)) s.camera = d != 0;
    if (ReadDword(key, L"FastBlend", &d)) s.fast_blend = d != 0;
    if (ReadDword(key, L"ShowFrameKind", &d)) s.show_kind = d != 0;
    if (ReadDword(key, L"TintCuts", &d)) s.tint_events = d != 0;
    if (ReadDword(key, L"NativeInput", &d)) s.native_input = d != 0;
    if (ReadDword(key, L"NativeOutput", &d)) s.native_output = d != 0;
    if (ReadDword(key, L"ClockSync", &d)) s.clock_sync = d != 0;
    if (ReadString(key, L"CustomStrength", &v)) s.custom = ValidCustom(_wtof(v.c_str()), s.custom);
    if (medium) s.custom = 0.6;   // Medium (until 21 Dec 2026) is Custom 0.6
    RegCloseKey(key);
    return s;
}

Settings Settings::Load() {
    Settings s = LoadStored();
    Mode m;
    bool medium = false;
    if (std::wstring v = Env(L"FILMFI_MODE"); !v.empty() && ParseMode(v, &m, &medium)) s.mode = m;
    if (std::wstring v = Env(L"FILMFI_SPACING"); !v.empty()) s.spacing = ValidSpacing(wcstoul(v.c_str(), nullptr, 10), s.spacing);
    if (std::wstring v = Env(L"FILMFI_NETWORK_RES"); !v.empty()) s.network_res = ValidRes(_wtof(v.c_str()), s.network_res);
    if (std::wstring v = Env(L"FILMFI_MAX_FPS"); !v.empty()) {
        const double f = _wtof(v.c_str());
        if (f >= 24.0 && f <= 240.0) s.max_fps = f;
    }
    if (!Env(L"FILMFI_LOG_PAIRS").empty()) s.log_pairs = true;
    if (std::wstring v = Env(L"FILMFI_SOFT_EDGES"); !v.empty()) s.soft_edges = v != L"0";
    if (std::wstring v = Env(L"FILMFI_REPAIR"); !v.empty()) s.repair = v != L"0";
    if (std::wstring v = Env(L"FILMFI_KEEP_GRAIN"); !v.empty()) s.keep_grain = v != L"0";
    if (std::wstring v = Env(L"FILMFI_BLEND_MOTION"); !v.empty()) s.blend_motion = ValidRange(_wtof(v.c_str()), kBlendMotionMax, s.blend_motion);
    if (std::wstring v = Env(L"FILMFI_BLEND_SHARE"); !v.empty()) s.blend_share_all = ValidRange(_wtof(v.c_str()), 1.0, 0.0);
    if (std::wstring v = Env(L"FILMFI_DOUBLE_FHD"); !v.empty()) s.double_fhd = v != L"0";
    if (std::wstring v = Env(L"FILMFI_CAMERA"); !v.empty()) s.camera = v != L"0";
    if (std::wstring v = Env(L"FILMFI_FAST_BLEND"); !v.empty()) s.fast_blend = v != L"0";
    if (std::wstring v = Env(L"FILMFI_SHOW_KIND"); !v.empty()) s.show_kind = v != L"0";
    if (std::wstring v = Env(L"FILMFI_TINT_CUTS"); !v.empty()) s.tint_events = v != L"0";
    if (std::wstring v = Env(L"FILMFI_NATIVE_INPUT"); !v.empty()) s.native_input = v != L"0";
    if (std::wstring v = Env(L"FILMFI_NATIVE_OUTPUT"); !v.empty()) s.native_output = v != L"0";
    if (std::wstring v = Env(L"FILMFI_CLOCK_SYNC"); !v.empty()) s.clock_sync = v != L"0";
    if (medium) s.custom = 0.6;
    if (std::wstring v = Env(L"FILMFI_CUSTOM"); !v.empty()) s.custom = ValidCustom(_wtof(v.c_str()), s.custom);
    return s;
}

bool Settings::Save() const {
    HKEY key = nullptr;
    if (RegCreateKeyExW(HKEY_CURRENT_USER, kKey, 0, nullptr, 0, KEY_WRITE, nullptr, &key, nullptr) != ERROR_SUCCESS)
        return false;
    auto put_s = [&](const wchar_t* name, const std::wstring& v) { return PutString(key, name, v); };
    auto put_d = [&](const wchar_t* name, DWORD v) {
        return RegSetValueExW(key, name, 0, REG_DWORD, reinterpret_cast<const BYTE*>(&v), sizeof(v)) == ERROR_SUCCESS;
    };
    bool ok = PutStrength(key, *this);
    ok &= put_d(L"FrameSpacing", static_cast<DWORD>(spacing));
    ok &= put_s(L"NetworkResolution", Format(network_res));
    ok &= put_d(L"SettingsVersion", 2);
    ok &= put_s(L"MaxFps", Format(max_fps));
    ok &= put_d(L"Log", log ? 1 : 0);
    ok &= put_d(L"LogPairs", log_pairs ? 1 : 0);
    ok &= put_d(L"SoftEdges", soft_edges ? 1 : 0);
    ok &= put_d(L"RepairObjects", repair ? 1 : 0);
    ok &= put_d(L"KeepGrain", keep_grain ? 1 : 0);
    ok &= put_s(L"BlendMotion", Format(blend_motion));
    RegDeleteValueW(key, L"BlendMix");  // a test version had it
    RegDeleteValueW(key, L"AdaptiveResolution");  // "Reduced network resolution" until 0.9.15
    ok &= put_s(L"BlendShares", blend_shares.Text());
    ok &= put_d(L"DoubleFhdNetwork", double_fhd ? 1 : 0);
    ok &= put_d(L"CameraFit", camera ? 1 : 0);
    ok &= put_d(L"FastBlend", fast_blend ? 1 : 0);
    ok &= put_d(L"ShowFrameKind", show_kind ? 1 : 0);
    ok &= put_d(L"TintCuts", tint_events ? 1 : 0);
    ok &= put_d(L"NativeInput", native_input ? 1 : 0);
    ok &= put_d(L"NativeOutput", native_output ? 1 : 0);
    ok &= put_d(L"ClockSync", clock_sync ? 1 : 0);
    // values of earlier versions (per-shot modes, choice of motion network, static check, split mode)
    for (const wchar_t* old : {L"FullStrengthSlow", L"CustomFast", L"CustomSlow", L"CustomAllShots", L"Model", L"StillObjects", L"MotionNetwork",
                               L"LargeNetwork", L"CameraFullStrength", L"ShowObjectMask", L"BlendShare", L"OriginalWithin"})
        RegDeleteValueW(key, old);
    RegCloseKey(key);
    return ok;
}

bool Settings::SaveStrength() const {
    if (!Env(L"FILMFI_MODE").empty() || !Env(L"FILMFI_CUSTOM").empty()) return true;
    HKEY key = nullptr;
    if (RegCreateKeyExW(HKEY_CURRENT_USER, kKey, 0, nullptr, 0, KEY_WRITE, nullptr, &key, nullptr) != ERROR_SUCCESS) return false;
    const bool ok = PutStrength(key, *this);
    RegCloseKey(key);
    return ok;
}

std::wstring Settings::DataDir() {
    const std::wstring base = Env(L"LOCALAPPDATA");
    return base.empty() ? std::wstring() : base + L"\\FilmFI";
}

std::wstring Settings::LogPath() const {
    if (std::wstring v = Env(L"FILMFI_LOG"); !v.empty()) return v;
    if (!log) return {};
    const std::wstring dir = DataDir();
    return dir.empty() ? std::wstring() : dir + L"\\filmfi.log";
}

}  // namespace filmfi
