#include "property_page.h"

#include <shellapi.h>
#include <commctrl.h>

#include <cmath>
#include <cstdio>
#include <string>

#include "resource.h"
#include <algorithm>
#include "interpolator.h"
#include "settings.h"

namespace filmfi {

namespace {

constexpr UINT_PTR kTimer = 1;
const wchar_t* const kModeNames[kModeCount] = {L"Off - repeat source frames", L"1 - strength 0.40",
                                              L"2 - strength 0.55", L"3 - strength 0.70", L"4 - strength 0.85",
                                              L"5 - strength 1.00 (fully smooth)", L"Custom - strength as set below"};
// Custom strength 0.25 .. 1.00 in steps of 0.05.
constexpr int kStrengths = 16;
const wchar_t* const kStrengthNames[kStrengths] = {L"0.25", L"0.30", L"0.35", L"0.40", L"0.45", L"0.50",
                                                   L"0.55", L"0.60", L"0.65", L"0.70", L"0.75", L"0.80",
                                                   L"0.85", L"0.90", L"0.95", L"1.00"};
double StrengthOf(int i) { return 0.25 + 0.05 * i; }
int StrengthIndex(double v) {
    const int i = static_cast<int>(std::lround((v - 0.25) / 0.05));
    return i < 0 ? 0 : i >= kStrengths ? kStrengths - 1 : i;
}
int Sel(HWND dlg, int id);
const wchar_t* ModeLabel(int m) {
    static const wchar_t* const names[kModeCount] = {L"off", L"1", L"2", L"3", L"4", L"5", L"custom"};
    return names[m >= 0 && m < kModeCount ? m : 0];
}
// The custom strength only takes part in the Custom mode.
void EnableModeFields(HWND dlg) {
    EnableWindow(GetDlgItem(dlg, IDC_CUSTOM), Sel(dlg, IDC_MODE) == static_cast<int>(Mode::Custom));
}
const wchar_t* const kResNames[] = {L"0.5 (sharpest, needs a very fast GPU)", L"0.375 (sharper, needs a fast GPU)",
                                    L"0.25 (default)", L"0.1875 (less GPU load)"};
const wchar_t* const kMaxFpsNames[kMaxFpsCount] = {L"60 fps (default)", L"120 fps (fast GPU)", L"144 fps (very fast GPU)"};

int Sel(HWND dlg, int id) { return static_cast<int>(SendDlgItemMessageW(dlg, id, CB_GETCURSEL, 0, 0)); }

void Fill(HWND dlg, int id, const wchar_t* const* items, int n, int sel) {
    HWND c = GetDlgItem(dlg, id);
    SendMessageW(c, CB_RESETCONTENT, 0, 0);
    for (int i = 0; i < n; ++i) SendMessageW(c, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(items[i]));
    SendMessageW(c, CB_SETCURSEL, sel, 0);
}


std::wstring EnvOverrides() {
    std::wstring s;
    for (const wchar_t* name : {L"FILMFI_MODE", L"FILMFI_NETWORK_RES", L"FILMFI_MAX_FPS", L"FILMFI_LOG", L"FILMFI_CAMERA", L"FILMFI_CUSTOM", L"FILMFI_ADAPTIVE_RES", L"FILMFI_UNSURE"}) {
        wchar_t buf[MAX_PATH];
        if (GetEnvironmentVariableW(name, buf, MAX_PATH)) {
            s += s.empty() ? L"Environment variables override these settings: " : L", ";
            s += std::wstring(name) + L"=" + buf;
        }
    }
    return s;
}

const wchar_t* EngineName(int e) {
    switch (e) {
        case 1: return L"loading";
        case 2: return L"ready";
        case 3: return L"off after an error";
        default: return L"not started";
    }
}

}  // namespace

CUnknown* WINAPI FilmFIPropertyPage::CreateInstance(LPUNKNOWN outer, HRESULT* hr) {
    auto* p = new FilmFIPropertyPage(outer, hr);
    if (!p && hr) *hr = E_OUTOFMEMORY;
    return p;
}

FilmFIPropertyPage::FilmFIPropertyPage(LPUNKNOWN outer, HRESULT* hr)
    : CBasePropertyPage(NAME("FilmFI property page"), outer, IDD_FILMFI_PAGE, IDS_FILMFI_PAGE_TITLE) {
    if (hr) *hr = S_OK;
}

HRESULT FilmFIPropertyPage::OnConnect(IUnknown* unknown) {
    // The dialog's progress bar (engine builds) needs the common control class.
    INITCOMMONCONTROLSEX icc{sizeof(icc), ICC_PROGRESS_CLASS};
    InitCommonControlsEx(&icc);
    if (status_) status_->Release();
    status_ = nullptr;
    // A page opened from the player's filter list may get no running filter: settings only.
    if (unknown) unknown->QueryInterface(IID_IFilmFIStatus, reinterpret_cast<void**>(&status_));
    return S_OK;
}

HRESULT FilmFIPropertyPage::OnDisconnect() {
    if (status_) status_->Release();
    status_ = nullptr;
    return S_OK;
}

HRESULT FilmFIPropertyPage::OnActivate() {
    const Settings s = Settings::LoadStored();
    loading_ = true;
    Fill(m_Dlg, IDC_MODE, kModeNames, kModeCount, static_cast<int>(s.mode));
    Fill(m_Dlg, IDC_CUSTOM, kStrengthNames, kStrengths, StrengthIndex(s.custom));
    int res_sel = 2;
    for (int i = 0; i < kNetworkResolutionCount; ++i)
        if (std::fabs(s.network_res - kNetworkResolutions[i]) < 1e-6) res_sel = i;
    Fill(m_Dlg, IDC_NETWORK_RES, kResNames, kNetworkResolutionCount, res_sel);
    int fps = 0;
    for (int i = 0; i < kMaxFpsCount; ++i)
        if (std::fabs(s.max_fps - kMaxFpsChoices[i]) < 0.01) fps = i;
    Fill(m_Dlg, IDC_MAX_FPS, kMaxFpsNames, kMaxFpsCount, fps);
    CheckDlgButton(m_Dlg, IDC_LOG, s.log ? BST_CHECKED : BST_UNCHECKED);
    CheckDlgButton(m_Dlg, IDC_LOG_PAIRS, s.log_pairs ? BST_CHECKED : BST_UNCHECKED);
    CheckDlgButton(m_Dlg, IDC_ADAPTIVE_RES, s.adaptive_res ? BST_CHECKED : BST_UNCHECKED);
    CheckDlgButton(m_Dlg, IDC_CAMERA, s.camera ? BST_CHECKED : BST_UNCHECKED);
    CheckDlgButton(m_Dlg, IDC_UNSURE, s.unsure ? BST_CHECKED : BST_UNCHECKED);
    EnableModeFields(m_Dlg);
    SetDlgItemTextW(m_Dlg, IDC_OVERRIDES, EnvOverrides().c_str());
    loading_ = false;
    UpdateStatus();
    SetTimer(m_Dlg, kTimer, 500, nullptr);
    return S_OK;
}

HRESULT FilmFIPropertyPage::OnDeactivate() {
    KillTimer(m_Dlg, kTimer);
    return S_OK;
}

HRESULT FilmFIPropertyPage::OnApplyChanges() {
    Settings s = Settings::LoadStored();
    const int mode = Sel(m_Dlg, IDC_MODE);
    if (mode >= 0) s.mode = static_cast<Mode>(mode);
    const int res = Sel(m_Dlg, IDC_NETWORK_RES);
    if (res >= 0) s.network_res = kNetworkResolutions[res];
    const int fps = Sel(m_Dlg, IDC_MAX_FPS);
    if (fps >= 0) s.max_fps = kMaxFpsChoices[fps];
    s.log = IsDlgButtonChecked(m_Dlg, IDC_LOG) == BST_CHECKED;
    s.log_pairs = IsDlgButtonChecked(m_Dlg, IDC_LOG_PAIRS) == BST_CHECKED;
    s.adaptive_res = IsDlgButtonChecked(m_Dlg, IDC_ADAPTIVE_RES) == BST_CHECKED;
    s.camera = IsDlgButtonChecked(m_Dlg, IDC_CAMERA) == BST_CHECKED;
    s.unsure = IsDlgButtonChecked(m_Dlg, IDC_UNSURE) == BST_CHECKED;
    const int cs = Sel(m_Dlg, IDC_CUSTOM);
    if (cs >= 0) s.custom = StrengthOf(cs);
    if (!s.Save()) MessageBoxW(m_Dlg, L"The settings could not be saved.", L"FilmFI", MB_ICONWARNING);
    else if (status_) status_->ApplySettings();  // takes effect at once (short re-sync of the picture)
    m_bDirty = FALSE;
    return S_OK;
}

void FilmFIPropertyPage::SetDirty() {
    if (loading_) return;
    m_bDirty = TRUE;
    if (m_pPageSite) m_pPageSite->OnStatusChange(PROPPAGESTATUS_DIRTY);
}

INT_PTR FilmFIPropertyPage::OnReceiveMessage(HWND hwnd, UINT msg, WPARAM wparam, LPARAM lparam) {
    switch (msg) {
        case WM_COMMAND: {
            const int id = LOWORD(wparam), code = HIWORD(wparam);
            if (code == CBN_SELCHANGE && id == IDC_MODE) EnableModeFields(hwnd);
            if (code == CBN_SELCHANGE || (code == BN_CLICKED && (id == IDC_LOG || id == IDC_LOG_PAIRS || id == IDC_ADAPTIVE_RES || id == IDC_CAMERA || id == IDC_UNSURE))) {
                SetDirty();
                return TRUE;
            }
            if (id == IDC_PREBUILD && code == BN_CLICKED) {
                // The network setting as selected on the page (also before Apply) and the playing video's size.
                const Settings stored = Settings::Load();
                double res = stored.network_res;
                if (const int sel = Sel(hwnd, IDC_NETWORK_RES);
                    sel >= 0 && GetEnvironmentVariableW(L"FILMFI_NETWORK_RES", nullptr, 0) == 0)
                    res = kNetworkResolutions[sel];
                bool adaptive = stored.adaptive_res;
                if (GetEnvironmentVariableW(L"FILMFI_ADAPTIVE_RES", nullptr, 0) == 0)
                    adaptive = IsDlgButtonChecked(hwnd, IDC_ADAPTIVE_RES) == BST_CHECKED;
                FilmFIStatus st;
                const bool playing = status_ && SUCCEEDED(status_->GetStatus(&st)) && st.streaming;
                Interpolator::StartPrebuild(res, adaptive, playing ? st.width : 0, playing ? st.height : 0);
                UpdateStatus();
                return TRUE;
            }
            if (id == IDC_OPEN_LOG && code == BN_CLICKED) {
                const std::wstring dir = Settings::DataDir();
                CreateDirectoryW(dir.c_str(), nullptr);
                ShellExecuteW(hwnd, L"open", dir.c_str(), nullptr, nullptr, SW_SHOWNORMAL);
                return TRUE;
            }
            break;
        }
        case WM_TIMER:
            if (wparam == kTimer) {
                UpdateStatus();
                return TRUE;
            }
            break;
    }
    return CBasePropertyPage::OnReceiveMessage(hwnd, msg, wparam, lparam);
}

void FilmFIPropertyPage::UpdateStatus() {
    FilmFIStatus st;
    std::wstring text;
    const Interpolator::PrebuildStatus pb = Interpolator::PrebuildState();
    if (!status_ || FAILED(status_->GetStatus(&st)) || !st.streaming) {
        text = L"Not playing. The status appears here while FilmFI is part of a running graph.\n";
    } else {
        wchar_t buf[1024];
        if (st.converting) {
            swprintf_s(buf, L"Converting %.3f to %.3f fps (display %.3f Hz).\n", st.source_fps, st.output_fps,
                       st.display_hz);
        } else {
            swprintf_s(buf, L"Pass-through: the display (%.3f Hz) is not faster than the source (%.3f fps), or "
                            L"playback is not at normal speed.\n", st.display_hz, st.source_fps);
        }
        text += buf;
        swprintf_s(buf, L"Frame %dx%d. Interpolation: %s, mode %s, network IFRNet-L %.4g = %dx%d.\n", st.width, st.height,
                   st.engine == 1 && st.build_progress >= 0 ? L"building the engines for this size" : EngineName(st.engine),
                   ModeLabel(st.mode),
                   st.network_res, st.net_width, st.net_height);
        text += buf;
        if (st.fast_res > 0) {
            swprintf_s(buf, L"Very fast motion at %.4g: %llu of %llu pairs.\n", st.fast_res, st.fast_pairs, st.pairs);
            text += buf;
        }
        if (st.engine == 1 && st.build_progress >= 0) {
            swprintf_s(buf, L"Building: %.0f %% (first use of this size and network, 1-4 minutes; the source frames "
                            L"are shown meanwhile).\n",
                       st.build_progress * 100.0);
            text += buf;
        }
        swprintf_s(buf, L"Output frames: %llu; interpolated %llu; between source frames but shown as a source "
                        L"frame (cuts, failed pairs) %llu.\n",
                   st.delivered, st.interpolated, st.held_back);
        text += buf;
        swprintf_s(buf, L"Mean GPU step times: upload + analysis %.1f ms per source frame, intermediate frame "
                        L"%.1f ms, source frame %.1f ms.\n",
                   st.ms_push, st.ms_render, st.ms_source);
        text += buf;
        if (st.message[0]) text += std::wstring(L"Last error: ") + st.message + L"\n";
    }
    // Engines built ahead of playback ("Build engines now").
    auto wide = [](const std::string& s) {
        std::wstring w(MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0), L'\0');
        MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), w.data(), static_cast<int>(w.size()));
        return w;
    };
    if (pb.running) {
        text += L"Building engines: " + std::to_wstring(pb.done) + L" of " + std::to_wstring(pb.total) + L" sizes done";
        if (!pb.current.empty()) text += L", now " + wide(pb.current);
        if (pb.progress >= 0) text += L" " + std::to_wstring(static_cast<int>(pb.progress * 100)) + L" %";
        text += L".";
    } else if (pb.total > 0) {
        // The error can be long (all messages of the ONNX parser): no fixed buffer.
        text += L"Engines built for " + std::to_wstring(pb.total) + L" sizes";
        if (!pb.error.empty()) text += L"; error: " + wide(pb.error.substr(0, 1000));
        text += L".";
    } else if (!(status_ && st.streaming)) {
        text += L"\"Build engines now\" prepares the network setting above for UHD and FHD (16:9, 2.40:1), "
                L"1-4 minutes per size.";
    }
    SetDlgItemTextW(m_Dlg, IDC_STATUS, text.c_str());
    EnableWindow(GetDlgItem(m_Dlg, IDC_PREBUILD), !pb.running);
    // Progress bar: the build ahead of playback, else a build of the playing stream.
    double progress = -1;
    if (pb.running && pb.total > 0)
        progress = (pb.done + (std::max)(0.0, pb.progress)) / pb.total;
    else if (status_ && st.streaming && st.engine == 1 && st.build_progress >= 0)
        progress = st.build_progress;
    if (HWND bar = GetDlgItem(m_Dlg, IDC_BUILD_PROGRESS)) {
        if (progress >= 0) {
            SendMessageW(bar, PBM_SETRANGE32, 0, 1000);
            SendMessageW(bar, PBM_SETPOS, static_cast<WPARAM>(progress * 1000.0), 0);
        }
        ShowWindow(bar, progress >= 0 ? SW_SHOW : SW_HIDE);
    }
}

}  // namespace filmfi
