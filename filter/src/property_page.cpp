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
// The strength slider: position 0 = Off, then steps of 5 % up to 20 = Maximum.
constexpr int kSliderMax = 20;
int SliderPos(Mode mode, double custom) {
    return mode == Mode::Off ? 0 : std::clamp(static_cast<int>(std::lround(ModeStrength(mode, custom) * kSliderMax)), 1, kSliderMax);
}
std::wstring StrengthLabel(int pos) {
    return pos <= 0 ? L"Off" : pos >= kSliderMax ? L"Maximum" : std::to_wstring(pos * 100 / kSliderMax) + L"%";
}
int StrengthSel(HWND dlg) { return static_cast<int>(SendDlgItemMessageW(dlg, IDC_STRENGTH, TBM_GETPOS, 0, 0)); }
void ShowStrength(HWND dlg) { SetDlgItemTextW(dlg, IDC_STRENGTH_TEXT, StrengthLabel(StrengthSel(dlg)).c_str()); }
// The slider for the motion of very fast scenes, only with the even blend: steps of 10 %.
constexpr int kBlendSteps = 10, kBlendMax = 10;
static_assert(kBlendMotionMax == static_cast<double>(kBlendMax) / kBlendSteps);
int BlendPos(double v) { return std::clamp(static_cast<int>(std::lround(v * kBlendSteps)), 0, kBlendMax); }
int BlendSel(HWND dlg) { return static_cast<int>(SendDlgItemMessageW(dlg, IDC_BLEND_MOTION, TBM_GETPOS, 0, 0)); }
void ShowBlend(HWND dlg) {
    // Relative to the strength; what comes out of it follows in brackets if it differs.
    const int pos = BlendSel(dlg), strength = StrengthSel(dlg);
    std::wstring text = pos <= 0 ? L"Off" : std::to_wstring(pos * 100 / kBlendSteps) + L"%";
    if (pos > 0 && strength > 0 && strength < kSliderMax)
        text += L" (" + std::to_wstring(std::lround(100.0 * pos * strength / (kBlendSteps * kSliderMax))) + L"%)";
    SetDlgItemTextW(dlg, IDC_BLEND_MOTION_TEXT, text.c_str());
    const BOOL on = IsDlgButtonChecked(dlg, IDC_FAST_BLEND) == BST_CHECKED;
    for (const int id : {IDC_BLEND_MOTION, IDC_BLEND_MOTION_TEXT}) EnableWindow(GetDlgItem(dlg, id), on);
}
const wchar_t* const kResNames[] = {L"0.5 (UHD: 1920, FHD: 960 wide)", L"0.375 (UHD: 1440, FHD: 720 wide)",
                                    L"0.25 (UHD: 960, FHD: 480 wide, default)", L"0.1875 (UHD: 720, FHD: 360 wide)"};
// With the size for FHD doubled.
const wchar_t* const kResNamesDouble[] = {L"0.5 (UHD and FHD: 1920 wide)", L"0.375 (UHD and FHD: 1440 wide)",
                                          L"0.25 (UHD and FHD: 960 wide, default)", L"0.1875 (UHD and FHD: 720 wide)"};
const wchar_t* const kMaxFpsNames[kMaxFpsCount] = {L"60 fps (default)", L"120 fps (fast GPU)", L"144 fps (very fast GPU)"};

int Sel(HWND dlg, int id) { return static_cast<int>(SendDlgItemMessageW(dlg, id, CB_GETCURSEL, 0, 0)); }

void Fill(HWND dlg, int id, const wchar_t* const* items, int n, int sel) {
    HWND c = GetDlgItem(dlg, id);
    SendMessageW(c, CB_RESETCONTENT, 0, 0);
    for (int i = 0; i < n; ++i) SendMessageW(c, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(items[i]));
    SendMessageW(c, CB_SETCURSEL, sel, 0);
}

void FillRes(HWND dlg, int sel, bool double_fhd) {
    Fill(dlg, IDC_NETWORK_RES, double_fhd ? kResNamesDouble : kResNames, kNetworkResolutionCount, sel);
}


std::wstring EnvOverrides() {
    std::wstring s;
    for (const wchar_t* name : {L"FILMFI_MODE", L"FILMFI_NETWORK_RES", L"FILMFI_MAX_FPS", L"FILMFI_LOG", L"FILMFI_CAMERA", L"FILMFI_CUSTOM", L"FILMFI_ADAPTIVE_RES", L"FILMFI_DOUBLE_FHD", L"FILMFI_FAST_BLEND", L"FILMFI_SHOW_KIND", L"FILMFI_TINT_CUTS", L"FILMFI_NATIVE_INPUT", L"FILMFI_NATIVE_OUTPUT", L"FILMFI_CLOCK_SYNC", L"FILMFI_SOFT_EDGES", L"FILMFI_BLEND_MOTION", L"FILMFI_BLEND_SHARE"}) {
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
    // The dialog's slider and progress bar (engine builds) need their common control classes.
    INITCOMMONCONTROLSEX icc{sizeof(icc), ICC_PROGRESS_CLASS | ICC_BAR_CLASSES};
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
    SendDlgItemMessageW(m_Dlg, IDC_STRENGTH, TBM_SETRANGE, FALSE, MAKELPARAM(0, kSliderMax));
    SendDlgItemMessageW(m_Dlg, IDC_STRENGTH, TBM_SETPAGESIZE, 0, 2);
    SendDlgItemMessageW(m_Dlg, IDC_STRENGTH, TBM_SETPOS, TRUE, SliderPos(s.mode, s.custom));
    ShowStrength(m_Dlg);
    int res_sel = 2;
    for (int i = 0; i < kNetworkResolutionCount; ++i)
        if (std::fabs(s.network_res - kNetworkResolutions[i]) < 1e-6) res_sel = i;
    FillRes(m_Dlg, res_sel, s.double_fhd);
    CheckDlgButton(m_Dlg, IDC_DOUBLE_FHD, s.double_fhd ? BST_CHECKED : BST_UNCHECKED);
    int fps = 0;
    for (int i = 0; i < kMaxFpsCount; ++i)
        if (std::fabs(s.max_fps - kMaxFpsChoices[i]) < 0.01) fps = i;
    Fill(m_Dlg, IDC_MAX_FPS, kMaxFpsNames, kMaxFpsCount, fps);
    CheckDlgButton(m_Dlg, IDC_LOG, s.log ? BST_CHECKED : BST_UNCHECKED);
    CheckDlgButton(m_Dlg, IDC_LOG_PAIRS, s.log_pairs ? BST_CHECKED : BST_UNCHECKED);
    CheckDlgButton(m_Dlg, IDC_ADAPTIVE_RES, s.adaptive_res ? BST_CHECKED : BST_UNCHECKED);
    CheckDlgButton(m_Dlg, IDC_CAMERA, s.camera ? BST_CHECKED : BST_UNCHECKED);
    CheckDlgButton(m_Dlg, IDC_FAST_BLEND, s.fast_blend ? BST_CHECKED : BST_UNCHECKED);
    CheckDlgButton(m_Dlg, IDC_SOFT_EDGES, s.soft_edges ? BST_CHECKED : BST_UNCHECKED);
    SendDlgItemMessageW(m_Dlg, IDC_BLEND_MOTION, TBM_SETRANGE, FALSE, MAKELPARAM(0, kBlendMax));
    SendDlgItemMessageW(m_Dlg, IDC_BLEND_MOTION, TBM_SETPAGESIZE, 0, 1);
    SendDlgItemMessageW(m_Dlg, IDC_BLEND_MOTION, TBM_SETPOS, TRUE, BlendPos(s.blend_motion));
    SendDlgItemMessageW(m_Dlg, IDC_BLEND_SHARE, TBM_SETPAGESIZE, 0, 1);
    ShowBlend(m_Dlg);
    shares_ = s.blend_shares;
    share_step_ = -1;  // fills the slider
    share_moved_ = false;
    ShowShare();
    CheckDlgButton(m_Dlg, IDC_SHOW_KIND, s.show_kind ? BST_CHECKED : BST_UNCHECKED);
    CheckDlgButton(m_Dlg, IDC_TINT_CUTS, s.tint_cuts ? BST_CHECKED : BST_UNCHECKED);
    CheckDlgButton(m_Dlg, IDC_NATIVE_INPUT, s.native_input ? BST_CHECKED : BST_UNCHECKED);
    CheckDlgButton(m_Dlg, IDC_NATIVE_OUTPUT, s.native_output ? BST_CHECKED : BST_UNCHECKED);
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
    // Only if it was moved: a stored value between the steps stays.
    if (const int pos = StrengthSel(m_Dlg); pos != SliderPos(s.mode, s.custom)) {
        s.mode = pos > 0 ? Mode::Custom : Mode::Off;
        if (pos > 0) s.custom = static_cast<double>(pos) / kSliderMax;
    }
    const int res = Sel(m_Dlg, IDC_NETWORK_RES);
    if (res >= 0) s.network_res = kNetworkResolutions[res];
    s.double_fhd = IsDlgButtonChecked(m_Dlg, IDC_DOUBLE_FHD) == BST_CHECKED;
    const int fps = Sel(m_Dlg, IDC_MAX_FPS);
    if (fps >= 0) s.max_fps = kMaxFpsChoices[fps];
    s.log = IsDlgButtonChecked(m_Dlg, IDC_LOG) == BST_CHECKED;
    s.log_pairs = IsDlgButtonChecked(m_Dlg, IDC_LOG_PAIRS) == BST_CHECKED;
    s.adaptive_res = IsDlgButtonChecked(m_Dlg, IDC_ADAPTIVE_RES) == BST_CHECKED;
    s.soft_edges = IsDlgButtonChecked(m_Dlg, IDC_SOFT_EDGES) == BST_CHECKED;
    if (const int pos = BlendSel(m_Dlg); pos != BlendPos(s.blend_motion)) s.blend_motion = static_cast<double>(pos) / kBlendSteps;
    if (share_moved_) s.blend_shares = shares_;
    share_moved_ = false;
    s.camera = IsDlgButtonChecked(m_Dlg, IDC_CAMERA) == BST_CHECKED;
    s.fast_blend = IsDlgButtonChecked(m_Dlg, IDC_FAST_BLEND) == BST_CHECKED;
    s.show_kind = IsDlgButtonChecked(m_Dlg, IDC_SHOW_KIND) == BST_CHECKED;
    s.tint_cuts = IsDlgButtonChecked(m_Dlg, IDC_TINT_CUTS) == BST_CHECKED;
    s.native_input = IsDlgButtonChecked(m_Dlg, IDC_NATIVE_INPUT) == BST_CHECKED;
    s.native_output = IsDlgButtonChecked(m_Dlg, IDC_NATIVE_OUTPUT) == BST_CHECKED;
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
            if (id == IDC_DOUBLE_FHD && code == BN_CLICKED) {
                FillRes(hwnd, Sel(hwnd, IDC_NETWORK_RES), IsDlgButtonChecked(hwnd, id) == BST_CHECKED);
                SetDirty();
                return TRUE;
            }
            if (code == CBN_SELCHANGE || (code == BN_CLICKED && (id == IDC_LOG || id == IDC_LOG_PAIRS || id == IDC_ADAPTIVE_RES || id == IDC_SOFT_EDGES || id == IDC_CAMERA || id == IDC_FAST_BLEND || id == IDC_SHOW_KIND || id == IDC_TINT_CUTS ||
                                                                              id == IDC_NATIVE_INPUT || id == IDC_NATIVE_OUTPUT))) {
                if (id == IDC_FAST_BLEND) {
                    ShowBlend(hwnd);
                    ShowShare();
                }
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
                bool double_fhd = stored.double_fhd;
                if (GetEnvironmentVariableW(L"FILMFI_DOUBLE_FHD", nullptr, 0) == 0)
                    double_fhd = IsDlgButtonChecked(hwnd, IDC_DOUBLE_FHD) == BST_CHECKED;
                bool adaptive = stored.adaptive_res;
                if (GetEnvironmentVariableW(L"FILMFI_ADAPTIVE_RES", nullptr, 0) == 0)
                    adaptive = IsDlgButtonChecked(hwnd, IDC_ADAPTIVE_RES) == BST_CHECKED;
                FilmFIStatus st;
                const bool playing = status_ && SUCCEEDED(status_->GetStatus(&st)) && st.streaming;
                Interpolator::StartPrebuild(res, double_fhd, adaptive, playing ? st.width : 0, playing ? st.height : 0);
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
        case WM_HSCROLL:
            if (lparam && reinterpret_cast<HWND>(lparam) == GetDlgItem(hwnd, IDC_STRENGTH)) {
                ShowStrength(hwnd);
                ShowBlend(hwnd);
                SetDirty();
                return TRUE;
            }
            if (lparam && reinterpret_cast<HWND>(lparam) == GetDlgItem(hwnd, IDC_BLEND_MOTION)) {
                ShowBlend(hwnd);
                ShowShare();
                SetDirty();
                return TRUE;
            }
            if (lparam && reinterpret_cast<HWND>(lparam) == GetDlgItem(hwnd, IDC_BLEND_SHARE)) {
                const std::vector<ShareLevel> levels = ShareLevels(share_step_);
                const size_t pos = static_cast<size_t>(SendMessageW(reinterpret_cast<HWND>(lparam), TBM_GETPOS, 0, 0));
                if (levels.size() < 2 || pos >= levels.size()) return TRUE;
                shares_.Set(share_step_, levels[pos].share);
                share_moved_ = true;
                ShowShare();
                SetDirty();
                return TRUE;
            }
            break;
        case WM_TIMER:
            if (wparam == kTimer) {
                UpdateStatus();
                return TRUE;
            }
            break;
    }
    return CBasePropertyPage::OnReceiveMessage(hwnd, msg, wparam, lparam);
}

void FilmFIPropertyPage::ShowShare() {
    // One position per level of the rates being played, each ratio with its own setting. Without a video there is none.
    FilmFIStatus st;
    double step = 0;
    if (status_ && SUCCEEDED(status_->GetStatus(&st)) && st.streaming && st.converting && st.output_fps > 0)
        step = (st.film_fps > 0 ? st.film_fps : st.source_fps) / st.output_fps;
    const std::vector<ShareLevel> levels = ShareLevels(step);
    const ShareLevel level = PickShare(shares_.Get(step), step);
    const int last = static_cast<int>(levels.size()) - 1;
    if (std::fabs(step - share_step_) > 0.002 * step || (step <= 0) != (share_step_ <= 0) || share_step_ < 0) {
        share_step_ = step;
        int pos = last;
        for (int i = 0; i < last; ++i)
            if (levels[i].share == level.share) pos = i;
        // A single level: the slider stands at the right end, disabled.
        SendDlgItemMessageW(m_Dlg, IDC_BLEND_SHARE, TBM_SETRANGE, TRUE, MAKELPARAM(0, std::max(last, 1)));
        SendDlgItemMessageW(m_Dlg, IDC_BLEND_SHARE, TBM_SETPOS, TRUE, last ? pos : 1);
    }
    const bool all = level.share >= 1;
    std::wstring text = step > 0 ? L"All" : L"no video";
    if (step > 0 && level.of) text = std::to_wstring(level.made) + L" of " + std::to_wstring(level.of);
    else if (!all) text = std::to_wstring(std::lround(level.share * 100)) + L"%";
    wchar_t old[32] = L"";
    GetDlgItemTextW(m_Dlg, IDC_BLEND_SHARE_TEXT, old, 32);
    if (text != old) SetDlgItemTextW(m_Dlg, IDC_BLEND_SHARE_TEXT, text.c_str());
    const BOOL on = IsDlgButtonChecked(m_Dlg, IDC_FAST_BLEND) == BST_CHECKED;
    const BOOL moves = on && BlendSel(m_Dlg) > 0;  // else no frame is made
    EnableWindow(GetDlgItem(m_Dlg, IDC_BLEND_SHARE), moves && last > 0);
    EnableWindow(GetDlgItem(m_Dlg, IDC_BLEND_SHARE_TEXT), moves);
}

void FilmFIPropertyPage::UpdateStatus() {
    ShowShare();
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
        // The reason first: the counters below are of no use then, and the field is small.
        const bool failed = st.engine == 3 && st.message[0];
        if (failed) text += std::wstring(L"Off after an error: ") + st.message + L"\n";
        swprintf_s(buf, L"Frame %dx%d. Interpolation: %s, strength %s, network IFRNet-L %.4g = %dx%d.\n", st.width, st.height,
                   st.engine == 1 && st.build_progress >= 0 ? L"building the engines for this size" : EngineName(st.engine),
                   StrengthLabel(st.mode == 0 ? 0 : SliderPos(Mode::Custom, st.strength)).c_str(),
                   st.network_res, st.net_width, st.net_height);
        text += buf;
        if (!failed && st.fast_res > 0) {
            swprintf_s(buf, L"Very fast motion at %.4g: %llu of %llu pairs.\n", st.fast_res, st.fast_pairs, st.pairs);
            text += buf;
        }
        if (st.engine == 1 && st.build_progress >= 0) {
            swprintf_s(buf, L"Building: %.0f %% (first use of this size and network, a few seconds; the source frames "
                            L"are shown meanwhile).\n",
                       st.build_progress * 100.0);
            text += buf;
        }
        if (!failed) {
            swprintf_s(buf, L"Output frames: %llu; interpolated %llu, blended %llu; between source frames but shown "
                            L"as a source frame (cuts, failed pairs) %llu.\n",
                       st.delivered, st.interpolated, st.blended, st.held_back);
            text += buf;
            swprintf_s(buf, L"Mean GPU step times: upload + analysis %.1f ms per source frame, intermediate frame "
                            L"%.1f ms, source frame %.1f ms. Input: %s, output: %s.\n",
                       st.ms_push, st.ms_render, st.ms_source, st.native_input ? L"D3D11 native" : L"memory",
                       st.native_output ? L"D3D11 native" : L"memory");
            text += buf;
        }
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
        if (pb.error.empty())
            text += L"Engines built for " + std::to_wstring(pb.total) + L" sizes";
        else
            text += L"Not all engines were built: " + wide(pb.error.substr(0, 1000));
        text += L".";
    } else if (!(status_ && st.streaming)) {
        text += L"\"Build engines now\" prepares the network setting above for UHD and FHD (16:9 and wider), "
                L"A few seconds per size.";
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
