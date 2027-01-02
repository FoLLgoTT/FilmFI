#include "property_page.h"

#include <shellapi.h>
#include <commctrl.h>

#include <cmath>
#include <cstdio>
#include <string>

#include "resource.h"
#include <algorithm>
#include "settings.h"

namespace filmfi {

namespace {

constexpr UINT_PTR kTimer = 1;
// The strength slider: position 0 = Off, then kStrengthSteps from 0 % to Maximum.
constexpr int kSliderMax = static_cast<int>(kStrengthSteps.size());
// The nearest position: a stored strength can lie between them.
int SliderPos(Mode mode, double custom) {
    if (mode == Mode::Off) return 0;
    const double strength = ModeStrength(mode, custom);
    const auto nearer = [&](double a, double b) { return std::fabs(a - strength) < std::fabs(b - strength); };
    return 1 + static_cast<int>(std::min_element(kStrengthSteps.begin(), kStrengthSteps.end(), nearer) - kStrengthSteps.begin());
}
int StrengthSel(HWND dlg) { return static_cast<int>(SendDlgItemMessageW(dlg, IDC_STRENGTH, TBM_GETPOS, 0, 0)); }
// The slider for the motion of very fast scenes, only with the even blend: steps of 10 %.
constexpr int kBlendSteps = 10, kBlendMax = 10;
static_assert(kBlendMotionMax == static_cast<double>(kBlendMax) / kBlendSteps);
int BlendPos(double v) { return std::clamp(static_cast<int>(std::lround(v * kBlendSteps)), 0, kBlendMax); }
int BlendSel(HWND dlg) { return static_cast<int>(SendDlgItemMessageW(dlg, IDC_BLEND_MOTION, TBM_GETPOS, 0, 0)); }
// strength: 0 for Off.
void ShowBlend(HWND dlg, const RatioShares& shares, double step, double strength) {
    // Relative to the strength; what comes out of it follows in brackets if it differs.
    const int pos = BlendSel(dlg);
    std::wstring text = pos <= 0 ? L"Off" : std::to_wstring(pos * 100 / kBlendSteps) + L"%";
    if (pos > 0 && strength > 0) {
        double result = pos * strength / kBlendSteps;
        // During playback also with the limits for the frames made (SharedStrength).
        const ShareLevel level = PickShare(shares.Get(step), step);
        if (step > 0 && step <= 0.5 && !WholeRatio(step, 1.0) && level.share < 1.0 && result > 0) result = SharedStrength(result, level.share, step);
        const long percent = std::lround(100.0 * result);
        if (percent != pos * 100 / kBlendSteps) text += L" (" + std::to_wstring(percent) + L"%)";
    }
    wchar_t old[32] = L"";
    GetDlgItemTextW(dlg, IDC_BLEND_MOTION_TEXT, old, 32);
    if (text != old) SetDlgItemTextW(dlg, IDC_BLEND_MOTION_TEXT, text.c_str());
    const BOOL on = IsDlgButtonChecked(dlg, IDC_FAST_BLEND) == BST_CHECKED;
    for (const int id : {IDC_BLEND_MOTION, IDC_BLEND_MOTION_LABEL, IDC_BLEND_MOTION_TEXT}) EnableWindow(GetDlgItem(dlg, id), on);
}
const wchar_t* const kResNames[kNetworkResolutionCount] = {
    L"0.5 (UHD: 1920, FHD: 960 wide)",      L"0.4375 (UHD: 1680, FHD: 840 wide)",       L"0.375 (UHD: 1440, FHD: 720 wide)",
    L"0.3125 (UHD: 1200, FHD: 600 wide)",   L"0.28125 (UHD: 1080, FHD: 540 wide)",      L"0.25 (UHD: 960, FHD: 480 wide)",
    L"0.21875 (UHD: 840, FHD: 420 wide, default)",   L"0.1875 (UHD: 720, FHD: 360 wide)"};
// With the size for FHD doubled.
const wchar_t* const kResNamesDouble[kNetworkResolutionCount] = {
    L"0.5 (UHD and FHD: 1920 wide)",        L"0.4375 (UHD and FHD: 1680 wide)",         L"0.375 (UHD and FHD: 1440 wide)",
    L"0.3125 (UHD and FHD: 1200 wide)",     L"0.28125 (UHD and FHD: 1080 wide)",        L"0.25 (UHD and FHD: 960 wide)",
    L"0.21875 (UHD and FHD: 840 wide, default)",     L"0.1875 (UHD and FHD: 720 wide)"};
const wchar_t* const kSpacingNames[kSpacingCount - 1] = {L"Film rate (default)", L"Half output rate (smoother)"};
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

// What the options do: the text for the control, its label and its value.
struct Tip {
    int ids[3];
    const wchar_t* text;
};
const Tip kTips[] = {
    {{IDC_STRENGTH, IDC_STRENGTH_LABEL, IDC_STRENGTH_TEXT},
     L"How smooth motion becomes. Low values keep more of the film's motion, Maximum is fully smooth. "
     L"Minimum leaves the least motion that is possible. Off shows only the film frames, evenly blended where the rates need it.\n\n"
     L"In the player Ctrl+Shift+Page Up and Page Down change it by one step, Ctrl+Shift+End switches it off and on.\n\nDefault: Maximum"},
    {{IDC_SPACING, IDC_SPACING_LABEL},
     L"Where the film rate does not fit into the output rate a whole number of times, as with 24 to 60, 25 to 60 or 24 to 50 fps, a reduced "
     L"strength alone would leave an uneven rhythm such as 3:2 pulldown. This sets the rate whose even judder is left instead. "
     L"The output always has the full output rate.\n\n"
     L"Film rate: slow around every film frame, fast between them. Even, and keeps the film's motion. The lowest strengths (below about "
     L"20% with 24 to 60) have the most judder, in less regular steps.\n"
     L"Half output rate: every second output frame is fully interpolated. Even and smoother, but fewer original frames. At 0% it is motion at half the output rate.\n\n"
     L"No effect at Off, at Maximum, where the rates fit (24 to 48 or 120, 25 to 50) and below twice the film rate.\n\nDefault: Film rate"},
    {{IDC_NETWORK_RES, IDC_NETWORK_RES_LABEL},
     L"Size of the picture in which the network looks for motion. The output keeps its full resolution. Higher values keep thin "
     L"objects in front of fast motion intact but cost far more GPU time.\n\n"
     L"If playback is not smooth, choose a smaller value. The first use of a value takes a few seconds.\n\nDefault: 0.21875"},
    {{IDC_MAX_FPS, IDC_MAX_FPS_LABEL},
     L"Upper limit of the output rate. The output rate is the display's refresh rate divided by the smallest whole number that keeps "
     L"it within this limit, for example 60 fps at 120 Hz and 48 fps at 144 Hz.\n\n"
     L"Higher rates make motion finer but cost more time here and in the renderer.\n\nDefault: 60 fps"},
    {{IDC_DOUBLE_FHD},
     L"On: videos up to 1920x1080 get the same network size as UHD, for better motion.\n"
     L"Off: half of that size, for less GPU load.\n\nDefault: on"},
    {{IDC_CAMERA},
     L"Finds the motion of the camera and lets the background follow it exactly, so that slow pans stay steady.\n\nDefault: on"},
    {{IDC_KEEP_GRAIN},
     L"Keeps film grain in place instead of moving it along with the picture, where it would swim or smear. "
     L"Without visible grain it does nothing. Costs a little GPU time.\n\nDefault: on"},
    {{IDC_SOFT_EDGES},
     L"In fast scenes, softens the borders between objects that move differently. This makes flickering hard edges less "
     L"visible.\n\nDefault: on"},
    {{IDC_REPAIR},
     L"Fewer torn and distorted objects in fast scenes, such as a motorbike racing past.\n\n"
     L"A second, smaller network also looks for the motion. It sees less detail, but finds movements that are too large for the set "
     L"network. Its result is used only where it fits the film frames better; the rest of the picture stays as it is.\n\n"
     L"Costs clearly more GPU time in fast scenes, and some video memory. If playback is not smooth there, switch this off or choose a smaller "
     L"network resolution above. The first use takes a few seconds.\n\nDefault: on"},
    {{IDC_FAST_BLEND},
     L"In very fast scenes, where interpolation makes the most errors, only a part of the output frames is interpolated. The others are "
     L"untouched film frames. The two sliders below set how many are interpolated and how far they move.\n\nDefault: off"},
    {{IDC_BLEND_SHARE, IDC_BLEND_SHARE_LABEL, IDC_BLEND_SHARE_TEXT},
     L"How many of the output frames are interpolated in very fast scenes. Fewer frames mean fewer artifacts, more frames smoother motion.\n\n"
     L"The levels depend on the film's rate and the output rate, and each ratio of the two keeps its own setting. Can only be set during "
     L"playback, and only if there is more than one level. Where the rates do not fit, as with 24 to 60 fps, the frames are placed as with \"Film rate\", and "
     L"fewer frames also limit the strength.\n\nDefault: about the middle"},
    {{IDC_BLEND_MOTION, IDC_BLEND_MOTION_LABEL, IDC_BLEND_MOTION_TEXT},
     L"How far the picture moves in very fast scenes, relative to the strength at the top. The result, which \"Interpolated frames\" can limit, is shown in brackets. "
     L"Lower values: fewer artifacts, but less smooth motion. Off: film frames only, evenly blended where the rates need "
     L"it.\n\nDefault: 100%"},
    {{IDC_NATIVE_LABEL},
     L"Passes the frames on as textures that stay on the GPU instead of copying them through memory. If the decoder or the renderer does not "
     L"support it, memory is used."},
    {{IDC_NATIVE_INPUT},
     L"Takes the frames from the decoder as textures on the GPU. Needs LAV Video with the hardware decoder \"D3D11\" and the device "
     L"\"Automatic (Native)\"; otherwise the frames come through memory. Takes effect with the next video.\n\nDefault: on"},
    {{IDC_NATIVE_OUTPUT},
     L"Hands the finished frames to the renderer as textures on the GPU. If the renderer does not support it, they go through memory. "
     L"Takes effect with the next video.\n\nDefault: on"},
    {{IDC_LOG},
     L"Writes rates, settings and errors to filmfi.log, for finding problems.\n\nDefault: off"},
    {{IDC_LOG_PAIRS},
     L"Also writes the measurements and the decision for every pair of film frames. The file grows quickly. Only together with "
     L"\"Write a log file\".\n\nDefault: off"},
    {{IDC_OPEN_LOG}, L"Opens the folder of the log file."},
    {{IDC_SHOW_KIND},
     L"Shows at the right of the picture what every output frame is: film frame, interpolated or blended. "
     L"Ctrl+J in the player switches it on and off for the current film.\n\nDefault: off"},
    {{IDC_TINT_CUTS},
     L"Colours the picture where it is not interpolated as usual, until the next film frame:\n"
     L"Red: cut\nYellow: abrupt change (flash, new pose)\nBlue: motion unclear\nGreen border: very fast scene\n\nDefault: off"},
};

std::wstring EnvOverrides() {
    std::wstring s;
    for (const wchar_t* name : {L"FILMFI_MODE", L"FILMFI_NETWORK_RES", L"FILMFI_MAX_FPS", L"FILMFI_LOG", L"FILMFI_CAMERA", L"FILMFI_CUSTOM", L"FILMFI_DOUBLE_FHD", L"FILMFI_FAST_BLEND", L"FILMFI_SHOW_KIND", L"FILMFI_TINT_CUTS", L"FILMFI_NATIVE_INPUT", L"FILMFI_NATIVE_OUTPUT", L"FILMFI_CLOCK_SYNC", L"FILMFI_SOFT_EDGES", L"FILMFI_REPAIR", L"FILMFI_KEEP_GRAIN", L"FILMFI_BLEND_MOTION", L"FILMFI_BLEND_SHARE", L"FILMFI_SPACING"}) {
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
    // The dialog's sliders need their common control class.
    INITCOMMONCONTROLSEX icc{sizeof(icc), ICC_BAR_CLASSES};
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
    strength_ = ModeStrength(s.mode, s.custom);
    strength_moved_ = false;
    SendDlgItemMessageW(m_Dlg, IDC_STRENGTH, TBM_SETPOS, TRUE, SliderPos(s.mode, s.custom));
    ShowStrength();
    Fill(m_Dlg, IDC_SPACING, kSpacingNames, kSpacingCount - 1, static_cast<int>(s.spacing) - 1);
    ShowSpacing();
    int res_sel = 0;  // for a value that is not in the list (tests): the default
    for (int i = 0; i < kNetworkResolutionCount; ++i)
        if (std::fabs(kNetworkResolutions[i] - Settings{}.network_res) < 1e-6) res_sel = i;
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
    CheckDlgButton(m_Dlg, IDC_CAMERA, s.camera ? BST_CHECKED : BST_UNCHECKED);
    CheckDlgButton(m_Dlg, IDC_FAST_BLEND, s.fast_blend ? BST_CHECKED : BST_UNCHECKED);
    CheckDlgButton(m_Dlg, IDC_SOFT_EDGES, s.soft_edges ? BST_CHECKED : BST_UNCHECKED);
    CheckDlgButton(m_Dlg, IDC_REPAIR, s.repair ? BST_CHECKED : BST_UNCHECKED);
    CheckDlgButton(m_Dlg, IDC_KEEP_GRAIN, s.keep_grain ? BST_CHECKED : BST_UNCHECKED);
    SendDlgItemMessageW(m_Dlg, IDC_BLEND_MOTION, TBM_SETRANGE, FALSE, MAKELPARAM(0, kBlendMax));
    SendDlgItemMessageW(m_Dlg, IDC_BLEND_MOTION, TBM_SETPAGESIZE, 0, 1);
    SendDlgItemMessageW(m_Dlg, IDC_BLEND_MOTION, TBM_SETPOS, TRUE, BlendPos(s.blend_motion));
    SendDlgItemMessageW(m_Dlg, IDC_BLEND_SHARE, TBM_SETPAGESIZE, 0, 1);
    ShowBlend(m_Dlg, shares_, share_step_, Strength());
    shares_ = s.blend_shares;
    share_step_ = -1;  // fills the slider
    share_moved_ = false;
    ShowShare();
    CheckDlgButton(m_Dlg, IDC_SHOW_KIND, s.show_kind ? BST_CHECKED : BST_UNCHECKED);
    CheckDlgButton(m_Dlg, IDC_TINT_CUTS, s.tint_events ? BST_CHECKED : BST_UNCHECKED);
    CheckDlgButton(m_Dlg, IDC_NATIVE_INPUT, s.native_input ? BST_CHECKED : BST_UNCHECKED);
    CheckDlgButton(m_Dlg, IDC_NATIVE_OUTPUT, s.native_output ? BST_CHECKED : BST_UNCHECKED);
    loading_ = false;
    UpdateStatus();
    AddTooltips();
    SetTimer(m_Dlg, kTimer, 500, nullptr);
    return S_OK;
}

HRESULT FilmFIPropertyPage::OnDeactivate() {
    KillTimer(m_Dlg, kTimer);
    if (tooltip_) DestroyWindow(tooltip_);
    tooltip_ = nullptr;
    return S_OK;
}

void FilmFIPropertyPage::AddTooltips() {
    if (tooltip_) return;
    tooltip_ = CreateWindowExW(WS_EX_TOPMOST, TOOLTIPS_CLASSW, nullptr, WS_POPUP | TTS_NOPREFIX | TTS_ALWAYSTIP, CW_USEDEFAULT,
                               CW_USEDEFAULT, CW_USEDEFAULT, CW_USEDEFAULT, m_Dlg, nullptr, g_hInst, nullptr);
    if (!tooltip_) return;
    RECT width{0, 0, 220, 0};  // dialog units; also makes the line breaks work
    MapDialogRect(m_Dlg, &width);
    SendMessageW(tooltip_, TTM_SETMAXTIPWIDTH, 0, width.right);
    SendMessageW(tooltip_, TTM_SETDELAYTIME, TTDT_AUTOPOP, 30000);
    for (const Tip& tip : kTips) {
        for (const int id : tip.ids) {
            const HWND control = id ? GetDlgItem(m_Dlg, id) : nullptr;
            if (!control) continue;
            TTTOOLINFOW tool{};
            tool.cbSize = TTTOOLINFOW_V1_SIZE;  // for players without common controls 6
            tool.hwnd = m_Dlg;
            tool.lpszText = const_cast<wchar_t*>(tip.text);
            tool.uFlags = TTF_SUBCLASS | TTF_IDISHWND;
            tool.uId = reinterpret_cast<UINT_PTR>(control);
            SendMessageW(tooltip_, TTM_ADDTOOLW, 0, reinterpret_cast<LPARAM>(&tool));
            // Labels and disabled controls get no mouse messages, the page does.
            tool.uFlags = TTF_SUBCLASS;
            tool.uId = static_cast<UINT_PTR>(id);
            GetWindowRect(control, &tool.rect);
            MapWindowPoints(nullptr, m_Dlg, reinterpret_cast<POINT*>(&tool.rect), 2);
            SendMessageW(tooltip_, TTM_ADDTOOLW, 0, reinterpret_cast<LPARAM>(&tool));
        }
    }
}

HRESULT FilmFIPropertyPage::OnApplyChanges() {
    Settings s = Settings::LoadStored();
    // Only if it was moved: a stored value between the steps stays.
    if (strength_moved_) {
        const int pos = StrengthSel(m_Dlg);
        s.mode = pos > 0 ? Mode::Custom : Mode::Off;
        if (pos > 0) s.custom = kStrengthSteps[pos - 1];
        strength_ = ModeStrength(s.mode, s.custom);
        strength_moved_ = false;
    }
    if (const int spacing = Sel(m_Dlg, IDC_SPACING); spacing >= 0) s.spacing = static_cast<Spacing>(spacing + 1);
    const int res = Sel(m_Dlg, IDC_NETWORK_RES);
    if (res >= 0) s.network_res = kNetworkResolutions[res];
    s.double_fhd = IsDlgButtonChecked(m_Dlg, IDC_DOUBLE_FHD) == BST_CHECKED;
    const int fps = Sel(m_Dlg, IDC_MAX_FPS);
    if (fps >= 0) s.max_fps = kMaxFpsChoices[fps];
    s.log = IsDlgButtonChecked(m_Dlg, IDC_LOG) == BST_CHECKED;
    s.log_pairs = IsDlgButtonChecked(m_Dlg, IDC_LOG_PAIRS) == BST_CHECKED;
    s.soft_edges = IsDlgButtonChecked(m_Dlg, IDC_SOFT_EDGES) == BST_CHECKED;
    s.repair = IsDlgButtonChecked(m_Dlg, IDC_REPAIR) == BST_CHECKED;
    s.keep_grain = IsDlgButtonChecked(m_Dlg, IDC_KEEP_GRAIN) == BST_CHECKED;
    if (const int pos = BlendSel(m_Dlg); pos != BlendPos(s.blend_motion)) s.blend_motion = static_cast<double>(pos) / kBlendSteps;
    if (share_moved_) s.blend_shares = shares_;
    share_moved_ = false;
    s.camera = IsDlgButtonChecked(m_Dlg, IDC_CAMERA) == BST_CHECKED;
    s.fast_blend = IsDlgButtonChecked(m_Dlg, IDC_FAST_BLEND) == BST_CHECKED;
    s.show_kind = IsDlgButtonChecked(m_Dlg, IDC_SHOW_KIND) == BST_CHECKED;
    s.tint_events = IsDlgButtonChecked(m_Dlg, IDC_TINT_CUTS) == BST_CHECKED;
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
            if (code == CBN_SELCHANGE || (code == BN_CLICKED && (id == IDC_LOG || id == IDC_LOG_PAIRS || id == IDC_SOFT_EDGES || id == IDC_REPAIR || id == IDC_KEEP_GRAIN || id == IDC_CAMERA || id == IDC_FAST_BLEND || id == IDC_SHOW_KIND || id == IDC_TINT_CUTS ||
                                                                              id == IDC_NATIVE_INPUT || id == IDC_NATIVE_OUTPUT))) {
                if (id == IDC_FAST_BLEND) {
                    ShowBlend(hwnd, shares_, share_step_, Strength());
                    ShowShare();
                }
                SetDirty();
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
                strength_moved_ = true;
                ShowStrength();
                ShowSpacing();
                ShowBlend(hwnd, shares_, share_step_, Strength());
                SetDirty();
                return TRUE;
            }
            if (lparam && reinterpret_cast<HWND>(lparam) == GetDlgItem(hwnd, IDC_BLEND_MOTION)) {
                ShowBlend(hwnd, shares_, share_step_, Strength());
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

void FilmFIPropertyPage::ShowSpacing() {
    // Without a video it can be set for the next one.
    FilmFIStatus st;
    bool none = false;  // as in PlaceFrame
    if (status_ && SUCCEEDED(status_->GetStatus(&st)) && st.streaming && st.output_fps > 0) {
        const double film = st.film_fps > 0 ? st.film_fps : st.source_fps;
        none = !st.converting || film > 0.5 * st.output_fps || WholeRatio(film, st.output_fps);
    }
    EnableWindow(GetDlgItem(m_Dlg, IDC_SPACING), !none && StrengthSel(m_Dlg) > 0 && Strength() < 1.0);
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
    // Nothing to choose with a single level (24 to 48, 25 to 50) or without a video: the whole line is grey.
    for (const int id : {IDC_BLEND_SHARE, IDC_BLEND_SHARE_LABEL, IDC_BLEND_SHARE_TEXT}) EnableWindow(GetDlgItem(m_Dlg, id), moves && last > 0);
    ShowBlend(m_Dlg, shares_, share_step_, Strength());
}

double FilmFIPropertyPage::Strength() const {
    if (!strength_moved_) return strength_;
    const int pos = StrengthSel(m_Dlg);
    return pos > 0 ? kStrengthSteps[pos - 1] : 0.0;
}

void FilmFIPropertyPage::ShowStrength() {
    SetDlgItemTextW(m_Dlg, IDC_STRENGTH_TEXT, StrengthLabel(StrengthSel(m_Dlg) <= 0 ? Mode::Off : Mode::Custom, Strength(), L"%").c_str());
}

void FilmFIPropertyPage::FollowKeys() {
    const Settings s = Settings::LoadStored();
    const double strength = ModeStrength(s.mode, s.custom);
    if (strength == strength_) return;
    strength_ = strength;
    strength_moved_ = false;
    SendDlgItemMessageW(m_Dlg, IDC_STRENGTH, TBM_SETPOS, TRUE, SliderPos(s.mode, s.custom));
    ShowStrength();
}

void FilmFIPropertyPage::UpdateStatus() {
    FollowKeys();
    ShowSpacing();
    ShowShare();
    FilmFIStatus st;
    std::wstring text = EnvOverrides();
    if (!text.empty()) text += L"\n";
    if (!status_ || FAILED(status_->GetStatus(&st)) || !st.streaming) {
        text += L"Not playing. The status appears here while FilmFI is part of a running graph.\n";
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
        swprintf_s(buf, L"Frame %dx%d, network %.5g = %dx%d, strength %s, %s.\n", st.width, st.height, st.network_res,
                   st.net_width, st.net_height, StrengthLabel(st.mode == 0 ? Mode::Off : Mode::Custom, st.strength, L"%").c_str(),
                   st.engine == 1 && st.build_progress >= 0 ? L"building the engines" : EngineName(st.engine));
        text += buf;
        const bool building = st.engine == 1 && st.build_progress >= 0;
        if (building) {
            swprintf_s(buf, L"Building: %.0f %% (first use of this size and network, a few seconds; the source frames "
                            L"are shown meanwhile).\n",
                       st.build_progress * 100.0);
            text += buf;
        }
        if (!failed) {
            swprintf_s(buf, L"Output frames: %llu, interpolated %llu, blended %llu, held (cuts) %llu.\n", st.delivered,
                       st.interpolated, st.blended, st.held_back);
            text += buf;
        }
        if (!failed && !building) {  // the field has room for one of them
            const double budget = st.film_fps > 0 ? 1000 / st.film_fps : 0;
            if (st.ms_film >= 0 && budget > 0) {
                swprintf_s(buf, L"Load: %.1f of %.1f ms per film frame (%.0f %%).\n", st.ms_film, budget, 100 * st.ms_film / budget);
                text += buf;
            }
            swprintf_s(buf, L"Input: %s, output: %s.\n", st.native_input ? L"D3D11 native" : L"memory",
                       st.native_output ? L"D3D11 native" : L"memory");
            text += buf;
        }
    }
    SetDlgItemTextW(m_Dlg, IDC_STATUS, text.c_str());
}

}  // namespace filmfi
