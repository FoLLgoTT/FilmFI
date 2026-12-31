// Property page of the filter: edits the stored settings (settings.h) and shows the live status
// of a running filter (IFilmFIStatus), refreshed twice a second.
#pragma once

#include <streams.h>

#include "filmfi_status.h"
#include "policy.h"  // RatioShares

namespace filmfi {

class FilmFIPropertyPage : public CBasePropertyPage {
public:
    static CUnknown* WINAPI CreateInstance(LPUNKNOWN outer, HRESULT* hr);

private:
    FilmFIPropertyPage(LPUNKNOWN outer, HRESULT* hr);

    HRESULT OnConnect(IUnknown* unknown) override;
    HRESULT OnDisconnect() override;
    HRESULT OnActivate() override;
    HRESULT OnDeactivate() override;
    HRESULT OnApplyChanges() override;
    INT_PTR OnReceiveMessage(HWND hwnd, UINT msg, WPARAM wparam, LPARAM lparam) override;

    void SetDirty();
    double Strength() const;  // of the slider: the stored one as long as it is not moved; 0 for Off
    void ShowStrength();
    void FollowKeys();  // the keys in the player change the stored strength
    void UpdateStatus();
    void AddTooltips();
    void ShowSpacing();  // Settings::spacing can only be chosen where it changes something
    void ShowShare();  // slider and text of Settings::blend_shares for the rates being played

    IFilmFIStatus* status_ = nullptr;
    RatioShares shares_;        // as set on the page
    double share_step_ = -1;    // rates the slider was filled for: source / output, 0: no video
    double strength_ = 0;       // the stored strength (ModeStrength) when it was last read; it can lie between the slider's steps
    bool strength_moved_ = false;  // the slider, since then
    bool share_moved_ = false;
    HWND tooltip_ = nullptr;    // of all options, while the page is active
    bool loading_ = false;  // filling the controls; no dirty flag
};

}  // namespace filmfi
