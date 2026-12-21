// Property page of the filter: edits the stored settings (settings.h) and shows the live status
// of a running filter (IFilmFIStatus), refreshed twice a second.
#pragma once

#include <streams.h>

#include "filmfi_status.h"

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
    void UpdateStatus();

    IFilmFIStatus* status_ = nullptr;
    bool loading_ = false;  // filling the controls; no dirty flag
};

}  // namespace filmfi
