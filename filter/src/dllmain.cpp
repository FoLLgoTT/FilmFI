// DLL entry, class factory templates and registration for filmfi.ax.
#include <streams.h>

#include <initguid.h>  // defines CLSID_FilmFI in this translation unit

#include "filmfi_filter.h"
#include "property_page.h"

using filmfi::CLSID_FilmFI;
using filmfi::CLSID_FilmFIPropertyPage;

static const AMOVIESETUP_MEDIATYPE kPinTypes[] = {
    {&MEDIATYPE_Video, &MEDIASUBTYPE_NULL},
};

static const AMOVIESETUP_PIN kPins[] = {
    {const_cast<LPWSTR>(L"In"), FALSE, FALSE, FALSE, FALSE, &CLSID_NULL, nullptr, 1, kPinTypes},
    {const_cast<LPWSTR>(L"Out"), FALSE, TRUE, FALSE, FALSE, &CLSID_NULL, nullptr, 1, kPinTypes},
};

// MERIT_DO_NOT_USE: the filter is never inserted automatically; the player adds it explicitly
// (e.g. MPC-HC/MPC-BE "External Filters" set to "Prefer").
static const AMOVIESETUP_FILTER kFilter = {&CLSID_FilmFI, filmfi::kFilterName, MERIT_DO_NOT_USE, 2, kPins};

CFactoryTemplate g_Templates[] = {
    {filmfi::kFilterName, &CLSID_FilmFI, filmfi::FilmFIFilter::CreateInstance, nullptr, &kFilter},
    {L"FilmFI property page", &CLSID_FilmFIPropertyPage, filmfi::FilmFIPropertyPage::CreateInstance, nullptr, nullptr},
};
int g_cTemplates = sizeof(g_Templates) / sizeof(g_Templates[0]);

STDAPI DllRegisterServer() { return AMovieDllRegisterServer2(TRUE); }
STDAPI DllUnregisterServer() { return AMovieDllRegisterServer2(FALSE); }

extern "C" BOOL WINAPI DllEntryPoint(HINSTANCE, ULONG, LPVOID);

BOOL APIENTRY DllMain(HANDLE module, DWORD reason, LPVOID reserved) {
    return DllEntryPoint(static_cast<HINSTANCE>(module), reason, reserved);
}
