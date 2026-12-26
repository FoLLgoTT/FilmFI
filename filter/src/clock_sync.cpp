#include "clock_sync.h"

#include <mmdeviceapi.h>
#include <objbase.h>

#include <algorithm>
#include <cmath>
#include <cwchar>

namespace filmfi {

void ClockFit::Reset() {
    samples_.clear();
    rate_ = mean_c_ = mean_n_ = 0;
    misses_ = 0;
}

bool ClockFit::Add(double qpc, double clock, double nominal_hz) {
    if (nominal_hz <= 0) return false;
    if (nominal_hz != hz_) Reset();
    hz_ = nominal_hz;
    if (!samples_.empty()) {
        // The number of refreshes since the last sample: at first from the nominal rate, which may be off by 0.2 %
        // and tells it only over a short gap; after 1.5 s from the measured one, so that at high refresh
        // rates a missed sample does not end the fit either.
        const Sample &first = samples_.front(), &last = samples_.back();
        const double gap = qpc - last.qpc, measured = last.qpc - first.qpc;
        const bool exact = measured >= 1.5;
        const double hz = exact ? (last.n - first.n) / measured : nominal_hz;
        const double passed = gap * hz, whole = std::round(passed);
        if (gap < 0 || gap > 2 || (!exact && passed > (std::max)(100.0, 0.4 * nominal_hz))) {
            Reset();
        } else {
            const double n = last_n_ + whole;
            bool fits = whole >= 1 && std::fabs(passed - whole) < (exact ? 0.2 : 0.3);  // else woken late
            // The clock jumped or stood still (pause, seek, another sound device).
            // The clock itself is unsteady by up to some 2 ms, whatever the refresh rate.
            const double most = (std::max)(0.5, 0.003 * nominal_hz);
            if (fits && samples_.size() >= 20) fits = std::fabs(Refresh(clock) - n) < most;
            else if (fits) fits = std::fabs((clock - last.clock) * nominal_hz - (n - last.n)) < most;
            if (!fits) {
                if (++misses_ >= 4) Reset();
                return false;
            }
            last_n_ = n;
        }
    }
    if (samples_.empty()) last_n_ = 0;
    misses_ = 0;
    samples_.push_back({qpc, clock, last_n_});
    while (span() > kWindow) samples_.pop_front();
    Fit();
    if (const size_t step = Step()) {
        samples_.erase(samples_.begin(), samples_.begin() + step);
        Fit();
    }
    return true;
}

bool ClockFit::Unsure() const {
    return !samples_.empty() && std::fabs(Refresh(samples_.back().clock) - samples_.back().n) > 0.0025 * hz_;
}

// The sound device's clock takes over some 3 s after the start and may step then, also later (it ran empty): 25 to
// 105 ms in the recordings of 26 Dec 2026, but nothing says it is never less than the half refresh Add() notices.
// So for every sample a line with a step before it is compared with the line without. Without a step these
// recordings (unsteady by 0.5 ms rms) give up to 1.9 ms over 20 samples and up to 1.0 ms over 100.
size_t ClockFit::Step() const {
    constexpr size_t kSide = 5;  // samples before and after it
    const size_t count = samples_.size();
    if (count < 20) return 0;
    double cc = 0, sse = 0;
    for (const Sample& s : samples_) {
        const double r = s.n - Refresh(s.clock);
        cc += (s.clock - mean_c_) * (s.clock - mean_c_);
        sse += r * r;
    }
    if (cc <= 0) return 0;
    double sum_c = 0, sum_r = 0, best = 0, step = 0;
    size_t at = 0;
    for (size_t k = count - 1; k >= kSide; --k) {
        const double after = static_cast<double>(count - k);
        sum_c += samples_[k].clock - mean_c_;
        sum_r += samples_[k].n - Refresh(samples_[k].clock);
        if (count - k < kSide) continue;
        const double u = after - after * after / static_cast<double>(count) - sum_c * sum_c / cc;
        if (u <= 0) continue;
        const double gain = sum_r * sum_r / u;  // less squared error with the step
        if (gain > best) {
            best = gain;
            step = sum_r / u;
            at = k;
        }
    }
    const double least = (count < 100 ? 0.0025 : 0.0015) * hz_;
    const double noise = (std::max)(sse - best, 0.0) / static_cast<double>(count - 3);
    return std::fabs(step) > least && best > 36 * noise ? at : 0;  // 6 sigma
}

void ClockFit::Fit() {
    const double count = static_cast<double>(samples_.size());
    double c = 0, n = 0;
    for (const Sample& s : samples_) { c += s.clock; n += s.n; }
    mean_c_ = c / count;
    mean_n_ = n / count;
    double cc = 0, cn = 0;
    for (const Sample& s : samples_) {
        cc += (s.clock - mean_c_) * (s.clock - mean_c_);
        cn += (s.clock - mean_c_) * (s.n - mean_n_);
    }
    rate_ = cc > 0 ? cn / cc : hz_;
}

bool DisplayClock::Measure(double nominal_hz, double due, Result* r) {
    std::lock_guard<std::mutex> lock(mu_);
    if (!has_known_ || nominal_hz != hz_) return false;
    *r = {known_, 0, -1};
    if (fit_.samples() < kPhaseSamples) return true;
    const double at = fit_.Refresh(due, hz_ * (1 + known_)), frac = at - std::floor(at);
    // How much later the frames should come; a larger correction makes them come earlier.
    const double later = (0.5 - frac) / hz_;
    r->steer = -std::clamp(later / kPhaseSeconds, -kMaxPhaseCorrection, kMaxPhaseCorrection);
    r->phase = frac;
    return true;
}

void DisplayClock::SetKnown(double nominal_hz, double correction) {
    std::lock_guard<std::mutex> lock(mu_);
    hz_ = nominal_hz;
    has_known_ = std::fabs(correction) <= kMaxCorrection;
    known_ = has_known_ ? correction : 0;
    known_span_ = has_known_ ? kGoodSpan : 0;
}

void DisplayClock::Restart() {
    std::lock_guard<std::mutex> lock(mu_);
    fit_.Reset();
    ++restarts_;
}

unsigned DisplayClock::restarts() {
    std::lock_guard<std::mutex> lock(mu_);
    return restarts_;
}

bool DisplayClock::AddSample(double qpc, double clock, unsigned restarts) {
    std::lock_guard<std::mutex> lock(mu_);
    if (restarts != restarts_) return false;
    if (!fit_.Add(qpc, clock, hz_) || !fit_.Valid() || fit_.Unsure()) return false;
    const double c = fit_.rate() / hz_ - 1, span = (std::min)(fit_.span(), kGoodSpan);
    if (std::fabs(c) > kMaxCorrection) return false;
    if (has_known_ && span < known_span_ && std::fabs(c - known_) < kOtherDevice) return false;
    known_ = c;
    known_span_ = span;
    has_known_ = true;
    return true;
}

namespace {

constexpr const wchar_t* kStore = L"Software\\FilmFI\\DisplayClock";

// The monitor's own name (connection and model), not that of the desktop's display number.
std::wstring MonitorName(HMONITOR monitor) {
    MONITORINFOEXW info{};
    info.cbSize = sizeof(info);
    if (!GetMonitorInfoW(monitor, &info)) return {};
    DISPLAY_DEVICEW device{};
    device.cb = sizeof(device);
    if (!EnumDisplayDevicesW(info.szDevice, 0, &device, EDD_GET_DEVICE_INTERFACE_NAME)) return {};
    return device.DeviceID;
}

// The clock is usually the sound renderer; which device it plays on it does not tell, so the default one
// stands for it. With another device the measurement replaces the stored value after 30 s.
std::wstring ClockName(IReferenceClock* clock) {
    std::wstring name;
    Microsoft::WRL::ComPtr<IPersist> persist;
    CLSID id{};
    wchar_t buf[64];
    if (SUCCEEDED(clock->QueryInterface(IID_PPV_ARGS(&persist))) && SUCCEEDED(persist->GetClassID(&id)) &&
        StringFromGUID2(id, buf, 64))
        name = buf;
    Microsoft::WRL::ComPtr<IMMDeviceEnumerator> devices;
    Microsoft::WRL::ComPtr<IMMDevice> device;
    LPWSTR text = nullptr;
    if (SUCCEEDED(CoCreateInstance(__uuidof(MMDeviceEnumerator), nullptr, CLSCTX_ALL, IID_PPV_ARGS(&devices))) &&
        SUCCEEDED(devices->GetDefaultAudioEndpoint(eRender, eConsole, &device)) && SUCCEEDED(device->GetId(&text))) {
        name += L" ";
        name += text;
        CoTaskMemFree(text);
    }
    return name;
}

bool Load(const std::wstring& key, double* correction) {
    wchar_t buf[64] = {};
    DWORD size = sizeof(buf) - sizeof(wchar_t);
    if (RegGetValueW(HKEY_CURRENT_USER, kStore, key.c_str(), RRF_RT_REG_SZ, nullptr, buf, &size) != ERROR_SUCCESS) return false;
    wchar_t* end = nullptr;
    *correction = wcstod(buf, &end) * 1e-6;
    return end != buf && std::isfinite(*correction);
}

void Store(const std::wstring& key, double correction) {
    wchar_t buf[64];
    const int n = swprintf_s(buf, L"%.2f", correction * 1e6);  // ppm
    RegSetKeyValueW(HKEY_CURRENT_USER, kStore, key.c_str(), REG_SZ, buf, (n + 1) * sizeof(wchar_t));
}

}  // namespace

void DisplayClock::Start(IReferenceClock* clock) {
    clock_name_ = clock ? ClockName(clock) : std::wstring();
    monitor_ = nullptr;
    output_.Reset();
    std::lock_guard<std::mutex> lock(mu_);
    fit_.Reset();
}

void DisplayClock::SetDisplay(HMONITOR monitor, double nominal_hz) {
    if (!monitor || nominal_hz <= 0 || (monitor == monitor_ && nominal_hz == hz_)) return;
    monitor_ = monitor;
    output_.Reset();
    retry_ = stored_ = 0;
    wchar_t rate[32];
    swprintf_s(rate, L" %.3f Hz ", nominal_hz);
    const std::wstring key = MonitorName(monitor) + rate + clock_name_;
    {
        std::lock_guard<std::mutex> lock(mu_);
        fit_.Reset();
        if (key == key_ && has_known_ && nominal_hz == hz_) return;  // the same devices as before
    }
    key_ = key;
    double correction = kMaxCorrection * 2;  // none
    Load(key, &correction);
    SetKnown(nominal_hz, correction);
}

void DisplayClock::Sample(IReferenceClock* clock) {
    if (!clock || !monitor_) return;
    if (!output_) {
        if (GetTickCount64() < retry_) return;
        retry_ = GetTickCount64() + 5000;
        Microsoft::WRL::ComPtr<IDXGIFactory1> factory;
        if (FAILED(CreateDXGIFactory1(IID_PPV_ARGS(&factory)))) return;
        Microsoft::WRL::ComPtr<IDXGIAdapter1> adapter;
        for (UINT a = 0; !output_ && factory->EnumAdapters1(a, adapter.ReleaseAndGetAddressOf()) == S_OK; ++a) {
            Microsoft::WRL::ComPtr<IDXGIOutput> out;
            for (UINT i = 0; adapter->EnumOutputs(i, out.ReleaseAndGetAddressOf()) == S_OK; ++i) {
                DXGI_OUTPUT_DESC desc{};
                if (SUCCEEDED(out->GetDesc(&desc)) && desc.Monitor == monitor_) { output_ = out; break; }
            }
        }
        if (!output_) return;
    }
    if (FAILED(output_->WaitForVBlank())) {
        output_.Reset();
        return;
    }
    LARGE_INTEGER f, before, after;
    REFERENCE_TIME now = 0;
    const unsigned before_restart = restarts();
    QueryPerformanceFrequency(&f);
    QueryPerformanceCounter(&before);
    if (FAILED(clock->GetTime(&now))) return;
    QueryPerformanceCounter(&after);
    if (after.QuadPart - before.QuadPart > f.QuadPart / 1000) return;  // interrupted in between
    if (!AddSample(static_cast<double>(before.QuadPart) / static_cast<double>(f.QuadPart), now / 1e7, before_restart)) return;
    if (stored_ && GetTickCount64() - stored_ < 60'000) return;
    stored_ = GetTickCount64();
    Store(key_, known_);  // only this thread changes it
}

}  // namespace filmfi
