#include "build_overlay.h"

#include "filmfi_filter.h"  // FrameFormat

#include <algorithm>
#include <cmath>

namespace filmfi {

void BuildOverlay::RenderText(const std::wstring& text, int width, int height, int lines) {
    if (text == text_ && width == mask_w_ && height == mask_h_) return;
    text_ = text;
    mask_w_ = width;
    mask_h_ = height;
    mask_.assign(static_cast<size_t>(width) * height, 0);

    HDC dc = CreateCompatibleDC(nullptr);
    if (!dc) return;
    BITMAPINFO bi{};
    bi.bmiHeader.biSize = sizeof(bi.bmiHeader);
    bi.bmiHeader.biWidth = width;
    bi.bmiHeader.biHeight = -height;  // top-down
    bi.bmiHeader.biPlanes = 1;
    bi.bmiHeader.biBitCount = 32;
    bi.bmiHeader.biCompression = BI_RGB;
    void* bits = nullptr;
    HBITMAP bmp = CreateDIBSection(dc, &bi, DIB_RGB_COLORS, &bits, nullptr, 0);
    if (!bmp || !bits) {
        if (bmp) DeleteObject(bmp);
        DeleteDC(dc);
        return;
    }
    HGDIOBJ old_bmp = SelectObject(dc, bmp);
    HFONT font = CreateFontW(-(height / lines * 3 / 4), 0, 0, 0, FW_SEMIBOLD, FALSE, FALSE, FALSE, DEFAULT_CHARSET,
                             OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS, ANTIALIASED_QUALITY, DEFAULT_PITCH, L"Segoe UI");
    HGDIOBJ old_font = SelectObject(dc, font);
    RECT r{0, 0, width, height};
    FillRect(dc, &r, static_cast<HBRUSH>(GetStockObject(BLACK_BRUSH)));
    SetTextColor(dc, RGB(255, 255, 255));
    SetBkMode(dc, TRANSPARENT);
    size_t from = 0;
    for (int i = 0; i < lines; ++i) {
        const size_t to = (std::min)(text.find(L'\n', from), text.size());
        RECT line{0, height / lines * i, width, height / lines * (i + 1)};
        DrawTextW(dc, text.c_str() + from, static_cast<int>(to - from), &line,
                  DT_CENTER | DT_VCENTER | DT_SINGLELINE | DT_NOPREFIX | DT_END_ELLIPSIS);
        from = (std::min)(to + 1, text.size());
    }
    GdiFlush();
    const auto* px = static_cast<const uint8_t*>(bits);
    for (size_t i = 0; i < mask_.size(); ++i) mask_[i] = px[i * 4 + 1];  // green channel = coverage
    SelectObject(dc, old_font);
    SelectObject(dc, old_bmp);
    DeleteObject(font);
    DeleteObject(bmp);
    DeleteDC(dc);
}

void BuildOverlay::Draw(BYTE* frame, const FrameFormat& f, int visible_height, Transfer transfer,
                        const std::wstring& text, double progress) {
    if (!frame || !f.valid || f.planar_420_vu || f.width < 320 || visible_height < 240) return;
    const bool wide = f.bytes_per_px == 2;  // P010/P016: 16-bit samples, 10-bit values in the top bits
    // Levels as 10-bit limited-range codes: black 64, text and bar white, panel darkening.
    double white = 0;
    switch (transfer) {
        case Transfer::PQ: white = 64 + 0.51 * 876; break;   // about 100 nits
        case Transfer::HLG: white = 64 + 0.60 * 876; break;  // below reference white
        default: white = 64 + 0.80 * 876; break;
    }
    const double kBlack = 64, kNeutral = 512, kDim = 0.3;

    const int W = f.width, H = visible_height;
    const bool bar = progress >= 0;
    const int lines = 1 + static_cast<int>(std::count(text.begin(), text.end(), L'\n'));
    const int text_h = ((std::max)(20, W / 60) & ~1) * lines;
    const int bar_h = bar ? (std::max)(6, W / 240) & ~1 : 0;
    const int pad = text_h / lines / 3 & ~1;
    // 60 % of the width; more in small videos, where the text has a minimum size.
    const int panel_w = (std::min)(W * 95 / 100, (std::max)(W * 6 / 10, text_h / lines * 36)) & ~1;
    const int panel_h = (text_h + bar_h + (bar ? 3 : 2) * pad) & ~1;
    const int x0 = ((W - panel_w) / 2) & ~1;
    const int y0 = (H - H / 12 - panel_h) & ~1;
    if (y0 < 0) return;

    RenderText(text, panel_w - 2 * pad, text_h, lines);

    const int bar_x0 = x0 + pad, bar_x1 = x0 + panel_w - pad;
    const int bar_y0 = y0 + 2 * pad + text_h, bar_y1 = bar_y0 + bar_h;
    const int fill_x = bar_x0 + static_cast<int>((bar_x1 - bar_x0) * (std::clamp)(progress, 0.0, 1.0));
    const int border = (std::max)(1, bar_h / 6);

    // Luma level of a panel pixel from its old value (10-bit).
    auto shade = [&](int x, int y, double v) {
        double out = kBlack + (v - kBlack) * kDim;
        const int tx = x - (x0 + pad), ty = y - (y0 + pad);
        if (tx >= 0 && ty >= 0 && tx < mask_w_ && ty < mask_h_) {
            const double a = mask_[static_cast<size_t>(ty) * mask_w_ + tx] / 255.0;
            out += (white - out) * a;
        }
        if (y >= bar_y0 && y < bar_y1 && x >= bar_x0 && x < bar_x1) {
            const bool edge = y < bar_y0 + border || y >= bar_y1 - border || x < bar_x0 + border || x >= bar_x1 - border;
            if (x < fill_x) out = white * 0.85 + kBlack * 0.15;
            else if (edge) out = white * 0.6 + kBlack * 0.4;
        }
        return out;
    };

    BYTE* luma = frame;
    for (int y = y0; y < y0 + panel_h; ++y) {
        BYTE* row = luma + static_cast<size_t>(y) * f.stride;
        for (int x = x0; x < x0 + panel_w; ++x) {
            if (wide) {
                auto* p = reinterpret_cast<uint16_t*>(row) + x;
                const double v = shade(x, y, (*p >> 6));
                *p = static_cast<uint16_t>(std::lround((std::clamp)(v, 0.0, 1023.0)) << 6);
            } else {
                const double v = shade(x, y, row[x] * 4.0);
                row[x] = static_cast<BYTE>(std::lround((std::clamp)(v, 0.0, 1023.0) / 4.0));
            }
        }
    }
    // Chroma: towards grey (the panel and its text are neutral).
    BYTE* chroma = frame + static_cast<size_t>(f.stride) * f.height;
    for (int y = y0 / 2; y < (y0 + panel_h) / 2; ++y) {
        BYTE* row = chroma + static_cast<size_t>(y) * f.stride;
        for (int x = x0; x < x0 + panel_w; ++x) {  // x indexes interleaved Cb, Cr samples
            if (wide) {
                auto* p = reinterpret_cast<uint16_t*>(row) + x;
                const double v = kNeutral + ((*p >> 6) - kNeutral) * kDim * 0.5;
                *p = static_cast<uint16_t>(std::lround(v) << 6);
            } else {
                const double v = kNeutral + (row[x] * 4.0 - kNeutral) * kDim * 0.5;
                row[x] = static_cast<BYTE>(std::lround(v / 4.0));
            }
        }
    }
}

}  // namespace filmfi
