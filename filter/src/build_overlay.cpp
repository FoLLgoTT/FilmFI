#include "build_overlay.h"

#include "filmfi_filter.h"  // FrameFormat

#include <algorithm>
#include <cmath>

namespace filmfi {

namespace {

// Place of the graph in the area of the text, below its lines (pixels).
constexpr int kGraphLines = 4;  // height in lines of text
constexpr int kColumn = 4;  // where the values and the graph begin, in heights of a line

struct GraphArea {
    GraphArea(int width, int line, int text_h)
        : left(line * kColumn), right(width), top(text_h + line * 3 / 4), bottom(text_h + kGraphLines * line - line / 2) {}
    int left, right, top, bottom;  // of the lines at 1 and -1
};

// Colour of the video for R'G'B' 0..1, as offsets from black and neutral; white: 1 of the panel's white.
// contrast: PQ codes need less distance from white than those of SDR for the same colour.
struct Yuv {
    double y, cb, cr;
};
Yuv ToYuv(double r, double g, double b, double white, double contrast) {
    for (double* c : {&r, &g, &b}) *c = 1 - (1 - *c) * contrast;
    const double y = 0.2126 * r + 0.7152 * g + 0.0722 * b, s = white / 876;
    return {y * white, 896 * s * (b - y) / 1.8556, 896 * s * (r - y) / 1.5748};
}

// Draws the graph over the panel's planes, w x h pixels; values multiplied by the alpha, above black and neutral.
void DrawGraph(const OverlayGraph& g, const GraphArea& a, int line, int pad, double white, double contrast, int w, int h,
               float* luma, float* alpha, float* cb, float* cr) {
    const auto put = [&](int x, int y, double coverage, const Yuv& c) {
        if (x < 0 || y < 0 || x >= w || y >= h || coverage <= 0) return;
        const float k = static_cast<float>((std::min)(coverage, 1.0));
        const size_t i = static_cast<size_t>(y) * w + x;
        luma[i] += (static_cast<float>(c.y) - luma[i]) * k;
        alpha[i] += (1 - alpha[i]) * k;
        cb[i] += (static_cast<float>(c.cb) - cb[i]) * k;
        cr[i] += (static_cast<float>(c.cr) - cr[i]) * k;
    };
    const double middle = pad + (a.top + a.bottom) / 2.0, scale = (a.bottom - a.top) / 2.0;
    const int x0 = pad + a.left, x1 = pad + a.right;
    const auto row = [&](double v) { return middle - (std::clamp)(v, -1.15, 1.15) * scale; };

    const Yuv grey = ToYuv(0.45, 0.45, 0.45, white, contrast), green = ToYuv(0.35, 0.80, 0.42, white, contrast),
              orange = ToYuv(1.0, 0.58, 0.18, white, contrast), bright = ToYuv(1, 1, 1, white, contrast);
    const int dash = (std::max)(2, line / 5), thin = (std::max)(1, line / 20);
    for (const double v : {-1.0, 0.0, 1.0})
        for (int x = x0; x < x1; ++x)
            if ((x - x0) / dash % 2 == 0)
                for (int i = 0; i < thin; ++i) put(x, static_cast<int>(row(v)) + i, 1, grey);

    if (g.points.empty()) return;
    const double half = (std::max)(0.75, line / 24.0);
    const auto& p = g.points;
    size_t from = 0;
    const auto at = [&](double x, size_t* i) {  // value at x, starting the search at point *i
        while (*i + 2 < p.size() && p[*i + 1].x < x) ++*i;
        if (p.size() < 2) return p[0].y;
        const auto &l = p[*i], &r = p[*i + 1];
        const double d = r.x - l.x;
        return d > 0 ? l.y + (r.y - l.y) * (std::clamp)((x - l.x) / d, 0.0, 1.0) : r.y;
    };
    const double width = x1 - x0;
    for (int x = x0; x < x1 && p.size() > 1; ++x) {
        // Values over the width of the line, so that steep parts are not thinner.
        const double centre = (x + 0.5 - x0) / width, reach = half / width;
        if (centre < p.front().x) continue;
        if (centre > p.back().x) break;
        const double y0 = row(at(centre - reach, &from));
        size_t mid = from;
        at(centre, &mid);
        const bool moving = p[mid + 1].moving;
        size_t to = mid;
        const double y1 = row(at(centre + reach, &to));
        double low = (std::min)(y0, y1), high = (std::max)(y0, y1);
        for (size_t i = from + 1; i <= to; ++i) {
            low = (std::min)(low, row(p[i].y));
            high = (std::max)(high, row(p[i].y));
        }
        for (int y = static_cast<int>(low - half) - 1; y <= static_cast<int>(high + half) + 1; ++y) {
            const double c = y + 0.5, away = (std::max)({low - c, c - high, 0.0});
            put(x, y, half + 0.5 - away, moving ? orange : green);
        }
    }
    const double cx = x0 + (std::clamp)(p.back().x, 0.0, 1.0) * width, cy = row(p.back().y), radius = (std::max)(2.5, line / 6.0);
    for (int y = static_cast<int>(cy - radius) - 1; y <= cy + radius + 1; ++y)
        for (int x = static_cast<int>(cx - radius) - 1; x <= cx + radius + 1; ++x)
            put(x, y, radius + 0.5 - std::hypot(x + 0.5 - cx, y + 0.5 - cy), bright);
}

// In a line with a tab the text after it begins at kColumn.
// Coverage of the text and the graph's labels, 0..255. left: left-aligned, else centred and bolder.
void RenderText(const std::wstring& text, int width, int height, int lines, int line_h, bool left, const OverlayGraph* graph,
                std::vector<uint8_t>& mask) {
    mask.assign(static_cast<size_t>(width) * height, 0);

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
    HFONT font = CreateFontW(-(line_h * 3 / 4), 0, 0, 0, left ? FW_NORMAL : FW_SEMIBOLD, FALSE, FALSE, FALSE, DEFAULT_CHARSET,
                             OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS, ANTIALIASED_QUALITY, DEFAULT_PITCH, L"Segoe UI");
    HGDIOBJ old_font = SelectObject(dc, font);
    RECT r{0, 0, width, height};
    FillRect(dc, &r, static_cast<HBRUSH>(GetStockObject(BLACK_BRUSH)));
    SetTextColor(dc, RGB(255, 255, 255));
    SetBkMode(dc, TRANSPARENT);
    size_t from = 0;
    for (int i = 0; i < lines; ++i) {
        const size_t to = (std::min)(text.find(L'\n', from), text.size());
        const int row = graph && i >= graph->line ? i + kGraphLines : i;
        RECT line{0, line_h * row, width, line_h * (row + 1)};
        if (const size_t tab = text.find(L'\t', from); tab < to) {
            DrawTextW(dc, text.c_str() + from, static_cast<int>(tab - from), &line, DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_NOPREFIX);
            line.left = line_h * kColumn;
            from = tab + 1;
        }
        DrawTextW(dc, text.c_str() + from, static_cast<int>(to - from), &line,
                  (left ? DT_LEFT : DT_CENTER) | DT_VCENTER | DT_SINGLELINE | DT_NOPREFIX | DT_END_ELLIPSIS);
        from = (std::min)(to + 1, text.size());
    }
    if (graph) {
        const GraphArea a(width, line_h, graph->line * line_h);
        const auto label = [&](const std::wstring& s, int y) {
            RECT at{0, y - line_h / 2, a.left - line_h / 2, y - line_h / 2 + line_h};
            DrawTextW(dc, s.c_str(), static_cast<int>(s.size()), &at, DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_NOPREFIX | DT_NOCLIP);
        };
        label(graph->top, a.top);
        label(L"0", (a.top + a.bottom) / 2);
        label(graph->bottom, a.bottom);
    }
    GdiFlush();
    const auto* px = static_cast<const uint8_t*>(bits);
    for (size_t i = 0; i < mask.size(); ++i) mask[i] = px[i * 4 + 1];  // green channel = coverage
    SelectObject(dc, old_font);
    SelectObject(dc, old_bmp);
    DeleteObject(font);
    DeleteObject(bmp);
    DeleteDC(dc);
}

// Two passes of a box filter in both directions, radius r; line: scratch.
void Blur(std::vector<float>& v, int w, int h, int r, std::vector<float>& line) {
    const float scale = 1.0f / (2 * r + 1);
    for (int pass = 0; pass < 2; ++pass) {
        line.assign(w, 0);
        for (int y = 0; y < h; ++y) {
            float* p = &v[static_cast<size_t>(y) * w];
            std::copy_n(p, w, line.begin());
            float sum = 0;
            for (int x = 0; x < r; ++x) sum += line[x];
            for (int x = 0; x < w; ++x) {
                if (x + r < w) sum += line[x + r];
                if (x - r - 1 >= 0) sum -= line[x - r - 1];
                p[x] = (std::max)(sum, 0.0f) * scale;
            }
        }
        // Columns, whole rows at a time; the unfiltered rows still needed are kept in a ring.
        const int kept = 2 * r + 2;
        std::vector<float> sum(w, 0.0f);
        line.assign(static_cast<size_t>(w) * kept, 0);
        const auto add = [&](int y) {
            const float* p = &v[static_cast<size_t>(y) * w];
            float* k = &line[static_cast<size_t>(y % kept) * w];
            for (int x = 0; x < w; ++x) sum[x] += k[x] = p[x];
        };
        for (int y = 0; y < (std::min)(r, h); ++y) add(y);
        for (int y = 0; y < h; ++y) {
            if (y - r - 1 >= 0) {
                const float* k = &line[static_cast<size_t>((y - r - 1) % kept) * w];
                for (int x = 0; x < w; ++x) sum[x] -= k[x];
            }
            if (y + r < h) add(y + r);
            float* p = &v[static_cast<size_t>(y) * w];
            for (int x = 0; x < w; ++x) p[x] = (std::max)(sum[x], 0.0f) * scale;
        }
    }
}

bool CanDraw(const FrameFormat& f, int visible_height) { return f.valid && !f.planar_420_vu && f.width >= 320 && visible_height >= 240; }

// 10-bit limited-range code of the texts' white.
double White(Transfer transfer) {
    switch (transfer) {
        case Transfer::PQ: return 64 + 0.51 * 876;   // about 100 nits
        case Transfer::HLG: return 64 + 0.60 * 876;  // below reference white
        default: return 64 + 0.80 * 876;
    }
}

int Lines(const std::wstring& text) { return 1 + static_cast<int>(std::count(text.begin(), text.end(), L'\n')); }

constexpr double kBlack = 64, kNeutral = 512;

}  // namespace

void BuildOverlay::Draw(BYTE* frame, const FrameFormat& f, int visible_height, Transfer transfer, const std::wstring& text,
                        double progress) {
    if (!frame || !CanDraw(f, visible_height)) return;
    const bool wide = f.bytes_per_px == 2;  // P010/P016: 16-bit samples, 10-bit values in the top bits
    const double white = White(transfer), kDim = 0.3;  // text and bar; the panel darkens

    const int W = f.width, H = visible_height;
    const bool bar = progress >= 0;
    const int lines = Lines(text);
    const int line_h = (std::max)(20, W / 60) & ~1;
    const int text_h = line_h * lines;
    const int bar_h = bar ? (std::max)(6, W / 240) & ~1 : 0;
    const int pad = line_h / 3 & ~1;
    // 60 % of the width; more in small videos, where the text has a minimum size.
    const int panel_w = (std::min)(W * 95 / 100, (std::max)(W * 6 / 10, line_h * 36)) & ~1;
    const int panel_h = (text_h + bar_h + (bar ? 3 : 2) * pad) & ~1;
    const int x0 = ((W - panel_w) / 2) & ~1;
    const int y0 = (H - H / 12 - panel_h) & ~1;
    if (x0 < 0 || y0 < 0 || y0 + panel_h > H) return;

    const int mask_w = panel_w - 2 * pad;
    if (text != text_ || mask_w != mask_w_ || text_h != mask_h_) {
        RenderText(text, mask_w, text_h, lines, line_h, false, nullptr, mask_);
        text_ = text;
        mask_w_ = mask_w;
        mask_h_ = text_h;
    }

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

KindOverlay::KindOverlay() = default;
KindOverlay::~KindOverlay() = default;

const OverlayLayer* KindOverlay::Render(const FrameFormat& f, Transfer transfer, const std::wstring& text, const OverlayGraph* graph,
                                        double bar) {
    if (!CanDraw(f, f.height)) return nullptr;
    const int W = f.width, H = f.height;
    const int lines = Lines(text);
    // UHD: letters of 24 pixels. Smaller frames are enlarged on the screen; there a little more, to stay readable.
    const int line_h = (std::max)({16, W / 120, (std::min)(18, W / 100)}) & ~1;
    const int text_h = line_h * (lines + (graph ? kGraphLines : 0));
    const int pad = line_h / 2 & ~1;
    // Just enough for the longest lines, a cadence of 12 film frames among them.
    const int w = (std::min)(W * 95 / 100, line_h * 66 / 5 + 2 * pad) & ~1, h = text_h + 2 * pad;
    const int x0 = (W - static_cast<int>(std::ceil(bar * W)) - w - W / 160) & ~1, y0 = (H - h) / 2 & ~1;
    if (x0 < 0 || y0 < 0) return nullptr;

    const int mask_w = w - 2 * pad;
    RenderText(text, mask_w, text_h, lines, line_h, true, graph, mask_);
    const size_t n = static_cast<size_t>(w) * h;
    y_.assign(n, 0);
    alpha_.assign(n, 0);
    const float white = static_cast<float>(White(transfer) - kBlack);
    for (int y = 0; y < text_h; ++y) {
        const uint8_t* m = &mask_[static_cast<size_t>(y) * mask_w];
        const size_t to = static_cast<size_t>(y + pad) * w + pad;
        for (int x = 0; x < mask_w; ++x) {
            alpha_[to + x] = m[x] / 255.0f;
            y_[to + x] = white * alpha_[to + x];
        }
    }
    // Only the graph has colours: planes for the rows from here on.
    const int first = pad + line_h * (graph ? graph->line : lines);
    const size_t skipped = static_cast<size_t>(first) * w;
    if (graph) {
        cb_.assign(n - skipped, 0);
        cr_.assign(n - skipped, 0);
        DrawGraph(*graph, GraphArea(mask_w, line_h, -pad), line_h, pad, white, transfer == Transfer::PQ ? 0.5 : 1.0, w, h - first,
                  &y_[skipped], &alpha_[skipped], cb_.data(), cr_.data());
    }
    // A black box the picture shows through, and in it a soft black outline: both, so that everything can be read on
    // bright pictures. PQ codes fall more slowly with the brightness: there less makes the box look as dark.
    const float through = transfer == Transfer::PQ ? 0.6f : 0.4f;
    outline_ = alpha_;
    Blur(outline_, w, h, (std::max)(1, line_h / 14), line_);
    for (size_t i = 0; i < n; ++i) outline_[i] = 1 - (1 - (std::min)(outline_[i] * 2.5f, 0.9f)) * (1 - alpha_[i]) * through;

    if (!layer_) layer_ = std::make_unique<OverlayLayer>();
    layer_->where = {x0, y0, x0 + w, y0 + h};
    layer_->luma.resize(n * 4);
    layer_->chroma.resize(n);
    // From 10-bit codes to the scale of the planes.
    const float scale = f.bytes_per_px == 2 ? 64.0f : 65535.0f / (4 * 255);
    const auto code = [](float v) { return static_cast<uint16_t>((std::clamp)(v + 0.5f, 0.0f, 65535.0f)); };
    for (size_t i = 0; i < n; ++i) {
        uint16_t* p = &layer_->luma[i * 4];
        p[0] = code((static_cast<float>(kBlack) * outline_[i] + y_[i]) * scale);
        p[1] = p[2] = 0;
        p[3] = code(outline_[i] * 65535);
    }
    for (int y = 0; y < h / 2; ++y) {
        for (int x = 0; x < w / 2; ++x) {
            const size_t i = static_cast<size_t>(y) * 2 * w + static_cast<size_t>(x) * 2;
            const auto mean = [&](const std::vector<float>& v, size_t at) { return (v[at] + v[at + 1] + v[at + w] + v[at + w + 1]) / 4; };
            const float a = mean(outline_, i);
            const bool colour = graph && i >= skipped;
            uint16_t* p = &layer_->chroma[(static_cast<size_t>(y) * (w / 2) + x) * 4];
            p[0] = code((static_cast<float>(kNeutral) * a + (colour ? mean(cb_, i - skipped) : 0)) * scale);
            p[1] = code((static_cast<float>(kNeutral) * a + (colour ? mean(cr_, i - skipped) : 0)) * scale);
            p[2] = 0;
            p[3] = code(a * 65535);
        }
    }
    return layer_.get();
}

void KindOverlay::Blend(BYTE* frame, const FrameFormat& f, const OverlayLayer& layer) {
    const int w = layer.where.right - layer.where.left, h = layer.where.bottom - layer.where.top;
    const auto over = [&](BYTE* row, int at, uint32_t value, uint32_t alpha) {
        if (!alpha) return;
        if (f.bytes_per_px == 2) {
            uint16_t& p = reinterpret_cast<uint16_t*>(row)[at];
            p = static_cast<uint16_t>((std::min)(value + (p * (65535u - alpha) + 32767) / 65535 + 32, 65535u) & 0xffc0);  // 10 bits
        } else {
            row[at] = static_cast<BYTE>((std::min)((value + (row[at] * 257u * (65535u - alpha) + 32767) / 65535 + 128) / 257, 255u));
        }
    };
    for (int y = 0; y < h; ++y) {
        BYTE* row = frame + static_cast<size_t>(f.stride) * (layer.where.top + y);
        const uint16_t* p = &layer.luma[static_cast<size_t>(y) * w * 4];
        for (int x = 0; x < w; ++x, p += 4) over(row, layer.where.left + x, p[0], p[3]);
    }
    for (int y = 0; y < h / 2; ++y) {
        BYTE* row = frame + static_cast<size_t>(f.stride) * (f.height + layer.where.top / 2 + y);
        const uint16_t* p = &layer.chroma[static_cast<size_t>(y) * (w / 2) * 4];
        for (int x = 0; x < w; x += 2, p += 4) {
            over(row, layer.where.left + x, p[0], p[3]);
            over(row, layer.where.left + x + 1, p[1], p[3]);
        }
    }
}

}  // namespace filmfi
