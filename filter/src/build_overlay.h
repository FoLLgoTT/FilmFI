// Texts drawn into the output frames.
// BuildOverlay: a darkened panel near the bottom with one or more lines of text and an optional progress bar. Shown while
// an engine is being built (the filter shows the source frames meanwhile) and after an error that switches interpolation off.
// KindOverlay: small text in a half-transparent black box at the right (kind of each frame, Settings::show_kind).
// Draws into NV12, P010 and P016 frames; other formats are left unchanged.
#pragma once

#include <windows.h>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace filmfi {

struct FrameFormat;
struct OverlayLayer;

// Transfer function of the video, for the brightness of the text.
enum class Transfer { SDR, PQ, HLG };

// Curve between the lines of KindOverlay's text, with dashed lines at -1, 0 and 1. The last point gets a dot.
struct OverlayGraph {
    struct Point {
        double x, y;   // 0..1 from left to right, ascending; -1..1 from bottom to top
        bool moving;   // colour of the line up to this point: orange, else green
    };
    std::vector<Point> points;
    int line = 0;              // lines of the text above it
    std::wstring top, bottom;  // labels of the lines at 1 and -1
};

class BuildOverlay {
public:
    // text: lines separated by \n; progress 0..1, below 0: no bar.
    void Draw(BYTE* frame, const FrameFormat& f, int visible_height, Transfer transfer, const std::wstring& text, double progress);

private:
    std::wstring text_;              // text of the cached mask
    int mask_w_ = 0, mask_h_ = 0;
    std::vector<uint8_t> mask_;      // text coverage 0..255, mask_w_ x mask_h_
};

class KindOverlay {
public:
    KindOverlay();
    ~KindOverlay();
    // The text with the graph (may be null) as a layer for frames of this format, valid until the next call; null if the
    // frame is too small or has another layout. bar: width of a black bar at the right as a share of the frame's width, the
    // text stays to the left of it.
    const OverlayLayer* Render(const FrameFormat& f, Transfer transfer, const std::wstring& text, const OverlayGraph* graph, double bar);
    // Draws the layer into a frame in memory.
    static void Blend(BYTE* frame, const FrameFormat& f, const OverlayLayer& layer);

private:
    std::unique_ptr<OverlayLayer> layer_;
    std::vector<uint8_t> mask_;
    std::vector<float> y_, alpha_, outline_, cb_, cr_, line_;  // of the panel
};

}  // namespace filmfi
