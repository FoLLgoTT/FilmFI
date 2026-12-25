// Message drawn into the output frames: a darkened panel near the bottom with one or more lines of
// text and an optional progress bar. Shown while an engine is being built (the filter shows the
// source frames meanwhile) and after an error that switches interpolation off. In the corner variant the
// panel is small and at the top right (kind of each frame, Settings::show_kind).
// Draws into NV12, P010 and P016 frames; other formats are left unchanged.
#pragma once

#include <windows.h>

#include <cstdint>
#include <string>
#include <vector>

namespace filmfi {

struct FrameFormat;

// Transfer function of the video, for the brightness of the text.
enum class Transfer { SDR, PQ, HLG };

class BuildOverlay {
public:
    // text: lines separated by \n; progress 0..1, below 0: no bar.
    // Returns the panel's rectangle, empty if nothing was drawn. opaque: does not read the frame.
    RECT Draw(BYTE* frame, const FrameFormat& f, int visible_height, Transfer transfer, const std::wstring& text,
              double progress, bool corner = false, bool opaque = false);

private:
    void RenderText(const std::wstring& text, int width, int height, int lines);
    std::wstring text_;              // text of the cached mask
    int mask_w_ = 0, mask_h_ = 0;
    std::vector<uint8_t> mask_;      // text coverage 0..255, mask_w_ x mask_h_
};

}  // namespace filmfi
