// Progress display drawn into the output frames while an engine is being built (the filter shows the
// source frames meanwhile): a darkened panel near the bottom with a line of text and a bar.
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
    // progress 0..1.
    void Draw(BYTE* frame, const FrameFormat& f, int visible_height, Transfer transfer, double progress);

private:
    void RenderText(const std::wstring& text, int width, int height);
    std::wstring text_;              // text of the cached mask
    int mask_w_ = 0, mask_h_ = 0;
    std::vector<uint8_t> mask_;      // text coverage 0..255, mask_w_ x mask_h_
};

}  // namespace filmfi
