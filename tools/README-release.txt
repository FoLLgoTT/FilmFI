FilmFI @VERSION@
Frame interpolation for film on Windows: a DirectShow filter with adjustable strength.
https://github.com/FoLLgoTT/FilmFI

You need
- Windows 10 or 11 (x64) and a 64-bit DirectShow player, for example MPC-HC with LAV Filters
- an NVIDIA RTX GPU (RTX 20 or newer) with driver 580 or newer
Developed and tested on an RTX 3060 Ti only; reports from other cards are welcome.

Installation
1. Unpack all files into a folder of their own, for example C:\Program Files\FilmFI, and keep them
   together.
2. MPC-HC: Options > External Filters > Add Filter > Browse > filmfi.ax > Prefer.
   Other players: run "regsvr32 filmfi.ax" in this folder as administrator, then select FilmFI in
   the player.
3. Play a video. The first use of a picture format takes a few seconds; the progress is shown in
   the picture. If something is missing or fails, the reason is shown there for 15 seconds.

Settings: the filter's property page, in MPC-HC during playback under Play > Filters > FilmFI.

Update: close the player and replace all files.
Removal: remove the filter from the player (or run "regsvr32 /u filmfi.ax"), then delete this folder,
%LOCALAPPDATA%\FilmFI and the registry key HKEY_CURRENT_USER\Software\FilmFI.

Licence
FilmFI is under the MIT license (LICENSE.txt). The two tensorrt_*.dll files are NVIDIA TensorRT for
RTX. They are not under the MIT license but under NVIDIA's software license agreement, may be used
only with FilmFI, and must not be modified, reverse engineered or passed on separately:
https://docs.nvidia.com/deeplearning/tensorrt-rtx/latest/reference/sla.html
All third-party components and their licences are in the folder "licenses".
FilmFI is not sponsored or endorsed by NVIDIA.
