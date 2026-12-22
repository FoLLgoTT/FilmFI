"""Real-time reference pipeline as a file-to-file tool: what the DirectShow filter will do.

IFRNet (network at reduced resolution, optional flow reuse) + cut detection + fixed-strength modes
(off/1-5/custom). No degraining or regraining. Output frame rate is given explicitly here;
the filter will take it from the Windows refresh rate.

  python python/interpolate_rt.py episode.mkv out.mkv --fps 60000/1001 --mode 3 --start 1065 --duration 20 --log log.csv
  --fast-res 0.125: switch to that network resolution for very fast motion (motion-adaptive)
"""
from __future__ import annotations

import argparse
import csv
import math
import time
from collections import deque
from fractions import Fraction

import numpy as np
import torch

from filmvfi.policy import MODES, ShotPolicy
from filmvfi.realtime import RealtimeVFI
from filmvfi.video import VideoReader, VideoWriter, parse_rate


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input")
    ap.add_argument("output")
    ap.add_argument("--fps", default="60000/1001", help="output frame rate (default 59.94)")
    ap.add_argument("--mode", choices=list(MODES) + ["custom"], default="3")
    ap.add_argument("--custom", type=float, default=0.6, help="custom mode: strength (0.25-1)")
    ap.add_argument("--version", default="ifrnet-l", help="ifrnet-l")
    ap.add_argument("--res", type=float, default=0.25, help="network resolution relative to the image")
    ap.add_argument("--fast-res", type=float,
                    help="network resolution for very fast motion, chosen per pair (e.g. 0.125)")
    ap.add_argument("--fast-up", type=float, default=0.025,
                    help="switch to --fast-res above this motion_p95 (fraction of the image width)")
    ap.add_argument("--fast-down", type=float, default=0.018, help="switch back below this motion_p95 ...")
    ap.add_argument("--fast-hold", type=int, default=3, help="... for this many pairs in a row")
    ap.add_argument("--fast-late", action="store_true",
                    help="switch to --fast-res only from the next pair on (the filter until 22 Dec 2026)")
    ap.add_argument("--fuse", action="store_true",
                    help="with --fast-res: fast pairs run both sets, per region the flow that explains the pair better")
    ap.add_argument("--temporal", action="store_true",
                    help="temporal consistency: keep the previous pair's motion where it explains the pair as well")
    ap.add_argument("--no-reuse", action="store_true", help="run the network for every t instead of reusing the flow")
    ap.add_argument("--start", type=float)
    ap.add_argument("--duration", type=float)
    ap.add_argument("--crf", type=int, default=16)
    ap.add_argument("--preset", default="medium")
    ap.add_argument("--log", help="CSV log per output frame")
    ap.add_argument("--camera", action="store_true", help="replace the flow by the fitted camera motion where it fits")
    ap.add_argument("--static", action="store_true",
                    help="static check: keep still objects in front of very fast motion from smearing")
    ap.add_argument("--pair-fallback", type=float,
                    help="show the source frames for a pair whose blend disagrees on more than this share (e.g. 0.15)")
    ap.add_argument("--fallback", choices=["side", "src", "blur"],
                    help="where the blend disagrees use the nearer frame only (side: warped, src: as it is)")
    ap.add_argument("--unsure", action="store_true",
                    help="fallback on unsure fast motion: the nearer source frame (as the filter's setting)")
    ap.add_argument("--unsure-motion", type=float, default=0.03,
                    help="with --unsure: pairs with motion_p50 at least this (fraction of the width) ...")
    ap.add_argument("--unsure-ratio", type=float, default=0.5, help="... and warp_ratio at least this ...")
    ap.add_argument("--unsure-strength", type=float, default=0.0,
                    help="... use this strength (0: show the nearer source frame)")
    a = ap.parse_args()

    reader = VideoReader(a.input, a.start, a.duration)
    out_fps = parse_rate(a.fps)
    ratio = Fraction(reader.fps) / out_fps            # source frames per output frame
    print(f"{reader.w}x{reader.h}  {float(reader.fps):.3f} -> {float(out_fps):.3f} fps  mode {a.mode}")
    rt = RealtimeVFI(reader.w, reader.h, a.version, a.res, not a.no_reuse,
                     camera=a.camera, static=a.static, fallback=a.fallback, temporal=a.temporal)
    if a.fast_res:
        from filmvfi.realtime import AdaptiveVFI
        fast = RealtimeVFI(reader.w, reader.h, a.version, a.fast_res, not a.no_reuse,
                           camera=a.camera, static=a.static, fallback=a.fallback,
                           temporal=a.temporal)
        rt = AdaptiveVFI(rt, fast, a.fast_up, a.fast_down, a.fast_hold, fuse=a.fuse,
                         instant=not a.fast_late)
    policy = ShotPolicy(a.mode, custom=a.custom, unsure=a.unsure, unsure_motion=a.unsure_motion, unsure_ratio=a.unsure_ratio,
                        unsure_strength=a.unsure_strength)
    codec = "libx265" if reader.color.is_pq else "libx264"
    writer = VideoWriter(a.output, reader.w, reader.h, out_fps, reader.high_bit, codec, a.crf, a.preset,
                         a.input, a.start, a.duration, color=reader.color)
    logf = open(a.log, "w", newline="") if a.log else None
    logw = csv.writer(logf) if logf else None
    if logw:
        logw.writerow(["out_idx", "src_idx", "t", "t_eff", "level", "reason", "cut",
                       "warp_ratio", "raw_err", "hist_corr", "motion_p50", "motion_p95", "net_res"])

    maxval = reader.maxval
    to_t = lambda raw: torch.from_numpy(raw.astype(np.float32)).cuda().permute(2, 0, 1)[None] / maxval
    to_np = lambda x: (x[0].permute(1, 2, 0) * maxval + 0.5).clamp(0, maxval).to(torch.int32).cpu().numpy() \
        .astype(np.uint16 if maxval > 255 else np.uint8)

    raws: dict[int, np.ndarray] = {}
    pairs: deque = deque()            # analysed pairs waiting for their decision
    k = 0                             # next output frame
    counts: dict[str, int] = {}
    t0 = time.time()

    def emit(final: bool):
        nonlocal k
        n = policy.ready(final)
        while pairs and pairs[0][0] < n:
            i, pair = pairs.popleft()
            d = policy.decisions[i]
            pfb = False
            if a.pair_fallback is not None:
                from filmvfi.ops import fallback_weight
                share = float(fallback_weight(pair.a[1], pair.b[1], pair.fm05, rt.nw, rt.nh).mean())
                pfb = share > a.pair_fallback
            while k * ratio < i + 1:
                p = k * ratio
                t = float(p - i)
                if t < 1e-6:
                    writer.write(raws[i]); action, t_eff = "source", 0.0
                elif pfb or (d.reason == "unsure" and d.strength == 0.0):
                    writer.write(raws[i] if t < 0.5 else raws[i + 1]); action, t_eff = "pair-fallback", 0.0
                else:
                    t_eff = t * d.strength
                    if t_eff < 0.01:
                        writer.write(raws[i]); action = "repeat"
                    else:
                        writer.write(to_np(rt.synth(pair, t_eff))); action = "interp"
                counts[action] = counts.get(action, 0) + 1
                if logw:
                    s = pair.stats
                    logw.writerow([k, i, round(t, 4), round(t_eff, 4), round(d.level, 3), d.reason,
                                   s.cut, round(s.warp_ratio, 4), round(s.raw_err, 4), round(s.hist_corr, 3),
                                   round(s.motion_p50, 5), round(s.motion_p95, 5),
                                   getattr(pair, "rt", rt).res])
                k += 1
            raws.pop(i, None)

    prev = None
    for i, raw in enumerate(reader):
        raws[i] = raw
        cur = rt.prepare(to_t(raw))
        if prev is not None:
            pair = rt.analyze(prev, cur)
            policy.push(pair.stats)
            pairs.append((i - 1, pair))
            emit(False)
        prev = cur
        if i % 24 == 0 and i:
            print(f"  source {i:6d}  output {k:6d}  {k / (time.time() - t0):5.2f} frames/s", flush=True)
    emit(True)
    last = max(raws) if raws else None
    if last is not None and math.isclose(float(k * ratio), last):
        writer.write(raws[last]); k += 1
    writer.close()
    if logf:
        logf.close()
    print(f"Done: {k} frames in {time.time() - t0:.1f}s  {counts}")
    tl = (rt.base if hasattr(rt, "base") else rt).tstate["log"]
    if tl:
        print(f"temporal check: {len(tl)} pairs, share replaced: mean {sum(i['used'] for i in tl) / len(tl):.3f}, "
              f"max {max(i['used'] for i in tl):.3f}")
    if getattr(rt, "fuse_log", None):
        u = rt.fuse_log
        print(f"fused pairs: {len(u)}, share from the base set: mean {sum(u) / len(u):.2f}")
    if getattr(rt, "log", None):
        print(f"adaptive resolution: {sum(rt.log)} of {len(rt.log)} pairs at {a.fast_res}, "
              f"{rt.instant_count} switched at once")
    if rt.camera_log:
        u = [c["used"] for c in rt.camera_log]
        print(f"camera fit: {len(u)} pairs, share of the image using it: mean {sum(u) / len(u):.2f}, min {min(u):.2f}")


if __name__ == "__main__":
    main()
