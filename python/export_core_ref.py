"""Writes reference data for the C++ core test (filter/tools/core_test.cpp).

Decodes P010 frames with ffmpeg, runs filmvfi.core_ref (IFRNet-L in PyTorch fp32) and writes per pair:
  a.p010, b.p010            source frames (Y plane, then interleaved UV plane; stride = 2 * width)
  net_a.f32                 network input of frame a (3 x ph x pw, float32)
  fm05.f32                  flows + mask at t = 0.5 (5 x ph x pw, float32)
  out_t<t>.p010             expected intermediate frames
  soft_t<t>.p010            the same with soft edges as for very fast motion
  borders_t<t>.p010         the same with soft edges only where two motions meet
  grain_t<t>.p010           the same (without soft edges) with the film grain kept in place
  coarse_t<t>.p010          that, with the second round for coarse noise
and meta.json with sizes, settings and the list of cases.

  python python/export_core_ref.py <video> [--start 1065] [--frames 45,50,100,330,460] [--t 0.2,0.5,0.8]
         [--res 0.25] [--out build/refdata]
"""
import argparse
import json
import os
import subprocess

import imageio_ffmpeg
import numpy as np
import torch

from filmvfi.core_ref import CoreRef


def read_p010(path, start, width, height, wanted):
    """Yields (index, (y, uv)) for the wanted frame indices (relative to start)."""
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-ss", str(start), "-i", path, "-map", "0:v:0",
           "-frames:v", str(max(wanted) + 1), "-f", "rawvideo", "-pix_fmt", "p010le", "-"]
    size = width * height * 3  # 2 bytes * (W*H + W*H/2)
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=size) as p:
        for i in range(max(wanted) + 1):
            buf = p.stdout.read(size)
            if len(buf) < size:
                break
            if i in wanted:
                a = np.frombuffer(buf, dtype=np.uint16)
                y = a[: width * height].reshape(height, width).copy()
                uv = a[width * height:].reshape(height // 2, width // 2, 2).copy()
                yield i, (y, uv)


def probe_size(path):
    out = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-i", path], capture_output=True, text=True).stderr
    for line in out.splitlines():
        if "Video:" in line:
            for tok in line.replace(",", " ").split():
                if "x" in tok and tok.split("x")[0].isdigit() and tok.split("x")[1].split("[")[0].isdigit():
                    w, h = tok.split("x")
                    return int(w), int(h.split("[")[0])
    raise RuntimeError("video size not found")


def write_p010(path, frame):
    y, uv = frame
    with open(path, "wb") as f:
        f.write(y.tobytes())
        f.write(uv.tobytes())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("--start", type=float, default=1065)
    ap.add_argument("--frames", default="45,50,100,330,460", help="first frame of each pair (relative to --start)")
    ap.add_argument("--t", default="0.2,0.5,0.8")
    ap.add_argument("--res", type=float, default=0.25, help="network resolution (0.25, 0.1875, 0.5 for FHD, ...)")
    ap.add_argument("--version", default="ifrnet-l")
    ap.add_argument("--matrix", default="bt2020")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "build", "refdata"))
    args = ap.parse_args()

    firsts = [int(x) for x in args.frames.split(",")]
    ts = [float(x) for x in args.t.split(",")]
    width, height = probe_size(args.video)
    wanted = set(firsts) | {f + 1 for f in firsts}
    frames = dict(read_p010(args.video, args.start, width, height, wanted))
    core = CoreRef(width, height, args.version, args.res, args.matrix)
    os.makedirs(args.out, exist_ok=True)
    meta = {"width": width, "height": height, "res": args.res, "version": args.version, "matrix": args.matrix,
            "nw": core.nw, "nh": core.nh, "pw": core.pw, "ph": core.ph, "video": os.path.basename(args.video),
            "start": args.start, "cases": []}
    for f in firsts:
        d = os.path.join(args.out, f"pair_{f:04d}")
        os.makedirs(d, exist_ok=True)
        a, b = core.prepare(frames[f]), core.prepare(frames[f + 1])
        fm05 = core.flow_mask_05(a, b)
        # Pair statistics (filmvfi.realtime.pair_stats, exact quantiles) from the same inputs.
        from filmvfi.realtime import pair_stats, _hist
        from filmvfi.ops import luma
        xa = a[1][:, :, : core.nh, : core.nw].float()
        xb = b[1][:, :, : core.nh, : core.nw].float()
        st = pair_stats(xa, xb, fm05[:, :, : core.nh, : core.nw], _hist(luma(xa)), _hist(luma(xb)), sample=False)
        write_p010(os.path.join(d, "a.p010"), frames[f])
        write_p010(os.path.join(d, "b.p010"), frames[f + 1])
        a[1].float().cpu().numpy().astype(np.float32).tofile(os.path.join(d, "net_a.f32"))
        fm05.cpu().numpy().astype(np.float32).tofile(os.path.join(d, "fm05.f32"))
        # Camera-motion fit (filmvfi.realtime.camera_fit) on the same flows.
        from filmvfi.realtime import camera_fit
        fm_cam, cam = camera_fit(fm05.float(), xa, xb, core.nw, core.nh)
        fm_cam.cpu().numpy().astype(np.float32).tofile(os.path.join(d, "fm_cam.f32"))
        cam_info = {"valid": cam.get("valid", False),
                    "inliers": cam["inliers"], "used": cam["used"]}
        outs = []
        for t in ts:
            name = f"out_t{t:.2f}.p010"
            write_p010(os.path.join(d, name), core.synth(a, b, fm05, t))
            write_p010(os.path.join(d, "soft_" + name[4:]), core.synth(a, b, fm05, t, soft=True))
            write_p010(os.path.join(d, "borders_" + name[4:]), core.synth(a, b, fm05, t, borders=True))
            write_p010(os.path.join(d, "grain_" + name[4:]), core.synth(a, b, fm05, t, grain=True))
            write_p010(os.path.join(d, "coarse_" + name[4:]), core.synth(a, b, fm05, t, grain="coarse"))
            outs.append({"t": t, "file": name})
        meta["cases"].append({"dir": os.path.basename(d), "frame": f, "outputs": outs,
                              "stats": {k: v for k, v in st.__dict__.items() if k != "cut"},
                              "camera": cam_info})
        print(f"pair {f}: written {len(ts)} outputs")
    with open(os.path.join(args.out, "meta.json"), "w") as fh:
        json.dump(meta, fh, indent=1)
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
