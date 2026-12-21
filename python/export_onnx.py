"""Exports IFRNet-L as used by the FilmFI filter as ONNX, one pair per network size.

  models/onnx/ifrnetl_enc_<W>x<H>.onnx    feature encoder (img -> out, the four levels packed)
  models/onnx/ifrnetl_flow_<W>x<H>.onnx   decoder (t, f0, f1) -> flows + mask (5 channels)

W x H is the padded network size (multiple of 16). Network resolution 0.25 / 0.1875 of UHD and
0.5 up to FHD:
  3840x1600 -> 960x400 -> 960x400     3840x2160 -> 960x540 -> 960x544
  3840x1600 -> 720x300 -> 720x304     3840x2160 -> 720x405 -> 720x416
  1920x1080 -> 960x540 -> 960x544     1920x800  -> 960x400 -> 960x400

  python python/export_onnx.py [--sizes <list>; default: all sizes the filter uses, including the
                        reduced sizes for very fast motion 480x272, 480x208, 368x208, 368x160]
                        [--out models/onnx]
  (UHD at 0.375: 1440x810 -> 1440x816, 1440x600 -> 1440x608; at 0.5: 1920x1080 -> 1920x1088,
  1920x800 -> 1920x800)

"""
import argparse
import os

import torch


def export_ifrnet(variant: str, pw: int, ph: int, out_dir: str):
    from filmvfi.ifrnet import EncOnnx, FlowOnnx, Ifrnet
    assert pw % 16 == 0 and ph % 16 == 0, "size must be a multiple of 16"
    tag = variant.replace("-", "")
    enc_p = os.path.join(out_dir, f"{tag}_enc_{pw}x{ph}.onnx")
    flow_p = os.path.join(out_dir, f"{tag}_flow_{pw}x{ph}.onnx")
    m = Ifrnet(pw, ph, variant, res=1.0, fp16=False)
    x = torch.rand(1, 3, ph, pw, device="cuda")
    t = torch.full((1, 1, 1, 1), 0.5, device="cuda")
    enc, flow = EncOnnx(m.net).eval(), FlowOnnx(m.net, pw, ph).eval()
    with torch.no_grad():
        f = enc(x)
        torch.onnx.export(enc, (x,), enc_p, input_names=["img"], output_names=["out"], opset_version=17, dynamo=False)
        torch.onnx.export(flow, (x, x, t, f, f), flow_p, input_names=["img0", "img1", "t", "f0", "f1"],
                          output_names=["out"], opset_version=17, dynamo=False)
    del m, enc, flow, x, f
    torch.cuda.empty_cache()
    print(f"{pw}x{ph}: {os.path.basename(enc_p)}, {os.path.basename(flow_p)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sizes", default="960x544,960x400,720x416,720x304,1440x816,1440x608,1920x1088,1920x800,480x272,480x208,368x208,368x160")
    ap.add_argument("--version", default="ifrnet-l", help="ifrnet-l (the only network kept)")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models", "onnx"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    for s in args.sizes.split(","):
        w, h = (int(v) for v in s.lower().split("x"))
        export_ifrnet(args.version, w, h, args.out)


if __name__ == "__main__":
    main()
