"""Exports IFRNet-L as used by the FilmFI filter as ONNX: one pair of files for every network size.

  models/onnx/ifrnetl_enc.onnx    feature encoder (img -> out, the four levels packed)
  models/onnx/ifrnetl_flow.onnx   decoder (t, f0, f1) -> flows + mask (5 channels)

Width and height are left open. The filter sets them (network size, padded to multiples of 16) when
it builds the TensorRT engines, so the engines have fixed sizes.

  python python/export_onnx.py [--out models/onnx]
"""
import argparse
import os
import tempfile

import onnx
import torch

CHECK_SIZES = ((960, 544), (960, 400), (720, 576), (960, 720))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models", "onnx"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    from filmvfi.ifrnet import EncOnnx, FlowOnnx, Ifrnet
    net = Ifrnet(960, 400, "ifrnet-l", res=1.0, fp16=False).net
    enc, flow = EncOnnx(net).eval(), FlowOnnx(net).eval()
    t = torch.full((1, 1, 1, 1), 0.5, device="cuda")
    with torch.no_grad():
        # Packing and unpacking the features must not change anything except the rounding to fp16.
        for w, h in CHECK_SIZES:
            a, b = torch.rand(2, 1, 3, h, w, device="cuda")
            for x in (a, b):
                same = [torch.equal(p, f.half().float()) for p, f in zip(flow.unpack(enc(x)), net.encoder(x - 0.5))]
                assert all(same), f"packing wrong at {w}x{h}: {same}"
            assert flow(t, enc(a), enc(b)).shape == (1, 5, h, w)
        # Exported twice from different sizes: identical graphs mean that no size was fixed by tracing.
        with tempfile.TemporaryDirectory() as tmp:
            export(enc, flow, t, 960, 400, args.out)
            export(enc, flow, t, 320, 192, tmp)
            for name in ("enc", "flow"):
                a, b = (onnx.load(os.path.join(d, f"ifrnetl_{name}.onnx")).graph for d in (args.out, tmp))
                for part in ("node", "initializer", "input", "output"):
                    same = [x.SerializeToString() for x in getattr(a, part)] == [x.SerializeToString() for x in getattr(b, part)]
                    if not same:
                        os.remove(os.path.join(args.out, f"ifrnetl_{name}.onnx"))
                        raise SystemExit(f"ifrnetl_{name}: the size is fixed in the graph ({part}); file removed")


def export(enc, flow, t, w, h, out_dir):
    x = torch.rand(1, 3, h, w, device="cuda")
    f = enc(x)
    for name, model, inputs, names, axes in (
            ("enc", enc, (x,), ["img"], {"img": {2: "H", 3: "W"}, "out": {2: "H16", 3: "W16"}}),
            ("flow", flow, (t, f, f), ["t", "f0", "f1"],
             {"f0": {2: "H16", 3: "W16"}, "f1": {2: "H16", 3: "W16"}, "out": {2: "H", 3: "W"}})):
        path = os.path.join(out_dir, f"ifrnetl_{name}.onnx")
        torch.onnx.export(model, inputs, path, input_names=names, output_names=["out"], opset_version=17,
                          dynamo=False, dynamic_axes=axes)
        print(f"{os.path.basename(path)}: {os.path.getsize(path) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
