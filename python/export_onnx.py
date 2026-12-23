"""Exports IFRNet-L as used by the FilmFI filter as ONNX: one pair of files for every network size.

  models/onnx/ifrnetl_enc.onnx    feature encoder (img -> out, the four levels packed)
  models/onnx/ifrnetl_flow.onnx   decoder (t, f0, f1) -> flows + mask (5 channels)

Width and height are left open. The filter sets them (network size, padded to multiples of 16) when
it builds the TensorRT engines, so the engines have fixed sizes.

The types in the files are the ones the engines compute with (TensorRT for RTX does not choose them):
fp16, with the flows and the warping in fp32. --fp32 exports everything in fp32, for comparison.

  python python/export_onnx.py [--out models/onnx] [--fp32]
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
    ap.add_argument("--fp32", action="store_true", help="fp32 network, for comparison (use another --out)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    from filmvfi.ifrnet import EncOnnx, FlowOnnx, Ifrnet
    net = Ifrnet(960, 400, "ifrnet-l", res=1.0, fp16=not args.fp32).net
    deconv_to_conv(net)
    prelu_to_relu(net)
    enc, flow = EncOnnx(net).eval(), FlowOnnx(net).eval()
    t = torch.full((1, 1, 1, 1), 0.5, device="cuda")
    with torch.no_grad():
        # Packing and unpacking the features must not change anything except the rounding to fp16.
        dtype = next(net.parameters()).dtype
        for w, h in CHECK_SIZES:
            a, b = torch.rand(2, 1, 3, h, w, device="cuda")
            for x in (a, b):
                same = [torch.equal(p, f.half().to(dtype)) for p, f in zip(flow.unpack(enc(x)), net.encoder((x - 0.5).to(dtype)))]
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


class PReluAsRelu(torch.nn.Module):
    """PReLU as relu(x) - a * relu(-x): same result, faster in TensorRT for RTX."""
    def __init__(self, prelu):
        super().__init__()
        self.weight = torch.nn.Parameter(prelu.weight.data.view(1, -1, 1, 1))

    def forward(self, x):
        return torch.relu(x) - self.weight * torch.relu(-x)


def prelu_to_relu(module):
    for name, m in module.named_children():
        if isinstance(m, torch.nn.PReLU):
            setattr(module, name, PReluAsRelu(m))
        else:
            prelu_to_relu(m)


def deconv_to_conv(module):
    """Replaces every ConvTranspose2d(4, 2, 1) by an equal 3x3 convolution + pixel shuffle (faster in TensorRT-RTX)."""
    for name, m in module.named_children():
        if not isinstance(m, torch.nn.ConvTranspose2d):
            deconv_to_conv(m)
            continue
        assert m.kernel_size == (4, 4) and m.stride == (2, 2) and m.padding == (1, 1)
        k = m.weight.data  # in, out, 4, 4
        n_in, n_out = k.shape[:2]
        w = torch.zeros(n_out, 4, n_in, 3, 3).to(k)
        for a in range(2):
            for b in range(2):
                for y in range(3):
                    for x in range(3):
                        ky, kx = a + 1 - 2 * (y - 1), b + 1 - 2 * (x - 1)
                        if 0 <= ky < 4 and 0 <= kx < 4:
                            w[:, a * 2 + b, :, y, x] = k[:, :, ky, kx].T
        c = torch.nn.Conv2d(n_in, 4 * n_out, 3, 1, 1).to(k)
        c.weight.data = w.reshape(4 * n_out, n_in, 3, 3)
        c.bias.data = m.bias.data.repeat_interleave(4)
        setattr(module, name, torch.nn.Sequential(c, torch.nn.PixelShuffle(2)))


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
