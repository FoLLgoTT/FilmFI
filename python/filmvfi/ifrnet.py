"""IFRNet (Kong et al., CVPR 2022): flow + blend mask at network resolution, so warping and
blending run at full resolution.

IFRNet also predicts a residual image that is added after blending; it is left out here, because
the filter derives other times from the t=0.5 flow and the residual belongs to one time only.
Only IFRNet-L is kept (21 Dec 2026; IFRNet and IFRNet-S removed).
Checkpoint: models/ifrnet/IFRNet_L_Vimeo90K.pth (trained on t=0.5 triplets).
"""
from __future__ import annotations

import importlib, math, os

import torch
import torch.nn.functional as F

VARIANTS = {"ifrnet-l": "IFRNet_L"}
MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "models", "ifrnet")


def net_size(n, res):
    """Halves round up, like lround in the filter (Python's round goes to the even number)."""
    return math.floor(n * res + 0.5)


def engine_size(nw, nh):
    """Padded network size, same rule as EngineSize in filter/core/film_core.cpp."""
    pw = math.ceil(nw / 16) * 16
    return pw, math.ceil(max(nh, pw * 9 / 16) / 16) * 16


class Ifrnet:
    def __init__(self, width: int, height: int, variant: str = "ifrnet-l", res: float = 1.0,
                 device="cuda", fp16: bool = True):
        self.device = torch.device(device)
        self.dtype = torch.float16 if fp16 else torch.float32
        self.w, self.h, self.res = width, height, res
        self.nw, self.nh = net_size(width, res), net_size(height, res)
        self.pw, self.ph = engine_size(self.nw, self.nh)
        self.fixed_mean = True  # as the filter; False: the pair's mean over the picture
        self.pad = (0, self.pw - self.nw, 0, self.ph - self.nh)
        name = VARIANTS[variant]
        mod = importlib.import_module(f"filmvfi.ifrnet_arch.{name}")
        net = mod.Model()
        sd = torch.load(os.path.join(MODEL_DIR, f"{name}_Vimeo90K.pth"), map_location="cpu", weights_only=True)
        net.load_state_dict(sd)
        self.net = net.eval().to(self.device, self.dtype)

    def small(self, img):
        x = img.to(self.device, self.dtype)
        if self.res != 1.0:
            x = F.interpolate(x, size=(self.nh, self.nw), mode="bilinear", align_corners=False, antialias=True)
        if any(self.pad):
            x = F.pad(x, self.pad)  # black, as in the filter
        return x

    @torch.inference_mode()
    def prepare(self, img: torch.Tensor):
        return img, self.small(img), None

    @torch.inference_mode()
    def flow_mask(self, a, b, t: float):
        """(1,5,ph,pw): F_t->0, F_t->1 in network pixels, mask for frame 0."""
        x0, x1 = a[1], b[1]
        # fixed_mean: subtract 0.5 instead of the pair's mean, so each frame's encoder output can be
        # cached and reused for two pairs (as in the filter; no measurable quality difference).
        mean = 0.5 if self.fixed_mean else torch.stack([x0, x1])[..., :self.nh, :self.nw].mean()
        embt = torch.full((1, 1, 1, 1), t, dtype=self.dtype, device=self.device)
        return decode(self.net, self.net.encoder(x0 - mean), self.net.encoder(x1 - mean), embt)


def decode(n, fa, fb, embt):
    """IFRNet decoders from the encoder pyramids of both frames -> flows to t + mask (no residual).

    The flows stay in fp32 from one decoder to the next, also in an fp16 network.
    """
    up = lambda f: 2.0 * F.interpolate(f, scale_factor=2.0, mode="bilinear", align_corners=False)
    o = n.decoder4(fa[3], fb[3], embt)
    fl0, fl1, ft = o[:, 0:2].float(), o[:, 2:4].float(), o[:, 4:]
    o = n.decoder3(ft, fa[2], fb[2], fl0, fl1)
    fl0, fl1, ft = o[:, 0:2].float() + up(fl0), o[:, 2:4].float() + up(fl1), o[:, 4:]
    o = n.decoder2(ft, fa[1], fb[1], fl0, fl1)
    fl0, fl1, ft = o[:, 0:2].float() + up(fl0), o[:, 2:4].float() + up(fl1), o[:, 4:]
    o = n.decoder1(ft, fa[0], fb[0], fl0, fl1)
    fl0, fl1 = o[:, 0:2].float() + up(fl0), o[:, 2:4].float() + up(fl1)
    return torch.cat([fl0, fl1, torch.sigmoid(o[:, 4:5]).float()], 1)


# ONNX wrappers for the filter (export_onnx.py), for any size that is a multiple of 16:
#   enc:  img (1,3,ph,pw) in [0,1] -> out (1,K,ph/16,pw/16): the four encoder levels one after the
#         other, fp16. Not a picture with K channels, only a shape the decoder can read the size from.
#   flow: t (1,1,1,1), f0, f1 (out of enc) -> out (1,5,ph,pw)
# Inputs and outputs are fp32 except the features: the networks run in fp16, and fp32 I/O cost a
# conversion of every feature set per pair (flow network 7.8 -> 6.9 ms at 960x400). The precision
# of the network passed in decides that of the engine: TensorRT for RTX uses the types in the ONNX file.
LEVELS = ((64, 8), (96, 4), (144, 2), (192, 1))  # channels and size (in 1/16 of the picture) of the encoder levels


class EncOnnx(torch.nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, img):
        fs = self.net.encoder((img - 0.5).to(next(self.net.parameters())))
        h, w = fs[3].shape[2], fs[3].shape[3]
        return torch.cat([f.reshape(1, c * s * s, h, w) for f, (c, s) in zip(fs, LEVELS)], 1).half()


class FlowOnnx(torch.nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def unpack(self, f):
        h, w = f.shape[2], f.shape[3]
        out, at = [], 0
        for c, s in LEVELS:
            n = c * s * s
            out.append(f[:, at:at + n].reshape(1, c, h * s, w * s).to(next(self.net.parameters())))
            at += n
        return out

    def forward(self, t, f0, f1):
        return decode(self.net, self.unpack(f0), self.unpack(f1), t.to(next(self.net.parameters())))
