"""Reference implementation of the C++/CUDA core (phase 3), step by step in PyTorch.

The C++ core must produce the same results; filter/tools/core_test compares against data written
by export_core_ref.py. Every function here corresponds to one stage of the core:

  p010_to_net   P010 frame -> network input: RGB (signal domain, e.g. PQ) in [0, 1] at network
                resolution, zero-padded to the network's size multiple. For res = 1/k (k even),
                luma is the mean of a k x k block and chroma the mean of a (k/2) x (k/2) block of
                the 4:2:0 chroma plane; at res 0.5 every network pixel has exactly one chroma
                sample. Other resolutions (e.g. 0.375): antialiased bilinear scaling of the luma
                and of the chroma plane to the network size (F.interpolate, antialias=True).
                YCbCr -> RGB with the matrix of the stream (BT.2020 or BT.709, limited range).
  IFRNet        encoder per frame, decoder once per pair at t = 0.5 -> flows + mask (5 channels).
  derive        flows/mask for other t from the t = 0.5 result (realtime.derive_flow_mask).
  warp_p010     flows/mask upsampled (bilinear) to the luma and to the chroma plane, backward
                warping of both source frames on Y and on Cb/Cr, blending with the mask, back to
                P010 (10 bit in the upper bits of 16).

All frames are numpy arrays as delivered by the decoder: Y (H, W) uint16 and UV (H/2, W/2, 2) uint16.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .ops import backwarp, warp_soft
from .ifrnet import net_size
from .realtime import derive_flow_mask

# (Kr, Kb) of the YCbCr matrices
MATRICES = {"bt2020": (0.2627, 0.0593), "bt709": (0.2126, 0.0722)}


def ycbcr_to_rgb_coeffs(matrix: str):
    """Coefficients for R = Y + a*Cr, G = Y - b*Cb - c*Cr, B = Y + d*Cb (Y in [0,1], Cb/Cr in [-0.5, 0.5])."""
    kr, kb = MATRICES[matrix]
    kg = 1.0 - kr - kb
    a = 2.0 * (1.0 - kr)
    d = 2.0 * (1.0 - kb)
    b = d * kb / kg
    c = a * kr / kg
    return a, b, c, d


def p010_planes(y: np.ndarray, uv: np.ndarray, device="cuda"):
    """uint16 planes -> float tensors with 10-bit code values (0..1023)."""
    yt = torch.from_numpy(y.astype(np.float32)).to(device) / 64.0
    uvt = torch.from_numpy(uv.astype(np.float32)).to(device) / 64.0
    return yt[None, None], uvt.permute(2, 0, 1)[None]  # (1,1,H,W), (1,2,H/2,W/2)


def box_divisor(width: int, height: int, res: float) -> int:
    """k if res is exactly 1/k with k even and dividing the frame (box average), else 0."""
    k = round(1.0 / res)
    return k if abs(1.0 / res - k) < 1e-9 and k % 2 == 0 and width % k == 0 and height % k == 0 else 0


def p010_to_net(y: np.ndarray, uv: np.ndarray, res: float, pw: int, ph: int, matrix: str, device="cuda"):
    """Network input (1, 3, ph, pw) float32, RGB signal values clamped to [0, 1], zero padding."""
    yt, uvt = p010_planes(y, uv, device)
    h, w = y.shape
    k = box_divisor(w, h, res)
    if k:
        ys = F.avg_pool2d(yt, k)                   # (1,1,H/k,W/k)
        cs = F.avg_pool2d(uvt, k // 2) if k > 2 else uvt
    else:
        size = (net_size(h, res), net_size(w, res))
        ys = F.interpolate(yt, size=size, mode="bilinear", align_corners=False, antialias=True)
        cs = F.interpolate(uvt, size=size, mode="bilinear", align_corners=False, antialias=True)
    yn = (ys - 64.0) / 876.0                       # limited range, 10 bit
    cb = (cs[:, 0:1] - 512.0) / 896.0
    cr = (cs[:, 1:2] - 512.0) / 896.0
    a, b, c, d = ycbcr_to_rgb_coeffs(matrix)
    rgb = torch.cat([yn + a * cr, yn - b * cb - c * cr, yn + d * cb], 1).clamp(0.0, 1.0)
    nh, nw = rgb.shape[2:]
    return F.pad(rgb, (0, pw - nw, 0, ph - nh))


def upsample_fm(fm: torch.Tensor, nw: int, nh: int, w: int, h: int, scale: float) -> torch.Tensor:
    """Flows + mask from the network crop (nw x nh) to (w x h); flows scaled to the target pixels."""
    up = F.interpolate(fm[:, :, :nh, :nw].float(), size=(h, w), mode="bilinear", align_corners=False)
    return torch.cat([up[:, :4] * scale, up[:, 4:5]], 1)


def warp_planes(p0: torch.Tensor, p1: torch.Tensor, fm: torch.Tensor) -> torch.Tensor:
    w0 = backwarp(p0, fm[:, 0:2])
    w1 = backwarp(p1, fm[:, 2:4])
    m = fm[:, 4:5]
    return w0 * m + w1 * (1.0 - m)


def to_p010(t: torch.Tensor) -> np.ndarray:
    """10-bit code values -> uint16 with the value in the upper 10 bits (round half up)."""
    v = torch.floor(t + 0.5).clamp(0, 1023).to(torch.int32) * 64
    return v.cpu().numpy().astype(np.uint16)


def warp_p010(a, b, fm: torch.Tensor, nw: int, nh: int, res: float, device="cuda", soft: bool = False,
              borders: bool = False):
    """Intermediate frame from frames a and b ((y, uv) uint16 each) with flows/mask fm (network size)."""
    ya, uva = p010_planes(*a, device)
    yb, uvb = p010_planes(*b, device)
    h, w = ya.shape[2:]
    if soft or borders:                            # soft edges: for very fast motion, or only where two motions meet
        y = warp_soft(ya, yb, fm, nw, nh, 1.0 / res, borders=borders)
        uv = warp_soft(uva, uvb, fm, nw, nh, 0.5 / res, wide=False, borders=borders)
        return to_p010(y[0, 0]), to_p010(uv[0].permute(1, 2, 0))
    fm_y = upsample_fm(fm, nw, nh, w, h, 1.0 / res)
    fm_c = upsample_fm(fm, nw, nh, w // 2, h // 2, 0.5 / res)
    y = warp_planes(ya, yb, fm_y)
    uv = warp_planes(uva, uvb, fm_c)
    return to_p010(y[0, 0]), to_p010(uv[0].permute(1, 2, 0))


class CoreRef:
    """The whole core for one stream: IFRNet in PyTorch (fp32 by default), network resolution res."""

    def __init__(self, width: int, height: int, version: str = "ifrnet-l", res: float = 0.25, matrix: str = "bt2020",
                 fp16: bool = False, device="cuda"):
        from .ifrnet import Ifrnet
        self.matrix, self.device = matrix, device
        self.res = res
        self.net = Ifrnet(width, height, version, res=self.res, device=device, fp16=fp16)
        self.net.fixed_mean = True                              # as the filter's encoder engine
        self.nw, self.nh, self.pw, self.ph = self.net.nw, self.net.nh, self.net.pw, self.net.ph

    @torch.inference_mode()
    def prepare(self, frame):
        x = p010_to_net(*frame, self.res, self.pw, self.ph, self.matrix, self.device).to(self.net.dtype)
        return frame, x, (self.net.head(x) if hasattr(self.net, "head") else None)

    @torch.inference_mode()
    def flow_mask_05(self, a, b) -> torch.Tensor:
        return self.net.flow_mask(a, b, 0.5).float()

    @torch.inference_mode()
    def synth(self, a, b, fm05: torch.Tensor, t: float, soft: bool = False, borders: bool = False):
        fm = fm05 if abs(t - 0.5) < 1e-6 else derive_flow_mask(fm05, t)
        return warp_p010(a[0], b[0], fm, self.nw, self.nh, self.res, self.device, soft, borders)
