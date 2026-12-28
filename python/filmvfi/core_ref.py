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

  split_grain   picture and film grain apart (option "Detect film grain"): the picture is interpolated, the
                grain of both frames stays where it is.

All frames are numpy arrays as delivered by the decoder: Y (H, W) uint16 and UV (H/2, W/2, 2) uint16.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .ops import backwarp, smoothstep, warp_soft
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
              borders: bool = False, grain=None):
    """Intermediate frame from frames a and b ((y, uv) uint16 each) with flows/mask fm (network size).
    grain: (t, planes of a without grain, planes of b without grain), see split_grain."""
    ya, uva = p010_planes(*a, device)
    yb, uvb = p010_planes(*b, device)
    h, w = ya.shape[2:]
    add = add_c = 0.0
    if grain is not None:
        t, pa, pb = grain
        wa, wb = grain_weights(t)
        add, add_c = wa * (ya - pa[0]) + wb * (yb - pb[0]), wa * (uva - pa[1]) + wb * (uvb - pb[1])
        (ya, uva), (yb, uvb) = pa, pb
    if soft or borders:                            # soft edges: for very fast motion, or only where two motions meet
        y = warp_soft(ya, yb, fm, nw, nh, 1.0 / res, borders=borders)
        uv = warp_soft(uva, uvb, fm, nw, nh, 0.5 / res, wide=False, borders=borders)
        return to_p010((y + add)[0, 0]), to_p010((uv + add_c)[0].permute(1, 2, 0))
    fm_y = upsample_fm(fm, nw, nh, w, h, 1.0 / res)
    fm_c = upsample_fm(fm, nw, nh, w // 2, h // 2, 0.5 / res)
    y = warp_planes(ya, yb, fm_y)
    uv = warp_planes(uva, uvb, fm_c)
    return to_p010((y + add)[0, 0]), to_p010((uv + add_c)[0].permute(1, 2, 0))


def _box(x: torch.Tensor, r: int) -> torch.Tensor:
    return F.avg_pool2d(F.pad(x, (r,) * 4, "replicate"), 2 * r + 1, 1)


def grain_table(m: torch.Tensor, v: torch.Tensor, moved: torch.Tensor):
    """Variance of the grain at 12 steps of brightness: 40 % quantile of the local variances of the blocks with the mean m,
    from a histogram. Two measurements, of which the lower one counts: v, of the frame alone, takes a picture full of fine
    detail for grain; moved, of the difference to the other frame along the motion, does not, but is too high where the
    motion is wrong. Grain is alike everywhere, detail is not: the quantile counts up to 1.3 times (standard deviation) the
    10 % quantile; it is 1.1 to 1.3 times that in real grain, 2 to 3 in bright steps that hold little but detail. Black (bars) does not count; steps with few blocks are filled in from the others.
    Returns (12 values, mean standard deviation over the blocks)."""
    use = (m >= 0.01).flatten()
    i = (m * 12).clamp(0, 11).long().flatten()[use]
    q = []
    for z in (v, moved):
        lv = ((z.clamp_min(1e-9).log2() + 30) * 8).clamp(0, 239).long().flatten()[use]
        h = torch.bincount(i * 240 + lv, minlength=2880).view(12, 240).double().cpu().numpy()
        n = h.sum(1)
        at = lambda share: (np.cumsum(h, 1) < share * n[:, None]).sum(1)  # noqa: B023, E731
        q.append(2.0 ** ((np.minimum(at(0.4), at(0.1) + 6) + 0.5) / 8 - 30))
    q = np.minimum(*q)
    ok = n > 200
    if not ok.any():
        return np.zeros(12), 0.0
    q = np.interp(np.arange(12), np.arange(12)[ok], q[ok])
    return q, float((n * np.sqrt(q)).sum() / n.sum())


def _split_planes(x0, x1, index, ab, ba, b: int, limit=None):
    """Grain of one plane of both frames (values around 0). index: brightness of the blocks (0..1), per frame; ab, ba: motion
    to the other frame at the centres of the blocks, pixels of the plane; b: block size; limit: motion from which on
    there is less grain, down to none at twice of it. Returns (grain, grain, strength). See split_grain."""
    h, w = x0.shape[2:]
    pool = lambda z: F.avg_pool2d(z, b, ceil_mode=True)  # noqa: E731
    up = lambda z: F.interpolate(z, scale_factor=b, mode="bilinear", align_corners=False)[:, :, :h, :w]  # noqa: E731

    half = torch.ones_like(x0)                      # every other pixel, as in a chessboard, is enough in blocks of 4 x 4
    if b >= 4:
        half[..., 0::2, 1::2] = half[..., 1::2, 0::2] = 0
    some = lambda z: pool(z * half) / pool(half).clamp_min(1e-9)  # noqa: E731
    there = lambda z, d: backwarp(z, d.repeat_interleave(b, 2).repeat_interleave(b, 3)[:, :, :h, :w])  # one motion for a block  # noqa: E731

    def one(y, bright, other, d):
        m = _box(pool(y), 2)
        v = (_box(pool(y * y), 2) - m * m).clamp_min(0)
        bright = _box(bright, 2)
        diff = y - there(other, d)
        moved = (_box(some(diff * diff), 2) - _box(some(diff), 2) ** 2).clamp_min(0)
        x, z = (d - d.floor()).split(1, 1)          # reading between the pixels makes the other frame's grain weaker
        moved = moved / (1 + (x * x + (1 - x) ** 2) * (z * z + (1 - z) ** 2))
        q, level = grain_table(bright, v, moved)
        q = torch.tensor(q, device=y.device, dtype=torch.float32)
        c = (bright * 12 - 0.5).clamp(0, 11)
        i = c.long().clamp(0, 10)
        s2 = q[i] * (1 - (c - i)) + q[i + 1] * (c - i)
        a = (v - 3.0 * s2).clamp_min(0) / (v + 1e-9)
        lim = up(3.25 * s2.sqrt())
        g = y - up(_box(a, 2)) * y - up(_box(m * (1 - a), 2))
        return torch.minimum(torch.maximum(g, -lim), lim), s2, level

    (g0, s0, l0), (g1, s1, l1) = one(x0, index[0], x1, ab), one(x1, index[1], x0, ba)
    out = []
    for g, other, s2, d in ((g0, g1, s0, ab), (g1, g0, s1, ba)):
        o = there(other, d)
        e = some(g * g)
        corr = _box(some(g * o), 4) / ((_box(e, 4) * _box(some(o * o), 4)).sqrt() + 1e-7)
        same = smoothstep(corr, 0.1, 0.5)
        keep = 1 - smoothstep(_box(e, 1) / (4.0 * s2 + 1e-9), 0.6, 1.4)
        if limit:
            keep = keep * (1 - smoothstep(d.norm(dim=1, keepdim=True), limit, 2 * limit))
        out.append((g - up(same) * (g + backwarp(other, up(d))) / 2) * up(keep))
    return out[0], out[1], 0.5 * (l0 + l1)


def split_grain(a, b, fm05: torch.Tensor, nw: int, nh: int, res: float, coarse: bool = False):
    """Both frames of a pair, each (luma, chroma) in 10-bit code values, without their grain; grain = frame - result. Also the
    strength of the grain in the luma (standard deviation, 0..1). For every plane:
      1. Guided filter with the plane itself as the guide: a place whose variance is at most 3 times that of the grain
         at its brightness is flat. Statistics on blocks of `n` pixels (4 in 4K, 2 in FHD).
      2. Nothing stronger than 3.25 standard deviations of the grain, so that edges and dirt stay in the picture.
      3. What both frames have in common along the motion is detail, not grain, and goes back into the picture.
      4. Less where the residual is much stronger than grain (edges).
    Colour grain is left in the picture where the motion is fast (2 to 4 % of the width).
    coarse: the same once more with the block means of the result, for noise with large blobs."""
    h, w = a[0].shape[2:]
    n = max(1, (4 * w + 960) // 1920 // 2)
    fm = fm05[:, :4, :nh, :nw].float()

    def motion(plane, r, scale):
        """Motion from each frame to the other at the centres of a plane's blocks of r pixels, each `scale` luma pixels wide"""
        ph, pw = ((z + r - 1) // r for z in plane.shape[2:])
        xs = nw * scale * r / w * (torch.arange(pw, device=fm.device) + 0.5) - 0.5
        ys = nh * scale * r / h * (torch.arange(ph, device=fm.device) + 0.5) - 0.5

        def at(dx=0.0, dy=0.0):
            gx, gy = torch.broadcast_tensors(xs[None, None] + dx, ys[None, :, None] + dy)
            return F.grid_sample(fm, torch.stack([gx * 2 / (nw - 1) - 1, gy * 2 / (nh - 1) - 1], -1), mode="bilinear",
                                 padding_mode="border", align_corners=True)

        f = at()
        fa, fb = at(-f[:, 0], -f[:, 1]), at(-f[:, 2], -f[:, 3])
        k = w / nw / scale
        return (fa[:, 2:] - fa[:, :2]) * k, (fb[:, :2] - fb[:, 2:]) * k

    pool = lambda z, r: F.avg_pool2d(z, r, ceil_mode=True)  # noqa: E731

    def level_of(y, c, scale, r):
        """One round for the luma y and the chroma c of both frames; blocks of r pixels in either plane"""
        bright = [pool(z, r) + 0.5 for z in y]
        gy = _split_planes(*y, bright, *motion(y[0], r, scale), r)
        bright = [pool(z, 2) for z in bright]
        ab, ba = motion(c[0], r, 2 * scale)
        gc = [_split_planes(c[0][:, i:i + 1], c[1][:, i:i + 1], bright, ab, ba, r, 0.02 * w / (2 * scale))
              for i in (0, 1)]
        return gy[:2], [torch.cat([gc[0][j], gc[1][j]], 1) for j in (0, 1)], gy[2]

    y = [(z[0] - 502.0) / 876.0 for z in (a, b)]
    c = [(z[1] - 512.0) / 896.0 for z in (a, b)]
    gy, gc, level = level_of(y, c, 1, n)
    y, c = [u - g for u, g in zip(y, gy)], [u - g for u, g in zip(c, gc)]
    if coarse:
        gy, gc, _ = level_of([pool(z, n) for z in y], [pool(z, n) for z in c], n, 4)
        up = lambda z, like: F.interpolate(z, scale_factor=n, mode="bilinear", align_corners=False)[  # noqa: E731
            :, :, :like.shape[2], :like.shape[3]]
        y, c = [u - up(g, u) for u, g in zip(y, gy)], [u - up(g, u) for u, g in zip(c, gc)]
    return *((u * 876.0 + 502.0, v * 896.0 + 512.0) for u, v in zip(y, c)), level


def grain_weights(t: float):
    """Shares of both frames' grain at time t: mixed grain keeps its strength (the patterns have nothing in common)."""
    n = ((1 - t) ** 2 + t * t) ** 0.5
    return (1 - t) / n, t / n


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
    def synth(self, a, b, fm05: torch.Tensor, t: float, soft: bool = False, borders: bool = False,
              grain=False):
        fm = fm05 if abs(t - 0.5) < 1e-6 else derive_flow_mask(fm05, t)
        split = None
        if grain:
            pa, pb, level = split_grain(p010_planes(*a[0], self.device), p010_planes(*b[0], self.device), fm05, self.nw, self.nh,
                                        self.res, grain == "coarse")
            split = (t, pa, pb)
        return warp_p010(a[0], b[0], fm, self.nw, self.nh, self.res, self.device, soft, borders, split)
