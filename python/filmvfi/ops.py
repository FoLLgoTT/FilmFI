"""Basic operations: warping, softmax splatting, push-pull hole filling, filters."""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

_grid_cache: dict = {}


def base_grid(h: int, w: int, device) -> tuple[torch.Tensor, torch.Tensor]:
    key = (h, w, str(device))
    if key not in _grid_cache:
        ys, xs = torch.meshgrid(torch.arange(h, device=device, dtype=torch.float32),
                                torch.arange(w, device=device, dtype=torch.float32), indexing="ij")
        _grid_cache[key] = (xs, ys)
    return _grid_cache[key]


def backwarp(img: torch.Tensor, flow: torch.Tensor) -> torch.Tensor:
    """Samples img at position x + flow(x) (bilinear, border pixels repeated)."""
    _, _, h, w = img.shape
    xs, ys = base_grid(h, w, img.device)
    gx = (xs + flow[:, 0]) * (2.0 / max(w - 1, 1)) - 1.0
    gy = (ys + flow[:, 1]) * (2.0 / max(h - 1, 1)) - 1.0
    grid = torch.stack([gx, gy], dim=-1)
    return F.grid_sample(img, grid, mode="bilinear", padding_mode="border", align_corners=True)


def splat(values: torch.Tensor, flow: torch.Tensor, weight: torch.Tensor):
    """Bilinear forward splatting (softmax splatting when weight = exp(Z)).

    Returns (sum w*v, sum w, coverage); coverage = sum of the plain bilinear weights.
    """
    b, c, h, w = values.shape
    xs, ys = base_grid(h, w, values.device)
    x = xs + flow[:, 0]
    y = ys + flow[:, 1]
    x0 = torch.floor(x)
    y0 = torch.floor(y)
    src = torch.cat([values * weight, weight, torch.ones_like(weight)], 1).reshape(b, c + 2, h * w)
    out = torch.zeros(b, c + 2, h * w, device=values.device, dtype=values.dtype)
    for dx in (0, 1):
        for dy in (0, 1):
            xi = x0 + dx
            yi = y0 + dy
            bw = (1 - (x - xi).abs()) * (1 - (y - yi).abs())
            valid = (xi >= 0) & (xi < w) & (yi >= 0) & (yi < h)
            bw = (bw * valid).reshape(b, 1, h * w)
            idx = (yi.clamp(0, h - 1) * w + xi.clamp(0, w - 1)).long().reshape(b, 1, h * w)
            out.scatter_add_(2, idx.expand(b, c + 2, h * w), src * bw)
    out = out.reshape(b, c + 2, h, w)
    return out[:, :c], out[:, c:c + 1], out[:, c + 1:c + 2]


def push_pull_fill(v: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Fills holes (w~0) by weighted pyramid interpolation (push-pull)."""
    _, _, h, wd = v.shape
    if min(h, wd) <= 2:
        tot = w.sum((2, 3), keepdim=True).clamp_min(1e-8)
        mean = (v * w).sum((2, 3), keepdim=True) / tot
        return w * v + (1 - w) * mean
    vw = F.avg_pool2d(v * w, 2, ceil_mode=True)
    ws = F.avg_pool2d(w, 2, ceil_mode=True)
    vc = vw / ws.clamp_min(1e-8)
    vc = push_pull_fill(vc, (ws * 2).clamp(0, 1))
    up = F.interpolate(vc, size=(h, wd), mode="bilinear", align_corners=False)
    return w * v + (1 - w) * up


def gaussian_blur(x: torch.Tensor, sigma: float) -> torch.Tensor:
    if sigma <= 0.05:
        return x
    r = max(1, int(math.ceil(3 * sigma)))
    k = torch.exp(-torch.arange(-r, r + 1, device=x.device, dtype=x.dtype) ** 2 / (2 * sigma ** 2))
    k = k / k.sum()
    c = x.shape[1]
    kx = k.view(1, 1, 1, -1).repeat(c, 1, 1, 1)
    ky = k.view(1, 1, -1, 1).repeat(c, 1, 1, 1)
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="replicate"), kx, groups=c)
    return F.conv2d(F.pad(x, (0, 0, r, r), mode="replicate"), ky, groups=c)


def box(x: torch.Tensor, r: int) -> torch.Tensor:
    return F.avg_pool2d(F.pad(x, (r, r, r, r), mode="replicate"), 2 * r + 1, stride=1)


def luma(x: torch.Tensor) -> torch.Tensor:
    return 0.2126 * x[:, 0:1] + 0.7152 * x[:, 1:2] + 0.0722 * x[:, 2:3]


def to_linear(x: torch.Tensor) -> torch.Tensor:
    return x.clamp_min(0) ** 2.4  # BT.1886 approximation


def from_linear(x: torch.Tensor) -> torch.Tensor:
    return x.clamp_min(0) ** (1 / 2.4)


# --- HDR10 / PQ (SMPTE ST 2084): signal 0..1 <-> linear light 0..1 (= 0..10000 nits)
_M1, _M2 = 2610 / 16384, 2523 / 4096 * 128
_C1, _C2, _C3 = 3424 / 4096, 2413 / 4096 * 32, 2392 / 4096 * 32


def pq_to_linear(x: torch.Tensor) -> torch.Tensor:
    p = x.clamp(0, 1) ** (1 / _M2)
    return ((p - _C1).clamp_min(0) / (_C2 - _C3 * p)) ** (1 / _M1)


def linear_to_pq(y: torch.Tensor) -> torch.Tensor:
    p = y.clamp(0, 1) ** _M1
    return ((_C1 + _C2 * p) / (1 + _C3 * p)) ** _M2


def transfer_fns(transfer: str):
    """(signal -> linear, linear -> signal) for 'gamma', 'pq' or 'none'."""
    if transfer == "pq":
        return pq_to_linear, linear_to_pq
    if transfer == "gamma":
        return to_linear, from_linear
    return (lambda x: x), (lambda x: x)


def flow_view(x: torch.Tensor, transfer: str) -> torch.Tensor:
    """SDR-like view for RAFT (trained on SDR): PQ -> nits -> Reinhard (reference white 203 nits) -> gamma."""
    if transfer != "pq":
        return x
    L = pq_to_linear(x) * (10000 / 203)
    return (L / (1 + L) * 2).clamp(0, 1) ** (1 / 2.4)


def smoothstep(x: torch.Tensor, a: float, b: float) -> torch.Tensor:
    t = ((x - a) / (b - a)).clamp(0, 1)
    return t * t * (3 - 2 * t)


def static_check(out, w0, w1, img0, img1, f, t, r=4, ratio=(2.0, 4.0), still=(0.015, 0.04),
                 motion=(16.0, 32.0), blur=3.0):
    """Fallback for objects that stand still in front of very fast motion (a missile on a wing tip
    while the landscape races past): at network resolution they are a few pixels thin and the
    network's flow there follows the background, so they smear. Where the two source frames agree
    at the same place (patch error es) much better than the warped pair (en), and the network
    claims large motion, the pixel is taken as standing still: (1 - t) * img0 + t * img1.
    Errors in luma, box radius r; motion in pixels at a width of 3840 (full motion 0 -> 1)."""
    def boxf(x):
        return F.avg_pool2d(F.pad(x, (r,) * 4, mode="replicate"), 2 * r + 1, 1)
    w = img0.shape[3]
    es = boxf((luma(img0) - luma(img1)).abs())
    en = boxf((luma(w0) - luma(w1)).abs())
    s = smoothstep(en / (es + 0.005), *ratio) * (1 - smoothstep(es, *still))
    mag = 0.5 * (f[:, 0:2].norm(dim=1, keepdim=True) / max(t, 1e-3)
                 + f[:, 2:4].norm(dim=1, keepdim=True) / max(1 - t, 1e-3))
    s = s * smoothstep(mag, motion[0] * w / 3840, motion[1] * w / 3840)
    if blur > 0:
        s = gaussian_blur(s, blur)
    return out * (1 - s) + (img0 * (1 - t) + img1 * t) * s


def still_search(out, w0, w1, img0, img1, f, t, search=4, r=2, ratio=(2.0, 4.0), still=(0.015, 0.04),
                 motion=(16.0, 32.0), blur=1.5, tex=(0.0, 0.0)):
    """Static check generalised to small motion (21 Dec 2026): objects that move only a little in
    front of very fast motion (the missile on the wing shakes by about 5 pixels per frame at 4K,
    so "exactly still" misses most of it). On a half-size luma grid the best displacement d within
    +-search half-size pixels between the two frames is found by block matching (box radius r);
    where it explains the pair much better than the network's warp (en / (es + 0.005) in ratio),
    explains it well (es in still) and the network claims large motion, the pixel is warped with d
    instead: a at x - t d, b at x + (1 - t) d. Parameters on the half-size grid except motion
    (pixels at a width of 3840, full motion). tex: only where the patch has structure (mean
    |luma - local mean| in that range, smoothstep): motion-blurred flat terrain matches some small
    displacement by chance and left dark blotches (Top Gun 1:36:05)."""
    def box(x):
        return F.avg_pool2d(F.pad(x, (r,) * 4, mode="replicate"), 2 * r + 1, 1)
    h, w = img0.shape[2:]
    la, lb = F.avg_pool2d(luma(img0), 2), F.avg_pool2d(luma(img1), 2)
    en = box(F.avg_pool2d((luma(w0) - luma(w1)).abs(), 2))
    pb = F.pad(lb, (search,) * 4, mode="replicate")
    hh, ww = la.shape[2:]
    best = torch.full_like(la, 1e9)
    dx = torch.zeros_like(la); dy = torch.zeros_like(la)
    for sy in range(-search, search + 1):
        for sx in range(-search, search + 1):
            e = box((la - pb[:, :, search + sy: search + sy + hh, search + sx: search + sx + ww]).abs())
            e = e + 1e-4 * (sx * sx + sy * sy) ** 0.5          # ties: the smaller displacement
            better = e < best
            best = torch.where(better, e, best)
            dx = torch.where(better, torch.full_like(dx, float(sx)), dx)
            dy = torch.where(better, torch.full_like(dy, float(sy)), dy)
    mag = 0.5 * (f[:, 0:2].norm(dim=1, keepdim=True) / max(t, 1e-3)
                 + f[:, 2:4].norm(dim=1, keepdim=True) / max(1 - t, 1e-3))
    mag = F.avg_pool2d(mag, 2)
    s = smoothstep(en / (best + 0.005), *ratio) * (1 - smoothstep(best, *still)) \
        * smoothstep(mag, motion[0] * w / 3840, motion[1] * w / 3840)
    if tex[1] > 0:
        tx = box((la - box(la)).abs())
        s = s * smoothstep(tx, *tex)
    if blur > 0:
        s = gaussian_blur(s, blur)
    up = lambda x: F.interpolate(x, size=(h, w), mode="bilinear", align_corners=False)
    d = up(torch.cat([dx, dy], 1)) * 2.0                       # frame pixels
    alt = backwarp(img0, -t * d) * (1 - t) + backwarp(img1, (1 - t) * d) * t
    s = up(s)
    return out * (1 - s) + alt * s


def fallback_weight(x0, x1, fm, nw, nh, lo=0.03, hi=0.08, r=4, blur=6):
    """Prototype (20 Dec 2026): where the mask mixes both frames (m near 0.5) but the two warped
    network inputs disagree, blending shows a double image or a smear (fast motion, Adar 16:14,
    16:19, 1:02:20). Weight at network resolution: smoothstep(box(|L0w - L1w| * 4m(1-m)), lo, hi),
    box-blurred."""
    fmc = fm[:, :, :nh, :nw].float()
    x0, x1 = x0[:, :, :nh, :nw].float(), x1[:, :, :nh, :nw].float()
    m = fmc[:, 4:5]
    d = (luma(backwarp(x0, fmc[:, 0:2])) - luma(backwarp(x1, fmc[:, 2:4]))).abs()
    box = lambda x, k: F.avg_pool2d(F.pad(x, (k,) * 4, mode="replicate"), 2 * k + 1, 1)
    return box(smoothstep(box(d * 4 * m * (1 - m), r), lo, hi), blur)


def upsample_guided(fm, img0, img1, nw, nh, res, sigma_s=1.0, sigma_r=0.02, r=2):
    """Edge-aware upsampling of flow + mask (21 Dec 2026). Bilinear upsampling puts the boundary
    between a fast background and a slower object on the network grid (8 x 8 pixels at 4K for a
    480 pixel network) and blends the two motions across it: staircase edges on fast motion (Adar
    1:02:20, head). Here every full-resolution pixel takes a weighted mean of the 3 x 3 nearest
    network cells; a cell's weight falls with its distance (sigma_s, network pixels) and with how
    badly its motion explains the pixel: mean |luma(a(x - f0)) - luma(b(x - f1))| over a
    (2r+1)^2 window (sigma_r). Where the cells agree it is a smooth upsampling."""
    h, w = img0.shape[2:]
    fl = fm[:, :, :nh, :nw].float()
    pad = F.pad(fl, (1, 1, 1, 1), mode="replicate")
    dev = fl.device
    ys = (torch.arange(h, device=dev, dtype=torch.float32) + 0.5) * nh / h - 0.5
    xs = (torch.arange(w, device=dev, dtype=torch.float32) + 0.5) * nw / w - 0.5
    cy = torch.floor(torch.arange(h, device=dev, dtype=torch.float32) * nh / h)
    cx = torch.floor(torch.arange(w, device=dev, dtype=torch.float32) * nw / w)
    la0, la1 = luma(img0.float()), luma(img1.float())
    acc = torch.zeros(1, fl.shape[1], h, w, device=dev); wsum = torch.zeros(1, 1, h, w, device=dev)
    box = lambda x: F.avg_pool2d(F.pad(x, (r,) * 4, mode="replicate"), 2 * r + 1, 1)
    for oy in (-1, 0, 1):
        for ox in (-1, 0, 1):
            c = pad[:, :, 1 + oy: 1 + oy + nh, 1 + ox: 1 + ox + nw]
            c = F.interpolate(c, size=(h, w), mode="nearest")
            dy = (ys - (cy + oy))[:, None]; dx = (xs - (cx + ox))[None, :]
            ws = torch.exp(-(dy * dy + dx * dx) / (2 * sigma_s ** 2))[None, None]
            f = c[:, :4] / res
            e = box((backwarp(la0, f[:, :2]) - backwarp(la1, f[:, 2:4])).abs())
            wt = ws * torch.exp(-e / sigma_r) + 1e-12
            acc += c * wt; wsum += wt
    return acc / wsum


# Places around a pixel whose flows + masks are averaged (soft edges): dx, dy in network pixels, weight. As kSoft in
# filter/core/kernels.cu.
SOFT_PLACES = ((0, 0, 1.0), (2, 0, 0.5), (-2, 0, 0.5), (0, 2, 0.5), (0, -2, 0.5),
               (0.7, 0.7, 0.8), (-0.7, 0.7, 0.8), (0.7, -0.7, 0.8), (-0.7, -0.7, 0.8))


# The same with more places, distances as share of the reach: where the motion jumps. As kWide in filter/core/kernels.cu.
SOFT_WIDE = ((0.0, 0.0, 1.0),) + tuple(
    (r * math.cos(2 * math.pi * (i + o) / n), r * math.sin(2 * math.pi * (i + o) / n), 0.5 ** (r * r))
    for r, n, o in ((1 / 3, 6, 0), (2 / 3, 8, 0.25), (1.0, 10, 0.5)) for i in range(n))


def _grid(nw: int, nh: int, w: int, h: int, dev):
    """Positions of the w x h output pixels in network pixels (align_corners=False)."""
    x = nw / w * (torch.arange(w, device=dev, dtype=torch.float32) + 0.5) - 0.5
    y = nh / h * (torch.arange(h, device=dev, dtype=torch.float32) + 0.5) - 0.5
    return x[None].expand(h, w), y[:, None].expand(h, w)


def _read(p: torch.Tensor, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Planes 1 x c x nh x nw at the positions x, y (bilinear, border repeated)."""
    nh, nw = p.shape[2:]
    x, y = x.clamp(0, nw - 1), y.clamp(0, nh - 1)
    x0, y0 = x.long(), y.long()
    x1, y1 = (x0 + 1).clamp(max=nw - 1), (y0 + 1).clamp(max=nh - 1)
    fx, fy = x - x0, y - y0
    return ((p[:, :, y0, x0] * (1 - fx) + p[:, :, y0, x1] * fx) * (1 - fy)
            + (p[:, :, y1, x0] * (1 - fx) + p[:, :, y1, x1] * fx) * fy)


def _flow_range(fm: torch.Tensor, hi: float) -> torch.Tensor:
    """Range of the flows within hi network pixels, as share of the width."""
    nh, nw = fm.shape[2:]
    xs, ys = torch.arange(nw, device=fm.device), torch.arange(nh, device=fm.device)
    top, low = None, None
    for j in range(-2, 3):
        for i in range(-2, 3):
            if (i + j) & 1:                                  # every second place is enough
                continue
            v = fm[:, :4][:, :, (ys + round(0.5 * j * hi)).clamp(0, nh - 1)][:, :, :, (xs + round(0.5 * i * hi)).clamp(0, nw - 1)]
            top = v if top is None else torch.maximum(top, v)
            low = v if low is None else torch.minimum(low, v)
    return (top - low).amax(1, True) / nw


def soft_reach(fm: torch.Tensor, lo: float, hi: float) -> torch.Tensor:
    """Reach of the soft edges per network pixel: lo where the motion is even, hi where it jumps (range of the flows
    within hi network pixels, from 0.5 to 3 % of the width)."""
    z = smoothstep(_flow_range(fm, hi), 0.005, 0.03)
    return lo + (hi - lo) * F.avg_pool2d(F.pad(z, (2,) * 4, mode="replicate"), 5, 1)


def soft_weight(fm: torch.Tensor, hi: float) -> torch.Tensor:
    """Weight of the soft edges per network pixel when they are used only where two motions meet: 0 where the motion is
    even, 1 where the flows within hi network pixels differ by 1.2 % of the width (from 0.3 % on)."""
    z = smoothstep(_flow_range(fm, hi), 0.003, 0.012)
    return F.avg_pool2d(F.pad(z, (2,) * 4, mode="replicate"), 5, 1)


def warp_soft(img0: torch.Tensor, img1: torch.Tensor, fm: torch.Tensor, nw: int, nh: int, scale: float,
              wide: bool = True, borders: bool = False) -> torch.Tensor:
    """Warp and blend with soft edges where two motions meet: weighted mean over the flows + masks at SOFT_PLACES, where the
    motion jumps at SOFT_WIDE (27 Dec 2026; used for very fast motion). The places reach 0.21 % of the width far, up to
    0.42 % where the motion jumps, and at least 2 network pixels. scale: network pixel -> pixel of the images; wide False: only
    SOFT_PLACES (chroma, where fine edges do not show). borders: only where two motions meet (soft_weight), the rest as
    without soft edges (28 Dec 2026; used for fast objects in front of a calm picture). The filter
    takes a single place where that shows nearly the same (LaunchSoftFlowMask)."""
    h, w = img0.shape[2:]
    fm = fm[:, :, :nh, :nw].float()
    x, y = _grid(nw, nh, w, h, fm.device)
    hi = max(nw / 240, 2.0)
    lo = max(0.5 * hi, 2.0)

    def mean(places, reach):
        out = 0
        for dx, dy, wt in places:
            f = _read(fm, x + reach * dx, y + reach * dy)
            m = f[:, 4:5]
            out = out + wt * (backwarp(img0, f[:, :2] * scale) * m + backwarp(img1, f[:, 2:4] * scale) * (1 - m))
        return out / sum(p[2] for p in places)

    if hi > lo:
        reach = _read(soft_reach(fm, lo, hi), x, y)[0, 0]
        nine = mean(SOFT_PLACES, 0.5 * reach)
        out = torch.where(reach > 1.25 * lo, mean(SOFT_WIDE, reach), nine) if wide else nine
    else:
        out = mean(SOFT_PLACES, 0.5 * lo)
    if borders:
        one = mean(((0, 0, 1.0),), 0.0)
        out = one + _read(soft_weight(fm, hi), x, y) * (out - one)
    return out


def warp_full(img0, img1, fm, nw, nh, res, t: float | None = None, fb=None, fb_mode: str = "side",
              fb_t: float = 0.5, search: int = 0, tex: tuple = (0.0, 0.0), guided: bool = False,
              edge_blur: bool = False):
    """Upsample flow + mask from network resolution to full resolution and warp there.
    fb: fallback weight (fallback_weight) - there use only the nearer frame: warped (side) or as it
    is (src)."""
    h, w = img0.shape[2:]
    fm_low = fm
    if guided:
        fm = upsample_guided(fm, img0, img1, nw, nh, res)
    else:
        fm = F.interpolate(fm[:, :, :nh, :nw].float(), size=(h, w), mode="bilinear", align_corners=False)
    flow, mask = fm[:, :4] / res, fm[:, 4:5]
    w0 = backwarp(img0.float(), flow[:, :2])
    w1 = backwarp(img1.float(), flow[:, 2:4])
    out = w0 * mask + w1 * (1 - mask)
    if fb is not None:
        wf = F.interpolate(fb, size=(h, w), mode="bilinear", align_corners=False)
        if fb_mode == "side":
            alt = w0 if fb_t < 0.5 else w1
        elif fb_mode == "blur":
            # motion blur along the full motion v (about a 180 degree shutter: +-0.25 v)
            v = flow[:, 2:4] - flow[:, 0:2]
            alt = sum(backwarp(out, s * v) for s in torch.linspace(-0.25, 0.25, 9).tolist()) / 9
        else:
            alt = img0.float() if fb_t < 0.5 else img1.float()
        out = out + wf * (alt - out)
    if edge_blur:
        # Motion edges (21 Dec 2026): where the motion jumps (an object against a racing
        # background) the warp switches hard between the two motions, while the source shows a
        # motion-blurred edge. There the result is blurred along the local motion (+-0.25 v, about
        # a 180 degree shutter), weighted by the size of the jump (range of v over 3 x 3 network
        # pixels, 8..32 pixels at a width of 3840).
        fl = fm_low[:, :, :nh, :nw].float()
        vl = (fl[:, 2:4] - fl[:, 0:2]) / res
        rng = (F.max_pool2d(vl, 3, 1, 1) + F.max_pool2d(-vl, 3, 1, 1)).norm(dim=1, keepdim=True)
        rng = F.interpolate(rng, size=(h, w), mode="bilinear", align_corners=False)
        s = smoothstep(rng, 8.0 * w / 3840, 32.0 * w / 3840)
        v = flow[:, 2:4] - flow[:, 0:2]
        blurred = sum(backwarp(out, k * v) for k in torch.linspace(-0.25, 0.25, 9).tolist()) / 9
        out = out + s * (blurred - out)
    if t is not None and search > 0:   # small-motion check (see still_search)
        out = still_search(out, w0, w1, img0.float(), img1.float(), flow, t, search,
                           tex=tex)
    elif t is not None:          # static check (see static_check)
        out = static_check(out, w0, w1, img0.float(), img1.float(), flow, t)
    return out
