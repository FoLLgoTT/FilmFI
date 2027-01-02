"""Real-time oriented pipeline (reference for the C++ filter): IFRNet + cheap pair statistics.

Per source pair the network runs once at t = 0.5 ("analysis"). That result provides
  - the statistics for cut detection and confidence (no second flow estimate needed),
  - with flow reuse, the flows for every other output time t (only a warp per frame).
Without reuse, the network runs again for every t ("direct").

All statistics are computed at network resolution, as the filter would do.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

from .ops import backwarp, luma, warp_full, warp_soft


@dataclass
class PairStats:
    raw_err: float = 0.0      # mean |I0 - I1| (no motion compensation)
    warp_err: float = 0.0     # mean |W0 - W1| after warping both to t = 0.5
    warp_ratio: float = 0.0   # warp_err / raw_err: how much of the difference the flow explains
    hist_corr: float = 1.0    # luma histogram correlation of the two frames
    structure: float = 0.0    # local structure kept where the warped frames differ (1 = only the light changed), -1: nearly all flat
    anchor: float = -1.0      # one shift of the whole picture stands out as the match (see anchor()), -1: not measured
    pan: float = -1.0         # the whole picture matches at one large shift (see pan_match()), -1: not measured
    black_b: float = 0.0      # share of the second frame in the darkest histogram bin (1 = black)
    motion_p50: float = 0.0   # median motion per source frame, fraction of the image width
    motion_p95: float = 0.0   # 95th percentile of the motion, fraction of the image width
    cut: bool = False
    jump: bool = False        # abrupt change within a shot (CutDetector.jump)

    def as_dict(self):
        return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in self.__dict__.items()}


@dataclass
class Pair:
    a: tuple
    b: tuple
    fm05: torch.Tensor                 # flow + mask at t = 0.5, network resolution (padded)
    stats: PairStats = field(default_factory=PairStats)


def derive_flow_mask(fm05: torch.Tensor, t: float, iters: int = 2) -> torch.Tensor:
    """Flows + mask for time t from the t = 0.5 result, assuming linear motion.

    v = F_0.5->1 - F_0.5->0 is the displacement 0 -> 1, sampled at the mid position. A point that
    is at x at time t was at x - (t - 0.5) * v at time 0.5, so v_t(x) = v(x - (t - 0.5) * v_t(x))
    (fixed-point iteration). Then F_t->0 = 2t * f0 and F_t->1 = 2(1 - t) * f1, with the network's
    own f0 = F_0.5->0 and f1 = F_0.5->1 taken at that t = 0.5 position (20 Dec 2026; before:
    -t * v_t and (1 - t) * v_t). At occlusion edges f0 and f1 are not opposite; the symmetric
    version dragged the edge of the frame that cannot see the background into it (a second,
    faint contour beside the moving object, Adar 10:00). The mask is moved the same way and
    re-weighted towards the nearer frame.
    """
    fm = fm05.float()
    f0, f1, m = fm[:, 0:2], fm[:, 2:4], fm[:, 4:5]
    v = f1 - f0
    d = t - 0.5
    vt = v
    for _ in range(iters):
        vt = backwarp(v, -d * vt)
    s = backwarp(fm, -d * vt)
    mt = s[:, 4:5]
    w0, w1 = mt * (1 - t), (1 - mt) * t
    mt = w0 / (w0 + w1).clamp_min(1e-6)
    return torch.cat([2 * t * s[:, 0:2], 2 * (1 - t) * s[:, 2:4], mt], 1)


def camera_fit(fm: torch.Tensor, x0: torch.Tensor, x1: torch.Tensor, nw: int, nh: int,
               step: int = 4, iters: int = 3, scale: float = 0.5, near: float = 3.0, win: int = 9,
               min_inliers: float = 0.3, refine: int = 2, apply: bool = True,
               alias: float = 1.0, alias_tex: float = 0.5) -> tuple[torch.Tensor, dict]:
    """Replace the network's flow by a smooth camera motion where that explains the pair as well.

    At low network resolution the flow is noisy by a few tenths of a pixel; on slow pans over
    fine, rigid detail this shows as wobbling. Here the displacement v = F_0.5->1 - F_0.5->0 is fitted
    by a quadratic motion field (pan, zoom, rotation, perspective) with robust weights. Per pixel the
    fitted motion replaces the flow where its warp error (luma, averaged over win x win) is not larger
    than that of the network's flow and it is within `near` pixels of it; elsewhere (parallax,
    moving objects) the network's flow is kept. All values in network pixels.
    Repeating patterns (alias > 0): where the network's motion differs by `near` or more but the fitted
    motion explains the pair at least as well (e_cam <= alias * e_net) and its error is small against
    the local texture (e_cam < alias_tex * mean |luma - local mean|, both over win x win), the network
    matched a grating or fence one period off; the fitted motion is used there too (Adar 7:28: a
    patch of the deck grating jumped by one bar spacing and left a seam). Blurred or flat areas, where
    no motion explains much, have a far higher ratio (0.8-40 against at most 0.35 on the grating).
    Returns the new flow + mask (same layout as fm) and fit info; with a valid fit, info["vg"] holds
    the fitted motion field (1 x 2 x nh x nw). apply=False: only fit, return fm unchanged.
    """
    fm = fm.clone()
    f0, f1 = fm[:, 0:2, :nh, :nw], fm[:, 2:4, :nh, :nw]
    v = f1 - f0                                                    # 1 x 2 x nh x nw
    dev = v.device
    ys, xs = torch.meshgrid(torch.linspace(-1, 1, nh, device=dev), torch.linspace(-1, 1, nw, device=dev),
                            indexing="ij")
    basis = torch.stack([torch.ones_like(xs), xs, ys, xs * xs, xs * ys, ys * ys])   # 6 x nh x nw
    bh, bw = max(2, int(0.02 * nh)), max(2, int(0.02 * nw))
    sl = (slice(bh, nh - bh, step), slice(bw, nw - bw, step))
    B = basis[:, sl[0], sl[1]].reshape(6, -1).T.double()           # N x 6
    V = v[0][:, sl[0], sl[1]].reshape(2, -1).T.double()            # N x 2
    w = torch.ones(B.shape[0], device=dev, dtype=torch.float64)
    for _ in range(iters):
        Bw = B * w[:, None]
        coef = torch.linalg.solve(Bw.T @ B + 1e-9 * torch.eye(6, device=dev, dtype=torch.float64), Bw.T @ V)
        r = (V - B @ coef).norm(dim=1)
        w = 1.0 / (1.0 + (r / scale) ** 2)                          # Cauchy weights
    inliers = float((r < scale).double().mean())
    info = {"inliers": round(inliers, 3), "used": 0.0}
    if inliers < min_inliers:
        return fm, info
    info["valid"] = True
    y0, y1 = luma(x0), luma(x1)
    if refine:
        # The network underestimates slow motion at low resolution (about 25 % at 0.375). Refine the
        # model on the images themselves (Gauss-Newton on the luma difference at t = 0.5), using only
        # pixels that follow the camera (flow inliers), with robust weights on the residual.
        inl = (w > 0.5).reshape(-1)
        Bs, coef = B[inl].float(), coef.float()
        gy = torch.arange(bh, nh - bh, step, device=dev)
        gx = torch.arange(bw, nw - bw, step, device=dev)
        gyy, gxx = torch.meshgrid(gy, gx, indexing="ij")
        px = gxx.reshape(-1)[inl].float()
        py = gyy.reshape(-1)[inl].float()

        def sample(img, x, y):                                     # bilinear, pixel coordinates
            g = torch.stack([2 * x / (nw - 1) - 1, 2 * y / (nh - 1) - 1], -1)[None, None]
            return F.grid_sample(img, g, mode="bilinear", padding_mode="border", align_corners=True)[0, 0, 0]

        y0c, y1c = y0[:, :, :nh, :nw].float(), y1[:, :, :nh, :nw].float()
        kx = torch.tensor([[[[-0.5, 0, 0.5]]]], device=dev)
        g0x, g1x = F.conv2d(F.pad(y0c, (1, 1, 0, 0), mode="replicate"), kx), F.conv2d(F.pad(y1c, (1, 1, 0, 0), mode="replicate"), kx)
        ky = kx.transpose(2, 3)
        g0y, g1y = F.conv2d(F.pad(y0c, (0, 0, 1, 1), mode="replicate"), ky), F.conv2d(F.pad(y1c, (0, 0, 1, 1), mode="replicate"), ky)
        for _ in range(refine):
            vv = Bs @ coef                                          # M x 2
            ax, ay = px - 0.5 * vv[:, 0], py - 0.5 * vv[:, 1]
            bx, by = px + 0.5 * vv[:, 0], py + 0.5 * vv[:, 1]
            res = sample(y1c, bx, by) - sample(y0c, ax, ay)
            jx = 0.5 * (sample(g1x, bx, by) + sample(g0x, ax, ay))
            jy = 0.5 * (sample(g1y, bx, by) + sample(g0y, ax, ay))
            J = torch.cat([Bs * jx[:, None], Bs * jy[:, None]], 1).double()   # M x 12
            sig = res.abs().median().clamp_min(1e-4) * 3
            rw = (1.0 / (1.0 + (res / sig) ** 2)).double()
            H = (J * rw[:, None]).T @ J + 1e-9 * torch.eye(12, device=dev, dtype=torch.float64)
            d = torch.linalg.solve(H, -(J * rw[:, None]).T @ res.double())
            coef = coef + d.float().reshape(2, 6).T
        info["refined"] = True
    info["coef"] = coef.cpu().numpy().tolist()
    vg = torch.einsum("kc,khw->chw", coef.float(), basis)[None]    # 1 x 2 x nh x nw
    info["vg"] = vg
    if not apply:
        return fm, info
    # photometric test at t = 0.5: warp both frames with the fitted and with the network's motion
    e_net = (backwarp(y0, f0) - backwarp(y1, f1)).abs()
    e_cam = (backwarp(y0, -0.5 * vg) - backwarp(y1, 0.5 * vg)).abs()
    pad = win // 2
    e_net = F.avg_pool2d(F.pad(e_net, (pad,) * 4, mode="replicate"), win, 1)
    e_cam = F.avg_pool2d(F.pad(e_cam, (pad,) * 4, mode="replicate"), win, 1)
    dist = (v - vg).norm(dim=1, keepdim=True)
    use = ((e_cam <= e_net * 1.05 + 1e-4) & (dist < near)).float()
    if alias > 0:
        # Repeating patterns (gratings, fences): the network may match one period off. Where the
        # camera motion explains the pair at least about as well (e_cam <= alias * e_net) although
        # it differs by more than `near`, the network's match is taken as a wrong period.
        yc = y0[:, :, :nh, :nw]
        tex = F.avg_pool2d(F.pad((yc - F.avg_pool2d(F.pad(yc, (pad,) * 4, mode="replicate"), win, 1)).abs(),
                                 (pad,) * 4, mode="replicate"), win, 1)
        far = ((e_cam <= e_net * alias + 1e-4) & (dist >= near) & (e_cam < alias_tex * tex)).float()
        info["alias"] = round(float(far.mean()), 4)

        use = torch.maximum(use, far)
    use = F.avg_pool2d(F.pad(use, (pad,) * 4, mode="replicate"), win, 1)   # soft edges
    fm[:, 0:2, :nh, :nw] = f0 + use * (-0.5 * vg - f0)
    fm[:, 2:4, :nh, :nw] = f1 + use * (0.5 * vg - f1)
    info["used"] = round(float(use.mean()), 3)
    return fm, info


def temporal_check(fm: torch.Tensor, x0: torch.Tensor, x1: torch.Tensor, vprev: torch.Tensor, nw: int, nh: int,
                   tol: float = 1.05, near: float = 1.0, win: int = 9, iters: int = 3) -> tuple[torch.Tensor, dict]:
    """Temporal consistency (as hardware motion estimators keep it with recursive vector search):
    the motion of the previous pair, continued at constant velocity, is the expectation for this
    pair. Where the network's motion differs from it by more than `near` network pixels and the
    expected motion explains the pair about as well (luma warp error at t = 0.5, averaged over
    win x win, at most tol times the network's), the expected motion is used. An object the network
    misses in one pair (Top Gun 1:36:05, missile on the wing tip twitching) then keeps its motion.

    vprev: displacement 0 -> 1 of the previous pair at its t = 0.5 positions, as a fraction of the
    image width (1 x 2 x h' x w', any network size). The expected field at this pair's mid
    positions: a point at x_mid_prev is at x_mid_prev + vprev at this pair's mid time, so
    v_exp(x) = vprev(x - v_exp(x)) (fixed point). Both flows are shifted by half the difference,
    which keeps the network's asymmetry at occlusion edges. Returns the new flow + mask and info."""
    fm = fm.clone()
    f0, f1 = fm[:, 0:2, :nh, :nw], fm[:, 2:4, :nh, :nw]
    v = f1 - f0
    vp = F.interpolate(vprev, size=(nh, nw), mode="bilinear", align_corners=False) * nw
    ve = vp
    for _ in range(iters):
        ve = backwarp(vp, -ve)
    y0, y1 = luma(x0), luma(x1)
    pad = win // 2
    pool = lambda e: F.avg_pool2d(F.pad(e, (pad,) * 4, mode="replicate"), win, 1)
    e_net = pool((backwarp(y0, f0) - backwarp(y1, f1)).abs())
    d = 0.5 * (ve - v)
    e_exp = pool((backwarp(y0, f0 - d) - backwarp(y1, f1 + d)).abs())
    dist = (ve - v).norm(dim=1, keepdim=True)
    use = ((e_exp <= tol * e_net + 1e-4) & (dist > near)).float()
    use = pool(use)                                           # soft edges
    fm[:, 0:2, :nh, :nw] = f0 - use * d
    fm[:, 2:4, :nh, :nw] = f1 + use * d
    return fm, {"used": round(float(use.mean()), 4), "differ": round(float((dist > near).float().mean()), 4)}


def _hist(y: torch.Tensor) -> torch.Tensor:
    h = torch.histc(y.clamp(0, 1), bins=32, min=0, max=1)
    return h / h.sum()


STRUCT_STEP, STRUCT_SIZE, STRUCT_FLAT = 8, 13, 0.008   # as in filter/core/kernels.h


def _shift_match(a, b, far: int = 4) -> float:
    """As ShiftMatch() in filter/core/film_core.cpp."""
    import numpy as np
    on = np.maximum(a, b) > 20 / 255
    r, c = np.where(on.sum(1) >= 2)[0], np.where(on.sum(0) >= 2)[0]
    if not len(r) or not len(c) or r[-1] - r[0] - 1 < 12 or c[-1] - c[0] - 1 < 50:
        return -1.0
    a, b = (v[r[0] + 1:r[-1], c[0] + 1:c[-1]].astype(np.float64) for v in (a, b))
    h, w = a.shape
    g = np.exp(-0.5 * np.arange(-4, 5) ** 2)
    g /= g.sum()

    def blur(v):
        v = np.pad(v, 4, mode="reflect")
        v = sum(g[i] * v[:, i:i + w] for i in range(9))
        return sum(g[i] * v[i:i + h] for i in range(9))

    def detail(v):
        m = blur(v)
        return (v - m) / np.sqrt(np.maximum(blur(v * v) - m * m, 0) + (2 / 255) ** 2)

    a, b = detail(a), detail(b)
    rx = w // 10
    ry = min(rx, h // 2)
    score = np.zeros((2 * ry + 1, 2 * rx + 1))
    for dy in range(-ry, ry + 1):
        for dx in range(-rx, rx + 1):
            u = a[max(0, dy):h + min(0, dy), max(0, dx):w + min(0, dx)]
            v = b[max(0, -dy):h - max(0, dy), max(0, -dx):w - max(0, dx)]
            score[dy + ry, dx + rx] = (u * v).sum() / np.sqrt(max((u * u).sum() * (v * v).sum(), 1e-12))
    iy, ix = np.unravel_index(score.argmax(), score.shape)
    yy, xx = np.mgrid[:score.shape[0], :score.shape[1]]
    return float(score.max() - score[np.maximum(abs(yy - iy), abs(xx - ix)) >= far].max())


def anchor(a, b) -> float:
    """As Anchor() in filter/core/film_core.cpp: a, b = lumas (0..1, numpy) averaged to 80 samples across."""
    import numpy as np
    whole = _shift_match(a, b)
    if whole <= 0:
        return whole
    # Subtitles in the picture stay across a cut and match alone: the upper part has to confirm it.
    r = np.where((np.maximum(a, b) > 20 / 255).sum(1) >= 2)[0]
    rows = slice(r[0], r[0] + (r[-1] - r[0] + 1) * 6 // 10 + 1)
    upper = _shift_match(a[rows], b[rows])
    return whole if upper < 0 else min(whole, 1.6 * upper)


def pan_match(a, b) -> float:
    """As PanMatch() in filter/core/film_core.cpp."""
    import numpy as np
    on = np.maximum(a, b) > 20 / 255
    r, c = np.where(on.sum(1) >= 2)[0], np.where(on.sum(0) >= 2)[0]
    if not len(r) or not len(c) or r[-1] - r[0] - 1 <= 18 or c[-1] - c[0] - 1 < 50:
        return -1.0
    a, b = (v[r[0] + 1:r[-1], c[0] + 1:c[-1]].astype(np.float64) for v in (a, b))
    h, w = a.shape

    def blur(v, sigma, n):
        g = np.exp(-0.5 * (np.arange(-n, n + 1) / sigma) ** 2)
        g /= g.sum()
        v = np.pad(v, n, mode="reflect")
        v = sum(g[i] * v[:, i:i + w] for i in range(2 * n + 1))
        return sum(g[i] * v[i:i + h] for i in range(2 * n + 1))

    a, b = (blur(v - blur(v, 6, 18), 1, 3) for v in (a, b))
    size = (2 * h, 2 * w)
    one = np.ones_like(a)
    f = lambda v: np.fft.rfft2(v, size)
    corr = lambda p, q: np.fft.irfft2(f(p) * np.conj(f(q)), size)
    n = np.round(corr(one, one))
    few = n < 0.45 * h * w
    n = np.maximum(n, 1)
    sa, sb = corr(a, one), corr(one, b)
    flat = (2 / 255) ** 2 * n
    aa = np.maximum(corr(a * a, one) - sa * sa / n, 0) + flat
    bb = np.maximum(corr(one, b * b) - sb * sb / n, 0) + flat
    score = (corr(a, b) - sa * sb / n) / np.sqrt(aa * bb)
    score[few] = -1
    score = np.fft.fftshift(score)
    iy, ix = np.unravel_index(score.argmax(), score.shape)
    if np.hypot(iy - h, ix - w) < 0.05 * w:
        return 0.0
    yy, xx = np.mgrid[:2 * h, :2 * w]
    return float(min(score.max(), 3.5 * (score.max() - score[np.maximum(abs(yy - iy), abs(xx - ix)) >= 8].max())))


def same_light(a, b) -> bool:
    """As SameButLight() in filter/core/film_core.cpp: b = gain * a + offset for lumas (0..1, numpy) averaged to 80 samples
    across. A fade in strong noise (TV static): the noise hides the structure, but not at this size."""
    import numpy as np

    def same(a, b, least):
        on = np.maximum(a, b) > 20 / 255
        if on.sum() < least:
            return False
        a, b = a[on].astype(np.float64), b[on].astype(np.float64)
        a, b = a - a.mean(), b - b.mean()
        aa, bb, ab = (a * a).mean(), (b * b).mean(), (a * b).mean()
        if aa <= 0 or ab <= 0 or ab * ab < 0.93 ** 2 * aa * bb:
            return False
        gain = ab / aa
        return bool(0.6 <= gain <= 1 / 0.6 and bb - gain * ab <= (3 / 255) ** 2)

    # A subtitle stays across a cut, and in dark pictures nothing else counts: the upper part has to confirm it.
    upper = len(a) * 6 // 10
    return same(a, b, 200) and same(a[:upper], b[:upper], 120)


def structure(w0: torch.Tensor, w1: torch.Tensor) -> float:
    """Correlation of the warped lumas in windows, without their local mean and contrast, weighted by
    the windows' difference. A flash changes only the light and keeps it high; a cut does not."""
    nh, nw = w0.shape[-2:]
    sp = max(1, (nw + 160) // 320)
    ya, yb = luma(w0).reshape(1, 1, nh, nw), luma(w1).reshape(1, 1, nh, nw)
    k = torch.ones(1, 1, STRUCT_SIZE, STRUCT_SIZE, device=w0.device, dtype=w0.dtype) / STRUCT_SIZE ** 2
    mean = lambda v: F.conv2d(v, k, stride=STRUCT_STEP, dilation=sp)
    ma, mb = mean(ya), mean(yb)
    va, vb = (mean(ya * ya) - ma * ma).clamp_min(0), (mean(yb * yb) - mb * mb).clamp_min(0)
    flat = STRUCT_FLAT ** 2
    corr = (mean(ya * yb) - ma * mb) / ((va + 0.25 * flat) * (vb + 0.25 * flat)).sqrt()
    use = torch.maximum(va, vb) >= flat
    if int(use.sum()) * 20 < use.numel() or not bool(use.any()):
        return -1.0
    d = mean((ya - yb).abs())[use]
    return float((d * corr[use].clamp_min(0)).sum() / d.sum().clamp_min(1e-9))


BAR_LUMA = 6 / 255   # as kBarLuma in filter/core/kernels.h
RAISED_BLACK, CORNER_SPREAD, CORNER_NOISE = 16 / 255, 1 / 255, 1.5 / 255   # as kRaisedBlack and so on there


def black_luma(y: torch.Tensor) -> float:
    """Luma up to which pixels of the frame (nh x nw) are black bars, as BlackLuma in kernels.cu."""
    corners = [float(y[r, c]) for r in (0, -1) for c in (0, -1)]
    if max(corners) <= RAISED_BLACK and max(corners) - min(corners) <= CORNER_SPREAD:
        return max(BAR_LUMA, max(corners) + CORNER_NOISE)
    return BAR_LUMA


class BarHistory:
    """Black bars from the narrowest black edges of the last 240 pairs (as BarHistory in film_core.h and
    Bars in kernels.cu)."""

    def __init__(self):
        self.pairs = deque(maxlen=240)

    def push(self, x0: torch.Tensor, x1: torch.Tensor) -> tuple[int, int, int, int]:
        """Adds a pair and returns the width of the bars: left, right, upper, lower."""
        nh, nw = x0.shape[-2:]
        y0, y1 = luma(x0).reshape(nh, nw), luma(x1).reshape(nh, nw)
        lit = (y0 > black_luma(y0)) | (y1 > black_luma(y1))
        cols, rows = lit.any(0).nonzero().flatten(), lit.any(1).nonzero().flatten()
        size = (nw, nw, nh, nh)
        if len(cols):
            edges = (int(cols[0]), nw - 1 - int(cols[-1]), int(rows[0]), nh - 1 - int(rows[-1]))
            if all(e <= n // 4 for e, n in zip(edges, size)):   # else a dark picture
                self.pairs.append(tuple(e / n for e, n in zip(edges, size)))
        if not self.pairs:
            return 0, 0, 0, 0
        left, right, top, bottom = (int(min(e) * n + 0.5) for e, n in zip(zip(*self.pairs), size))
        if min(left, right) * 50 > nw and min(top, bottom) * 50 > nh:   # all four sides: text on black
            return 0, 0, 0, 0
        return left, right, top, bottom


def pair_stats(x0: torch.Tensor, x1: torch.Tensor, fmc: torch.Tensor, hist_a: torch.Tensor, hist_b: torch.Tensor,
               sample: bool = True, bars: BarHistory | None = None) -> PairStats:
    """Statistics of a pair from the network inputs (cropped to nw x nh) and the t = 0.5 flows + mask
    (same crop). sample: estimate the motion quantiles from 200k random pixels (fast); else exact."""
    nh, nw = x0.shape[-2:]
    w0 = backwarp(x0, fmc[:, 0:2])
    w1 = backwarp(x1, fmc[:, 2:4])
    bh, bw = max(2, int(0.02 * nh)), max(2, int(0.02 * nw))   # ignore borders
    inner = (slice(None), slice(None), slice(bh, nh - bh), slice(bw, nw - bw))
    st = PairStats()
    st.raw_err = float((x0 - x1).abs()[inner].mean())
    st.warp_err = float((w0 - w1).abs()[inner].mean())
    st.warp_ratio = st.warp_err / max(st.raw_err, 1e-4)
    ha, hb = hist_a - hist_a.mean(), hist_b - hist_b.mean()
    st.hist_corr = float((ha * hb).sum() / (ha.norm() * hb.norm()).clamp_min(1e-12))
    st.structure = structure(w0, w1)
    if st.structure < 0.43:                                                 # kAnchorStructure
        rows = min(80, max(1, (nh * 80 + nw // 2) // nw))
        thumb = lambda x: F.adaptive_avg_pool2d(luma(x).reshape(1, 1, nh, nw), (rows, 80))[0, 0].cpu().numpy()
        ta, tb = thumb(x0), thumb(x1)
        if st.raw_err > 0.03 or st.hist_corr < 0.6:                         # kAnchorRaw, kAnchorHist
            st.anchor = anchor(ta, tb)
    st.black_b = float(hist_b[0])
    le, ri, to, bo = (bars or BarHistory()).push(x0, x1)   # black bars stand still and would lower the motion
    mag = (fmc[:, 2:4] - fmc[:, 0:2]).norm(dim=1)[0][to + bh:nh - bo - bh, le + bw:nw - ri - bw].flatten() / nw
    if sample and mag.numel() > 200_000:
        mag = mag[torch.randperm(mag.numel(), device=mag.device)[:200_000]]
    if mag.numel() > 16_000_000:   # torch.quantile limit
        mag = mag.sort().values[:: (mag.numel() + 15_999_999) // 16_000_000]
    q = torch.quantile(mag.double(), torch.tensor([0.5, 0.95], device=mag.device, dtype=torch.float64))
    st.motion_p50, st.motion_p95 = float(q[0]), float(q[1])
    if st.anchor >= 0 and st.warp_ratio > 0.6 and st.motion_p50 >= 0.03:    # kPanRatio, kPanMotion
        st.pan = pan_match(ta, tb)
    if st.structure < 0.43 and st.motion_p95 < 0.02 and same_light(ta, tb):
        st.structure = 1.0
    return st


class RealtimeVFI:
    """IFRNet-based interpolation (PyTorch) with pair statistics.

    version: ifrnet-l. res: network resolution relative to the image. reuse:
    derive the flows for t != 0.5 from the analysis run instead of running the network again.
    """

    def __init__(self, width: int, height: int, version: str = "ifrnet-l", res: float = 0.25,
                 reuse: bool = True, cut_warp_ratio: float = 0.6,
                 cut_raw_err: float = 0.12, cut_hist: float = 0.6, camera: bool = False,
                 static: bool = False, fallback: str | None = None,
                 temporal: bool = False, search: int = 0, tex: tuple = (0.0, 0.0), guided: bool = False,
                 edge_blur: bool = False, soft: bool = False):
        from .ifrnet import Ifrnet
        self.net = Ifrnet(width, height, version, res=res)
        self.w, self.h, self.res, self.reuse, self.camera = width, height, res, reuse, camera
        self.static = static        # static check: still objects in front of very fast motion
        self.fallback = fallback    # None, side or src: nearer frame where the blend disagrees
        self.tex = tex              # still_search: texture condition
        self.edge_blur = edge_blur  # blur along the motion at motion edges (warp_full)
        self.soft = soft            # soft edges where two motions meet (ops.warp_soft)
        self.guided = guided        # edge-aware upsampling of flow + mask (upsample_guided)
        self.search = search        # with static: small-motion search range (still_search), half-size pixels
        self.temporal = temporal    # temporal consistency with the previous pair (temporal_check)
        self.tstate: dict = {"v": None, "log": []}   # shared between the sets of AdaptiveVFI
        self.bars = BarHistory()   # shared between the sets of AdaptiveVFI
        self.camera_info: dict = {}
        self.camera_log: list = []
        self.nw, self.nh = self.net.nw, self.net.nh
        from .policy import CutDetector
        self.cuts = CutDetector(cut_warp_ratio, cut_raw_err, cut_hist)

    @torch.inference_mode()
    def prepare(self, img: torch.Tensor):
        """Once per source frame: (full image, network input, features, luma histogram)."""
        full, x, f = self.net.prepare(img)
        return full, x, f, _hist(luma(x[:, :, : self.nh, : self.nw].float()))

    @torch.inference_mode()
    def analyze(self, a, b, cut: bool | None = None) -> Pair:
        """cut: decision already made for this pair (second analysis at another size); None: decide."""
        fm = self.net.flow_mask(a[:3], b[:3], 0.5).float()
        x0 = a[1][:, :, : self.nh, : self.nw].float()
        x1 = b[1][:, :, : self.nh, : self.nw].float()
        fmc = fm[:, :, : self.nh, : self.nw]
        st = pair_stats(x0, x1, fmc, a[3], b[3], bars=self.bars)
        st.cut = self.cuts.push(st) if cut is None else cut
        st.jump = cut is None and self.cuts.jump
        if st.cut:
            self.tstate["v"] = None
        elif self.temporal and self.tstate["v"] is not None:
            fm, info = temporal_check(fm, x0, x1, self.tstate["v"], self.nw, self.nh)
            self.tstate["log"].append(info)
        if self.camera and not st.cut and not st.jump:
            fm, self.camera_info = camera_fit(fm, x0, x1, self.nw, self.nh)
            self.camera_info.pop("vg", None)
            self.camera_log.append(self.camera_info)
        if self.temporal and not st.cut:
            self.tstate["v"] = (fm[:, 2:4, : self.nh, : self.nw] - fm[:, 0:2, : self.nh, : self.nw]) / self.nw
        return Pair(a, b, fm, st)

    @torch.inference_mode()
    def synth(self, p: Pair, t: float) -> torch.Tensor:
        """Intermediate frame at time t (0 < t < 1), full resolution."""
        if abs(t - 0.5) < 1e-6:
            fm = p.fm05
        elif self.reuse:
            fm = derive_flow_mask(p.fm05, t)
        else:
            fm = self.net.flow_mask(p.a[:3], p.b[:3], t)
        borders = not self.soft and getattr(p, "borders", False)
        if (self.soft or borders) and not (self.static or self.fallback or self.guided or self.edge_blur):
            return warp_soft(p.a[0].float(), p.b[0].float(), fm, self.nw, self.nh, 1.0 / self.res, borders=borders).clamp(0, 1)
        fb = None
        if self.fallback:
            from .ops import fallback_weight
            fb = fallback_weight(p.a[1], p.b[1], fm, self.nw, self.nh)
        return warp_full(p.a[0], p.b[0], fm, self.nw, self.nh, self.res,
                         t if self.static else None, fb, self.fallback or "side", t, self.search, self.tex,
                         self.guided, self.edge_blur).clamp(0, 1)


class AdaptiveVFI:
    """Two network resolutions, chosen per pair by the motion (motion-adaptive resolution).

    Very fast motion is matched worse at a high network resolution: the network's search range in
    network pixels is limited, so large displacements come out wrong and leave smears and contours
    (Top Gun 1:36:01: 0.5 showed the most contours, 0.125 the fewest). Calm scenes keep the higher
    resolution for sharp edges. Both encoders run per source frame (the next pair's choice is not
    known in advance); the flow network runs once per pair, at the chosen resolution.

    Decision for the next pair, from the motion_p95 of the pair just analysed (fraction of the
    image width; the same unit at both resolutions):
      - at the base resolution: switch to the fast one when motion_p95 > up. The base network
        underestimates very fast motion, so `up` sits low. With `instant` (default, 22 Dec 2026)
        this pair is analysed again at the fast resolution instead of only the next ones.
      - at the fast resolution: switch back when motion_p95 < down for `hold` pairs in a row.
      - a cut: back to the base resolution (the new shot's motion is unknown).
    Both only count motion as very fast when most of the picture moves (motion_p50 >= share *
    motion_p95): with a large still foreground in front of racing terrain (Top Gun 1:36:05, wing
    and missile; median/p95 about 0.07) the fast network loses the thin still parts, while in
    scenes it helps the whole picture races (trees, Adar 16:19; about 0.75-0.85). 21 Dec 2026.
    Such pairs get the soft edges too, but only where two motions meet (Pair.borders; same thresholds
    without `share`). 28 Dec 2026.
    """

    def __init__(self, base: RealtimeVFI, fast: RealtimeVFI, up: float = 0.025, down: float = 0.018,
                 hold: int = 3, fuse: bool = False, share: float = 0.2, instant: bool = True, soft: bool = True):
        self.base, self.fast, self.up, self.down, self.hold = base, fast, up, down, hold
        self.share = share
        self.fuse = fuse   # fast pairs: run both sets, per region the flow that explains the pair better
        self.instant = instant   # a pair that triggers the switch is analysed again at the fast size
        self.instant_count = 0
        self.fuse_log: list = []
        fast.soft = soft                         # soft edges on very fast motion, as in the filter
        fast.cuts = base.cuts                    # one cut history for the sequence
        fast.tstate = base.tstate                # one motion history
        fast.bars = base.bars
        self.use_fast = False
        self.calm = 0
        self.soft, self.use_borders, self.borders_calm = soft, False, 0
        self.log: list[bool] = []
        self.nw, self.nh = base.nw, base.nh      # for callers that ask (pair fallback): base size

    @property
    def camera_log(self):
        return self.base.camera_log + self.fast.camera_log

    def prepare(self, img: torch.Tensor):
        return self.base.prepare(img), self.fast.prepare(img)

    def analyze(self, a, b) -> Pair:
        fast = self.use_fast
        rt = self.fast if fast else self.base
        p = rt.analyze(a[1 if fast else 0], b[1 if fast else 0])
        borders = self._borders(p.stats)
        if self.instant and not fast and not p.stats.cut and not p.stats.jump and p.stats.motion_p95 > self.up \
                and p.stats.motion_p50 >= self.share * p.stats.motion_p95:
            fast, rt = True, self.fast
            p = rt.analyze(a[1], b[1], cut=False)
            self.use_fast, self.calm = True, 0
            self.instant_count += 1
        p.rt = rt
        p.borders = borders and not fast
        self.log.append(fast)
        if p.stats.jump:                         # its motion means nothing
            return p
        if fast and self.fuse and not p.stats.cut:
            p = self._fused(a[0], b[0], p)
        m = p.stats.motion_p95
        if p.stats.motion_p50 < self.share * m:
            m = 0.0                              # mostly still picture: not "very fast"
        if p.stats.cut:
            self.use_fast, self.calm = False, 0
        elif not fast:
            if m > self.up:
                self.use_fast, self.calm = True, 0
        else:
            self.calm = self.calm + 1 if m < self.down else 0
            if self.calm >= self.hold:
                self.use_fast, self.calm = False, 0
        return p

    def _borders(self, st) -> bool:
        """Soft edges where two motions meet for this pair? (fast motion, no matter how much of the picture moves)"""
        now = self.soft and (self.use_borders or (not st.cut and not st.jump and st.motion_p95 > self.up))
        if st.jump:
            return self.soft and self.use_borders
        self.borders_calm = self.borders_calm + 1 if now and st.motion_p95 < self.down else 0
        self.use_borders = now and not st.cut and self.borders_calm < self.hold
        return now

    def _fused(self, a, b, pf: Pair) -> Pair:
        """Both sets for a fast pair: the fast set's flow, upsampled to the base size, and the base
        set's; per region the one with the smaller luma warp error at t = 0.5 (win x win average).
        Large fast motion comes from the small network, thin objects in front of it (the missile on
        the wing) from the large one."""
        B = self.base
        pb = B.analyze(a, b)
        nw, nh, fw, fh = B.nw, B.nh, self.fast.nw, self.fast.nh
        ff = F.interpolate(pf.fm05[:, :, :fh, :fw].float(), size=(nh, nw), mode="bilinear", align_corners=False)
        ff[:, 0:4] *= nw / fw
        fb = pb.fm05[:, :, :nh, :nw].float()
        x0, x1 = luma(a[1][:, :, :nh, :nw].float()), luma(b[1][:, :, :nh, :nw].float())
        win = 9; pad = win // 2
        pool = lambda e: F.avg_pool2d(F.pad(e, (pad,) * 4, mode="replicate"), win, 1)
        err = lambda f: pool((backwarp(x0, f[:, 0:2]) - backwarp(x1, f[:, 2:4])).abs())
        eb, ef = err(fb), err(ff)
        use = pool(((eb < ef)).float())                       # 1: base set
        fm = pb.fm05.clone()
        fm[:, :, :nh, :nw] = ff + use * (fb - ff)
        self.fuse_log.append(float(use.mean()))
        out = Pair(pb.a, pb.b, fm, pf.stats)
        out.rt = B
        return out

    def synth(self, p: Pair, *args, **kw) -> torch.Tensor:
        return p.rt.synth(p, *args, **kw)
