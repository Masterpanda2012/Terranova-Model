"""
Front end v5 ("line5"): v4 plus the two fixes the Dec 10 validation run pointed at.  The candidate stage is
now the bottleneck (recall 0.29 at SNR 7-10, 0.82 at 10-20 on the validation days), and on real NEOSSat
frames the line filters still lose sensitivity to cosmic rays and uneven noise.

    1. Sharp-pixel masking BEFORE the line filters.  v4 masks only cosmic rays that are bright enough to be
       box candidates (>= 6 px at 2.5 sigma, SNR >= 6) and shorter than 6 px.  The rest (faint hits, 1-3 px
       hits, and long oblique hits that are thin) still enter the line sums.  v5 also masks every pixel
       that is significant on its own (|diff| >= SHARP_K sigma) AND too sharp to be starlight: its value
       minus the mean of its 8 neighbours is more than SHARP_FRAC of its value.  Light through the optics
       is spread by the PSF; a cosmic ray is not.
         single-pixel hit 1.0 | one-pixel-wide oblique hit ~0.75 | point source, PSF sigma 0.6 px ~0.84
         streak, PSF sigma 0.6 px ~0.56 | streak, sigma 0.8 px ~0.41 | streak, sigma 1.2 px ~0.24
       so the default 0.68 keeps every streak with PSF sigma >= 0.6 px.  Faint streaks have no pixel
       above SHARP_K anyway; this mask only removes what would have been clipped noise in their line sums.
       Point-like sources ARE masked from the line image, but they are still box candidates.
    2. Local noise normalisation.  v4 divides the whole binned image by one robust scale.  Real frames have
       noise that changes across the field (star residuals, vignetting, the CCD's warm corner), so one scale
       is too small in noisy regions (false line candidates) and too large in quiet ones (missed streaks).
       v5 measures a robust median and scale in blocks of LOCAL_BLOCK binned px (masked pixels left out),
       smooths the block map, and normalises each pixel by its own region.
    Everything else is v4: masked, coverage-normalised line filters, destriping, negative blobs masked,
    line candidates with their own budget of max_cands.

Use it like v4:
    import frontend_v5; frontend_v5.install()        # or TERRANOVA_FRONTEND=v5 once frontend_v4.py knows v5
Every script that takes --front-end (real_eval.py, train.py, terranova_studio.py) accepts v5 after the
small frontend_v4.py patch in this folder's README.  rc.DETECTOR_VERSION becomes "line5", so cached
training and validation sets are rebuilt and never mixed with v4 ones.

Compare on synthetic frames with heavy cosmic rays (no real data needed, ~3 min):
    python frontend_bench.py --frames 30 --cosmic 300
On your validation days (the real decision):
    python real_eval.py --dir $R/2026046 --dir $R/2026270 --front-end v5 --inject 3000 --repeat 2 ...
"""
import numpy as np
from scipy import ndimage as nd

import frontend_v4 as v4
import terranova_reality_checks as rc

VERSION = "line5"
SHARP_K = 4.0          # sigma: only pixels this significant on their own are tested for sharpness
SHARP_FRAC = 0.68      # (value - mean of 8 neighbours) / value above this = too sharp for the optics
SHARP_GROW = 1         # px the sharp-pixel mask is grown by
LOCAL_BLOCK = 24       # binned px per side of the blocks for the local noise map (48 native px)
LOCAL_MIN_VALID = 0.5  # a block needs this fraction of valid pixels, otherwise it takes its neighbours' value
K_LINE_SHIFT = -0.5    # v5's line significance is measured against LOCAL noise, so its numbers are not on v4's
                       # scale.  Callers pass k_line (4.75 everywhere); v5 thresholds at k_line + K_LINE_SHIFT.
                       # Chosen on synthetic NEOSSat-like frames (frontend_bench.py, Dec 14 2026): at 4.25 v5
                       # gives fewer false line candidates per frame than v4 at 4.75 (34 vs 47) and higher
                       # recall (SNR 7-10: 0.41 vs 0.32; 10-20: 0.84 vs 0.69).  Re-check on real validation days.


def sharp_mask(diff, sigma, k=SHARP_K, frac=SHARP_FRAC):
    """Pixels that are significant on their own and too sharp for the PSF, positive or negative."""
    a = np.abs(diff)
    hot = a >= k * sigma
    if not hot.any():
        return hot
    s8 = nd.uniform_filter(diff.astype(np.float32), size=3, mode="nearest") * 9.0 - diff
    sharp = np.zeros_like(hot)
    ys, xs = np.nonzero(hot)
    c = diff[ys, xs]
    sharp[ys, xs] = (c - s8[ys, xs] / 8.0) / c > frac
    if SHARP_GROW and sharp.any():
        sharp = nd.binary_dilation(sharp, iterations=SHARP_GROW)
    return sharp


def _fill_blocks(v, ok):
    """Replace blocks without enough valid pixels by the median of their valid neighbours (repeat)."""
    v = v.copy()
    for _ in range(8):
        if ok.all():
            break
        vv = np.where(ok, v, np.nan)
        pad = np.pad(vv, 1, mode="edge")
        stack = np.stack([pad[i:i + v.shape[0], j:j + v.shape[1]] for i in range(3) for j in range(3)])
        with np.errstate(all="ignore"):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                nb = np.nanmedian(stack, axis=0)
        newly = ~ok & np.isfinite(nb)
        v[newly] = nb[newly]
        ok = ok | newly
    if not ok.all():
        v[~ok] = np.median(v[ok]) if ok.any() else 1.0
    return v


def local_scale(b, valid, block=LOCAL_BLOCK):
    """Robust median and scale maps of the binned image, measured per block on valid pixels only, median-
    smoothed over 3 x 3 blocks and interpolated back to full resolution."""
    ny, nx = b.shape
    nby, nbx = max(1, ny // block), max(1, nx // block)
    med = np.zeros((nby, nbx), np.float32)
    mad = np.zeros((nby, nbx), np.float32)
    ok = np.zeros((nby, nbx), bool)
    for i in range(nby):
        y0, y1 = i * block, ny if i == nby - 1 else (i + 1) * block
        for j in range(nbx):
            x0, x1 = j * block, nx if j == nbx - 1 else (j + 1) * block
            v = b[y0:y1, x0:x1][valid[y0:y1, x0:x1]]
            if v.size >= LOCAL_MIN_VALID * (y1 - y0) * (x1 - x0):
                m = np.median(v)
                med[i, j], mad[i, j] = m, 1.4826 * np.median(np.abs(v - m))
                ok[i, j] = mad[i, j] > 0
    if not ok.any():
        m, s = v4._robust(b[valid] if valid.any() else b.ravel())
        return np.full(b.shape, m, np.float32), np.full(b.shape, max(s, 1e-9), np.float32)
    med, mad = _fill_blocks(med, ok), _fill_blocks(mad, ok)
    if min(nby, nbx) >= 3:
        med, mad = nd.median_filter(med, 3, mode="nearest"), nd.median_filter(mad, 3, mode="nearest")
    zy, zx = ny / nby, nx / nbx
    yy = np.clip((np.arange(ny) + 0.5) / zy - 0.5, 0, nby - 1)
    xx = np.clip((np.arange(nx) + 0.5) / zx - 0.5, 0, nbx - 1)
    up = lambda a: nd.map_coordinates(a, np.meshgrid(yy, xx, indexing="ij"), order=1, mode="nearest")
    # a block's scale can never be below a quarter of the frame's: guards against blocks that are all sky
    # with a few valid pixels left
    gmad = float(np.median(mad))
    return up(med).astype(np.float32), np.maximum(up(mad), 0.25 * gmad).astype(np.float32)


def line_image_v5(diff, pmask, use_destripe=True):
    """v4.line_image with local (per-region) normalisation instead of one global scale."""
    ny, nx = diff.shape
    ny2, nx2 = ny // 2, nx // 2
    b = diff[:2 * ny2, :2 * nx2].reshape(ny2, 2, nx2, 2).sum(axis=(1, 3))
    valid = ~pmask[:2 * ny2, :2 * nx2].reshape(ny2, 2, nx2, 2).any(axis=(1, 3))
    med, mad = local_scale(b, valid)
    z = (b - med) / mad
    if use_destripe:
        z = v4.destripe(z, valid)
    z = np.clip(z, -3.0, 3.0).astype(np.float32)
    z[~valid] = 0.0
    return z, valid, b


def masks_v5(diff, sigma, k_sigma=2.5, min_pix=6, snr_min=6.0):
    """Box candidates, the v4 point / negative mask plus the v5 sharp-pixel mask, and the elongated-box mask
    used for the clash test."""
    cands, used = rc.box_candidates(diff, sigma, k_sigma, min_pix, snr_min, want_mask=True)
    pmask, used_long = v4.point_mask(diff, sigma, cands, used, k_sigma, min_pix, snr_min)
    sm = sharp_mask(diff, sigma)
    return cands, pmask | sm, used_long & ~sm, sm


def line_candidates_v5(diff, sigma, k_sigma=2.5, min_pix=6, snr_min=6.0, k_line=4.75, k_grow=3.5,
                       max_cands=64, use_destripe=True):
    """Same signature and output as rc.line_candidates; all box candidates kept, up to max_cands line
    candidates on top."""
    k_line = k_line + K_LINE_SHIFT
    cands, pmask, used_long, _ = masks_v5(diff, sigma, k_sigma, min_pix, snr_min)
    z, valid, b = line_image_v5(diff, pmask, use_destripe)
    S, K = v4.line_filter_max_masked(z, valid)
    lab, n = nd.label(S > k_grow)
    if n == 0:
        return cands
    ny2, nx2 = z.shape
    idx = np.arange(1, n + 1)
    peak = np.asarray(nd.maximum(S, lab, idx))
    sizes = np.bincount(lab.ravel(), minlength=n + 1)[1:]
    used2 = used_long[:2 * ny2, :2 * nx2].reshape(ny2, 2, nx2, 2).any(axis=(1, 3))
    clash = np.bincount(lab[used2], minlength=n + 1)[1:] > 0
    keep = np.nonzero((peak >= k_line) & (sizes >= 3) & ~clash)[0]
    keep = keep[np.argsort(-peak[keep])][:max_cands]
    boxes = nd.find_objects(lab)
    nl = len(rc.LINE_LENGTHS)
    for k in keep:
        sl = boxes[k]
        ys, xs = np.nonzero(lab[sl] == k + 1)
        ys, xs = ys + sl[0].start, xs + sl[1].start
        mx, my, lam, ang = rc._moments(xs.astype(float), ys.astype(float), S[ys, xs] - k_grow + 1e-3)
        j = int(np.argmax(S[ys, xs]))
        lk = 2.0 * rc.LINE_LENGTHS[K[ys[j], xs[j]] % nl]
        cands.append(dict(x=float(2 * mx + 0.5), y=float(2 * my + 0.5), snr=float(peak[k]),
                          flux=float(b[ys, xs].sum()),
                          length=float(np.sqrt(max(48 * lam - lk ** 2, 1.0))), angle=float(ang),
                          npix=int(4 * len(xs)), stage="line"))
    return cands


def line_map_v5(diff, sigma):
    """The significance image v5 thresholds (2 x 2-binned), for display and miss diagnosis."""
    _, pmask, _, _ = masks_v5(diff, sigma)
    z, valid, _ = line_image_v5(diff, pmask)
    return v4.line_filter_max_masked(z, valid)[0]


def install():
    rc.line_candidates = line_candidates_v5
    rc.DETECTOR_VERSION = VERSION
    return "v5"
