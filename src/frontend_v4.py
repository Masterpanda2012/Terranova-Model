"""
Front end v4 ("line4"): the v3 candidate generator (box filter + oriented line filters) with three
fixes aimed at real backgrounds, where v3's line stage lost most of its sensitivity.

    1. Point-like box candidates (cosmic rays, hot pixels, star residuals; < POINT_LEN px long) are
       MASKED out of the line image instead of clipped.  In v3 each of ~300 cosmic rays per real frame
       still adds +3 sigma to every line filter that crosses it, and any line blob that touched one was
       thrown away ("clash").  Elongated box candidates (possible streak fragments) are still used
       for the clash test.
    2. Each line filter is normalised by the number of valid (unmasked, in-frame) pixels it covers,
       so masking and the frame edge do not bias the significance, and the per-filter noise is
       measured only where the filter is fully covered.
    3. Row and column offsets (readout banding) are removed from the line image before filtering.
       Correlated noise like banding grows faster than sqrt(length) in a line sum and pushes faint
       streaks under k_line; run --diagnose to see whether your frames have it.
    Also: line candidates get their own budget of max_cands, on top of the box candidates.  In v3 the
    real frames' 200-400 box candidates used up the whole 64-candidate cap, so no line candidate
    could ever be kept.

Use it from any script that imports terranova_reality_checks:
    import frontend_v4; frontend_v4.install()            # or set TERRANOVA_FRONTEND=v4
All existing code (FrontEnd, OnboardPipeline, data.py, train.py) then uses the v4 generator, and
rc.DETECTOR_VERSION becomes "line4" so cached training sets are rebuilt.

Diagnose the line stage on your real frames (no classifier needed):
    python frontend_v4.py --diagnose --dir ../real_data/neossat/2026001 --product cor
"""
import argparse
import os
import warnings

import numpy as np
from scipy import ndimage as nd

import terranova_reality_checks as rc

VERSION = "line4"
POINT_LEN = 6.0       # px: box candidates shorter than this are treated as point-like and masked
MASK_GROW = 2         # px the point-like mask is grown by
MIN_COVER = 0.6       # a line filter needs at least this fraction of its pixels valid to count
_V3 = rc.line_candidates

# ---------------------------------------------------------------------- run-time settings
# TERRANOVA_V4_<NAME>=value changes a setting for one run without editing this file.  K_LINE and K_GROW
# win over the values the pipeline passes in; child processes inherit the variables.
_DEFAULTS = dict(K_LINE=4.75, K_GROW=3.5, POINT_LEN=POINT_LEN, MASK_GROW=MASK_GROW, MIN_COVER=MIN_COVER)
ENV_PREFIX = "TERRANOVA_V4_"


def _env(name):
    raw = os.environ.get(ENV_PREFIX + name)
    return None if raw in (None, "") else type(_DEFAULTS[name])(raw)


def param(name):
    v = _env(name)
    return _DEFAULTS[name] if v is None else v


def param_or(name, passed):
    v = _env(name)
    return passed if v is None else v


def version_tag():
    # "line4" with the default settings; otherwise the tag lists the overrides (names cached sets)
    o = {k: _env(k) for k in _DEFAULTS if _env(k) is not None and _env(k) != _DEFAULTS[k]}
    return VERSION + "".join(f"-{k.lower()}{v:g}" for k, v in sorted(o.items()))


# ---------------------------------------------------------------------- building blocks
def destripe(z, valid):
    """Subtract the median of each row, then of each column, over valid pixels only."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        r = np.nan_to_num(np.nanmedian(np.where(valid, z, np.nan), axis=1))
        z = z - r[:, None]
        c = np.nan_to_num(np.nanmedian(np.where(valid, z, np.nan), axis=0))
    return (z - c[None, :]).astype(np.float32)


def _robust(v):
    med = np.median(v)
    return med, 1.4826 * np.median(np.abs(v - med))


def line_filter_max_masked(z, valid, lengths=rc.LINE_LENGTHS, n_ang=rc.LINE_ANGLES, min_cover=None):
    """Like rc.line_filter_max, but masked pixels contribute nothing and each response is divided by
    sqrt(number of valid pixels under the filter), then by its own robust noise measured where the
    filter is at least min_cover covered.  Returns (S, K) like rc.line_filter_max."""
    if min_cover is None:
        min_cover = param("MIN_COVER")
    S = np.full(z.shape, -np.inf, np.float32)
    K = np.zeros(z.shape, np.int16)
    w = valid.astype(np.float32)
    zv = (z * w).astype(np.float32)
    L0 = lengths[0]
    for ia in range(n_ang):
        th = np.pi * ia / n_ang
        ux, uy = np.cos(th), np.sin(th)
        r, n = np.zeros_like(zv), np.zeros_like(zv)
        for i in range(L0):
            t = i - (L0 - 1) / 2.0
            dy, dx = int(round(t * uy)), int(round(t * ux))
            rc._shift_add(r, zv, dy, dx)
            rc._shift_add(n, w, dy, dx)
        taps = L0
        for il, L in enumerate(lengths):
            if il:
                h = L / 4.0
                r2, n2 = np.zeros_like(r), np.zeros_like(n)
                for s in (-1, 1):
                    dy, dx = int(round(s * h * uy)), int(round(s * h * ux))
                    rc._shift_add(r2, r, dy, dx)
                    rc._shift_add(n2, n, dy, dx)
                r, n = r2, n2
                taps *= 2
            ok = n >= min_cover * taps
            score = r / np.sqrt(np.maximum(n, 1.0))
            samp = score[::3, ::3][ok[::3, ::3]]
            if samp.size < 100:
                continue
            med, mad = _robust(samp)
            zz = np.where(ok, (score - med) / max(mad, 1e-9), -np.inf).astype(np.float32)
            better = zz > S
            S[better] = zz[better]
            K[better] = ia * len(lengths) + il
    return S, K


def point_mask(diff, sigma, cands, used, k_sigma=2.5, min_pix=6, snr_min=6.0):
    """Pixels to leave out of the line image (grown by MASK_GROW): point-like positive box candidates,
    and every NEGATIVE blob (cosmic rays, star residuals or objects from the previous frame; a new
    streak is always positive in cur - prev).  Also returns the box mask of the elongated positive
    candidates, which is still used for the clash test."""
    point_len, grow = param("POINT_LEN"), param("MASK_GROW")
    lab, n = nd.label(used)
    point = np.zeros(n + 1, bool)
    ny, nx = diff.shape
    for cd in cands:
        if cd["length"] < point_len:
            l = lab[int(np.clip(round(cd["y"]), 0, ny - 1)), int(np.clip(round(cd["x"]), 0, nx - 1))]
            point[l] = l > 0
    _, neg = rc.box_candidates(-diff, sigma, k_sigma, min_pix, snr_min, want_mask=True)
    pm = point[lab] | neg
    if grow and pm.any():
        pm = nd.binary_dilation(pm, iterations=grow)
    return pm, used & ~point[lab]


def line_image(diff, pmask, use_destripe=True):
    """2 x 2-binned significance image for the line filters, and its valid-pixel map."""
    ny, nx = diff.shape
    ny2, nx2 = ny // 2, nx // 2
    b = diff[:2 * ny2, :2 * nx2].reshape(ny2, 2, nx2, 2).sum(axis=(1, 3))
    valid = ~pmask[:2 * ny2, :2 * nx2].reshape(ny2, 2, nx2, 2).any(axis=(1, 3))
    med, mad = _robust(b[::3, ::3][valid[::3, ::3]])
    z = (b - med) / max(mad, 1e-9)
    if use_destripe:
        z = destripe(z, valid)
    z = np.clip(z, -3.0, 3.0).astype(np.float32)
    z[~valid] = 0.0
    return z, valid, b


# ---------------------------------------------------------------------- the v4 generator
def line_candidates_v4(diff, sigma, k_sigma=2.5, min_pix=6, snr_min=6.0, k_line=4.75, k_grow=3.5,
                       max_cands=64, use_destripe=True):
    """Same signature and output as rc.line_candidates.  All box candidates are kept; up to
    max_cands line candidates are added on top (their own budget)."""
    k_line, k_grow = param_or("K_LINE", k_line), param_or("K_GROW", k_grow)
    cands, used = rc.box_candidates(diff, sigma, k_sigma, min_pix, snr_min, want_mask=True)
    pmask, used_long = point_mask(diff, sigma, cands, used, k_sigma, min_pix, snr_min)
    z, valid, b = line_image(diff, pmask, use_destripe)
    S, K = line_filter_max_masked(z, valid)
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


def install(version="v4"):
    """Make every user of terranova_reality_checks use this front end (version "v4") or v3."""
    if version == "v4":
        rc.line_candidates = line_candidates_v4
        rc.DETECTOR_VERSION = version_tag()
    elif version == "v3":
        rc.line_candidates = _V3
        rc.DETECTOR_VERSION = "line3"
    elif version == "v5":
        import frontend_v5
        return frontend_v5.install()
    else:
        raise ValueError(f"unknown front end {version!r} (v3, v4 or v5)")
    return version


def install_from_env():
    """Worker processes (DataLoader, multiprocessing) re-import modules; they inherit the
    environment, so the choice travels as TERRANOVA_FRONTEND=v3|v4."""
    return install(os.environ.get("TERRANOVA_FRONTEND", "v3"))


def use(version):
    """Set the environment variable (for child processes) and install in this process."""
    os.environ["TERRANOVA_FRONTEND"] = version
    return install(version)


# ---------------------------------------------------------------------- diagnosis
def noise_profile(z, valid, n_ang=8):
    """MAD of plain line sums relative to sqrt(taps) x MAD(z), per filter length (median over angles).
    1.0 = white noise; > 1 = noise that is correlated along lines (banding, residual patterns)."""
    _, s0 = _robust(z[::3, ::3][valid[::3, ::3]])
    w = valid.astype(np.float32)
    zv = (z * w).astype(np.float32)
    out = {L: [] for L in rc.LINE_LENGTHS}
    for ia in range(n_ang):
        th = np.pi * (ia + 0.5) / n_ang
        ux, uy = np.cos(th), np.sin(th)
        r, n = np.zeros_like(zv), np.zeros_like(zv)
        L0 = rc.LINE_LENGTHS[0]
        for i in range(L0):
            t = i - (L0 - 1) / 2.0
            rc._shift_add(r, zv, int(round(t * uy)), int(round(t * ux)))
            rc._shift_add(n, w, int(round(t * uy)), int(round(t * ux)))
        taps = L0
        for il, L in enumerate(rc.LINE_LENGTHS):
            if il:
                h = L / 4.0
                r2, n2 = np.zeros_like(r), np.zeros_like(n)
                for s in (-1, 1):
                    rc._shift_add(r2, r, int(round(s * h * uy)), int(round(s * h * ux)))
                    rc._shift_add(n2, n, int(round(s * h * uy)), int(round(s * h * ux)))
                r, n = r2, n2
                taps *= 2
            full = (n >= taps - 0.5)[::3, ::3]
            _, mad = _robust(r[::3, ::3][full])
            out[L].append(mad / (s0 * np.sqrt(taps)))
    return {L: float(np.median(v)) for L, v in out.items()}


def peak_near(S, seg, tol_binned=3.0):
    """Highest line significance within tol of a segment given in native pixels (S is 2 x 2-binned)."""
    x1, y1, x2, y2 = [v / 2.0 for v in seg]
    ny, nx = S.shape
    yy, xx = np.mgrid[0:ny, 0:nx]
    d = np.array([x2 - x1, y2 - y1])
    L = max(np.linalg.norm(d), 1e-6)
    u = d / L
    along = (xx - x1) * u[0] + (yy - y1) * u[1]
    perp = np.abs(-(xx - x1) * u[1] + (yy - y1) * u[0])
    m = (perp <= tol_binned) & (along >= -tol_binned) & (along <= L + tol_binned)
    return float(S[m].max()) if m.any() else np.nan


def _v3_line_S(d):
    """v3's line image and filters, exactly as rc.line_candidates builds them."""
    ny, nx = d.shape
    b = d[:2 * (ny // 2), :2 * (nx // 2)].reshape(ny // 2, 2, nx // 2, 2).sum(axis=(1, 3))
    med, mad = _robust(b[::3, ::3])
    z = np.clip((b - med) / max(mad, 1e-9), -3, 3).astype(np.float32)
    return z, rc.line_filter_max(z)[0]


def _v4_line_S(d, sigma):
    c2, u2 = rc.box_candidates(d, sigma, want_mask=True)
    z, valid, _ = line_image(d, point_mask(d, sigma, c2, u2)[0], True)
    return z, valid, line_filter_max_masked(z, valid)[0]


def diagnose(args):
    import terranova_real as tr
    files = tr.find_files(args.dir, args.product)
    if not files:
        raise SystemExit(f"no {args.product} files in {args.dir}")
    frames = [tr.load_frame(f) for f in files]
    for f in frames:
        f.setdefault("mode", "?")
    seqs = [s for s in tr.sequences(frames, 600.0) if ("FINE_POINT" in s[0]["mode"] or s[0]["mode"] == "?") and len(s) >= 2]
    for s in seqs:                                    # the dark the pipeline uses: leave-one-out median
        st_ = np.stack([f["img"] for f in s])
        for i, f in enumerate(s):
            f["dark"] = (np.median(np.delete(st_, i, axis=0), axis=0) if len(s) >= 4 else
                         np.median(st_, axis=0) if len(s) >= 3 else np.zeros(st_.shape[1:])).astype(np.float32)
    pairs = [(s[k - 1], s[k]) for s in seqs for k in range(1, len(s))][:args.pairs]
    if not pairs:
        raise SystemExit("no steady frame pairs")
    rng = np.random.default_rng(1)
    names = ("gaussian (ideal)", "real, no dark, v3", "real, LOO dark, v3", "real, LOO dark, v4")
    prof = {n: [] for n in names}
    peaks = {n: [] for n in names}
    print(f"{len(pairs)} steady frame pairs from {args.dir} (dark: leave-one-out median of each sequence)")
    for prev, cur in pairs:
        ny, nx = cur["img"].shape
        z0 = np.zeros((ny, nx), np.float32)
        diff0 = rc.calibrate_frame(cur["img"], z0, 40) - rc.calibrate_frame(prev["img"], z0, 40)
        diff = rc.calibrate_frame(cur["img"], cur["dark"], 40) - rc.calibrate_frame(prev["img"], prev["dark"], 40)
        sigma = rc.noise_sigma(diff)
        noise_var = sigma ** 2 / 2.0
        gauss = rng.normal(0, sigma, diff.shape).astype(np.float32)
        for name, d in zip(names[:3], (gauss, diff0, diff)):
            z = _v3_line_S(d)[0]
            prof[name].append(noise_profile(z, np.ones(z.shape, bool)))
        z, valid, _ = _v4_line_S(diff, sigma)
        prof[names[3]].append(noise_profile(z, valid))
        # streak-response test: the same streak (SNR args.snr, length args.length) on real and Gaussian noise
        for t in range(args.streaks):
            st = tr.place_streaks(rng, nx, ny, 1, margin=40)[0]
            L = args.length
            th = rng.uniform(0, np.pi)
            dx, dy = L * np.cos(th) / 2, L * np.sin(th) / 2
            st.update(L=L, snr=args.snr, seg=(st["xc"] - dx, st["yc"] - dy, st["xc"] + dx, st["yc"] + dy))
            add = tr.inject(np.zeros((ny, nx), np.float32), [st], noise_var, rng)
            peaks[names[0]].append(peak_near(_v3_line_S(gauss + add)[1], st["seg"]))
            peaks[names[1]].append(peak_near(_v3_line_S(diff0 + add)[1], st["seg"]))
            peaks[names[2]].append(peak_near(_v3_line_S(diff + add)[1], st["seg"]))
            peaks[names[3]].append(peak_near(_v4_line_S(diff + add, sigma)[2], st["seg"]))
    print("\n1. Noise of line sums relative to independent pixels (the ideal row is the reference: ~1.25,")
    print("   because the filters' rounded tap positions overlap a little).  Rows well above it at long")
    print("   lengths = noise correlated along lines, which hides faint long streaks.")
    print(f"   {'filter length (native px)':<28}" + "".join(f"{2 * L:>8d}" for L in rc.LINE_LENGTHS))
    for name, rows in prof.items():
        print(f"   {name:<28}" + "".join(f"{np.median([r[L] for r in rows]):8.2f}" for L in rc.LINE_LENGTHS))
    print("   'no dark' high: the block background, estimated per frame on top of the fixed pattern, steps")
    print("   between frames; the dark removes most of it.")
    print(f"\n2. Line-filter peak on one streak, SNR {args.snr:g}, {args.length:g} px "
          f"({len(peaks[names[0]])} streaks; k_line = 4.75 is the detection cut)")
    for name, v in peaks.items():
        v = np.array(v, float)
        print(f"   {name:<28} median {np.nanmedian(v):5.2f}   found (>= 4.75): {np.mean(v >= 4.75):5.2f}")
    print("   The closer a real row is to the ideal row, the less sensitivity real noise is costing.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--diagnose", action="store_true")
    ap.add_argument("--dir")
    ap.add_argument("--product", default="cor", choices=("raw", "cor"))
    ap.add_argument("--pairs", type=int, default=6, help="frame pairs to use")
    ap.add_argument("--streaks", type=int, default=10, help="test streaks per pair")
    ap.add_argument("--snr", type=float, default=10.0)
    ap.add_argument("--length", type=float, default=64.0)
    args = ap.parse_args()
    if not (args.diagnose and args.dir):
        ap.print_help()
        return
    diagnose(args)


if __name__ == "__main__":
    main()
