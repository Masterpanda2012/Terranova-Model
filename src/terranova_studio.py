"""
Terranova Studio (review desk): look through observations, decide on every candidate the pipeline finds,
and let the model learn from your decisions.

    pip install flask pillow pillow-heif        # pillow-heif: only needed for iPhone .HEIC photos
    python terranova_studio.py --run runs/ens_v4                      # open http://127.0.0.1:8765
    python terranova_studio.py --run runs/real_v5_s0 --front-end v5
    python terranova_studio.py --onnx runs/ens_v4/terranova_classifier.onnx    # scoring only, no learning

Put this file and studio_ui.html in the terranova_model folder (next to terranova_reality_checks.py, model.py,
frontend_v4.py, frontend_v5.py, terranova_real.py, data.py).  It runs the SAME code as training and
real_eval.py, so what you see is what the model does.

The desk
  * Left: "Upload photos" (JPEG, PNG, HEIC, TIFF, FITS; or drop files anywhere) and the review queue.
      - one photo        looks for streaks in that photo alone (see "Photos" below)
      - several photos   taken in a row of the same view: lined up, subtracted, tracked, like camera frames;
                         or separate photos, each analysed on its own
      - FITS / 16-bit    camera frames, exactly as before
    The Practice set is simulated with a known answer.  Practice decisions are never used for training.
  * Middle: Photo / Compare / Difference / Pipeline.  Wheel or pinch zooms, drag pans; the image can never
    leave the window.  M marks a streak the pipeline missed.
  * Right: one candidate at a time, with the model's score against your cutoff, the reasons for and against,
    and three answers: 1 Real object, 2 Unsure (no label), 3 Not real.  U undoes the last answer.
  * Model (top bar): cutoff, learning, recalibration, versions and roll-back.

Photos
  * The classifier compares two frames (previous, current, difference).  A single photo has no previous frame,
    so an EMPTY one (noise only) stands in for it.  Stars then cannot be subtracted: only elongated candidates
    are kept, and scores are less reliable than on consecutive frames.
  * Photos are reduced to at most PHOTO_MAX px (the flight camera is 1920 px wide; phone photos are blurrier
    per pixel than the training data).  Their noise is correlated by JPEG / phone processing, so the noise
    level is measured after the 3 x 3 box filter as well (photo_sigma).
  * Decisions on photos are saved and exported but do not train the model unless you choose that at upload.

Honest limits
  * Your decisions are a biased sample (you label what you look at).  Threshold and temperature suggestions are
    only as good as how representative those observations are.
  * Fine-tuning on a few dozen labels can overfit; the check labels and the guard set decide.  Final numbers
    still come from real_eval.py on held-out days, not from this tool.
  * Never open frames from your locked TEST days here: anything the model learns from them stops being a test.
"""
import argparse
import base64
import copy
import glob
import hashlib
import io
import json
import os
import re
import threading
import time
import uuid
from datetime import datetime, timedelta

import numpy as np

import studio_checks as checks
import terranova_reality_checks as rc

try:
    import frontend_v4
except ImportError:                       # v3 only
    frontend_v4 = None
try:
    import frontend_v5
except ImportError:
    frontend_v5 = None

try:                                      # iPhone photos (.heic)
    import pillow_heif
    pillow_heif.register_heif_opener()
except ImportError:
    pillow_heif = None

HERE = os.path.dirname(os.path.abspath(__file__))
CUT = 64
BLOCK = 40
PHOTO_MAX = 1920                          # px: longest side a photo is analysed at (the flight camera's width)
PHOTO_CANDS = 400                         # most candidates of one photo that go to the classifier
ANALYSIS_LOCK = threading.Lock()          # front-end install is global: one analysis at a time


# ====================================================================== small helpers
def now():
    return datetime.now().isoformat(timespec="seconds")


def sha(s, n=12):
    return hashlib.sha1(s.encode()).hexdigest()[:n]


def png_bytes(arr):
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG", optimize=False, compress_level=3)
    return buf.getvalue()


def jpg_bytes(arr):
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG", quality=92)
    return buf.getvalue()


def natural(name):
    """Sort key that puts IMG_9 before IMG_10."""
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", name)]


def png_b64(arr):
    return base64.b64encode(png_bytes(arr)).decode()


def robust(v):
    v = v[np.isfinite(v)]
    med = float(np.median(v))
    return med, float(1.4826 * np.median(np.abs(v - med))) or 1e-9


def stretch_asinh(img, sig_lo=2.0, sig_hi=40.0, ref=None):
    """Display stretch: median -> dark grey, asinh up to sig_hi noise sigmas.  ref = (med, mad) to give every
    frame of an observation the same stretch (so brightness changes are real, not the display)."""
    med, mad = ref if ref else robust(img[::4, ::4])
    z = np.clip((img - med) / mad, -sig_lo, sig_hi)
    lo, hi = np.arcsinh(-sig_lo / 2.0), np.arcsinh(sig_hi / 2.0)
    v = (np.arcsinh(z / 2.0) - lo) / (hi - lo)
    return (np.clip(v, 0, 1) * 255).astype(np.uint8)


def stretch_diff(diff, sigma):
    """Difference image: 0 -> mid grey, positive brighter, negative darker (tanh of sigma units)."""
    return (127.5 + 127.5 * np.tanh(diff / (4.0 * max(sigma, 1e-9)))).astype(np.uint8)


def heat_rgba(S, k_lo, k_hi):
    """Line-filter significance as a transparent colour map: invisible below k_lo."""
    S = np.where(np.isfinite(S), S, -99.0)
    t = np.clip((S - k_lo) / max(k_hi - k_lo, 1e-6), 0, 1)
    stops = np.array([[60, 20, 110], [190, 40, 120], [250, 120, 40], [255, 230, 90]], float)
    pos = t * (len(stops) - 1)
    i = np.clip(pos.astype(int), 0, len(stops) - 2)
    f = (pos - i)[..., None]
    rgb = stops[i] * (1 - f) + stops[i + 1] * f
    a = np.where(S >= k_lo, 70 + 185 * t, 0)
    return np.dstack([rgb, a]).astype(np.uint8)


def thumb(cut):
    """3 x 64 x 64 cut-out (prev, cur, diff in sigma units) -> one 196 x 64 grey PNG strip."""
    out = np.full((CUT, 3 * CUT + 4), 40, np.uint8)
    for c in range(3):
        out[:, c * (CUT + 2):c * (CUT + 2) + CUT] = (127.5 + 127.5 * np.tanh(cut[c].astype(np.float32) / 5.0)).astype(np.uint8)
    return png_b64(out)


def small(img8, width=168):
    """Down-sampled thumbnail of an 8-bit image, grey or colour (block mean)."""
    h, w = img8.shape[:2]
    f = max(1, int(np.ceil(w / width)))
    hh, ww = h // f, w // f
    return img8[:hh * f, :ww * f].reshape(hh, f, ww, f, *img8.shape[2:]).mean(axis=(1, 3)).astype(np.uint8)


def near_segment(x, y, seg, tol=6.0):
    x1, y1, x2, y2 = seg
    d = np.array([x2 - x1, y2 - y1], float)
    L = np.linalg.norm(d)
    rel = np.array([x - x1, y - y1], float)
    if L < 1e-6:
        return float(np.linalg.norm(rel)) <= tol
    u = d / L
    along, perp = rel @ u, abs(rel @ np.array([-u[1], u[0]]))
    return perp <= tol and -tol <= along <= L + tol


def peak_near(S, seg, tol_binned=3.0):
    """Highest line significance within tol of a segment in native pixels (S is 2 x 2-binned)."""
    x1, y1, x2, y2 = [v / 2.0 for v in seg]
    ny, nx = S.shape
    x0, x1b = int(max(min(x1, x2) - tol_binned - 1, 0)), int(min(max(x1, x2) + tol_binned + 2, nx))
    y0, y1b = int(max(min(y1, y2) - tol_binned - 1, 0)), int(min(max(y1, y2) + tol_binned + 2, ny))
    if x1b <= x0 or y1b <= y0:
        return float("nan")
    yy, xx = np.mgrid[y0:y1b, x0:x1b]
    d = np.array([x2 - x1, y2 - y1])
    L = max(np.linalg.norm(d), 1e-6)
    u = d / L
    along = (xx - x1) * u[0] + (yy - y1) * u[1]
    perp = np.abs(-(xx - x1) * u[1] + (yy - y1) * u[0])
    m = (perp <= tol_binned) & (along >= -tol_binned) & (along <= L + tol_binned)
    sub = S[y0:y1b, x0:x1b][m]
    sub = sub[np.isfinite(sub)]
    return float(sub.max()) if sub.size else float("nan")


def auc(score, y):
    y = np.asarray(y)
    if y.min() == y.max():
        return float("nan")
    order = np.argsort(score)
    ranks = np.empty(len(score))
    ranks[order] = np.arange(1, len(score) + 1)
    n1, n0 = y.sum(), len(y) - y.sum()
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def log_loss(p, y):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def balanced_acc(p, y, thr):
    y = np.asarray(y)
    tpr = float((p[y == 1] >= thr).mean()) if (y == 1).any() else np.nan
    tnr = float((p[y == 0] < thr).mean()) if (y == 0).any() else np.nan
    return float(np.nanmean([tpr, tnr])), tpr, tnr


def suggest_threshold(p, y):
    """Threshold with the best balanced accuracy on the labels (ties -> the middle of the best run)."""
    y = np.asarray(y)
    if len(y) < 6 or y.min() == y.max():
        return None
    grid = np.linspace(0.02, 0.98, 97)
    ba = np.array([balanced_acc(p, y, t)[0] for t in grid])
    best = np.flatnonzero(ba >= ba.max() - 1e-9)
    return float(grid[best[len(best) // 2]])


# ====================================================================== frames
def load_any(path):
    """FITS via terranova_real.load_frame (NEOSSat: ADU -> e-, overscan, dropped packets) with a
    generic astropy fallback; TIFF / PNG / JPEG via Pillow (converted to one grey channel)."""
    name = os.path.basename(path)
    low = name.lower()
    if re.search(r"\.(fits?|fts)(\.gz)?$", low):
        try:
            import terranova_real as tr
            f = tr.load_frame(path)
            f.setdefault("bad", np.zeros(f["img"].shape, bool))
            return dict(name=name, img=f["img"], t=f.get("t"), bad=f["bad"], mode=f.get("mode", "?"),
                        exp=f.get("exp"), n_sat=f.get("n_sat", 0), source="NEOSSat")
        except Exception:
            from astropy.io import fits
            with fits.open(path) as h:
                i = next(k for k, x in enumerate(h) if x.data is not None)
                img = np.asarray(h[i].data, np.float32)
                hd = h[i].header
            if img.ndim > 2:
                img = img.reshape(-1, *img.shape[-2:])[0]
            t = None
            try:
                t = datetime.fromisoformat(str(hd["DATE-OBS"]).strip())
            except Exception:
                pass
            exp = hd.get("EXPTIME", hd.get("EXPOSURE"))
            return dict(name=name, img=img, t=t, bad=np.zeros(img.shape, bool), mode="?",
                        exp=float(exp) if exp is not None else None, source="FITS")
    return load_photo(path, name)


def load_photo(path, name):
    """A picture file.  8-bit pictures (phones, JPEG, screenshots) become source "Photo": rotated as the camera
    intended, reduced to PHOTO_MAX px, with the colour version kept for display.  16-bit TIFF / PNG are camera
    frames and stay untouched (source "image")."""
    from PIL import Image, ImageOps
    if name.lower().endswith((".heic", ".heif")) and pillow_heif is None:
        raise ValueError("HEIC photos need one more package: run  pip install pillow-heif  and restart, "
                         "or export the photo as JPEG")
    im = Image.open(path)
    blank = lambda img: np.zeros(img.shape, bool)
    if im.mode.startswith("I") or im.mode == "F":
        img = np.ascontiguousarray(np.asarray(im).astype(np.float32))
        return dict(name=name, img=img, t=None, bad=blank(img), mode="?", exp=None, source="image")
    ex = im.getexif()
    sub = ex.get_ifd(0x8769) if ex else {}
    t = None
    try:
        t = datetime.strptime(str(sub.get(36867) or ex.get(306)), "%Y:%m:%d %H:%M:%S")
        t += timedelta(seconds=float("0." + str(sub.get(37521) or "0").strip()))
    except (ValueError, TypeError):
        pass
    try:
        exp = float(sub.get(33434))
    except (ValueError, TypeError, ZeroDivisionError):
        exp = None
    im = ImageOps.exif_transpose(im)
    if im.mode in ("RGBA", "LA", "P", "PA"):                       # transparent parts count as black
        im = im.convert("RGBA")
        im = Image.alpha_composite(Image.new("RGBA", im.size, (0, 0, 0, 255)), im)
    im = im.convert("RGB")
    size0 = im.size
    if min(size0) < 2 * CUT:
        raise ValueError(f"the picture is too small ({size0[0]} x {size0[1]} px; at least {2 * CUT} px a side)")
    a = np.asarray(im, np.float32)
    grey = Image.fromarray(0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2])
    f = PHOTO_MAX / max(size0)
    if f < 1:
        size = (max(1, round(size0[0] * f)), max(1, round(size0[1] * f)))
        grey, im = grey.resize(size, Image.BOX), im.resize(size, Image.BOX)
    img = np.array(grey, np.float32)
    n_sat = int((img >= 250).sum())
    # +-0.5 level of dither: 8-bit skies are often one constant value, which would measure as zero noise
    img += np.random.default_rng(0).uniform(-0.5, 0.5, img.shape).astype(np.float32)
    return dict(name=name, img=img, rgb=np.asarray(im), t=t, bad=blank(img), mode="PHOTO", exp=exp, n_sat=n_sat,
                source="Photo", size0=size0)


def photo_sigma(diff):
    """Noise of a photo's difference image.  JPEG and phone processing smooth the noise, so neighbouring pixels
    agree and the 3 x 3 box filter averages it down less than for a real sensor; use the larger estimate, or
    every lump of processed noise would become a candidate.  The two agree for independent pixels."""
    from scipy import ndimage as nd
    return float(max(rc.noise_sigma(diff), 3.0 * rc.noise_sigma(nd.uniform_filter(diff, 3)), 1e-3))


def star_map(img):
    """Where a photo has something bright on its own (stars, lights), grown by 3 px."""
    from scipy import ndimage as nd
    c = rc.calibrate_frame(img, np.zeros(img.shape, np.float32), BLOCK)
    return nd.binary_dilation(nd.uniform_filter(c, 3) > 1.5 * photo_sigma(c), iterations=3)


def star_shift(a, b):
    """Sub-pixel (dy, dx) that lines a up with b: phase correlation on the central part, then two Lucas-Kanade
    steps (same method as external_data.phase_shift)."""
    from scipy import ndimage as nd
    ny, nx = a.shape
    c = (slice(ny // 8, ny - ny // 8), slice(nx // 8, nx - nx // 8))
    a, b = np.clip(a[c], -50, 50), np.clip(b[c], -50, 50)
    R = np.fft.rfft2(b) * np.conj(np.fft.rfft2(a))
    r = np.fft.irfft2(R / np.maximum(np.abs(R), 1e-9), s=a.shape)
    d = np.array(np.unravel_index(np.argmax(r), r.shape), float)
    d = np.where(d > np.array(r.shape) / 2, d - np.array(r.shape), d)
    for _ in range(2):
        w = nd.shift(a, d, order=1, mode="nearest", prefilter=False)
        gy, gx = np.gradient(w)
        m = (np.abs(gy) + np.abs(gx)) > 1.0
        if m.sum() < 50:
            break
        step = np.linalg.lstsq(np.stack([gy[m], gx[m]], 1), -(b - w)[m], rcond=None)[0]
        if np.abs(step).max() > 2:
            break
        d = d + step
    return d


def align_photos(frames):
    """Shift every photo onto the first one, so that stars cancel in the difference images.  Hand-held and
    fixed-tripod photos drift by many pixels.  Translation only.  Returns a note for the person."""
    from scipy import ndimage as nd
    z = np.zeros(frames[0]["img"].shape, np.float32)

    def flat(f):
        c = rc.calibrate_frame(f["img"], z, BLOCK)
        return np.clip(c / photo_sigma(c), -50, 50)

    def corr(a, b, ok):
        a, b = a[ok] - a[ok].mean(), b[ok] - b[ok].mean()
        return float((a * b).sum() / max(np.sqrt((a * a).sum() * (b * b).sum()), 1e-9))

    ref, moved, failed = flat(frames[0]), 0.0, []
    for f in frames[1:]:
        cur = flat(f)
        d = star_shift(cur, ref)
        out = nd.shift(np.ones(cur.shape, np.float32), d, order=1, mode="constant", cval=0, prefilter=False) < 0.999
        before = corr(cur, ref, np.ones(cur.shape, bool))
        after = corr(nd.shift(cur, d, order=1, mode="nearest", prefilter=False), ref, ~out) if (~out).mean() > 0.3 else -1
        if max(before, after) < 0.4:              # same view: ~0.7; two different skies: < 0.3 (background only)
            failed.append(f["name"])
        if after <= before or np.hypot(*d) < 0.05:
            continue
        f["img"] = nd.shift(f["img"], d, order=1, mode="nearest", prefilter=False)
        f["rgb"] = np.dstack([nd.shift(f["rgb"][..., i].astype(np.float32), d, order=1, mode="constant", prefilter=False)
                              for i in range(3)]).astype(np.uint8)
        f["bad"] = f["bad"] | out
        moved = max(moved, float(np.hypot(*d)))
    if failed:
        return (f"{len(failed)} photo(s) could not be lined up with the first one, so stars will show up as false "
                f"candidates. If these are different views, upload them as separate photos.")
    return f"Photos lined up (largest shift {moved:.0f} px)." if moved >= 1 else ""


def set_darks(frames, how):
    imgs = np.stack([f["img"] for f in frames])
    n = len(frames)
    if how == "auto":
        how = "loo" if n >= 4 else ("seq" if n >= 3 else "none")
    if how == "loo" and n >= 4:
        for i, f in enumerate(frames):
            f["dark"] = np.median(np.delete(imgs, i, axis=0), axis=0).astype(np.float32)
        return f"leave-one-out median of {n - 1} frames"
    if how == "seq" and n >= 3:
        d = np.median(imgs, axis=0).astype(np.float32)
        for f in frames:
            f["dark"] = d
        return f"median of all {n} frames"
    z = np.zeros(imgs.shape[1:], np.float32)
    for f in frames:
        f["dark"] = z
    return "none"


# ====================================================================== practice set (simulated, known answer)
PRACTICE = [
    # (title, objects [(snr, v px/frame, angle deg, first frame, last frame)], glare frames, cosmic storm, note)
    ("Faint mover", [(14, 26, 32, 1, 7)], (), False, "a faint object crossing slowly"),
    ("Bright mover beside glare", [(40, 22, 205, 0, 6)], (2, 3, 4, 5, 6), False, "stray light saturates part of the field"),
    ("Cosmic-ray storm", [], (), True, "no object: only radiation hits"),
    ("Two objects", [(9, 30, 120, 1, 7), (28, 40, 15, 2, 6)], (), False, "one faint, one bright"),
    ("Very faint mover", [(7, 24, 300, 0, 7)], (), False, "near the detection limit"),
    ("Fast crosser", [(30, 520, 12, 4, 4)], (), False, "crosses the whole field in one frame"),
    ("Glare only", [], (3, 4, 5, 6, 7), False, "stray light, nothing real"),
    ("Mover through a storm", [(18, 32, 75, 1, 7)], (), True, "a real object among many radiation hits"),
]


def practice_observation(idx, seed=0, W=768, H=480, n=8):
    """Simulated NEOSSat-like observation with the answer attached: fixed stars, static detector pattern,
    cosmic rays, optional stray-light glare (saturating) and moving objects defined by their per-frame SNR."""
    title, objs, glare, storm, note = PRACTICE[idx % len(PRACTICE)]
    rng = np.random.default_rng(1000 + 31 * idx + seed)
    sky, rn, full = 600.0, 8.0, 60000.0
    pattern = rng.normal(0, 30, (H, W)) + (rng.random((H, W)) < 2e-4) * rng.uniform(500, 5000, (H, W))
    ns = 220
    sx, sy = rng.uniform(0, W, ns), rng.uniform(0, H, ns)
    sf = np.exp(rng.uniform(np.log(800), np.log(4e5), ns))
    noise_var = sky + rn ** 2
    truth = [[] for _ in range(n)]
    frames = []
    t0 = datetime(2026, 12, 1, 3, 0, 0)
    for k in range(n):
        img = np.full((H, W), sky) + pattern
        rc.render_points(img, sx + rng.normal(0, 0.05), sy + rng.normal(0, 0.05), sf, sigma=0.9, r=3)
        if k in glare:                                     # stray light from outside the field, growing
            gx, gy = W + 60 - 25 * (k - glare[0]), H * 0.62
            yy, xx = np.mgrid[0:H, 0:W]
            img += 9e4 * (0.6 + 0.12 * (k - glare[0])) * np.exp(-((xx - gx) ** 2 + (yy - gy) ** 2) / (2 * 150.0 ** 2))
        for oi, (snr, v, ang, k0, k1) in enumerate(objs):
            if not k0 <= k <= k1:
                continue
            a = np.radians(ang)
            L = 0.45 * v if v < 300 else v
            xs0 = W * (0.22 + 0.5 * ((oi * 0.37) % 1)) if v < 300 else 0.0
            ys0 = H * (0.25 + 0.4 * ((oi * 0.61) % 1)) if v < 300 else H * 0.35
            cx = xs0 + v * (k - k0) * np.cos(a)
            cy = ys0 + v * (k - k0) * np.sin(a)
            x1, y1 = cx, cy
            x2, y2 = cx + L * np.cos(a), cy + L * np.sin(a)
            m = max(int(2 * L), 2)
            t = np.linspace(0, 1, m)
            S = 0.5 * (snr ** 2 + np.sqrt(snr ** 4 + 4 * snr ** 2 * 3.0 * (L + 2) * noise_var))
            rc.render_points(img, x1 + t * (x2 - x1), y1 + t * (y2 - y1), np.full(m, S / m), sigma=1.0, r=3)
            truth[k].append(dict(obj=oi, seg=[float(x1), float(y1), float(x2), float(y2)], snr=snr))
        img = rng.poisson(np.clip(img, 0, None)).astype(np.float64) + rng.normal(0, rn, (H, W))
        n_cr = rng.poisson(260 if storm else 35)
        for _ in range(n_cr):
            x0, y0 = rng.uniform(0, W), rng.uniform(0, H)
            amp = 54 * np.exp(rng.uniform(np.log(4), np.log(200)))
            ln = rng.uniform(0, 12) if rng.random() < 0.4 else 0
            a = rng.uniform(0, np.pi)
            m = int(ln * 1.5) + 1
            xs = np.clip((x0 + np.linspace(0, ln, m) * np.cos(a)).astype(int), 0, W - 1)
            ys = np.clip((y0 + np.linspace(0, ln, m) * np.sin(a)).astype(int), 0, H - 1)
            img[ys, xs] += amp / max(1, np.sqrt(m))
        img = np.clip(img, 0, full).astype(np.float32)
        frames.append(dict(name=f"P{idx + 1:02d}_frame{k + 1:02d}.sim", img=img, t=t0 + timedelta(seconds=k),
                           bad=np.zeros((H, W), bool), mode="SIMULATED", exp=1.0,
                           n_sat=int((img >= full).sum()), source="Simulated"))
    return dict(title=title, note=note, frames=frames, truth=truth, full_well=full)


# ====================================================================== model + learning
class Models:
    """Scores cut-outs with the ACTIVE version, fine-tunes, keeps versions."""

    def __init__(self, run, onnx_path, store, guard_path=None, anchor_path=None, use_anchor=True, camera=None):
        self.store = store
        self.vdir = os.path.join(store, "versions")
        os.makedirs(self.vdir, exist_ok=True)
        self.lock = threading.RLock()
        self.camera = camera or "B 50mm f/1.4, 5.86um"
        self.torch_ok = False
        self.net = self.onnx = self.onnx_path = None
        self._hash = {}
        self.T = 1.0
        self.reason = ""
        vfile = os.path.join(store, "versions.json")
        if os.path.exists(vfile):
            with open(vfile) as fh:
                st = json.load(fh)
            self.versions, self.active = st["versions"], st["active"]
        else:
            self.versions, self.active = [], None
        self.name = os.path.basename(os.path.normpath(run)) if run else (os.path.basename(onnx_path) if onnx_path else "")
        base_pt = os.path.join(run, "model.pt") if run else None
        base_T = 1.0
        if run and os.path.exists(os.path.join(run, "model_card.json")):
            with open(os.path.join(run, "model_card.json")) as fh:
                base_T = float(json.load(fh).get("temperature", 1.0))
        if base_pt and os.path.exists(base_pt):
            if not any(v["id"] == "v000" for v in self.versions):
                self.versions.insert(0, dict(id="v000", weights=os.path.abspath(base_pt), T=base_T, time=now(),
                                             note=f"starting model ({run})", report=None))
            known = next((v for v in self.versions if v["weights"] == os.path.abspath(base_pt)), None)
            if known is None:                              # the store was started with another run: use the one asked for
                known = dict(id=f"v{len(self.versions):03d}", weights=os.path.abspath(base_pt), T=base_T, time=now(),
                             note=f"starting model ({run})", report=None)
                self.versions.append(known)
                self.active = known["id"]
            if self.active is None:
                self.active = "v000"
        elif run and os.path.exists(os.path.join(run, "terranova_classifier.onnx")) and not onnx_path:
            onnx_path = os.path.join(run, "terranova_classifier.onnx")      # e.g. an ensemble: ONNX only
        # an ONNX-only model (an ensemble) scores with exactly that file, whatever versions the store holds
        self.onnx_only = bool(onnx_path) and not (base_pt and os.path.exists(base_pt))
        try:
            import torch  # noqa: F401
            from model import TinyCNN  # noqa: F401
            self.torch_ok = bool(self.versions) and not self.onnx_only
        except Exception as e:
            self.reason = f"PyTorch / model.py not importable ({e})"
        if self.onnx_only or not self.versions:
            if onnx_path:
                import onnxruntime as ort
                self.onnx_path = os.path.abspath(onnx_path)
                self.onnx = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
                self.reason = "ONNX only: scoring works, learning needs --run with model.pt"
            else:
                self.reason = "no model: candidates are shown without classifier scores"
        if self.torch_ok:
            self._load(self.active)
        self.guard = self._load_guard(guard_path)
        self.anchor_path, self.use_anchor = anchor_path, use_anchor
        self.anchor = None
        self.status = dict(running=False, phase="idle", step=0, steps=0, message="", last=None, runs=0)
        self.save()

    def save(self):
        with open(os.path.join(self.store, "versions.json"), "w") as fh:
            json.dump(dict(versions=self.versions, active=self.active), fh, indent=1)

    def version(self, vid):
        return next(v for v in self.versions if v["id"] == vid)

    def _new_net(self):
        from model import TinyCNN
        return TinyCNN()

    def _load(self, vid):
        import torch
        v = self.version(vid)
        net = self._new_net()
        net.load_state_dict(torch.load(v["weights"], map_location="cpu"))
        net.eval()
        with self.lock:
            self.net, self.T, self.active = net, float(v["T"]), vid

    def use(self, vid):
        self._load(vid)
        self.save()

    def identity(self):
        """Exactly which model scores right now, for the export."""
        v = self.version(self.active) if self.torch_ok else None
        path = v["weights"] if v else self.onnx_path
        if path and path not in self._hash:
            self._hash[path] = checks.file_sha256(path)
        return dict(name=self.name, version=self.label(), weights=os.path.basename(path) if path else None,
                    weights_sha256=self._hash.get(path), temperature=float(v["T"]) if v else None)

    def label(self):
        if self.torch_ok:
            return self.active
        return "onnx" if self.onnx is not None else "none"

    def _logits(self, net, x, batch=512):
        import torch
        out = []
        with torch.no_grad():
            for i in range(0, len(x), batch):
                out.append(net(torch.from_numpy(np.asarray(x[i:i + batch], np.float32))).float().numpy())
        return np.concatenate(out) if out else np.zeros((0, 2), np.float32)

    @staticmethod
    def _prob(logits, T):
        z = logits / T
        z = z - z.max(axis=1, keepdims=True)
        e = np.exp(z)
        return (e[:, 1] / e.sum(axis=1)).astype(np.float64)

    def predict(self, x):
        if len(x) == 0:
            return np.zeros(0)
        with self.lock:
            if self.net is not None:
                return self._prob(self._logits(self.net, x), self.T)
            if self.onnx is not None:
                return self.onnx.run(None, {self.onnx.get_inputs()[0].name: np.asarray(x, np.float32)})[0][:, 1].astype(np.float64)
        return np.full(len(x), np.nan)

    def _load_guard(self, path):
        cands = [path] if path else []
        det = getattr(rc, "DETECTOR_VERSION", "")
        for d in (os.path.join(HERE, "data_cache"), "data_cache"):
            cands += sorted(glob.glob(os.path.join(d, f"val_*seed1001*{det}.npz")))
            cands += sorted(glob.glob(os.path.join(d, "val_*seed1001*.npz")))
        cands += sorted(glob.glob(os.path.join(HERE, "val_*seed1001*.npz")))
        for p in cands:
            if p and os.path.exists(p):
                try:
                    z = np.load(p)
                    x, y = z["x"][:2000], z["y"][:2000]
                    return dict(path=p, x=x, y=y.astype(np.int64))
                except Exception:
                    continue
        return None

    def _get_anchor(self):
        """Simulated replay examples so fine-tuning does not forget: --anchor npz, or 1500 cut-outs made
        once with data.make_fixed_set (seed 5005, never used for validation or test) and cached."""
        if self.anchor is not None or not self.use_anchor:
            return self.anchor
        det = getattr(rc, "DETECTOR_VERSION", "line3")
        path = self.anchor_path or os.path.join(self.store, f"anchor_1500_seed5005_{det}.npz")
        if os.path.exists(path):
            z = np.load(path)
            self.anchor = dict(x=z["x"], y=z["y"].astype(np.int64), path=path)
            return self.anchor
        try:
            import data
            self.status.update(phase="anchor", message="making 1500 simulated replay examples (once, ~1-3 min) ...")
            out = data.make_fixed_set(1500, 5005, self.camera)
            x, y = out[0], out[1]
            np.savez_compressed(path, x=x, y=y)
            self.anchor = dict(x=x, y=y.astype(np.int64), path=path)
        except Exception as e:
            self.status["message"] = f"no simulated replay set ({e}); using weight anchoring only"
            self.use_anchor = False
        return self.anchor

    def recalibrate(self, x, y):
        """Refit the temperature on labelled cut-outs; saved as a new version (same weights)."""
        import torch
        with self.lock:
            lg = torch.from_numpy(self._logits(self.net, x))
        t = torch.from_numpy(np.asarray(y, np.int64))
        log_t = torch.zeros(1, requires_grad=True)
        opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=200)

        def closure():
            opt.zero_grad()
            loss = torch.nn.functional.cross_entropy(lg / log_t.exp(), t)
            loss.backward()
            return loss
        opt.step(closure)
        T_new = float(np.clip(log_t.detach().exp().item(), 0.2, 10.0))
        old = self.version(self.active)
        before = log_loss(self._prob(lg.numpy(), self.T), np.asarray(y))
        after = log_loss(self._prob(lg.numpy(), T_new), np.asarray(y))
        vid = f"v{len(self.versions):03d}"
        self.versions.append(dict(id=vid, weights=old["weights"], T=T_new, time=now(), parent=old["id"],
                                  note=f"temperature {self.T:.2f} -> {T_new:.2f}, refit on {len(y)} labels",
                                  report=dict(kind="temperature", n=len(y), log_loss_before=before, log_loss_after=after)))
        self.use(vid)
        return self.versions[-1]

    def finetune(self, train, check, thr, steps=200, lr=1e-4, lam=0.01, force=False):
        import torch
        from model import CalibratedModel, focal_loss
        st = self.status
        st.update(running=True, phase="prepare", step=0, steps=steps, message="preparing ...")
        try:
            Xtr, ytr = train
            anchor = self._get_anchor()
            st.update(phase="train", message="fine-tuning on your labels ...")
            with self.lock:
                base = copy.deepcopy(self.net)
                T, parent = self.T, self.active
            net = copy.deepcopy(base)
            net.train()
            ref = [p.detach().clone() for p in net.parameters()]
            opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.0)
            rng = np.random.default_rng(int(time.time()))
            pos, neg = np.flatnonzero(ytr == 1), np.flatnonzero(ytr == 0)
            bf = 32
            for s in range(steps):
                if len(pos) and len(neg):
                    idx = np.concatenate([rng.choice(pos, bf // 2), rng.choice(neg, bf - bf // 2)])
                else:
                    idx = rng.integers(0, len(ytr), bf)
                xb, yb = augment(Xtr[idx], rng), ytr[idx]
                if anchor is not None:
                    ia = rng.integers(0, len(anchor["y"]), bf)
                    xb = np.concatenate([xb, augment(anchor["x"][ia], rng)])
                    yb = np.concatenate([yb, anchor["y"][ia]])
                xt, yt = torch.from_numpy(xb), torch.from_numpy(yb.astype(np.int64))
                loss = focal_loss(net(xt), yt)
                loss = loss + lam * sum(((p - r) ** 2).sum() for p, r in zip(net.parameters(), ref))
                opt.zero_grad()
                loss.backward()
                opt.step()
                st["step"] = s + 1
            net.eval()
            st.update(phase="check", message="comparing old and new model ...")
            rep = dict(kind="finetune", parent=parent, n_train=int(len(ytr)), n_train_real=int((ytr == 1).sum()),
                       steps=steps, lr=lr, anchor=bool(anchor is not None), threshold=thr, time=now())
            p_old_tr, p_new_tr = self._prob(self._logits(base, Xtr), T), self._prob(self._logits(net, Xtr), T)
            rep["train_labels"] = dict(acc_before=balanced_acc(p_old_tr, ytr, thr)[0], acc_after=balanced_acc(p_new_tr, ytr, thr)[0])
            verdicts, ok = [], True
            Xc, yc = check
            if len(yc) >= 6 and yc.min() != yc.max():
                po, pn = self._prob(self._logits(base, Xc), T), self._prob(self._logits(net, Xc), T)
                c = dict(n=int(len(yc)), log_loss_before=log_loss(po, yc), log_loss_after=log_loss(pn, yc),
                         acc_before=balanced_acc(po, yc, thr)[0], acc_after=balanced_acc(pn, yc, thr)[0])
                rep["check_labels"] = c
                good = c["log_loss_after"] <= c["log_loss_before"] + 1e-4
                ok &= good
                verdicts.append(("better" if good else "WORSE") + f" on your {c['n']} check labels "
                                f"(log loss {c['log_loss_before']:.3f} -> {c['log_loss_after']:.3f})")
            else:
                rep["check_labels"] = None
                verdicts.append("not verified on your own data: label some uploads as 'check' (or keep labelling; "
                                "1 observation pair in 5 becomes check automatically)")
            if self.guard is not None:
                g = self.guard
                ao = auc(self._prob(self._logits(base, g["x"]), T), g["y"])
                an = auc(self._prob(self._logits(net, g["x"]), T), g["y"])
                rep["guard"] = dict(path=g["path"], n=int(len(g["y"])), auc_before=ao, auc_after=an)
                good = an >= ao - 0.005
                ok &= good
                verdicts.append(("kept" if good else "LOST") + f" accuracy on the synthetic validation set "
                                f"(AUC {ao:.4f} -> {an:.4f})")
            else:
                rep["guard"] = None
                verdicts.append("no synthetic validation set found (data_cache/val_*seed1001*.npz): forgetting not checked")
            rep["verdicts"] = verdicts
            rep["accepted"] = bool(ok or force)
            rep["forced"] = bool(force and not ok)
            if rep["accepted"]:
                vid = f"v{len(self.versions):03d}"
                d = os.path.join(self.vdir, vid)
                os.makedirs(d, exist_ok=True)
                torch.save(net.state_dict(), os.path.join(d, "model.pt"))
                onnx_file = None
                try:
                    cal = CalibratedModel(copy.deepcopy(net).eval(), T)
                    kw = dict(input_names=["cutouts"], output_names=["prob"], opset_version=13,
                              dynamic_axes={"cutouts": {0: "N"}, "prob": {0: "N"}})
                    onnx_file = os.path.join(d, "terranova_classifier.onnx")
                    try:
                        torch.onnx.export(cal, torch.zeros(1, 3, CUT, CUT), onnx_file, dynamo=False, **kw)
                    except TypeError:
                        torch.onnx.export(cal, torch.zeros(1, 3, CUT, CUT), onnx_file, **kw)
                except Exception as e:
                    rep["onnx_error"] = str(e)
                    onnx_file = None
                rep["onnx"] = onnx_file
                with open(os.path.join(d, "model_card.json"), "w") as fh:
                    json.dump(dict(model="TinyCNN (Terranova Studio fine-tune)", temperature=T, report=rep,
                                   candidate_detector=getattr(rc, "DETECTOR_VERSION", "?")), fh, indent=1, default=float)
                self.versions.append(dict(id=vid, weights=os.path.abspath(os.path.join(d, "model.pt")), T=T,
                                          time=now(), parent=parent, report=rep,
                                          note=f"fine-tuned on {len(ytr)} labels" + (" (forced)" if rep["forced"] else "")))
                self.use(vid)
                rep["version"] = vid
            st["last"] = rep
            st["message"] = ("KEPT as " + rep["version"]) if rep["accepted"] else "NOT kept: the old model stays active"
            return rep
        except Exception as e:
            st["message"] = f"fine-tune failed: {e}"
            st["last"] = dict(kind="finetune", accepted=False, verdicts=[f"error: {e}"])
            raise
        finally:
            st.update(running=False, phase="idle", runs=st.get("runs", 0) + 1)


def augment(x, rng):
    x = np.asarray(x, np.float32)
    out = np.empty_like(x)
    for i in range(len(x)):
        a = x[i][:, :, ::-1] if rng.random() < 0.5 else x[i]
        out[i] = np.rot90(a, rng.integers(4), axes=(1, 2))
    return (out * rng.uniform(0.8, 1.2, (len(x), 1, 1, 1))).astype(np.float32)


# ====================================================================== labels
class Labels:
    """Labelled cut-outs.  role: train | check | practice | photo.  Practice labels (simulated observations with a
    known answer) and photo labels are kept but never used to train, check or calibrate the model."""

    def __init__(self, store):
        self.dir = os.path.join(store, "cutouts")
        os.makedirs(self.dir, exist_ok=True)
        self.file = os.path.join(store, "labels.json")
        self.rec = {}
        if os.path.exists(self.file):
            with open(self.file) as fh:
                self.rec = json.load(fh)
        self.cache = {}
        self.lock = threading.Lock()
        self.since_learn = 0

    def save(self):
        tmp = self.file + ".tmp"
        with open(tmp, "w") as fh:
            json.dump(self.rec, fh, indent=0)
        os.replace(tmp, self.file)

    def put(self, rec, cut):
        with self.lock:
            np.save(os.path.join(self.dir, rec["id"] + ".npy"), cut.astype(np.float16))
            new = rec["id"] not in self.rec or self.rec[rec["id"]]["label"] != rec["label"]
            self.rec[rec["id"]] = rec
            self.cache[rec["id"]] = cut.astype(np.float16)
            if new and rec["role"] == "train":
                self.since_learn += 1
            self.save()

    def drop(self, lid):
        with self.lock:
            self.rec.pop(lid, None)
            self.cache.pop(lid, None)
            try:
                os.remove(os.path.join(self.dir, lid + ".npy"))
            except OSError:
                pass
            self.save()

    def arrays(self, role=None):
        """role None = every label that may touch the model (train + check), never practice."""
        ids = [k for k, r in self.rec.items() if (r["role"] == role if role else r["role"] in ("train", "check"))]
        xs = []
        for k in ids:
            if k not in self.cache:
                self.cache[k] = np.load(os.path.join(self.dir, k + ".npy"))
            xs.append(self.cache[k])
        y = np.array([self.rec[k]["label"] for k in ids], np.int64)
        x = np.stack(xs).astype(np.float32) if xs else np.zeros((0, 3, CUT, CUT), np.float32)
        return ids, x, y

    def for_pair(self, group):
        return [r for r in self.rec.values() if r["group"] == group]

    def counts(self):
        c = {f"{role}_{lab}": 0 for role in ("train", "check") for lab in ("real", "artifact")}
        for r in self.rec.values():
            if r["role"] in ("train", "check"):
                c[f"{r['role']}_{'real' if r['label'] else 'artifact'}"] += 1
        c["missed"] = sum(r.get("stage") == "missed" for r in self.rec.values() if r["role"] in ("train", "check"))
        c["photo"] = sum(r["role"] == "photo" for r in self.rec.values())
        c["practice"] = sum(r["role"] == "practice" for r in self.rec.values())
        return c


# ====================================================================== sessions (observations) + analysis
SESSIONS = {}
ORDER = []                              # sids in queue order


def analyse(sess, k, opts):
    """Run frames k-1, k through the front end, keeping every stage for display."""
    fr = sess["frames"]
    a, b = fr[k - 1], fr[k]
    fe = opts.get("front_end", "v3")
    tm = {}
    photo, single = b.get("source") == "Photo", bool(sess.get("single"))
    with ANALYSIS_LOCK:
        install_front_end(fe)
        t0 = time.perf_counter()
        cal_prev = rc.calibrate_frame(a["img"], a["dark"], BLOCK)
        cal_cur = rc.calibrate_frame(b["img"], b["dark"], BLOCK)
        tm["calibrate"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        prev_s = rc.register_shift(cal_prev, float(opts.get("drift", 0.0)))
        diff = (cal_cur - prev_s).astype(np.float32)
        sigma = photo_sigma(diff) if photo else float(rc.noise_sigma(diff))
        tm["difference"] = time.perf_counter() - t0
        k_line, k_grow = float(opts.get("k_line", 4.75)), 3.5
        max_cands = int(opts.get("max_cands", 64))
        t0 = time.perf_counter()
        cands = rc.line_candidates(diff, sigma, 2.5, 6, 6.0, k_line, k_grow, max_cands)
        tm["candidates"] = time.perf_counter() - t0
        S = None
        if opts.get("heat", False):
            t0 = time.perf_counter()
            S = line_map(diff, sigma, fe)
            tm["line map (display only)"] = time.perf_counter() - t0
    ny, nx = diff.shape
    border = int(opts.get("border", 8))
    bad = a["bad"] | b["bad"]
    keep = []
    for cd in cands:
        xi, yi = int(np.clip(round(cd["x"]), 0, nx - 1)), int(np.clip(round(cd["y"]), 0, ny - 1))
        if bad[yi, xi] or xi < border or yi < border or xi >= nx - border or yi >= ny - border:
            continue
        keep.append(cd)
    cands, n_raw = keep, len(keep)
    if single:
        # nothing to subtract the stars with, so only streak-shaped candidates mean anything
        cands = [cd for cd in cands if cd["length"] >= 12 and
                 (cd["stage"] == "line" or cd["length"] ** 2 >= 4.0 * cd["npix"])]
    elif photo:
        # imperfect line-up leaves dots where the stars are: drop short candidates that sit on a star of the
        # previous photo (a moving object was somewhere else then)
        stars = star_map(a["img"])
        cands = [cd for cd in cands if cd["length"] >= 12 or not stars[int(np.clip(round(cd["y"]), 0, ny - 1)),
                                                                      int(np.clip(round(cd["x"]), 0, nx - 1))]]
    if photo and len(cands) > PHOTO_CANDS:
        cands = sorted(cands, key=lambda cd: -cd["snr"])[:PHOTO_CANDS]
    t0 = time.perf_counter()
    cuts = rc.make_cutouts(cal_cur, prev_s, diff, sigma, cands, CUT, 3) if cands else np.zeros((0, 3, CUT, CUT), np.float32)
    p = MODELS.predict(cuts)
    tm["classifier"] = time.perf_counter() - t0
    group = f"{sess['fp']}:{k}"
    pair = dict(k=k, cal_cur=cal_cur, prev_s=prev_s, diff=diff, sigma=sigma, S=S, cands=cands, cuts=cuts, p=p,
                group=group, opts=dict(opts), times=tm, n_raw=n_raw)
    sess["pairs"][k] = pair
    sess.setdefault("img_cache", {}).clear()
    return pair


def install_front_end(fe):
    if fe == "v5":
        if frontend_v5 is None:
            raise ValueError("frontend_v5.py not found next to this file")
        frontend_v5.install()
    elif frontend_v4 is not None:
        frontend_v4.install(fe)
    elif fe != "v3":
        raise ValueError("frontend_v4.py not found next to this file: only v3 is available")


def line_map(diff, sigma, fe):
    """The line-filter significance image the front end thresholds (2 x 2-binned), for display and
    for diagnosing misses.  Same maths as rc.line_candidates (v3) / frontend_v4 (v4) / frontend_v5 (v5)."""
    if fe == "v5" and frontend_v5 is not None:
        return frontend_v5.line_map_v5(diff, sigma)
    if fe == "v4" and frontend_v4 is not None:
        return frontend_v4._v4_line_S(diff, sigma)[2]
    ny, nx = diff.shape
    b = diff[:2 * (ny // 2), :2 * (nx // 2)].reshape(ny // 2, 2, nx // 2, 2).sum(axis=(1, 3))
    v = b[::3, ::3]
    med = np.median(v)
    mad = max(1.4826 * np.median(np.abs(v - med)), 1e-9)
    z = np.clip((b - med) / mad, -3.0, 3.0).astype(np.float32)
    return rc.line_filter_max(z)[0]


def k_line_effective(opts):
    kl = float(opts.get("k_line", 4.75))
    if opts.get("front_end") == "v5" and frontend_v5 is not None:
        kl += frontend_v5.K_LINE_SHIFT
    return kl


def pair_json(sess, pair, with_images=True):
    """One pair with its stage images (base64), for the Pipeline view."""
    k = pair["k"]
    b = sess["frames"][k]
    thr = STATE["threshold"]
    labels = LABELS.for_pair(pair["group"])
    out = dict(k=k, sigma=pair["sigma"], times=pair["times"], opts=pair["opts"], threshold=thr,
               names=[sess["frames"][k - 1]["name"], b["name"]], model=MODELS.label(),
               k_line_eff=k_line_effective(pair["opts"]))
    ny, nx = pair["diff"].shape
    out["w"], out["h"] = nx, ny
    if with_images:
        out["img"] = dict(raw=png_b64(stretch_asinh(b["img"], ref=sess.get("stretch"))),
                          cal=png_b64(stretch_asinh(pair["cal_cur"])),
                          diff=png_b64(stretch_diff(pair["diff"], pair["sigma"])))
        if pair["S"] is not None:
            kl = k_line_effective(pair["opts"])
            out["img"]["heat"] = png_b64(heat_rgba(pair["S"], 3.5, kl + 3.0))
    out["cands"] = cands_json(pair, labels, with_images)
    out["misses"] = [dict(lid=r["id"], seg=r["seg"], diag=r.get("diag", "")) for r in labels if r.get("stage") == "missed"]
    return out


def cands_json(pair, labels=None, with_thumbs=True):
    labels = LABELS.for_pair(pair["group"]) if labels is None else labels
    cl = []
    for i, cd in enumerate(pair["cands"]):
        pv = pair["p"][i] if len(pair["p"]) else np.nan
        lab = next((r for r in labels if r.get("stage") != "missed" and abs(r["x"] - cd["x"]) <= 3 and abs(r["y"] - cd["y"]) <= 3), None)
        cl.append(dict(i=i, x=cd["x"], y=cd["y"], length=cd["length"], angle=cd["angle"], snr=cd["snr"],
                       stage=cd.get("stage", "box"), npix=cd.get("npix", 0),
                       p=None if not np.isfinite(pv) else float(pv),
                       label=None if lab is None else lab["label"], lid=None if lab is None else lab["id"],
                       thumb=thumb(pair["cuts"][i]) if with_thumbs else None))
    return cl


def role_for(sess, group):
    if sess.get("source") == "Simulated":
        return "practice"
    r = sess.get("role", "auto")
    if sess.get("single") or (sess.get("source") == "Photo" and r == "auto"):
        return "photo"                                     # kept and exported, never trains the model
    if r in ("train", "check"):
        return r
    return "check" if int(hashlib.sha1(group.encode()).hexdigest(), 16) % 5 == 0 else "train"


def label_summary():
    ids, x, y = LABELS.arrays()
    out = dict(counts=LABELS.counts(), threshold=STATE["threshold"], suggestion=None, strip=None,
               practice=practice_score())
    if len(y) and MODELS.label() != "none":
        p = MODELS.predict(x)
        roles = [LABELS.rec[i]["role"] for i in ids]
        out["strip"] = [dict(p=float(pp), y=int(yy), role=r) for pp, yy, r in zip(p, y, roles)]
        out["suggestion"] = suggest_threshold(p, y)
        ba, tpr, tnr = balanced_acc(p, y, STATE["threshold"])
        out["at_threshold"] = dict(balanced_acc=ba, real_kept=tpr, artifacts_rejected=tnr)
    return out


def practice_score():
    n = ok = 0
    for sess in SESSIONS.values():
        for it in sess.get("items") or []:
            if it.get("truth") is not None and it.get("decision") in ("escalate", "dismiss"):
                n += 1
                ok += (it["decision"] == "escalate") == bool(it["truth"])
    return dict(decided=n, correct=ok)


# ---------------------------------------------------------------------- whole observations
def frame_quality(sess):
    """Per-frame warnings: saturation, dropped data, slewing, radiation storms, unusual noise."""
    fr = sess["frames"]
    n_box = {k: sum(cd.get("stage") == "box" for cd in sess["pairs"][k]["cands"]) for k in sess["pairs"]}
    sig = {k: sess["pairs"][k]["sigma"] for k in sess["pairs"]}
    med_box = float(np.median(list(n_box.values()))) if n_box else 0.0
    med_sig = float(np.median(list(sig.values()))) if sig else 0.0
    out = []
    for k, f in enumerate(fr):
        flags = []
        n_sat = int(f.get("n_sat") or 0)
        if f.get("source") == "Photo":
            if sess.get("single") and k == 0:
                out.append(flags)
                continue
            if n_sat > 0.01 * f["img"].size:
                flags.append(dict(kind="Overexposed", detail=f"{100 * n_sat / f['img'].size:.0f}% of the photo is pure "
                                                             f"white; streaks there cannot be seen"))
            if np.median(f["img"][::4, ::4]) > 110:
                flags.append(dict(kind="Not a dark sky", detail="this photo is bright; the model only knows dark night "
                                                                "skies, so its scores mean little here"))
            elif k in sess["pairs"] and sess["pairs"][k]["n_raw"] > 1500:
                flags.append(dict(kind="Busy photo", detail="a lot of detail besides stars (buildings, trees, clouds?); "
                                                            "expect false candidates there"))
            out.append(flags)
            continue
        if n_sat >= 25:
            flags.append(dict(kind="Saturation", detail=f"{n_sat:,} saturated pixels: stray light or a very bright "
                                                       f"source; candidates near it are unreliable"))
        nb = int(f["bad"].sum())                           # dropped packets (never set for photos here)
        if nb:
            flags.append(dict(kind="Dropped data", detail=f"{nb:,} pixels lost in the downlink are masked"))
        if "ACQUIRE" in str(f.get("mode", "")).upper() or "SLEW" in str(f.get("mode", "")).upper():
            flags.append(dict(kind="Slewing", detail="the telescope was moving: stars are streaks, alerts are inhibited"))
        if k in n_box and med_box > 0 and n_box[k] > max(3 * med_box, med_box + 60):
            flags.append(dict(kind="Radiation hits", detail=f"{n_box[k]} point candidates vs {med_box:.0f} typical: "
                                                           f"a cosmic-ray burst"))
        if k in sig and med_sig > 0 and sig[k] > 1.5 * med_sig:
            flags.append(dict(kind="High noise", detail=f"difference noise {sig[k]:.0f} e- vs {med_sig:.0f} typical"))
        if f.get("note"):
            flags.append(dict(kind="8-bit", detail=f["note"]))
        out.append(flags)
    if fr and fr[0].get("source") == "Simulated":
        for k, f in enumerate(fr):                         # practice frames have no headers: count directly
            if f.get("n_sat", 0) >= 25 and not any(q["kind"] == "Saturation" for q in out[k]):
                out[k].append(dict(kind="Saturation", detail="stray light saturates part of the frame"))
    return out


def link_tracks(sess, thr, max_singles=3, max_tracks=8, single_p=0.6):
    """Group candidates of consecutive difference frames into review items.

    A track is the same object in 2+ frames: it moves on a straight line at a steady step, and a streak
    points along its motion.  Every pair of plausible candidates in consecutive frames is a hypothesis; each
    is extended forwards and backwards by predicting the next position (gaps of one frame allowed), and the
    best-supported hypotheses (frames found + classifier scores) are kept without sharing candidates.
    Candidates that reappear at the same place (hot pixels, star residuals) never start or join a track.
    A single-frame candidate becomes an item only if the classifier is confident (fast crossers)."""
    from scipy.spatial import cKDTree
    ks = sorted(sess["pairs"])
    slot = checks.health(sess)["slots"]                    # place in time: jumps where a frame is missing
    C = {k: sess["pairs"][k]["cands"] for k in ks}
    P = {k: sess["pairs"][k]["p"] for k in ks}
    has_p = any(len(P[k]) and np.isfinite(P[k]).any() for k in ks)

    def pv(k, i):
        v = P[k][i] if len(P[k]) else np.nan
        return float(v) if np.isfinite(v) else None

    XY = {k: np.array([[c["x"], c["y"]] for c in C[k]]).reshape(-1, 2) for k in ks}
    static = {k: np.zeros(len(C[k]), bool) for k in ks}
    for a, b in zip(ks, ks[1:]):
        if len(XY[a]) and len(XY[b]):
            d, j = cKDTree(XY[a]).query(XY[b], distance_upper_bound=3.0)
            hit = np.isfinite(d)
            static[b][hit] = True
            static[a][j[hit]] = True
    ok = {k: np.array([not static[k][i] and ((pv(k, i) or 0) >= min(0.1, thr) if has_p else
                                              (C[k][i]["stage"] == "line" or C[k][i]["length"] >= 10))
                       for i in range(len(C[k]))], bool) for k in ks}
    trees = {k: cKDTree(XY[k]) if len(XY[k]) else None for k in ks}

    def ang_ok(c, u):
        if c["length"] < 8:
            return True
        a = (c["angle"] - np.arctan2(u[1], u[0]) + np.pi / 2) % np.pi - np.pi / 2
        return abs(a) <= max(np.radians(15), np.arctan2(5.0, c["length"]))

    def extend(m, direction):
        """Follow a hypothesis (dict k -> i) forwards (+1) or backwards (-1)."""
        while True:
            kk = sorted(m)
            pts = np.array([XY[k][m[k]] for k in kk])
            t = np.array([slot[k] for k in kk], float)
            v = (pts[-1] - pts[0]) / max(t[-1] - t[0], 1)
            edge = kk[-1] if direction > 0 else kk[0]
            found = False
            for gap in (1, 2):
                k = edge + direction * gap
                if k not in trees or trees[k] is None:
                    continue
                step = slot[k] - slot[edge]
                pred = XY[edge][m[edge]] + v * step
                tol = 6.0 + 0.1 * np.linalg.norm(v) * abs(step)
                cand = trees[k].query_ball_point(pred, tol)
                cand = [i for i in cand if ok[k][i] and ang_ok(C[k][i], v / max(np.linalg.norm(v), 1e-9))]
                if cand:
                    i = min(cand, key=lambda i: np.hypot(*(XY[k][i] - pred)))
                    m[k] = i
                    found = True
                    break
            if not found:
                return m

    hyps = []
    for kp, k in zip(ks, ks[1:]):
        if trees[kp] is None or trees[k] is None:
            continue
        for a in np.flatnonzero(ok[kp]):
            ca = C[kp][a]
            near = trees[k].query_ball_point(XY[kp][a], (3.0 * max(ca["length"], 8.0) + 60) * (slot[k] - slot[kp]))
            near = sorted((i for i in near if ok[k][i]), key=lambda i: np.hypot(*(XY[k][i] - XY[kp][a])))[:6]
            for b in near:
                d = XY[k][b] - XY[kp][a]
                sd = np.linalg.norm(d)
                if sd < 3.0 or not (ang_ok(ca, d / sd) and ang_ok(C[k][b], d / sd)):
                    continue
                m = extend(extend({kp: int(a), k: int(b)}, +1), -1)
                ps = [pv(kk, i) for kk, i in m.items()]
                score = len(m) + sum((p if p is not None else 0.3) for p in ps)
                hyps.append((score, m))
    hyps.sort(key=lambda h: -h[0])
    used, tracks = set(), []
    for score, m in hyps:
        if any((k, i) in used for k, i in m.items()):
            continue
        kk = sorted(m)
        pts = np.array([XY[k][m[k]] for k in kk])
        t = np.array([slot[k] for k in kk], float)
        vfit = np.array([np.polyfit(t, pts[:, j], 1)[0] for j in (0, 1)])
        if np.linalg.norm(vfit) < 2.0:
            continue                                           # not moving: a residual that jitters in place
        if len(kk) >= 3:
            res = [pts[:, j] - np.polyval(np.polyfit(t, pts[:, j], 1), t) for j in (0, 1)]
            if np.hypot(*res).max() > 8.0:
                continue
        ps = [pv(k, m[k]) for k in kk]
        good = [p for p in ps if p is not None]
        n_pass = sum(p >= thr for p in good)
        if good and n_pass < max(2, int(np.ceil(len(kk) / 3))):
            continue                                           # the classifier rejects most of its frames
        if len(kk) == 2 and not (n_pass == 2 if good else all(C[k][m[k]]["stage"] == "line" for k in kk)):
            continue                                           # two frames pair up by chance in a busy field
        used.update((k, m[k]) for k in kk)
        tracks.append(dict(kind="track", members=[[int(k), int(m[k])] for k in kk], frames=[int(k) for k in kk],
                           pos=[[float(x), float(y)] for x, y in pts], p=ps, score=max(good) if good else None,
                           n_pass=n_pass, snr=[float(C[k][m[k]]["snr"]) for k in kk]))
    singles = []
    for k in ks:
        for i, c in enumerate(C[k]):
            if (k, i) in used or static[k][i]:
                continue
            p = pv(k, i)
            # one frame only: a fast crosser or an artefact; shown if confidently real (or long, with no model)
            if (p is not None and p >= max(thr, single_p)) or (p is None and (c["length"] >= 30 or c["snr"] >= 40)):
                singles.append(dict(kind="single", members=[[int(k), int(i)]], frames=[int(k)],
                                    pos=[[float(c["x"]), float(c["y"])]], p=[p], score=p, n_pass=int(p is not None),
                                    snr=[float(c["snr"])]))
    # long, steady, consistently scored tracks first: the sum of per-frame scores rewards both
    rank = lambda it: -(sum((p if p is not None else 0.3) for p in it["p"]) + 0.3 * len(it["members"]))
    singles.sort(key=lambda it: -(it["score"] if it["score"] is not None else it["snr"][0] / 100.0))
    tracks.sort(key=rank)
    items = tracks[:max_tracks] + singles[:max_singles]
    items.sort(key=lambda it: (it["kind"] != "track", rank(it), it["frames"][0]))
    for n, it in enumerate(items):
        it["id"] = sha(f"{sess['fp']}:{it['members'][0]}:{len(it['members'])}", 10)
        it["n"] = n + 1
    return items


def photo_items(sess, thr, max_items=12):
    """Review items of a single photo: every streak-shaped candidate the classifier accepts.  A long trail breaks
    into several candidates; pieces on one line with the same direction are joined into one item."""
    pair = sess["pairs"][1]
    C, P = pair["cands"], pair["p"]
    has_p = len(P) and np.isfinite(P).any()
    order = sorted(range(len(C)), key=lambda i: -(C[i]["length"]))
    groups = []
    for i in order:
        c = C[i]
        if has_p and not P[i] >= thr:
            continue
        u = np.array([np.cos(c["angle"]), np.sin(c["angle"])])
        xy = np.array([c["x"], c["y"]])
        ends = [xy - u * c["length"] / 2, xy + u * c["length"] / 2]
        for g in groups:
            d = (c["angle"] - g["ang"] + np.pi / 2) % np.pi - np.pi / 2
            rel = [e - g["xy"] for e in ends]
            along = [float(r @ g["u"]) for r in rel]
            perp = max(abs(float(r @ np.array([-g["u"][1], g["u"][0]]))) for r in rel)
            tol = 5.0 + 0.01 * (g["hi"] - g["lo"])
            gap = max(min(along) - g["hi"], g["lo"] - max(along))
            if abs(d) < np.radians(8) and perp < tol and gap < max(60.0, 0.5 * (g["hi"] - g["lo"])):
                g["lo"], g["hi"] = min(g["lo"], *along), max(g["hi"], *along)
                g["idx"].append(i)
                break
        else:
            groups.append(dict(xy=xy, u=u, ang=c["angle"], lo=-c["length"] / 2, hi=c["length"] / 2, idx=[i]))
    items = []
    for g in groups:
        best = max(g["idx"], key=lambda i: (P[i] if has_p else C[i]["snr"]))
        p = float(P[best]) if has_p else None
        a, b = g["xy"] + g["u"] * g["lo"], g["xy"] + g["u"] * g["hi"]
        items.append(dict(kind="photo", members=[[1, int(best)]], frames=[1], p=[p], score=p, n_pass=len(g["idx"]),
                          pos=[[C[best]["x"], C[best]["y"]]], snr=[float(C[best]["snr"])],
                          span=[float(v) for v in (*a, *b)], pieces=len(g["idx"])))
    items.sort(key=lambda it: -(it["score"] if it["score"] is not None else it["snr"][0]))
    items = items[:max_items]
    for n, it in enumerate(items):
        it["id"], it["n"] = sha(f"{sess['fp']}:{it['members'][0]}:photo", 10), n + 1
    return items


def build_items(sess):
    if sess.get("single"):
        return photo_items(sess, STATE["threshold"])
    items = link_tracks(sess, STATE["threshold"])
    if sess["source"] == "Photo":
        # hand-held photos leave more dots than a camera on a mount: a dot must line up in 3 photos (the
        # pipeline's confirmation rule); a streak also counts in 1 or 2
        items = [it for it in items if len(it["members"]) >= 3 or
                 all(sess["pairs"][k]["cands"][i]["length"] >= 12 for k, i in it["members"])]
        for n, it in enumerate(items):
            it["n"] = n + 1
    return items


def attach_truth(sess, items):
    truth = sess.get("truth")
    if truth is None:
        return
    for it in items:
        hit = 0
        for (k, i) in it["members"]:
            c = sess["pairs"][k]["cands"][i]
            if any(near_segment(c["x"], c["y"], t["seg"], tol=8.0) for t in truth[k]):
                hit += 1
        it["truth"] = int(hit >= max(1, len(it["members"]) // 2))


def observe(sess, opts):
    """Analyse every pair of an observation, then build its review items and frame warnings."""
    t0 = time.time()
    for k in range(1, len(sess["frames"])):
        analyse(sess, k, opts)
    sess["opts"] = dict(opts)
    old = {it["id"]: it for it in sess.get("items") or []}
    items = build_items(sess)
    attach_truth(sess, items)
    for it in items:                                      # keep decisions across re-analysis
        if it["id"] in old:
            it["decision"] = old[it["id"]].get("decision")
            it["decided"] = old[it["id"]].get("decided")
    sess["items"] = items
    sess["quality"] = checks.add_flags(sess, frame_quality(sess))
    sess["check"] = checks.assess(sess)
    sess["scored"] = scored_with()
    sess["analysed"] = time.time() - t0
    sess["img_cache"] = {}
    return obs_json(sess)


def obs_summary(sess):
    items = sess.get("items") or []
    nflag = sum(bool(q) for q in sess.get("quality", []))
    n_tracks = sum(it["kind"] == "track" for it in items)
    decided = sum(it.get("decision") in ("escalate", "dismiss") for it in items)
    sub = []
    if items:
        sub.append(f"{len(items)} candidate" + ("s" if len(items) != 1 else ""))
    if nflag:
        sub.append("flag")
    status = "done" if items and decided == len(items) else ("partial" if decided else "todo")
    if not items and sess.get("items") is not None:
        status = "done" if sess.get("seen") else "todo"
        if (sess.get("check") or {}).get("state") == "inconclusive":
            status = "inconclusive"                        # not checked, so never "done"
    return dict(sid=sess["sid"], name=sess["name"], title=sess.get("title", ""), source=sess["source"],
                single=bool(sess.get("single")), cover=1 if sess.get("single") else 0,
                n_frames=1 if sess.get("single") else len(sess["frames"]), n_items=len(items), n_tracks=n_tracks, decided=decided,
                flagged=nflag > 0, subtitle=" + ".join(sub) if sub else ("no candidates" if sess.get("items") is not None
                                                                      else "not analysed yet"),
                status=status, analysed=sess.get("items") is not None, state=(sess.get("check") or {}).get("state"))


def obs_json(sess):
    fr = sess["frames"]
    ny, nx = fr[0]["img"].shape
    out = obs_summary(sess)
    ps = np.concatenate([p["p"] for p in sess["pairs"].values()]) if sess["pairs"] else np.zeros(0)
    ps = ps[np.isfinite(ps)]
    out.update(checked=sum(len(p["cands"]) for p in sess["pairs"].values()),
               best_p=float(ps.max()) if len(ps) else None, size0=fr[-1].get("size0"),
               trains=role_for(sess, "x") in ("train", "check"))
    out.update(check=sess.get("check"), w=nx, h=ny, dark=sess.get("dark"), note=sess.get("note", ""), threshold=STATE["threshold"],
               model=MODELS.label(), opts=sess.get("opts", {}), analysed_s=sess.get("analysed"),
               frames=[dict(k=k, name=f["name"], t=f["t"].isoformat() if f.get("t") else None,
                            exp=f.get("exp"), mode=f.get("mode", "?"),
                            quality=sess.get("quality", [[]] * len(fr))[k],
                            n_cands=len(sess["pairs"][k]["cands"]) if k in sess["pairs"] else None,
                            sigma=sess["pairs"][k]["sigma"] if k in sess["pairs"] else None)
                       for k, f in enumerate(fr)])
    items = []
    for it in sess.get("items") or []:
        d = {k: v for k, v in it.items()}
        mem = []
        for (k, i) in it["members"]:
            pair = sess["pairs"][k]
            c = pair["cands"][i]
            pv = pair["p"][i] if len(pair["p"]) else np.nan
            mem.append(dict(k=k, i=i, x=c["x"], y=c["y"], length=c["length"], angle=c["angle"], snr=c["snr"],
                            stage=c.get("stage", "box"), p=None if not np.isfinite(pv) else float(pv),
                            thumb=thumb(pair["cuts"][i])))
        d["detail"] = mem
        slot = checks.health(sess)["slots"]
        d["span_slots"] = slot[it["frames"][-1]] - slot[it["frames"][0]]
        items.append(d)
    out["items"] = items
    out["misses"] = {int(k): [dict(lid=r["id"], seg=r["seg"], diag=r.get("diag", ""))
                              for r in LABELS.for_pair(sess["pairs"][k]["group"]) if r.get("stage") == "missed"]
                     for k in sess["pairs"]}
    if sess.get("truth") is not None:
        out["truth"] = sess["truth"]
    return out


def frame_image(sess, kind, k):
    """PNG bytes of one frame: raw (same stretch for all frames), cal, diff, heat (pairs only)."""
    cache = sess.setdefault("img_cache", {})
    key = (kind, k)
    if key in cache:
        return cache[key]
    fr = sess["frames"]
    if kind in ("raw", "thumb") and "rgb" in fr[k]:        # a photo is shown as it is, in colour
        arr = fr[k]["rgb"] if kind == "raw" else small(fr[k]["rgb"])
    elif kind == "raw":
        arr = stretch_asinh(fr[k]["img"], ref=sess.get("stretch"))
    elif kind == "thumb":
        arr = small(stretch_asinh(fr[k]["img"], ref=sess.get("stretch")))
    elif kind == "cal":
        if k in sess["pairs"]:
            arr = stretch_asinh(sess["pairs"][k]["cal_cur"])
        elif k == 0 and 1 in sess["pairs"]:
            arr = stretch_asinh(sess["pairs"][1]["prev_s"])
        else:
            arr = stretch_asinh(rc.calibrate_frame(fr[k]["img"], fr[k]["dark"], BLOCK))
    elif kind == "diff":
        if k not in sess["pairs"]:
            arr = np.full(fr[k]["img"].shape, 127, np.uint8)
        else:
            arr = stretch_diff(sess["pairs"][k]["diff"], sess["pairs"][k]["sigma"])
    elif kind == "heat":
        pair = sess["pairs"].get(k)
        if pair is None:
            raise KeyError("no pair")
        if pair["S"] is None:
            with ANALYSIS_LOCK:
                install_front_end(pair["opts"].get("front_end", "v3"))
                pair["S"] = line_map(pair["diff"], pair["sigma"], pair["opts"].get("front_end", "v3"))
        kl = k_line_effective(pair["opts"])
        arr = heat_rgba(pair["S"], 3.5, kl + 3.0)
    else:
        raise KeyError(kind)
    data = jpg_bytes(arr) if arr.ndim == 3 and arr.shape[2] == 3 else png_bytes(arr)
    if len(cache) > 64:
        cache.clear()
    cache[key] = data
    return data


def scored_with():
    return dict(MODELS.identity(), threshold=STATE["threshold"])


def verify_export(path, folder):
    """Analyse every observation of an exported review again, from the original files, and compare.
    Returns 0 if everything was reproduced, 2 if anything differs or could not be checked."""
    with open(path, encoding="utf-8") as fh:
        doc = json.load(fh)
    if doc.get("format") != checks.EXPORT_FORMAT:
        print("This export was made before the review checks existed: it has no fingerprints to compare.")
        return 2
    code = checks.code_hashes(HERE)
    changed = [n for n in sorted(set(code) | set(doc["code_sha256"])) if code.get(n) != doc["code_sha256"].get(n)]
    print("code: " + ("same as in the export" if not changed else "DIFFERENT: " + ", ".join(changed)))
    wanted = {f["name"] for o in doc["observations"] for f in o["frames"]}
    found = {}
    for d, _, names in os.walk(folder):
        for n in names:
            if n in wanted or re.sub(r"^\d{3}_", "", n) in wanted:
                p = os.path.join(d, n)
                found.setdefault(checks.file_sha256(p), p)
    bad = 0
    for o in doc["observations"]:
        want, diffs = o["scored_with"], []
        for v in (MODELS.versions if MODELS.torch_ok else []):
            if os.path.exists(v["weights"]) and v["T"] == want["temperature"] and \
                    checks.file_sha256(v["weights"]) == want["weights_sha256"]:
                MODELS._load(v["id"])
                break
        if MODELS.identity()["weights_sha256"] != want["weights_sha256"] or \
                MODELS.identity()["temperature"] != want["temperature"]:
            diffs.append(f"another model is loaded (the review used {want['name']} {want['version']})")
        STATE["threshold"] = want["threshold"]
        real = [f for f in o["frames"] if not f["made_up"]]
        missing = [f["name"] for f in real if f["file_sha256"] not in found] if not o["practice"] else []
        if missing:
            diffs.append(f"original file not found or changed: {', '.join(missing[:3])}" + (" ..." if len(missing) > 3 else ""))
        if not diffs:
            if o["practice"]:
                ob = practice_observation(*o["practice"])
                sess = new_session(ob["frames"], "Simulated", truth=ob["truth"])
            else:
                frames = [dict(load_any(found[f["file_sha256"]]), name=f["name"], file_sha256=f["file_sha256"]) for f in real]
                sess = new_session(frames, o["source"], dark=o["dark"], single=o["single"])
            observe(sess, o["settings"])
            diffs = checks.compare(o, checks.observation_record(sess))
            SESSIONS.pop(sess["sid"])
            ORDER.remove(sess["sid"])
        bad += bool(diffs)
        print(f"  {'DIFFERENT ' if diffs else 'reproduced'}  {o['name']}" + (": " + "; ".join(diffs) if diffs else ""))
    print(f"{len(doc['observations']) - bad} of {len(doc['observations'])} observations reproduced")
    print("This checks the analysis, not who made the decisions or where the files came from.")
    return 2 if bad or not doc["observations"] else 0


def practice_name():
    return f"Practice {1 + sum(s['source'] == 'Simulated' for s in SESSIONS.values()):02d}"


def new_session(frames, source, name=None, title="", note="", role="auto", dark="auto", truth=None, fp_parts=None,
                single=False):
    sid = uuid.uuid4().hex[:10]
    if all(fr.get("t") is not None for fr in frames):
        frames.sort(key=lambda fr: (fr["t"], natural(fr["name"])))
    else:
        frames.sort(key=lambda fr: natural(fr["name"]))
    checks.fingerprint(frames)                              # before photos are lined up, which changes them
    if single:                                             # an empty previous frame: noise only, no stars
        f = frames[0]
        cal = rc.calibrate_frame(f["img"], np.zeros(f["img"].shape, np.float32), BLOCK)
        noise = np.random.default_rng(1).normal(0, photo_sigma(cal), cal.shape).astype(np.float32)
        frames.insert(0, dict(f, name="(empty frame)", img=noise, rgb=np.zeros_like(f["rgb"]), n_sat=0))
        dark = "none"
    elif source == "Photo":
        note = "; ".join(x for x in (note, align_photos(frames)) if x)
    dark_note = set_darks(frames, dark)
    med, mad = robust(frames[-1 if single else 0]["img"][::4, ::4])
    sess = dict(sid=sid, frames=frames, pairs={}, role=role, source=source, title=title, note=note,
                fp=sha("|".join(sorted(fp_parts or [fr["name"] for fr in frames]))), dark=dark_note,
                truth=truth, stretch=(med, mad), dark_how=dark, items=None, single=single, created=now())
    sess["name"] = name or f"Observation {len(SESSIONS) + 1:02d}"
    SESSIONS[sid] = sess
    ORDER.append(sid)
    return sess


# ====================================================================== web app
STATE = dict(threshold=0.35, auto_threshold=False, auto_learn=True, learn_every=10, learning_paused=False)
MODELS = LABELS = None


def default_opts(args):
    return dict(front_end=args.front_end, k_line=4.75, max_cands=64, border=8, drift=0.0, heat=False)


def make_app(args):
    from flask import Flask, Response, jsonify, request
    from flask.json.provider import DefaultJSONProvider

    def clean(o):
        """NaN / inf are not valid JSON for browsers: send null instead."""
        if isinstance(o, dict):
            return {k: clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [clean(v) for v in o]
        if isinstance(o, (float, np.floating)):
            return float(o) if np.isfinite(o) else None
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.bool_):
            return bool(o)
        if isinstance(o, np.ndarray):
            return clean(o.tolist())
        return o

    class SafeJSON(DefaultJSONProvider):
        def dumps(self, obj, **kw):
            return super().dumps(clean(obj), **kw)

    app = Flask(__name__)
    app.json = SafeJSON(app)
    app.config["MAX_CONTENT_LENGTH"] = 2 * 1024 ** 3
    ui = os.path.join(HERE, "studio_ui.html")

    def err(msg, code=400):
        return jsonify(error=msg), code

    def get_sess(sid):
        s = SESSIONS.get(sid)
        if not s:
            raise LookupError("observation not found (the studio was restarted?): open the frames again")
        return s

    @app.errorhandler(LookupError)
    def lookup(e):
        return err(str(e), 404)

    @app.get("/")
    def index():
        with open(ui, encoding="utf-8") as fh:
            return Response(fh.read(), mimetype="text/html")

    # ---------------------------------------------------------------- observations
    @app.get("/api/observations")
    def observations():
        return jsonify(items=[obs_summary(SESSIONS[s]) for s in ORDER if s in SESSIONS],
                       practice=practice_score())

    @app.post("/api/upload")
    def upload():
        """Photos or camera frames.  opts.mode: "sequence" (same view, one after the other), "separate" (each
        photo on its own), or "auto" (one photo -> separate, otherwise a sequence)."""
        files = [f for f in request.files.getlist("files") if f.filename]
        opts = json.loads(request.form.get("opts", "{}"))
        if not files:
            return err("no files were received")
        separate = opts.get("mode") == "separate" or len(files) == 1
        d = os.path.join(args.store, "uploads", uuid.uuid4().hex[:10])
        os.makedirs(d, exist_ok=True)
        frames, notes = [], []
        for i, f in enumerate(files):
            name = os.path.basename(f.filename.replace("\\", "/"))
            path = os.path.join(d, f"{i:03d}_{name}")
            f.save(path)
            try:
                fr = load_any(path)
                fr["name"] = name
                fr["fp"] = f"{name}:{os.path.getsize(path)}"
                fr["file_sha256"] = checks.file_sha256(path)
                if separate and fr["source"] != "Photo":
                    raise ValueError("a camera frame (FITS or 16-bit) needs the frame before or after it: "
                                     "choose at least 2 consecutive frames")
                frames.append(fr)
            except Exception as e:
                msg = "not a picture or FITS file" if type(e).__name__ == "UnidentifiedImageError" else str(e)
                if not separate or len(files) == 1:
                    return err(f"Could not use {name}: {msg}")
                notes.append(f"Skipped {name}: {msg}")
        if not frames:
            return err("; ".join(notes))
        role, title = opts.get("role", "auto"), opts.get("title") or ""
        if separate:
            made = [new_session([fr], "Photo", name=fr["name"], role=role, title=title, fp_parts=[fr["fp"], "single"],
                                single=True)["sid"] for fr in frames]
            return jsonify(sid=made[0], made=made, notes=notes)
        if len({fr["source"] == "Photo" for fr in frames}) > 1:
            return err("Upload photos and camera frames (FITS, 16-bit) separately.")
        shapes = {fr["img"].shape for fr in frames}
        if len(shapes) > 1:
            return err("These pictures have different sizes, so they cannot be compared with each other. "
                       "Upload them as separate photos.")
        if any("ACQUIRE" in fr["mode"] for fr in frames):
            notes.append("Some frames are ST_ACQUIRE (slewing): stars are streaks there, expect false candidates")
        src = frames[0]["source"]
        try:
            sess = new_session(frames, src, role=role, dark=opts.get("dark", "auto"), title=title or frames[0]["name"],
                               name=f"{min((fr['name'] for fr in frames), key=natural)} + {len(frames) - 1}" if src == "Photo" else None,
                               fp_parts=[fr["fp"] for fr in frames], note="; ".join(notes))
        except Exception as e:
            return err(f"Could not prepare the frames: {e}", 500)
        return jsonify(sid=sess["sid"], made=[sess["sid"]], notes=[])

    @app.post("/api/practice")
    def practice():
        q = request.get_json() or {}
        n = int(q.get("n", len(PRACTICE)))
        seed = int(q.get("seed", int(time.time()) % 1000))
        made = []
        for i in range(n):
            ob = practice_observation(i, seed)
            sess = new_session(ob["frames"], "Simulated", name=practice_name(), truth=ob["truth"], fp_parts=[f"practice:{seed}:{i}"])
            sess["scenario"], sess["practice"] = ob["title"], [i, seed]
            made.append(sess["sid"])
        return jsonify(made=made)

    @app.post("/api/observe")
    def api_observe():
        q = request.get_json()
        sess = get_sess(q["sid"])
        opts = dict(sess.get("opts") or default_opts(args))
        opts.update(q.get("opts", {}))
        if q.get("force") or sess.get("items") is None or opts != sess.get("opts"):
            try:
                return jsonify(observe(sess, opts))
            except Exception as e:
                return err(f"analysis failed: {e}", 500)
        sess["seen"] = True
        return jsonify(obs_json(sess))

    @app.get("/api/img/<sid>/<kind>/<int:k>.png")
    def img(sid, kind, k):
        sess = get_sess(sid)
        try:
            data = frame_image(sess, kind, k)
        except KeyError:
            return err("no such image", 404)
        return Response(data, mimetype="image/jpeg" if data[:2] == b"\xff\xd8" else "image/png",
                        headers={"Cache-Control": "no-store"})

    @app.post("/api/decide")
    def decide():
        """Decision on a review item: escalate (real) / another_view (no label, back in the queue) / dismiss
        (artefact) / clear.  Labels every frame of the item."""
        q = request.get_json()
        sess = get_sess(q["sid"])
        it = next((x for x in sess.get("items") or [] if x["id"] == q["id"]), None)
        if it is None:
            return err("no such item")
        dec = q.get("decision")
        lab = {"escalate": 1, "dismiss": 0}.get(dec)
        for (k, i) in it["members"]:
            pair = sess["pairs"][k]
            cd = pair["cands"][i]
            lid = sha(f"{pair['group']}:{round(cd['x'])}:{round(cd['y'])}")
            if lab is None:
                LABELS.drop(lid)
                continue
            rec = dict(id=lid, group=pair["group"], role=role_for(sess, pair["group"]), k=k,
                       frames=[sess["frames"][k - 1]["name"], sess["frames"][k]["name"]],
                       x=cd["x"], y=cd["y"], length=cd["length"], angle=cd["angle"], snr=cd["snr"],
                       stage=cd.get("stage", "box"), label=lab, item=it["id"], decision=dec,
                       p_at_label=None if not len(pair["p"]) or not np.isfinite(pair["p"][i]) else float(pair["p"][i]),
                       model=MODELS.label(), front_end=pair["opts"].get("front_end"), time=now())
            LABELS.put(rec, pair["cuts"][i])
        it["decision"] = None if dec == "clear" else dec
        it["decided"] = None if dec == "clear" else dict(time=now(), **(sess.get("scored") or {}))
        if lab is not None and sess["source"] != "Simulated":
            after_label()
        out = dict(item=it["id"], decision=it["decision"], summary=label_summary(), obs=obs_summary(sess),
                   status=MODELS.status)
        if it.get("truth") is not None and lab is not None:
            out["feedback"] = dict(correct=(lab == it["truth"]), truth="real object" if it["truth"] else "artefact")
        return jsonify(out)

    @app.get("/api/export")
    def export():
        decisions = []
        for sid in ORDER:
            s = SESSIONS.get(sid)
            if not s:
                continue
            for it in s.get("items") or []:
                if it.get("decision"):
                    decisions.append(dict(observation=s["name"], title=s.get("title") or s.get("scenario"), source=s["source"],
                                          frames=[s["frames"][k]["name"] for k in it["frames"]], kind=it["kind"],
                                          decision=it["decision"], positions=it["pos"], p=it["p"],
                                          truth=it.get("truth")))
        seen = [SESSIONS[s] for s in ORDER if s in SESSIONS and SESSIONS[s].get("items") is not None]
        body = json.dumps(dict(format=checks.EXPORT_FORMAT, exported=now(), model=MODELS.label(), threshold=STATE["threshold"],
                               model_now=MODELS.identity(), code_sha256=checks.code_hashes(HERE), versions=checks.environment(),
                               observations=[checks.observation_record(s) for s in seen],
                               decisions=decisions, labels=list(LABELS.rec.values())), indent=1, default=float)
        return Response(body, mimetype="application/json",
                        headers={"Content-Disposition": f"attachment; filename=terranova_review_{datetime.now():%Y%m%d_%H%M}.json"})

    # ---------------------------------------------------------------- one pair (pipeline view, misses, k_line)
    @app.post("/api/analyse")
    def api_analyse():
        q = request.get_json()
        sess = get_sess(q["sid"])
        k = int(q["k"])
        if not 1 <= k < len(sess["frames"]):
            return err("no such pair")
        opts = dict(sess.get("opts") or default_opts(args))
        opts.update(q.get("opts", {}))
        opts["heat"] = True
        try:
            pair = analyse(sess, k, opts)
        except Exception as e:
            return err(f"analysis failed: {e}", 500)
        return jsonify(pair_json(sess, pair))

    @app.post("/api/rescore")
    def rescore():
        q = request.get_json()
        sess = get_sess(q["sid"])
        for pair in sess["pairs"].values():
            pair["p"] = MODELS.predict(pair["cuts"])
        if sess.get("items") is not None:
            old = {it["id"]: it for it in sess["items"]}
            sess["items"] = build_items(sess)
            attach_truth(sess, sess["items"])
            for it in sess["items"]:
                it["decision"] = old.get(it["id"], {}).get("decision")
                it["decided"] = old.get(it["id"], {}).get("decided")
            sess["check"] = checks.assess(sess)
            sess["scored"] = scored_with()
        return jsonify(obs_json(sess))

    @app.post("/api/label")
    def api_label():
        q = request.get_json()
        sess = get_sess(q["sid"])
        pair = sess["pairs"].get(int(q["k"]))
        if not pair:
            return err("analyse the pair first", 404)
        i = int(q["i"])
        cd = pair["cands"][i]
        lid = sha(f"{pair['group']}:{round(cd['x'])}:{round(cd['y'])}")
        if q.get("label") is None:
            LABELS.drop(lid)
            return jsonify(lid=None, summary=label_summary())
        rec = dict(id=lid, group=pair["group"], role=role_for(sess, pair["group"]), k=pair["k"],
                   frames=[sess["frames"][pair["k"] - 1]["name"], sess["frames"][pair["k"]]["name"]],
                   x=cd["x"], y=cd["y"], length=cd["length"], angle=cd["angle"], snr=cd["snr"],
                   stage=cd.get("stage", "box"), label=int(q["label"]),
                   p_at_label=None if not len(pair["p"]) or not np.isfinite(pair["p"][i]) else float(pair["p"][i]),
                   model=MODELS.label(), front_end=pair["opts"].get("front_end"), time=now())
        LABELS.put(rec, pair["cuts"][i])
        if sess["source"] != "Simulated":
            after_label()
        return jsonify(lid=lid, role=rec["role"], summary=label_summary(), status=MODELS.status)

    @app.post("/api/miss")
    def api_miss():
        q = request.get_json()
        sess = get_sess(q["sid"])
        pair = sess["pairs"].get(int(q["k"]))
        if not pair:
            return err("this frame has no difference image (the first frame of an observation)", 404)
        x1, y1, x2, y2 = map(float, q["seg"])
        L = float(np.hypot(x2 - x1, y2 - y1))
        cd = dict(x=(x1 + x2) / 2, y=(y1 + y2) / 2, length=max(L, 1.0), angle=float(np.arctan2(y2 - y1, x2 - x1)),
                  snr=float("nan"))
        cut = rc.make_cutouts(pair["cal_cur"], pair["prev_s"], pair["diff"], pair["sigma"], [cd], CUT, 3)[0]
        seg = (x1, y1, x2, y2)
        on = [i for i, c in enumerate(pair["cands"]) if near_segment(c["x"], c["y"], seg)]
        kl = k_line_effective(pair["opts"])
        thr = STATE["threshold"]
        if on:
            ps = [pair["p"][i] for i in on if len(pair["p"]) and np.isfinite(pair["p"][i])]
            best = max(ps) if ps else float("nan")
            if np.isfinite(best) and best < thr:
                diag = (f"Classifier miss: the front end found it ({len(on)} candidate(s) on the line) but the best "
                        f"score was p = {best:.2f}, below your threshold {thr:.2f}.  Marking it real teaches "
                        f"the model this kind of miss.")
            else:
                diag = (f"Not a miss at the current threshold: {len(on)} candidate(s) lie on this line"
                        + (f" (best p = {best:.2f})." if np.isfinite(best) else "."))
            kind = "classifier"
        else:
            if pair["S"] is None:
                with ANALYSIS_LOCK:
                    install_front_end(pair["opts"].get("front_end", "v3"))
                    pair["S"] = line_map(pair["diff"], pair["sigma"], pair["opts"].get("front_end", "v3"))
            pk = peak_near(pair["S"], seg)
            if np.isfinite(pk) and pk >= kl:
                diag = (f"The line filter did respond here ({pk:.2f}, threshold {kl:.2f}), but the candidate was dropped: "
                        f"too short, touching another candidate, or over the limit.  Try a higher 'Max line cands' in "
                        f"Model > Detection settings.")
            elif np.isfinite(pk):
                diag = (f"Too faint for the front end: line-filter peak {pk:.2f}, threshold {kl:.2f}, so no candidate "
                        f"was made and the classifier never saw it.  Lowering the line threshold by {kl - pk + 0.05:.2f} would "
                        f"catch it; Model > Detection settings shows how many extra false candidates that costs.  Training "
                        f"cannot fix this one.")
            else:
                diag = "Front-end miss: nothing in the line-filter map along this line (inside the masked border?)."
            kind = "front end"
        lid = sha(f"{pair['group']}:miss:{round(x1)}:{round(y1)}:{round(x2)}:{round(y2)}")
        rec = dict(id=lid, group=pair["group"], role=role_for(sess, pair["group"]), k=pair["k"],
                   frames=[sess["frames"][pair["k"] - 1]["name"], sess["frames"][pair["k"]]["name"]],
                   x=cd["x"], y=cd["y"], length=cd["length"], angle=cd["angle"], snr=None, stage="missed",
                   seg=[x1, y1, x2, y2], label=1, diag=diag, miss_kind=kind, model=MODELS.label(),
                   front_end=pair["opts"].get("front_end"), time=now())
        LABELS.put(rec, cut)
        if sess["source"] != "Simulated":
            after_label()
        return jsonify(lid=lid, diag=diag, kind=kind, on=on, summary=label_summary())

    @app.post("/api/unmiss")
    def unmiss():
        LABELS.drop(request.get_json()["lid"])
        return jsonify(summary=label_summary())

    @app.post("/api/kline")
    def kline_preview():
        """How many candidates a different k_line would give on this pair, and which marked misses it catches."""
        q = request.get_json()
        sess = get_sess(q["sid"])
        pair = sess["pairs"].get(int(q["k"]))
        if not pair:
            return err("analyse the observation first", 404)
        kl = float(q["k_line"])
        fe = q.get("front_end") or pair["opts"].get("front_end", "v3")
        with ANALYSIS_LOCK:
            install_front_end(fe)
            cs = rc.line_candidates(pair["diff"], pair["sigma"], 2.5, 6, 6.0, kl, 3.5, int(pair["opts"].get("max_cands", 64)))
        misses = [r for r in LABELS.for_pair(pair["group"]) if r.get("stage") == "missed"]
        caught = sum(any(near_segment(c["x"], c["y"], r["seg"]) for c in cs) for r in misses)
        return jsonify(k_line=kl, box=sum(c.get("stage") == "box" for c in cs), line=sum(c.get("stage") == "line" for c in cs),
                       now_line=sum(c.get("stage") == "line" for c in pair["cands"]), misses=len(misses), caught=caught)

    # ---------------------------------------------------------------- model
    @app.get("/api/state")
    def state():
        return jsonify(model=MODELS.label(), can_learn=MODELS.torch_ok, reason=MODELS.reason,
                       versions=[dict(id=v["id"], note=v["note"], time=v["time"], T=v["T"],
                                      report=v.get("report")) for v in ([] if MODELS.onnx_only else MODELS.versions)],
                       name=MODELS.name, active=MODELS.active, status=MODELS.status, settings=STATE,
                       guard=MODELS.guard["path"] if MODELS.guard else None,
                       front_end=args.front_end, has_v4=frontend_v4 is not None, has_v5=frontend_v5 is not None,
                       summary=label_summary(), since_learn=LABELS.since_learn)

    @app.post("/api/settings")
    def settings():
        q = request.get_json()
        for k in ("threshold", "auto_threshold", "auto_learn", "learn_every", "learning_paused"):
            if k in q:
                STATE[k] = type(STATE[k])(q[k])
        return jsonify(settings=STATE)

    @app.post("/api/learn")
    def learn():
        q = request.get_json() or {}
        msg = start_learning(force=bool(q.get("force")), steps=int(q.get("steps", args.steps)))
        if msg:
            return err(msg)
        return jsonify(status=MODELS.status)

    @app.post("/api/recalibrate")
    def recalibrate():
        if not MODELS.torch_ok:
            return err(MODELS.reason)
        _, x, y = LABELS.arrays()
        if len(y) < 20 or min((y == 1).sum(), (y == 0).sum()) < 5:
            return err("need at least 20 labels with 5 or more of each kind (practice decisions do not count)")
        v = MODELS.recalibrate(x, y)
        return jsonify(version=v, summary=label_summary())

    @app.post("/api/use")
    def use():
        if MODELS.status["running"]:
            return err("wait for the fine-tune to finish")
        MODELS.use(request.get_json()["id"])
        return jsonify(active=MODELS.active)

    return app


def after_label():
    """Per-label learning: the threshold now, the weights every N labels (in the background)."""
    if STATE["auto_threshold"]:
        s = label_summary()["suggestion"]
        if s is not None:
            STATE["threshold"] = round(s, 2)
    if STATE["auto_learn"] and not STATE["learning_paused"] and MODELS.torch_ok and not MODELS.status["running"] \
            and LABELS.since_learn >= max(1, STATE["learn_every"]):
        start_learning()


def start_learning(force=False, steps=200):
    if not MODELS.torch_ok:
        return MODELS.reason or "learning needs PyTorch and --run with model.pt"
    if MODELS.status["running"]:
        return "already learning"
    _, xt, yt = LABELS.arrays("train")
    _, xc, yc = LABELS.arrays("check")
    n_real, n_art = int((yt == 1).sum()), int((yt == 0).sum())
    if len(yt) < 8 or n_real < 3 or n_art < 3:
        return (f"need at least 8 training labels with 3 or more of each kind "
                f"(have {n_real} real, {n_art} artefact; marked misses count as real; practice does not count)")
    LABELS.since_learn = 0
    thr = STATE["threshold"]

    def run():
        try:
            MODELS.finetune((xt, yt), (xc, yc), thr, steps=steps, lr=ARGS.lr, force=force)
        except Exception as e:
            print("fine-tune error:", e)
    threading.Thread(target=run, daemon=True).start()
    return None


ARGS = None


def main():
    global MODELS, LABELS, ARGS
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", help="training run folder with model.pt and model_card.json, e.g. runs/run1")
    ap.add_argument("--onnx", help="ONNX classifier, if you have no model.pt (scoring only, no learning)")
    ap.add_argument("--front-end", default="v3", choices=("v3", "v4", "v5"), help="default front end (switchable in the UI)")
    ap.add_argument("--camera", default="B 50mm f/1.4, 5.86um", help="camera for the simulated replay set")
    ap.add_argument("--store", default="studio_data", help="where labels, cut-outs and model versions are kept")
    ap.add_argument("--guard", help="validation .npz that must not get worse (default: data_cache/val_*seed1001*.npz)")
    ap.add_argument("--anchor", help="replay .npz mixed into fine-tuning (default: made once with data.make_fixed_set)")
    ap.add_argument("--no-anchor", action="store_true", help="no simulated replay, weight anchoring only")
    ap.add_argument("--steps", type=int, default=200, help="fine-tuning steps per 'Learn'")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--threshold", type=float, default=0.35, help="starting classifier threshold (Dec 10: 0.35)")
    ap.add_argument("--practice", type=int, default=8, help="practice observations made at start (0 = none)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--verify", metavar="EXPORT.json", help="analyse an exported review again and compare, then quit")
    ap.add_argument("--frames", help="with --verify: folder with the original files (default: the store's uploads)")
    args = ap.parse_args()
    ARGS = args
    if args.front_end == "v4" and frontend_v4 is None:
        raise SystemExit("--front-end v4 needs frontend_v4.py next to this file")
    if args.front_end == "v5" and frontend_v5 is None:
        raise SystemExit("--front-end v5 needs frontend_v5.py next to this file")
    os.makedirs(args.store, exist_ok=True)
    STATE["threshold"] = args.threshold
    install_front_end(args.front_end)
    MODELS = Models(args.run, args.onnx, args.store, args.guard, args.anchor, not args.no_anchor, args.camera)
    LABELS = Labels(args.store)
    if args.verify:
        raise SystemExit(verify_export(args.verify, args.frames or os.path.join(args.store, "uploads")))
    for i in range(args.practice):
        ob = practice_observation(i, 0)
        sess = new_session(ob["frames"], "Simulated", name=practice_name(), truth=ob["truth"], fp_parts=[f"practice:0:{i}"])
        sess["practice"] = [i, 0]
        sess["scenario"] = ob["title"]         # not shown while reviewing: it would give the answer away
    print(f"model: {MODELS.label()} ({MODELS.name or '-'})  {MODELS.reason}")
    print(f"guard set: {MODELS.guard['path'] if MODELS.guard else 'none found'}")
    print(f"labels so far: {LABELS.counts()}")
    print(f"open http://{args.host}:{args.port}")
    make_app(args).run(host=args.host, port=args.port, threaded=True, debug=False)


if __name__ == "__main__":
    main()
