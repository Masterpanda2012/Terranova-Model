"""
Terranova Studio checks: can this observation be trusted, and can this review be reproduced?

Put this file next to terranova_studio.py, which imports it.  Nothing here changes the front end, the
classifier or the cutoff: it only decides whether "no candidates" means "checked, nothing there" or
"could not check", and records what an export needs to be reproduced.

Frame checks (health)
  Repeated frame   the same pixels as an earlier frame.  Two identical frames subtract to zero, which looks
                   like an empty sky.
  Gap              a frame seems to be missing, from the time stamps, or from the file numbers if there are no
                   usable times.  Frames keep their place in time ("slots"), so a track across a gap is
                   still followed at the right speed.
  Blurred          stars clearly wider (or much fainter) than in the sharpest frames, or wide in every frame.
  Blank frame      one constant value.

Result of an observation (assess)
  candidates       there is something to review
  clear            every frame was checked and nothing was found
  partial          nothing found, but some frames could not be checked
  inconclusive     nothing found, and never CONFIRM usable difference frames in a row, so the pipeline could
                   not have confirmed an object even if one was there

The limits below were set on SIMULATED frames.  Look at what they flag on a few validation days before
relying on them.
"""
import hashlib
import os
import platform
import re

import numpy as np

CONFIRM = 3              # difference frames in a row the pipeline needs to confirm an object
GAP_RATIO = 1.6          # an interval this many times the usual one means a missing frame
SAME_FRACTION = 0.9      # camera frames: share of exactly equal pixels that counts as a repeat
MIN_STARS = 8            # fewer stars than this: blur is not judged
BLUR_RATIO = 1.4         # star width against the sharpest frames of the observation ...
BLUR_ADDED = 1.0         # ... and at least this much added blur, px (in quadrature)
BLUR_FLUX = 0.35         # or stars this faint against the observation
BLUR_MAX = 2.5           # star width (sigma, px) too wide in any frame.  Widths are measured in 11 x 11 px, so they
                         # read low above about 2.5 and never pass about 3.6: keep this limit below 3
LOST_FRACTION = 0.2      # saturated or lost share of a frame that makes it unusable
EXPORT_FORMAT = "terranova-review/2"


# ====================================================================== fingerprints
def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def pixels_sha256(img):
    """Fingerprint of a frame's pixels as loaded (before any alignment): shape + little-endian float32."""
    a = np.ascontiguousarray(img, dtype="<f4")
    return hashlib.sha256(repr(a.shape).encode() + a.tobytes()).hexdigest()


def fingerprint(frames):
    """Call this when an observation is made, before photos are lined up (that changes their pixels)."""
    for k, f in enumerate(frames):
        f["pixels_sha256"] = pixels_sha256(f["img"])
        f["repeat_of"] = next((j for j in range(k) if _same(frames[j], f)), None)
        lo, hi = float(np.min(f["img"])), float(np.max(f["img"]))
        f["blank"] = hi - lo <= (1.0 if f.get("source") == "Photo" else 0.0)     # photos carry +-0.5 dither


def _same(a, b):
    if a["img"].shape != b["img"].shape:
        return False
    if a["pixels_sha256"] == b["pixels_sha256"]:
        return True
    if b.get("source") == "Photo":                 # a black 8-bit sky is legitimately equal almost everywhere
        return False
    x, y = a["img"][::3, ::3], b["img"][::3, ::3]
    ok = ~(a["bad"][::3, ::3] | b["bad"][::3, ::3]) & (x < x.max())              # not lost, not saturated
    return bool(ok.sum() > 100 and (x[ok] == y[ok]).mean() >= SAME_FRACTION)


# ====================================================================== gaps
def _counter(names):
    """A running number in the file names (IMG_0412.jpg), or None.  Dates and times are not counters."""
    got = []
    for n in names:
        stem = re.sub(r"(\.[A-Za-z]+)+$", "", n)
        m = list(re.finditer(r"\d+", stem))
        if not m or len(m[-1].group()) > 6 or any(len(g.group()) >= 8 for g in m):
            return None
        got.append((stem[:m[-1].start()], stem[m[-1].end():], int(m[-1].group())))
    if len({g[:2] for g in got}) != 1:
        return None
    v = [g[2] for g in got]
    return v if all(b > a for a, b in zip(v, v[1:])) else None


def find_gaps(frames):
    """(slots, gaps, basis).  slots[k] = place of frame k in time, counted in frames.  basis = what the order
    was checked with: "time", "file numbers" or None (the files say nothing about timing)."""
    n = len(frames)
    flat = list(range(n))
    if n < 3:
        return flat, [], None
    t = [f.get("t") for f in frames]
    steps, unit, basis = None, None, None
    if all(x is not None for x in t):
        dt = [(b - a).total_seconds() for a, b in zip(t, t[1:])]
        pos = sorted(d for d in dt if d > 0)
        coarse = 1.0 if frames[0].get("source") == "Photo" else 0.0              # many phones store whole seconds
        if pos:
            base = pos[(len(pos) - 1) // 2]                                      # lower median
            if base > 2 * coarse:
                steps, unit, basis = [max(d, 0.0) / base for d in dt], base, "time"
                steps = [s if (s - 1) * base > 0.6 * base + coarse else 1.0 for s in steps]
    if steps is None:
        v = _counter([f["name"] for f in frames])
        if v:
            d = np.diff(v)
            steps, unit, basis = [float(x) / float(d.min()) for x in d], float(d.min()), "file numbers"
    if steps is None:
        return flat, [], None
    slots, gaps = [0], []
    for k, s in enumerate(steps, start=1):
        missing = max(int(round(s)) - 1, 1) if s >= GAP_RATIO else 0
        slots.append(slots[-1] + 1 + missing)
        if missing:
            took = f"{s * unit:.3g} s instead of {unit:.3g} s" if basis == "time" else "the file numbers jump"
            gaps.append(dict(before=k, missing=missing, detail=took))
    return slots, gaps, basis


# ====================================================================== blur
def _flatten(img):
    """Remove the background: median of coarse blocks, interpolated."""
    from scipy import ndimage as nd
    B = 32
    ny, nx = img.shape
    h, w = max(ny // B, 1), max(nx // B, 1)
    bh, bw = ny // h, nx // w
    bg = np.median(img[:h * bh, :w * bw].reshape(h, bh, w, bw).transpose(0, 2, 1, 3).reshape(h, w, -1), axis=2)
    yy = np.clip((np.arange(ny) + 0.5) / bh - 0.5, 0, h - 1)
    xx = np.clip((np.arange(nx) + 0.5) / bw - 0.5, 0, w - 1)
    return img - nd.map_coordinates(bg, np.meshgrid(yy, xx, indexing="ij"), order=1).astype(np.float32)


def _width(stamp):
    """(sigma px, flux) of a stacked star from the light inside 3 x 3 against 11 x 11 px."""
    from scipy.special import erfinv
    c = stamp.shape[0] // 2
    near = stamp[c - 3:c + 4, c - 3:c + 4]
    dy, dx = np.unravel_index(np.argmax(near), near.shape)                       # small jitter: re-centre
    y, x = c - 3 + dy, c - 3 + dx
    core = float(stamp[y - 1:y + 2, x - 1:x + 2].sum())
    total = float(stamp[y - 5:y + 6, x - 5:x + 6].sum())
    if core <= 0 or total <= 0:
        return float("inf"), 0.0
    frac = min(core / total, 0.999)
    return float(1.5 / (np.sqrt(2) * erfinv(np.sqrt(frac)))), total


def star_widths(frames):
    """Star width per frame, measured on stars seen in the whole observation (so cosmic rays and moving
    objects do not count).  None if there are too few stars."""
    from scipy import ndimage as nd
    flat = [_flatten(np.asarray(f["img"], np.float32)) for f in frames]
    ref = flat[0] if len(flat) == 1 else np.min(flat, axis=0) if len(flat) == 2 else np.median(flat, axis=0)
    sm = nd.uniform_filter(ref, 3)
    s = sm[::5, ::5]
    noise = max(1.4826 * float(np.median(np.abs(s - np.median(s)))), 1e-6)
    H = 9
    top = (sm == nd.maximum_filter(sm, 2 * H + 1)) & (sm > 8 * noise)
    top[:H] = top[-H:] = False
    top[:, :H] = top[:, -H:] = False
    ys, xs = np.nonzero(top)
    sat = max(float(np.max(f["img"])) for f in frames)
    stars = []
    for y, x in sorted(zip(ys, xs), key=lambda p: -sm[p]):
        peak = ref[y - 1:y + 2, x - 1:x + 2].max()
        py, px = np.argwhere(ref[y - 1:y + 2, x - 1:x + 2] == peak)[0] + (y - 1, x - 1)
        ring = (ref[py - 1, px] + ref[py + 1, px] + ref[py, px - 1] + ref[py, px + 1]) / 4
        if ring < 0.12 * peak:                                                   # one hot pixel, not a star
            continue
        if max(f["img"][py, px] for f in frames) >= 0.95 * sat and len(ys) > 3 * MIN_STARS:
            continue                                                             # saturated: looks wide
        stars.append((py, px))
        if len(stars) >= 200:
            break
    stars = [(y, x) for y, x in stars if H <= y < ref.shape[0] - H and H <= x < ref.shape[1] - H]
    if len(stars) < MIN_STARS:
        return None
    edge = np.ones((2 * H + 1, 2 * H + 1), bool)
    edge[2:-2, 2:-2] = False

    def stack(img):
        out = []
        for y, x in stars:
            r = ref[y - H:y + H + 1, x - H:x + H + 1]
            c = img[y - H:y + H + 1, x - H:x + H + 1]
            out.append((c - np.median(c[edge])) / max(float((r - np.median(r[edge]))[H - 2:H + 3, H - 2:H + 3].sum()), 1e-6))
        return np.median(out, axis=0)
    return [_width(stack(f)) for f in flat]


def find_blur(frames):
    """(flags {k: detail}, widths per frame or None)."""
    w = star_widths(frames)
    if w is None:
        return {}, None
    sig, flux = np.array([a for a, _ in w]), np.array([b for _, b in w])
    best, usual = float(np.sort(sig)[len(sig) // 5]), float(np.median(flux))
    out = {}
    for k in range(len(frames)):
        wide = sig[k] > BLUR_RATIO * best and sig[k] ** 2 - best ** 2 > BLUR_ADDED ** 2
        if flux[k] < BLUR_FLUX * usual:
            out[k] = "the stars are spread out or hidden (heavy blur, cloud or something in the way)"
        elif wide:
            out[k] = f"stars are {sig[k] / best:.1f}x wider than in the sharp frames; faint objects are smeared out"
        elif sig[k] > BLUR_MAX:
            out[k] = f"stars are at least {2.355 * sig[k]:.0f} px wide; faint objects are smeared out"
    return out, [float(s) if np.isfinite(s) else None for s in sig]


# ====================================================================== one observation
def health(sess):
    """Everything that can be said about the frames before looking for objects.  Cached on the observation."""
    if sess.get("health"):
        return sess["health"]
    fr, single = sess["frames"], bool(sess.get("single"))
    first = 1 if single else 0                     # frame 0 of a single photo is the made-up empty one
    slots, gaps, basis = (list(range(len(fr))), [], None) if single else find_gaps(fr)
    flags = [[] for _ in fr]
    for k, f in enumerate(fr):
        if k < first:
            continue
        if f.get("blank"):
            flags[k].append(dict(kind="Blank frame", blocks=True, detail="every pixel has the same value"))
        elif f.get("repeat_of") is not None and not single:
            flags[k].append(dict(kind="Repeated frame", blocks=True,
                                 detail=f"the same picture as frame {f['repeat_of'] + 1}, so nothing could be seen to move"))
    for g in gaps:
        what = "1 frame seems" if g["missing"] == 1 else f"{g['missing']} frames seem"
        flags[g["before"]].append(dict(kind="Gap", detail=f"{what} to be missing before this one ({g['detail']})"))
    use = [k for k in range(first, len(fr)) if not fr[k].get("blank")]
    blur, widths = find_blur([fr[k] for k in use]) if use else ({}, None)
    for i, detail in blur.items():
        flags[use[i]].append(dict(kind="Blurred", blocks=True, detail=detail))
    star = [None] * len(fr)
    for i, k in enumerate(use):
        star[k] = widths[i] if widths else None
    sess["health"] = dict(slots=slots, gaps=gaps, order_checked_by=basis, flags=flags, star_sigma_px=star,
                          blur_checked=widths is not None)
    return sess["health"]


def add_flags(sess, quality):
    """Merge these checks into the studio's own frame warnings, and mark the warnings that make a frame
    unusable (as opposed to only less reliable)."""
    for k, (f, flags) in enumerate(zip(sess["frames"], quality)):
        size = f["img"].size
        for q in flags:
            lost = {"Saturation": f.get("n_sat") or 0, "Overexposed": f.get("n_sat") or 0,
                    "Dropped data": int(f["bad"].sum())}.get(q["kind"], 0)
            if q["kind"] in ("Slewing", "Not a dark sky") or lost > LOST_FRACTION * size:
                q["blocks"] = True
        flags.extend(dict(q) for q in health(sess)["flags"][k])
    return quality


def _ranges(ks):
    out = []
    for k in sorted(ks):
        if out and k == out[-1][1] + 1:
            out[-1][1] = k
        else:
            out.append([k, k])
    return ", ".join(f"{a + 1}" if a == b else f"{a + 1}-{b + 1}" for a, b in out)


def assess(sess):
    """Was this observation checked?  Needs quality and items.  See the top of the file for the states."""
    fr, q, h = sess["frames"], sess["quality"], health(sess)
    bad = {k for k in range(len(fr)) if any(x.get("blocks") for x in q[k])}
    smeared = {k for k in bad if any(x.get("blocks") and x["kind"] != "Repeated frame" for x in q[k])}
    # a difference frame needs itself AND a good frame to subtract (a repeat is still a good picture of the sky)
    usable = [k for k in range(1, len(fr)) if k not in bad and (sess.get("single") or k - 1 not in smeared)]
    run = best = 0
    last = None
    for k in usable:
        run = run + 1 if last is not None and h["slots"][k] == h["slots"][last] + 1 else 1
        best, last = max(best, run), k
    n = len(fr) - 1
    lost = [k for k in range(1, len(fr)) if k not in usable]
    kinds = list(dict.fromkeys(x["kind"] for k in sorted(bad) for x in q[k] if x.get("blocks")))
    need = 1 if sess.get("single") else CONFIRM
    reasons = []
    if sess.get("single"):
        if lost:
            reasons.append(f"The photo can't be used: {', '.join(kinds).lower()}.")
    else:
        if bad:
            reasons.append(f"Frame{'s' if len(bad) > 1 else ''} {_ranges(bad)} can't be used: {', '.join(kinds).lower()}.")
        if set(lost) - bad:
            reasons.append(f"Frame{'s' if len(set(lost) - bad) > 1 else ''} {_ranges(set(lost) - bad)} had no good "
                           f"frame before to compare with.")
        for g in h["gaps"]:
            reasons.append(f"{g['missing']} frame{'s' if g['missing'] > 1 else ''} missing before frame {g['before'] + 1} "
                           f"({g['detail']}).")
        if n < CONFIRM:
            reasons.append(f"Only {n + 1} frames: confirming an object takes {CONFIRM + 1} in a row.")
        elif best < need:
            reasons.append(f"Never {CONFIRM + 1} good frames in a row, which confirming an object takes.")
    if sess.get("items"):
        state = "candidates"
    elif best < need:
        state = "inconclusive"
    else:
        state = "partial" if reasons else "clear"
    notes = []
    if not sess.get("single") and n >= 2 and h["order_checked_by"] is None:
        notes.append("The files carry no usable times or numbers, so missing frames can't be noticed.")
    if not h["blur_checked"]:
        notes.append("Too few stars to check for blur.")
    return dict(state=state, usable=usable, unusable=lost, n=n, longest_run=best, reasons=reasons, notes=notes,
                gaps=h["gaps"], order_checked_by=h["order_checked_by"], blur_checked=h["blur_checked"])


# ====================================================================== traceable export
def code_hashes(here):
    names = ("terranova_studio.py", "studio_checks.py", "terranova_reality_checks.py", "frontend_v4.py",
             "frontend_v5.py", "terranova_real.py", "model.py")
    return {n: file_sha256(os.path.join(here, n)) for n in names if os.path.exists(os.path.join(here, n))}


def environment():
    out = dict(python=platform.python_version(), machine=platform.machine(), system=platform.system())
    from importlib import metadata
    for p in ("numpy", "scipy", "pillow", "onnxruntime", "torch", "astropy"):
        try:
            out[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            pass
    return out


def observation_record(sess):
    """One analysed observation: what went in, with which settings, what came out, what was decided."""
    h = health(sess)
    frames = []
    for k, f in enumerate(sess["frames"]):
        made_up = bool(sess.get("single") and k == 0)
        frames.append(dict(k=k, slot=h["slots"][k], name=f["name"], file_sha256=None if made_up else f.get("file_sha256"),
                           pixels_sha256=None if made_up else f.get("pixels_sha256"), shape=list(f["img"].shape),
                           time=f["t"].isoformat() if f.get("t") else None, exposure_s=f.get("exp"),
                           star_sigma_px=h["star_sigma_px"][k], warnings=sess["quality"][k],
                           made_up=made_up))
    cands = [dict(k=int(k), x=float(c["x"]), y=float(c["y"]), length=float(c["length"]), snr=float(c["snr"]),
                  p=None if not len(p["p"]) or not np.isfinite(p["p"][i]) else float(p["p"][i]))
             for k, p in sorted(sess["pairs"].items()) for i, c in enumerate(p["cands"])]
    items = [dict(id=it["id"], kind=it["kind"], frames=it["frames"], positions=it["pos"], p=it["p"],
                  decision=it.get("decision"), decided=it.get("decided"), truth=it.get("truth")) for it in sess["items"]]
    return dict(name=sess["name"], title=sess.get("title") or sess.get("scenario"), source=sess["source"],
                single=bool(sess.get("single")), practice=sess.get("practice"), dark=sess.get("dark_how"),
                settings=sess.get("opts"), scored_with=sess.get("scored"), result=sess["check"],
                frames=frames, candidates=cands, items=items)


def compare(old, new):
    """Differences between an exported observation and the same one analysed again ([] = reproduced)."""
    out = []
    if old["result"]["state"] != new["result"]["state"]:
        out.append(f"result was {old['result']['state']}, now {new['result']['state']}")
    for f, g in zip(old["frames"], new["frames"]):
        if f["pixels_sha256"] != g["pixels_sha256"]:
            out.append(f"{f['name']}: pixels differ after loading")
    a, b = old["candidates"], new["candidates"]
    if len(a) != len(b):
        out.append(f"{len(a)} candidates before, {len(b)} now")
    else:
        pos = max([max(abs(c["x"] - d["x"]), abs(c["y"] - d["y"])) if c["k"] == d["k"] else 1e9 for c, d in zip(a, b)] or [0])
        if pos > 0.05:
            out.append("candidates are in different places")
        if any((c["p"] is None) != (d["p"] is None) for c, d in zip(a, b)):
            out.append("one of the two has no model scores")
        else:
            dp = max([abs(c["p"] - d["p"]) for c, d in zip(a, b) if c["p"] is not None] or [0])
            if dp > 1e-3:
                out.append(f"scores differ by up to {dp:.3f}")
    key = lambda o: [(it["kind"], it["frames"], [[round(v, 1) for v in p] for p in it["positions"]]) for it in o["items"]]
    if len(old["items"]) != len(new["items"]) or (not out and key(old) != key(new)):
        out.append(f"review items differ ({len(old['items'])} before, {len(new['items'])} now)")
    return out
