"""
Did the pipeline see the REAL catalogued objects that crossed the frames?  A strict check with a chance control.

    python satcheck.py --day 2026040

Needs satlabels/DAY/predictions.json (neossat_satlabel.py --tle ... --out satlabels/DAY).  For every sunlit crossing:

  1. Star check.  Gaia stars are matched to the frame to measure how far the header's pointing is off, and the
     predicted track is moved by that amount.  Only stars are used, never the candidates.
  2. Tolerance.  Orbit elements are wrong by about 1-2 km, which is many pixels for a near object, so the allowed
     distance from the track is  2 px + (1.5 km + 1.5 km per day of element age) / range,  at most 120 px.
  3. Pipeline.  Front end v5 + the leave-one-day-out CNN that never saw this day + the length / SNR add-on fitted
     WITHOUT this day, at the operating point p >= 0.555.  A candidate counts only if it is near the track, points
     the same way and is long enough.
  4. Light on the track.  The difference image is summed along the predicted direction near the track, whatever the
     pipeline says.  This separates "missed" from "too faint for anyone".
  5. Chance control.  Steps 3 and 4 are repeated with the SAME track on every other frame of the day, where the object
     was not.  "chance" = share of those frames that do at least as well (the frame itself counted once).

FOUND = a passing candidate, and either no more than 5% of the other frames do as well, or the light test says so for
the same line (within 5 px).

The settings above were fixed before any real result was seen.  Test days are refused.
Outputs: satlabels/DAY/satcheck.json and one picture per crossing, satlabels/DAY/check_*.png
"""
import argparse
import glob
import json
import os

import numpy as np

TEST_DAYS = ("2026021", "2026067", "2026248")
COMET = "2026265"
P_CUT = 0.5551              # operating point (Dec 27)
KM0, KM_PER_DAY = 1.5, 1.5  # assumed orbit error: at the element epoch, and growth per day
WCS_TOL, NO_STARS_TOL = 2.0, 15.0
MAX_TOL = 120.0
ANG_TOL = np.radians(8.0)
CHANCE = 0.05


# ---------------------------------------------------------------------- 1. star check
_DOWN = []


def gaia(ra, dec, radius, folder):
    """[n, 3] RA, Dec, G of Gaia DR3 stars brighter than G 15; None if no server answers.  One download per field:
    it is saved in the folder and reused for every frame it covers."""
    for f in sorted(glob.glob(os.path.join(folder, "gaia_*.json"))):
        with open(f) as fh:
            q = json.load(fh)
        a, b = np.radians([q["dec"], dec])
        sep = np.degrees(np.arccos(np.clip(np.sin(a) * np.sin(b) + np.cos(a) * np.cos(b) * np.cos(np.radians(q["ra"] - ra)), -1, 1)))
        if sep + radius <= q["radius"]:
            return np.array(q["stars"], float).reshape(-1, 3)
    if _DOWN:
        return None
    import csv
    import io
    import requests
    wide = radius + 0.1
    servers = (("https://gea.esac.esa.int/tap-server/tap/sync", "gaiadr3.gaia_source", "ra", "dec", "phot_g_mean_mag"),
               ("https://tapvizier.cds.unistra.fr/TAPVizieR/tap/sync", '"I/355/gaiadr3"', "RA_ICRS", "DE_ICRS", "Gmag"))
    for url, table, a, d, g in servers:
        q = (f"SELECT TOP 2000 {a}, {d}, {g} FROM {table} WHERE 1=CONTAINS(POINT('ICRS',{a},{d}),"
             f"CIRCLE('ICRS',{ra:.6f},{dec:.6f},{wide:.5f})) AND {g}<15 ORDER BY {g}")
        try:
            r = requests.post(url, data=dict(REQUEST="doQuery", LANG="ADQL", FORMAT="csv", QUERY=q), timeout=90)
            r.raise_for_status()
            rows = [[float(v) for v in row] for row in list(csv.reader(io.StringIO(r.text)))[1:] if len(row) == 3 and all(row)]
            if not rows:
                raise ValueError("no stars in the answer: " + r.text[:80].replace("\n", " "))
        except Exception as e:
            print(f"  (star catalogue {url.split('/')[2]} failed: {type(e).__name__} {str(e)[:120]})")
            continue
        with open(os.path.join(folder, f"gaia_{ra:.2f}_{dec:.2f}.json"), "w") as fh:
            json.dump(dict(ra=ra, dec=dec, radius=wide, stars=rows), fh)
        return np.array(rows)
    _DOWN.append(True)
    return None


def find_stars(img, n=100):
    """Brightest star-like spots [x, y] of a background-subtracted frame; single hot pixels are left out."""
    from scipy import ndimage as nd
    s = nd.gaussian_filter(img, 1.0)
    v = s[::5, ::5]
    noise = 1.4826 * np.median(np.abs(v - np.median(v)))
    ys, xs = np.nonzero((s == nd.maximum_filter(s, 7)) & (s > 6 * noise))
    out = []
    for y, x in zip(ys, xs):
        if not (3 <= y < img.shape[0] - 3 and 3 <= x < img.shape[1] - 3):
            continue
        b = np.clip(img[y - 2:y + 3, x - 2:x + 3], 0, None)
        if b.sum() <= 0 or b.max() > 0.8 * b.sum():
            continue
        g = np.arange(-2, 3)
        out.append((b.sum(), x + (b.sum(0) * g).sum() / b.sum(), y + (b.sum(1) * g).sum() / b.sum()))
    return np.array(sorted(out, reverse=True)[:n]).reshape(-1, 3)[:, 1:]


def star_offset(found, cat, search=100.0, r=2.5, least=8):
    """Constant shift (dx, dy) = found - catalogue that lines up the most stars; None if it is not convincing."""
    if len(found) < 8 or len(cat) < 8:
        return None
    D = (found[:, None] - cat[None]).reshape(-1, 2)
    D = D[np.abs(D).max(1) <= search]
    if not len(D):
        return None
    n = np.array([(np.hypot(*(D - d).T) <= r).sum() for d in D])
    lam = len(D) * np.pi * r * r / (2 * search) ** 2
    if n.max() < max(least, lam + 6 * np.sqrt(lam)):
        return None
    c = D[n.argmax()]
    for _ in range(3):
        near = D[np.hypot(*(D - c).T) <= r]
        c = np.median(near, 0)
    return dict(dx=float(c[0]), dy=float(c[1]), stars=int(len(near)), scatter=float(np.median(np.hypot(*(near - c).T))))


# ---------------------------------------------------------------------- 2. the predicted track
def track_in_field(path, off, nx, ny):
    """The part of the shifted path inside the frame: ends, direction, length.  None if it misses the frame."""
    p = np.array(path, float) + off
    t = np.linspace(0, len(p) - 1, 4001)
    x, y = np.interp(t, np.arange(len(p)), p[:, 0]), np.interp(t, np.arange(len(p)), p[:, 1])
    i = np.flatnonzero((x >= 0) & (x < nx) & (y >= 0) & (y < ny))
    if not len(i):
        return None
    a, b = np.array([x[i[0]], y[i[0]]]), np.array([x[i[-1]], y[i[-1]]])
    L = float(np.hypot(*(b - a)))
    full = p[-1] - p[0]
    th = float(np.arctan2(*((b - a) if L > 1 else full)[::-1]))
    return dict(a=a, b=b, L=L, th=th, u=np.array([np.cos(th), np.sin(th)]))


def on_track(cd, tk, tol):
    rel = np.array([cd["x"], cd["y"]]) - tk["a"]
    along, perp = rel @ tk["u"], abs(rel @ np.array([-tk["u"][1], tk["u"][0]]))
    if perp > tol or along < -tol or along > tk["L"] + tol:
        return False
    if cd["length"] > 1.3 * tk["L"] + 12 or cd["length"] < min(15.0, 0.5 * tk["L"]):
        return False
    if tk["L"] >= 8 and cd["length"] >= 8:
        a = (cd["angle"] - tk["th"] + np.pi / 2) % np.pi - np.pi / 2
        return abs(a) <= max(ANG_TOL, np.arctan2(4.0, cd["length"]))
    return True


# ---------------------------------------------------------------------- 4. light on the track
def light(fr, tk, tol):
    """Largest sum of light along the predicted direction near the track, in units of that sum's own noise.
    Returns (value, x, y)."""
    from scipy.signal import fftconvolve
    ny, nx = fr["z"].shape
    L = float(np.clip(tk["L"], 3, 120))
    yy, xx = np.mgrid[0:ny, 0:nx]
    rx, ry = xx - tk["a"][0], yy - tk["a"][1]
    along, perp = rx * tk["u"][0] + ry * tk["u"][1], np.abs(-rx * tk["u"][1] + ry * tk["u"][0])
    region = (perp <= tol) & (along >= -tol) & (along <= tk["L"] + tol)
    best = (-np.inf, np.nan, np.nan)
    h = int(L / 2 + 3)
    gy, gx = np.mgrid[-h:h + 1, -h:h + 1]
    for da in (np.radians((-2, -1, 0, 1, 2)) if L >= 20 else (0.0,)):
        c, s = np.cos(tk["th"] + da), np.sin(tk["th"] + da)
        k = ((np.abs(gx * c + gy * s) <= L / 2) & (np.abs(-gx * s + gy * c) <= 1.5)).astype(np.float32)
        cover = fftconvolve(fr["ok"].astype(np.float32), k[::-1, ::-1], mode="same")
        good = cover >= 0.6 * k.sum()
        if not (good & region).any():
            continue
        r = fftconvolve(np.where(fr["ok"], fr["z"], 0), k[::-1, ::-1], mode="same") / np.sqrt(np.maximum(cover, 1))
        v = r[good][::7]
        med = np.median(v)
        r = np.where(good & region, (r - med) / max(1.4826 * np.median(np.abs(v - med)), 1e-9), -np.inf)
        j = int(np.argmax(r))
        if r.flat[j] > best[0]:
            best = (float(r.flat[j]), float(j % nx), float(j // nx))
    return best


# ---------------------------------------------------------------------- 3. the pipeline, blind to this day
def blind_scorer(day):
    """(CNN score function, add-on) from models that never saw this day."""
    import onnxruntime as ort
    import addon
    import fusion_test as ft
    onnx = f"runs/lodo_{day}_s0/terranova_classifier.onnx"
    if not os.path.exists(onnx):
        raise SystemExit(f"{onnx} not found: no model that never saw {day}")
    s = ort.InferenceSession(onnx, providers=["CPUExecutionProvider"])
    inp = s.get_inputs()[0].name

    def raw(x):
        if not len(x):
            return np.zeros(0)
        return addon.logit(np.concatenate([s.run(None, {inp: x[i:i + 256].astype(np.float32)})[0][:, 1] for i in range(0, len(x), 256)]))
    with np.load(sorted(glob.glob("data_cache/test_*_seed2002_line5.npz"))[0]) as z:
        q50, q88 = np.quantile(raw(z["x"][z["y"] == 0]), [0.5, 0.88])
    X, y, w, used = [], [], [], []
    for f in sorted(glob.glob("lodo/fusion_2*.npz")):
        d = os.path.basename(f)[7:-4]
        if d in (day, COMET) or d in TEST_DAYS:
            continue
        with np.load(f) as z:
            R, st = z["raw"], z["streaks"]
        neg, pos = R[:, 0] == 0, R[:, 0] == 1
        pos[pos] = st[R[pos, 1].astype(int), 0] >= 5
        used.append(d)
        for m, lab in ((neg, 0.0), (pos, 1.0)):
            if m.any():
                X.append(addon.features(R[m, 7], R[m, 5], R[m, 4]))
                y.append(np.full(m.sum(), lab))
                w.append(np.full(m.sum(), 1 / m.sum()))
    if len(used) < 3:
        raise SystemExit("lodo/fusion_*.npz not found (made by fusion_test.py)")
    fit = ft.fit_logistic(np.concatenate(X), np.concatenate(y), np.concatenate(w))

    def score(cuts, cs):
        if not cs:
            return np.zeros(0)
        z = (raw(cuts) - q88) / (q88 - q50)
        q = fit(addon.features(z, [c["length"] for c in cs], [c["snr"] for c in cs]))
        return 1 / (1 + np.exp(-np.clip(q, -30, 30)))
    return score, used


def prepare(day, data):
    """Every difference frame of the day: candidates with p, and the cleaned difference image."""
    import frontend_v4
    frontend_v4.use("v5")
    import frontend_v5
    import real_eval as ev
    import terranova_reality_checks as rc
    import terranova_tracking as tt
    score, used = blind_scorer(day)
    c = rc.CAMERAS["B 50mm f/1.4, 5.86um"]
    out, first = [], []
    for si, s in enumerate(ev.load_days([os.path.join(data, day)], "cor", 600.0)[0]["seqs"]):
        if not ev.steady(s, 20.0) or "FINE_POINT" not in s[0]["mode"].upper():
            continue
        first.append(s[0]["name"])
        if len(s) < 2:
            continue
        ev.set_darks(s, "loo")
        ny, nx = s[0]["img"].shape
        zero = np.zeros((ny, nx), np.float32)
        fe = tt.FrontEnd(c, s[0]["dark"], 0.0, model=None, detector="line")
        cal = [rc.calibrate_frame(f["img"], f["dark"], 40) for f in s]
        for k in range(1, len(s)):
            diff = cal[k] - cal[k - 1]
            sg = float(rc.noise_sigma(diff))
            mask = s[k - 1]["bad"] | s[k]["bad"] | ev.border_mask((ny, nx), 8)
            cs = ev.keep_unmasked(tt._strip([dict(q, p=np.nan) for q in fe.candidates(diff, sg)]), mask)
            for cd, p in zip(cs, score(rc.make_cutouts(cal[k], cal[k - 1], diff, sg, cs, 64, 3), cs)):
                cd["p"] = float(p)
            out.append(dict(name=s[k]["name"], path=s[k]["path"], cands=cs, stars=rc.calibrate_frame(s[k]["img"], zero, 40),
                            z=np.clip(diff / sg, -5, 5).astype(np.float32), ok=~(mask | frontend_v5.sharp_mask(diff, sg))))
        print(f"  sequence {si}: {len(s) - 1} difference frames of {nx} x {ny} px", flush=True)
    return out, first, used


# ---------------------------------------------------------------------- picture
def picture(fr, tk, tol, hits, spot, title, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    ny, nx = fr["z"].shape
    b = np.where(fr["ok"], fr["z"], 0)[:ny // 2 * 2, :nx // 2 * 2].reshape(ny // 2, 2, nx // 2, 2).mean((1, 3))
    fig, axs = plt.subplots(1, 2, figsize=(13, 6.8))
    for ax in axs:
        ax.imshow(b, cmap="gray", vmin=-1, vmax=2, origin="lower", extent=(-0.5, nx - 0.5, -0.5, ny - 0.5))
        ax.set_xlim(-0.5, nx - 0.5), ax.set_ylim(-0.5, ny - 0.5), ax.set_axis_off()
    ax, n = axs[1], np.array([-tk["u"][1], tk["u"][0]])
    ax.plot(*zip(tk["a"], tk["b"]), color="cyan", lw=1, label="predicted track")
    for sgn in (-1, 1):
        ax.plot(*zip(tk["a"] + sgn * tol * n, tk["b"] + sgn * tol * n), color="cyan", lw=0.7, ls=":", label="allowed distance" if sgn > 0 else None)
    if np.isfinite(spot[1]):
        ax.plot(spot[1], spot[2], "x", color="orange", ms=9, label="most light along the track")
    for i, cd in enumerate(hits):
        ax.add_patch(plt.Circle((cd["x"], cd["y"]), max(8, cd["length"] / 2), fill=False, color="lime" if cd["p"] >= P_CUT else "red", lw=1.2,
                                label=None if i else "matching candidate (green: passes)"))
    ax.legend(loc="upper right", fontsize=8)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


# ---------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--day", required=True)
    ap.add_argument("--data", default="../real_data/neossat")
    ap.add_argument("--labels", default="satlabels")
    args = ap.parse_args()
    if any(t in args.day for t in TEST_DAYS):
        raise SystemExit("test day refused: the test days are for the single final run")
    folder = os.path.join(args.labels, args.day)
    with open(os.path.join(folder, "predictions.json")) as fh:
        preds = json.load(fh)
    if not any(c["sunlit"] for p in preds for c in p["crossings"]):
        raise SystemExit("no sunlit crossings predicted on this day: nothing to check")
    from astropy.wcs.utils import proj_plane_pixel_scales
    import neossat_satlabel as nl
    frames, first, used = prepare(args.day, args.data)
    print(f"  models: CNN runs/lodo_{args.day}_s0, add-on fitted on {', '.join(used)} (this day in neither)")
    by_name = {f["name"]: f for f in frames}
    lit = {p["frame"] for p in preds if any(c["sunlit"] for c in p["crossings"])}
    control = [f for f in frames if f["name"] not in lit]
    if len(control) < 19:
        print(f"  WARNING: only {len(control)} control frames, so chance can never get below {1 / (len(control) + 1):.2f}")

    rows, skipped = [], []
    print("\n=== 1. Star check: how far the header's pointing is off ===")
    offs, far = {}, False
    for p in preds:
        fr = by_name.get(p["frame"])
        if fr is None or p["frame"] not in lit:
            continue
        hd, shape = nl.read_header(fr["path"])
        w = nl.header_wcs(hd)
        oy, ox = nl.crop_offset(shape)
        ny, nx = fr["z"].shape
        scale = float(np.mean(proj_plane_pixel_scales(w)) * 3600)
        ra, dec = (float(v) for v in w.pixel_to_world_values(ox + nx / 2, oy + ny / 2))
        cat = gaia(ra, dec, (np.hypot(nx, ny) / 2 + 300) * scale / 3600, folder)
        o = None
        if cat is not None:
            x, y = w.world_to_pixel_values(cat[:, 0], cat[:, 1])
            q = np.stack([np.asarray(x) - ox, np.asarray(y) - oy], 1)
            near = lambda m: q[(q > -m).all(1) & (q[:, 0] < nx + m) & (q[:, 1] < ny + m)]
            seen = find_stars(fr["stars"])
            o = star_offset(seen, near(100)[:150]) or star_offset(seen, near(300)[:400], search=300.0, least=14)
            far = far or bool(o and np.hypot(o["dx"], o["dy"]) > 60)
        offs[p["frame"]] = (o, scale)
        print(f"  {p['frame'][:34]:<34} {scale:.2f}\"/px  " + (f"{o['stars']} stars matched, shift {o['dx']:+.1f}, {o['dy']:+.1f} px, scatter {o['scatter']:.1f} px"
              if o else "NO star match: pointing not verified, tolerance widened"), flush=True)

    if far:
        print("  WARNING: a shift above 60 px means the list of crossings itself was made for the wrong patch of sky.  Do not use the results below.")
    print("\n=== 2. Every sunlit crossing ===")
    print(f"  {'frame':<26}{'NORAD':>7} {'name':<18}{'range km':>9}{'age d':>6}{'len px':>7}{'tol px':>7} |{'best p':>7}{'chance':>7} |{'light':>6}{'chance':>7} | verdict")
    for p in preds:
        for cr in p["crossings"]:
            if not cr["sunlit"]:
                continue
            fr = by_name.get(p["frame"])
            tag = f"  {p['frame'][-34:].replace('_cor.fits', '').replace('.gz', '')[-24:]:<26}{cr['norad']:>7} {cr['name'][:17]:<18}{cr['range_km']:>9.0f}{cr['tle_age_days']:>6.1f}"
            if fr is None:
                why = "first frame of its sequence, nothing to subtract" if p["frame"] in first else "frame not steady"
                skipped.append(dict(frame=p["frame"], norad=cr["norad"], name=cr["name"], why=why))
                print(f"{tag}   not checkable: {why}")
                continue
            o, scale = offs[p["frame"]]
            ny, nx = fr["z"].shape
            tk = track_in_field(cr["path"], np.array([o["dx"], o["dy"]]) if o else np.zeros(2), nx, ny)
            if tk is None:
                skipped.append(dict(frame=p["frame"], norad=cr["norad"], name=cr["name"], why="track just outside the frame"))
                print(f"{tag}   not checkable: track just outside the frame")
                continue
            want = (WCS_TOL if o else NO_STARS_TOL) + np.degrees((KM0 + KM_PER_DAY * abs(cr["tle_age_days"])) / cr["range_km"]) * 3600 / scale
            tol = min(want, MAX_TOL)
            hits = [cd for cd in fr["cands"] if on_track(cd, tk, tol)]
            best = max((cd["p"] for cd in hits), default=0.0)
            ctl = np.array([max((cd["p"] for cd in f["cands"] if on_track(cd, tk, tol)), default=0.0) for f in control])
            c_pipe = float((1 + (ctl >= best).sum()) / (1 + len(ctl)))
            spot = light(fr, tk, tol)
            lc = np.array([light(f, tk, tol)[0] for f in control])
            c_light = float((1 + (lc >= spot[0]).sum()) / (1 + len(lc)))
            if best >= P_CUT:
                n = np.array([-tk["u"][1], tk["u"][0]])            # is the light on the same line as a passing candidate?
                same = any(abs((np.array([cd["x"], cd["y"]]) - spot[1:]) @ n) <= 5 for cd in hits if cd["p"] >= P_CUT)
                verdict = "FOUND" if c_pipe <= CHANCE or (c_light <= CHANCE and same) else "match, but could be chance"
            else:
                verdict = "MISSED (light is there)" if c_light <= CHANCE else "no light seen: too faint, or track wrong"
            rows.append(dict(frame=p["frame"], norad=cr["norad"], name=cr["name"], range_km=cr["range_km"], tle_age_days=cr["tle_age_days"],
                             length_in_frame_px=tk["L"], tolerance_px=float(tol), tolerance_capped=bool(want > MAX_TOL), star_check=o,
                             matching_candidates=hits, best_p=best, chance_pipeline=c_pipe, control_rate_pipeline=float((ctl >= P_CUT).mean()),
                             light=spot[0], light_xy=spot[1:], chance_light=c_light, light_control_max=float(lc.max()), verdict=verdict))
            print(f"{tag}{tk['L']:>7.0f}{tol:>6.0f}{'*' if want > MAX_TOL else ' '} |{f'{best:.2f}' if hits else '-':>7}{f'{c_pipe:.2f}' if hits else '-':>7} |{spot[0]:>6.1f}{c_light:>7.2f} | {verdict}", flush=True)
            picture(fr, tk, tol, hits, spot, f"{cr['name']} (NORAD {cr['norad']}), {cr['range_km']:.0f} km, {p['frame']}\n{verdict}: best p {best:.2f} (chance {c_pipe:.2f}), "
                    f"light {spot[0]:.1f} sigma (chance {c_light:.2f})", os.path.join(folder, f"check_{cr['norad']}_{len(rows)}.png"))
    print("  best p = highest classifier score on the track (cutoff 0.555).  light = brightest sum along the track, in sigma.")
    print("  chance = share of the frames WITHOUT the object that do at least as well.  * = tolerance cut to 120 px.")

    n = {v: sum(r["verdict"].startswith(v) for r in rows) for v in ("FOUND", "match", "MISSED", "no light")}
    exp_pipe = sum(r["control_rate_pipeline"] for r in rows)
    print(f"\n=== 3. Summary: {len(rows)} crossings checked, {len(skipped)} not checkable, {len(control)} control frames ===")
    print(f"  found {n['FOUND']}, possible chance match {n['match']}, missed with light on the track {n['MISSED']}, no light seen {n['no light']}")
    print(f"  passing candidates on the track: {sum(r['best_p'] >= P_CUT for r in rows)}; expected by luck alone: {exp_pipe:.2f}")
    print(f"  'light' tests at chance <= {CHANCE:g}: {sum(r['chance_light'] <= CHANCE for r in rows)}; expected by luck alone: at most {CHANCE * len(rows):.1f}")
    with open(os.path.join(folder, "satcheck.json"), "w") as fh:
        json.dump(dict(day=args.day, p_cut=P_CUT, control_frames=len(control), rows=rows, not_checkable=skipped), fh, indent=1)
    print(f"  saved {folder}/satcheck.json and check_*.png")


if __name__ == "__main__":
    main()
