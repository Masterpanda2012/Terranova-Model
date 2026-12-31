"""
Label REAL satellites in NEOSSat frames from their orbits, and score the pipeline on them.

Injected streaks show the pipeline finds what you put in.  Catalogued satellites crossing the field are real
objects with real brightness profiles, glints, PSF and timing: the strongest test you can run without a
Terranova camera in orbit.  This script predicts where every catalogued object in your TLE file crossed each
frame, then (with --score) runs the same front end and classifier as real_eval.py and reports, per crossing,
whether it was found, its classifier score and its position error.

    # 1. orbits for the frame dates (Space-Track account, free; historical elements need it)
    export SPACETRACK_USER=you@example.com SPACETRACK_PASS=...
    python neossat_satlabel.py --dir ../real_data/neossat_tle/2026230 --fetch-tle tle/2026230.tle
    # 2. predict + score
    python neossat_satlabel.py --dir ../real_data/neossat_tle/2026230 --tle tle/2026230.tle \
        --score --front-end v5 --onnx runs/ens_v5/terranova_classifier.onnx --refine --out satlabels/2026230

How the prediction works (no ground station, no plate solve needed to start):
  * NEOSSat's own position comes from the frame header (JPOS*, J2000 km at exposure start / middle / end;
    CSA FITS guide v4.00).  If those keywords are missing, pass --observer-tle with NEOSSat's elements
    (NORAD 39089) and it is propagated instead.
  * Each satellite's position comes from the TLE whose epoch is closest to the frame (SGP4 via skyfield),
    light-time corrected; the direction is corrected for annual aberration so it lines up with a WCS made
    from star positions.
  * The pointing comes from the header WCS (CRVAL / CD / CRPIX, from the spacecraft attitude estimate) or
    from --wcs-dir (astrometry.net solutions named <frame stem>.wcs: more accurate).  The attitude WCS can be
    off by several pixels; --refine searches a constant pixel offset that lines the predictions up with
    long candidates and reports it.  Use the plate-solved WCS for position errors you will quote.
  * The streak is the path between exposure start (DATE-OBS) and end (+EXPOSURE).  Crossings are marked
    sunlit or in Earth's shadow (an object in shadow is invisible: count it, but not as a miss).

Outputs in --out:
    predictions.json   every predicted crossing: frame, NORAD id, name, segment (pixels of the cropped frame
                       the pipeline uses), range, angular rate, sunlit, TLE age
    results.json       with --score: per crossing found / missed, best p, offsets; summary table
    labelled_cutouts.npz  with --score: cut-outs of every candidate in the scored frames; y = 1 if it lies on a
                       predicted sunlit crossing.  A REAL labelled test set (ensemble.py --test, or your own
                       analysis).  Label noise: uncatalogued objects (debris, objects missing from your TLE file)
                       are labelled 0; satellites in shadow are excluded.
Only steady frames (FINE_POINT, stars fixed) are scored: in FINE_SLEW NEOSSat tracks the target, which then
appears as a point while the stars streak; those frames are listed and skipped.
"""
import argparse
import glob
import json
import os
import re
from collections import defaultdict
from datetime import datetime, timedelta, timezone

import numpy as np

C_KMS = 299792.458
R_EARTH = 6378.137
AU_KM = 149597870.7
SCALE_ARCSEC = 2.997            # NEOSSat unbinned pixel scale (CSA FITS guide)
BLOCK = 40                      # terranova_real.load_frame crops frames to a multiple of 40 px, centred


# ---------------------------------------------------------------------- headers
def read_header(path):
    from astropy.io import fits
    with fits.open(path) as h:
        i = next(k for k, x in enumerate(h) if x.data is not None)
        return h[i].header.copy(), h[i].data.shape


def crop_offset(shape):
    """(oy, ox) of terranova_real.load_frame's centred crop to a multiple of 40 px."""
    ny, nx = shape
    return (ny - (ny // BLOCK) * BLOCK) // 2, (nx - (nx // BLOCK) * BLOCK) // 2


def header_wcs(hd):
    """Celestial WCS from the header.  CSA's guide names the type keywords CRTYPE1/2 in one table; if CTYPE is
    missing the TAN projection is assumed from CRVAL / CRPIX / CD."""
    from astropy.wcs import WCS
    hd = hd.copy()
    for i in (1, 2):
        hd[f"CUNIT{i}"] = "deg"
        if "CD1_1" in hd:
            for k in (f"CDELT{i}", f"CROTA{i}"):
                hd.remove(k, ignore_missing=True)
        if f"CTYPE{i}" not in hd:
            hd[f"CTYPE{i}"] = hd.get(f"CRTYPE{i}", "RA---TAN" if i == 1 else "DEC--TAN")
    if "CRVAL1" not in hd:
        return None
    try:
        w = WCS(hd, naxis=2)
    except Exception:
        return None
    return w if "RA" in w.wcs.ctype[0].upper() else None


def parse_time(hd):
    t = str(hd["DATE-OBS"]).strip().replace("Z", "")
    if "T" not in t and "TIME-OBS" in hd:
        t = t + "T" + str(hd["TIME-OBS"]).strip()
    return datetime.fromisoformat(t).replace(tzinfo=timezone.utc)


def jpos(hd):
    """J2000 positions (km) at exposure start / mid / end from JPOS<t>_<axis> keywords, or None."""
    vals = {}
    for k in hd.keys():
        m = re.fullmatch(r"JPOS(\d)_(\d)", k)
        if m:
            vals[(int(m.group(1)), int(m.group(2)))] = float(hd[k])
    if len(vals) < 9:
        return None
    return np.array([[vals[(t, a)] for a in (1, 2, 3)] for t in (1, 2, 3)])


def norad_from_object(hd):
    m = re.search(r"tle[-_ ]?(\d{3,6})", str(hd.get("OBJECT", "")), re.I)
    return int(m.group(1)) if m else None


# ---------------------------------------------------------------------- orbits
def read_tles(paths):
    """All element sets in the files, grouped by NORAD id: {id: [(epoch, name, l1, l2), ...]}."""
    from sgp4.api import Satrec
    out = defaultdict(list)
    for p in paths:
        lines = [ln.rstrip() for ln in open(p) if ln.strip()]
        i = 0
        while i < len(lines) - 1:
            name = None
            if not lines[i].startswith("1 ") and i + 2 < len(lines) and lines[i + 1].startswith("1 "):
                name = lines[i].lstrip("0 ").strip()
                i += 1
            l1, l2 = lines[i], lines[i + 1]
            if l1.startswith("1 ") and l2.startswith("2 "):
                s = Satrec.twoline2rv(l1, l2)
                q = l1[2:7].strip()                      # Alpha-5 numbers: A0000 = 100000 (no I or O)
                nid = int(q) if q.isdigit() else ("ABCDEFGHJKLMNPQRSTUVWXYZ".index(q[0]) + 10) * 10000 + int(q[1:])
                ep = datetime(2000 + s.epochyr if s.epochyr < 57 else 1900 + s.epochyr, 1, 1, tzinfo=timezone.utc) \
                    + timedelta(days=s.epochdays - 1)
                out[nid].append((ep, name or str(nid), l1, l2))
                i += 2
            else:
                i += 1
    return out


class Orbits:
    def __init__(self, tles, max_age_days):
        from skyfield.api import load
        self.ts = load.timescale(builtin=True)
        self.tles, self.max_age = tles, max_age_days
        self.cache = {}

    def sat(self, nid, t):
        """EarthSatellite for the element set closest in time to t, and its age in days."""
        from skyfield.api import EarthSatellite
        sets = self.tles[nid]
        j = int(np.argmin([abs((ep - t).total_seconds()) for ep, *_ in sets]))
        ep, name, l1, l2 = sets[j]
        age = (t - ep).total_seconds() / 86400
        if abs(age) > self.max_age:
            return None, name, age
        key = (nid, j)
        if key not in self.cache:
            self.cache[key] = EarthSatellite(l1, l2, name, self.ts)
        return self.cache[key], name, age

    def gcrs(self, sat, times):
        key = tuple(times)                               # all objects share a frame's times: build them once
        if getattr(self, "_key", None) != key:
            self._key, self._t = key, self.ts.from_datetimes(list(times))
        t = self._t
        return np.asarray(sat.at(t).position.km).T          # [n, 3] km, GCRS (= J2000 to ~0.02")


def sun_and_earth_velocity(t):
    """Low-precision geocentric Sun vector (km, equatorial) and Earth's heliocentric velocity (km/s)
    (Astronomical Almanac formulae; ~0.01 deg, enough for shadow tests and aberration)."""
    jd = (t - datetime(2000, 1, 1, 12, tzinfo=timezone.utc)).total_seconds() / 86400
    L = np.radians((280.460 + 0.9856474 * jd) % 360)
    g = np.radians((357.528 + 0.9856003 * jd) % 360)
    lam = L + np.radians(1.915) * np.sin(g) + np.radians(0.020) * np.sin(2 * g)
    eps = np.radians(23.439 - 4e-7 * jd)
    R = (1.00014 - 0.01671 * np.cos(g) - 0.00014 * np.cos(2 * g)) * AU_KM
    sun = R * np.array([np.cos(lam), np.cos(eps) * np.sin(lam), np.sin(eps) * np.sin(lam)])
    v_earth = 29.78 * np.array([np.sin(lam), -np.cos(eps) * np.cos(lam), -np.sin(eps) * np.cos(lam)])
    return sun, v_earth


def sunlit(r, sun):
    s = sun / np.linalg.norm(sun)
    along = r @ s
    return bool(along > 0 or np.linalg.norm(r - along * s) > R_EARTH)


def radec(u):
    ra = np.degrees(np.arctan2(u[..., 1], u[..., 0])) % 360
    dec = np.degrees(np.arcsin(np.clip(u[..., 2], -1, 1)))
    return ra, dec


# ---------------------------------------------------------------------- prediction
def observer_positions(hd, times, t0, exp, obs_sat, orbits):
    p = jpos(hd)
    if p is not None:
        # quadratic through start / mid / end
        s = np.array([(t - t0).total_seconds() for t in times]) / max(exp, 1e-6)
        knots = np.array([0.0, 0.5, 1.0])
        return np.stack([np.polyval(np.polyfit(knots, p[:, a], 2), s) for a in range(3)], axis=1), "header JPOS"
    if obs_sat is None:
        return None, "none"
    return orbits.gcrs(obs_sat, times), "observer TLE"


def predict_frame(path, args, orbits, obs_sat):
    hd, shape = read_header(path)
    t0 = parse_time(hd)
    exp = float(hd.get("EXPOSURE", hd.get("AEXPTIME", 0.0)))
    mode = str(hd.get("MODE", "?")).strip()
    stem = re.sub(r"(_cor|_cord|_clean)?\.fits(\.gz)?$", "", os.path.basename(path))
    w, wsrc = None, "header"
    if args.wcs_dir:
        cand = glob.glob(os.path.join(args.wcs_dir, stem + "*.wcs")) + glob.glob(os.path.join(args.wcs_dir, stem + "*.fits"))
        if cand:
            from astropy.io import fits
            w, wsrc = header_wcs(fits.getheader(cand[0])), "plate solve"
    if w is None:
        w = header_wcs(hd)
    info = dict(frame=os.path.basename(path), time=t0.isoformat(), exposure=exp, mode=mode, wcs=wsrc if w else None,
                target=str(hd.get("OBJECT", "")).strip(), crossings=[])
    if w is None:
        info["error"] = "no WCS in header and none in --wcs-dir"
        return info
    times = [t0 + timedelta(seconds=exp * f) for f in np.linspace(0, 1, args.samples)]
    obs, osrc = observer_positions(hd, times, t0, exp, obs_sat, orbits)
    info["observer"] = osrc
    if obs is None:
        info["error"] = "no JPOS keywords: pass --observer-tle with NEOSSat's elements (NORAD 39089)"
        return info
    oy, ox = crop_offset(shape)
    ny_c, nx_c = (shape[0] // BLOCK) * BLOCK, (shape[1] // BLOCK) * BLOCK
    sun, v_earth = sun_and_earth_velocity(times[len(times) // 2])
    margin = args.margin
    near = []
    for nid in orbits.tles:
        sat, name, age = orbits.sat(nid, t0)
        if sat is None:
            continue
        r = orbits.gcrs(sat, times)
        rng = np.linalg.norm(r - obs, axis=1)
        if rng.min() < 1.0:                                         # the observer itself (NEOSSat in the file)
            continue
        los = (r - obs) / rng[:, None]                              # skip objects nowhere near the field
        a0, d0 = np.radians(w.wcs.crval[:2])
        sep = np.degrees(np.arccos(np.clip(los @ [np.cos(d0) * np.cos(a0), np.cos(d0) * np.sin(a0), np.sin(d0)], -1, 1)))
        step = np.degrees(np.arccos(np.clip((los[1:] * los[:-1]).sum(1), -1, 1))).max()
        if not sep.min() <= 2 + step:
            continue
        near.append((sat, name, age, nid, r, rng))
    for sat, name, age, nid, r, rng in near:
        if not args.no_light_time:                                  # one light-time iteration
            r = orbits.gcrs(sat, [t - timedelta(seconds=float(d / C_KMS)) for t, d in zip(times, rng)])
        d = r - obs
        u = d / np.linalg.norm(d, axis=1)[:, None]
        if not args.no_aberration:                                 # into the star (catalogue) frame
            v = -v_earth / C_KMS
            u = u + v - (u @ v)[:, None] * u
            u /= np.linalg.norm(u, axis=1)[:, None]
        ra, dec = radec(u)
        x, y = w.world_to_pixel_values(ra, dec)
        x, y = np.asarray(x) - ox, np.asarray(y) - oy
        if not np.all(np.isfinite(x)):
            continue
        inside = (x > -margin) & (x < nx_c + margin) & (y > -margin) & (y < ny_c + margin)
        # also catch a fast crosser whose start and end are both outside: test the chord
        crosses = inside.any() or _chord_hits(x, y, nx_c, ny_c)
        if not crosses:
            continue
        dx = np.diff(x)
        rate = float(np.hypot(dx, np.diff(y)).sum() * SCALE_ARCSEC / max(exp, 1e-6))
        lit = sunlit(r[len(r) // 2], sun)
        cos_phase = float(np.dot(-u[len(u) // 2], (sun - r[len(r) // 2]) / np.linalg.norm(sun - r[len(r) // 2])))
        info["crossings"].append(dict(
            norad=int(nid), name=name, tle_age_days=round(age, 2),
            seg=[float(x[0]), float(y[0]), float(x[-1]), float(y[-1])],
            path=[[round(float(a), 2), round(float(b), 2)] for a, b in zip(x, y)],
            length_px=float(np.hypot(x[-1] - x[0], y[-1] - y[0])), rate_arcsec_s=rate,
            range_km=float(rng[len(rng) // 2]), sunlit=lit, phase_deg=float(np.degrees(np.arccos(np.clip(-cos_phase, -1, 1)))),
            target=(norad_from_object(hd) == nid)))
    return info


def _chord_hits(x, y, nx, ny):
    for i in range(len(x) - 1):
        for t in np.linspace(0, 1, 50):
            xx, yy = x[i] + t * (x[i + 1] - x[i]), y[i] + t * (y[i + 1] - y[i])
            if 0 <= xx < nx and 0 <= yy < ny:
                return True
    return False


# ---------------------------------------------------------------------- scoring
def seg_match(cd, seg, tol, tol_along, off=(0.0, 0.0)):
    """Perpendicular / along offsets of candidate cd from segment seg (shifted by off); None if outside."""
    x1, y1, x2, y2 = seg[0] + off[0], seg[1] + off[1], seg[2] + off[0], seg[3] + off[1]
    d = np.array([x2 - x1, y2 - y1])
    L = max(np.linalg.norm(d), 1e-6)
    u = d / L
    rel = np.array([cd["x"] - x1, cd["y"] - y1])
    along, perp = rel @ u, rel @ np.array([-u[1], u[0]])
    if abs(perp) <= tol and -tol_along <= along <= L + tol_along:
        return float(perp), float(along)
    return None


def refine_offset(scored, search, tol=4.0, tol_along=30.0, step=1.0, min_len=12.0):
    """Constant pixel offset that puts the most sunlit crossings on a long candidate; among those, the one with
    the smallest summed distance across the tracks (then the smallest shift).  One crossing only fixes the
    offset across its track, not along it; crossings at different angles fix both."""
    grid = np.arange(-search, search + 1e-9, step)
    best, best_key = (0.0, 0.0), None
    for dx in grid:
        for dy in grid:
            n, cost = 0, 0.0
            for f in scored:
                for cr in f["crossings"]:
                    if not cr["sunlit"]:
                        continue
                    m = [seg_match(cd, cr["seg"], tol, tol_along, (dx, dy)) for cd in f["_cands"] if cd["length"] >= min_len]
                    m = [abs(v[0]) for v in m if v is not None]
                    if m:
                        n += 1
                        cost += min(m)
            key = (-n, round(cost, 1), np.hypot(dx, dy))
            if best_key is None or key < best_key:
                best, best_key = (float(dx), float(dy)), key
    return best, -best_key[0]


def score(preds, args):
    import frontend_v4
    frontend_v4.use(args.front_end)
    import terranova_real as tr
    import terranova_reality_checks as rc
    sess = None
    if args.onnx:
        import onnxruntime as ort
        sess = ort.InferenceSession(args.onnx, providers=["CPUExecutionProvider"])
    by_name = {p["frame"]: p for p in preds}
    files = tr.find_files(args.dir, args.product)
    frames = [tr.load_frame(f) for f in files]
    for f in frames:
        f.setdefault("bad", np.zeros(f["img"].shape, bool))
    seqs = tr.sequences(frames, args.max_gap)
    scored, skipped = [], []
    for seq in seqs:
        mode = seq[0].get("mode", "?")
        if "FINE_POINT" not in mode.upper() and not args.any_mode:
            skipped += [(f["name"], mode) for f in seq]
            continue
        if len(seq) < 2:
            continue
        imgs = np.stack([f["img"] for f in seq])
        for i, f in enumerate(seq):
            f["dark"] = (np.median(np.delete(imgs, i, axis=0), axis=0) if len(seq) >= 4 else
                         np.median(imgs, axis=0) if len(seq) >= 3 else np.zeros(imgs.shape[1:])).astype(np.float32)
        ny, nx = seq[0]["img"].shape
        border = np.zeros((ny, nx), bool)
        b = args.border
        border[:b] = border[-b:] = True
        border[:, :b] = border[:, -b:] = True
        for k in range(1, len(seq)):
            a, c = seq[k - 1], seq[k]
            pred = by_name.get(c["name"])
            if pred is None or "error" in pred:
                continue
            cal_prev = rc.calibrate_frame(a["img"], a["dark"], BLOCK)
            cal_cur = rc.calibrate_frame(c["img"], c["dark"], BLOCK)
            diff = (cal_cur - cal_prev).astype(np.float32)
            sigma = float(rc.noise_sigma(diff))
            cands = rc.line_candidates(diff, sigma, max_cands=args.max_cands)
            mask = border | a["bad"] | c["bad"]
            cands = [cd for cd in cands if not mask[int(np.clip(round(cd["y"]), 0, ny - 1)), int(np.clip(round(cd["x"]), 0, nx - 1))]]
            cuts = rc.make_cutouts(cal_cur, cal_prev, diff, sigma, cands) if cands else np.zeros((0, 3, 64, 64), np.float32)
            p = sess.run(None, {sess.get_inputs()[0].name: cuts})[0][:, 1] if (sess is not None and len(cuts)) \
                else np.full(len(cands), np.nan)
            for cd, pv in zip(cands, p):
                cd["p"] = float(pv)
            scored.append(dict(frame=c["name"], prev=a["name"], crossings=pred["crossings"], _cands=cands, _cuts=cuts,
                               sigma=sigma))
    off, n_off = (0.0, 0.0), None
    if args.refine and scored:
        off, n_off = refine_offset(scored, args.refine_search, tol_along=args.tol_along)
        print(f"  --refine: WCS offset {off[0]:+.0f}, {off[1]:+.0f} px lines up {n_off} crossing(s) with long candidates "
              f"(position errors below are then residuals of a fit: quote errors from a plate-solved --wcs-dir)")
    rows, xs, ys, groups = [], [], [], []
    for f in scored:
        on_any = np.zeros(len(f["_cands"]), bool)
        excl = np.zeros(len(f["_cands"]), bool)
        for cr in f["crossings"]:
            hits = [(i, seg_match(cd, cr["seg"], args.tol, args.tol_along, off)) for i, cd in enumerate(f["_cands"])]
            hits = [(i, m) for i, m in hits if m is not None]
            idx = [i for i, _ in hits]
            if cr["sunlit"]:
                on_any[idx] = True
            else:
                excl[idx] = True                                   # in shadow: neither positive nor negative
            pv = [f["_cands"][i]["p"] for i in idx if np.isfinite(f["_cands"][i]["p"])]
            perps = [m[0] for _, m in hits]
            rows.append(dict(frame=f["frame"], norad=cr["norad"], name=cr["name"], target=cr["target"],
                             sunlit=cr["sunlit"], range_km=cr["range_km"], rate_arcsec_s=cr["rate_arcsec_s"],
                             length_px=cr["length_px"], candidates_on_track=len(idx), found=bool(idx),
                             best_p=max(pv) if pv else None,
                             passes=bool(pv and max(pv) >= args.p),
                             perp_offset_px=float(np.median(perps)) if perps else None,
                             perp_offset_arcsec=float(np.median(np.abs(perps)) * SCALE_ARCSEC) if perps else None))
        keep = ~excl
        if keep.any():
            xs.append(f["_cuts"][keep].astype(np.float16))
            ys.append(on_any[keep].astype(np.int64))
            groups += [f["frame"]] * int(keep.sum())
    os.makedirs(args.out, exist_ok=True)
    if xs:
        np.savez_compressed(os.path.join(args.out, "labelled_cutouts.npz"), x=np.concatenate(xs), y=np.concatenate(ys),
                            snr=np.zeros(sum(len(v) for v in ys), np.float32), frame=np.array(groups))
    lit = [r for r in rows if r["sunlit"]]
    summ = dict(frames_scored=len(scored), frames_skipped_mode=len(skipped), crossings=len(rows),
                sunlit_crossings=len(lit), found_candidate_stage=sum(r["found"] for r in lit),
                passing_p=sum(r["passes"] for r in lit) if args.onnx else None, p=args.p,
                wcs_offset_px=off, crossings_aligned_by_offset=n_off,
                median_position_error_arcsec=float(np.median([r["perp_offset_arcsec"] for r in lit if r["perp_offset_arcsec"] is not None]))
                if any(r["perp_offset_arcsec"] is not None for r in lit) else None,
                positives=int(sum(int(v.sum()) for v in ys)), negatives=int(sum(int((v == 0).sum()) for v in ys)))
    with open(os.path.join(args.out, "results.json"), "w") as fh:
        json.dump(dict(summary=summ, crossings=rows, skipped_frames=skipped, args=vars(args)), fh, indent=1, default=str)
    print(f"\n  scored {len(scored)} steady frame(s); {len(skipped)} frame(s) skipped (not FINE_POINT)")
    hdr = ("frame", "NORAD", "lit", "range km", '"/s', "len px", "found", "best p", "off px")
    print("  {:<34} {:>6} {:>4} {:>9} {:>7} {:>7} {:>6} {:>7} {:>7}".format(*hdr))
    for r in rows:
        print(f"  {r['frame'][:34]:<34} {r['norad']:>6} {'yes' if r['sunlit'] else 'no':>4} {r['range_km']:9.0f} "
              f"{r['rate_arcsec_s']:7.1f} {r['length_px']:7.0f} {'yes' if r['found'] else '-':>6} "
              f"{r['best_p'] if r['best_p'] is None else round(r['best_p'], 2)!s:>7} "
              f"{'' if r['perp_offset_px'] is None else round(r['perp_offset_px'], 1)!s:>7}")
    print(f"\n  sunlit crossings: {summ['sunlit_crossings']}; found by the front end: {summ['found_candidate_stage']}"
          + (f"; passing p >= {args.p}: {summ['passing_p']}" if args.onnx else "")
          + (f"; median position error {summ['median_position_error_arcsec']:.1f}\"" if summ['median_position_error_arcsec'] is not None else ""))
    print(f"  labelled cut-outs: {summ['positives']} on catalogued tracks, {summ['negatives']} others "
          f"-> {os.path.join(args.out, 'labelled_cutouts.npz')}")
    return summ


# ---------------------------------------------------------------------- Space-Track
def fetch_tle(args, frames_meta):
    import requests
    user, pw = os.environ.get("SPACETRACK_USER"), os.environ.get("SPACETRACK_PASS")
    if not (user and pw):
        raise SystemExit("set SPACETRACK_USER and SPACETRACK_PASS (free account at space-track.org)")
    times = [datetime.fromisoformat(m["time"]) for m in frames_meta]
    lo, hi = (min(times) - timedelta(days=3)).date(), (max(times) + timedelta(days=1)).date()
    ids = sorted({m["norad"] for m in frames_meta if m["norad"]} | set(args.norad or []) | {39089})
    base = "https://www.space-track.org"
    s = requests.Session()
    r = s.post(base + "/ajaxauth/login", data=dict(identity=user, password=pw), timeout=60)
    r.raise_for_status()
    if args.catalog_all:
        q = f"/basicspacedata/query/class/gp_history/EPOCH/{lo}--{hi}/orderby/NORAD_CAT_ID/format/3le"
        print(f"  fetching the WHOLE catalogue's elements for {lo} to {hi} (tens of MB; be patient)")
    else:
        q = (f"/basicspacedata/query/class/gp_history/NORAD_CAT_ID/{','.join(map(str, ids))}"
             f"/EPOCH/{lo}--{hi}/orderby/EPOCH/format/3le")
        print(f"  fetching elements of {len(ids)} object(s) {ids} for {lo} to {hi}")
    r = s.get(base + q, timeout=600)
    r.raise_for_status()
    os.makedirs(os.path.dirname(os.path.abspath(args.fetch_tle)), exist_ok=True)
    with open(args.fetch_tle, "w") as fh:
        fh.write(r.text)
    n = r.text.count("\n1 ")
    print(f"  saved {args.fetch_tle}: {n} element sets.  Space-Track asks for at most ~1 such query per hour.")


# ---------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", required=True, help="folder of NEOSSat FITS for one day")
    ap.add_argument("--product", default="cor", choices=("raw", "cor"))
    ap.add_argument("--tle", nargs="*", default=[], help="TLE / 3LE file(s); several epochs per object are fine")
    ap.add_argument("--fetch-tle", metavar="PATH", help="download elements from Space-Track into PATH and stop")
    ap.add_argument("--norad", type=int, nargs="*", help="extra NORAD ids to fetch (targets are read from OBJECT)")
    ap.add_argument("--catalog-all", action="store_true", help="with --fetch-tle: every object (finds incidental crossers)")
    ap.add_argument("--observer-tle", help="NEOSSat elements, used only if the headers have no JPOS keywords")
    ap.add_argument("--wcs-dir", help="astrometry.net solutions named <frame stem>.wcs (better than the header WCS)")
    ap.add_argument("--max-tle-age", type=float, default=5.0, help="days; older element sets are not used")
    ap.add_argument("--samples", type=int, default=9, help="points along each predicted streak")
    ap.add_argument("--margin", type=float, default=50.0, help="px outside the frame still reported")
    ap.add_argument("--no-light-time", action="store_true")
    ap.add_argument("--no-aberration", action="store_true")
    ap.add_argument("--score", action="store_true", help="run the pipeline and match candidates to predictions")
    ap.add_argument("--front-end", default="v5", choices=("v3", "v4", "v5"))
    ap.add_argument("--onnx", help="classifier for --score")
    ap.add_argument("--p", type=float, default=0.35, help="operating point to report")
    ap.add_argument("--max-cands", type=int, default=64)
    ap.add_argument("--border", type=int, default=8)
    ap.add_argument("--max-gap", type=float, default=600.0)
    ap.add_argument("--any-mode", action="store_true", help="also score frames that are not FINE_POINT")
    ap.add_argument("--tol", type=float, default=8.0, help="px across a predicted track that still matches")
    ap.add_argument("--tol-along", type=float, default=40.0, help="px beyond the predicted ends (timing / orbit error)")
    ap.add_argument("--refine", action="store_true", help="fit a constant WCS pixel offset to the candidates")
    ap.add_argument("--refine-search", type=float, default=30.0, help="px searched each way by --refine")
    ap.add_argument("--out", default="satlabels")
    args = ap.parse_args()

    files = sorted(f for f in glob.glob(os.path.join(args.dir, "*.fits*"))
                   if (args.product == "raw") != bool(re.search(r"_cor\.fits", f)) and not re.search(r"_cord\.fits", f))
    if not files:
        raise SystemExit(f"no {args.product} FITS in {args.dir}")
    if args.fetch_tle:
        meta = []
        for f in files:
            hd, _ = read_header(f)
            meta.append(dict(time=parse_time(hd).isoformat(), norad=norad_from_object(hd)))
        fetch_tle(args, meta)
        return
    if not args.tle:
        raise SystemExit("need --tle (or --fetch-tle first)")
    tles = read_tles(args.tle)
    print(f"{len(files)} frames in {args.dir}; {sum(len(v) for v in tles.values())} element sets for {len(tles)} object(s)")
    orbits = Orbits(tles, args.max_tle_age)
    obs_sat = None
    if args.observer_tle:
        ot = read_tles([args.observer_tle])
        nid = 39089 if 39089 in ot else next(iter(ot))
        tmp = Orbits(ot, 30)
        obs_sat = tmp.sat(nid, parse_time(read_header(files[0])[0]))[0]
    preds = [predict_frame(f, args, orbits, obs_sat) for f in files]
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "predictions.json"), "w") as fh:
        json.dump(preds, fh, indent=1)
    modes = defaultdict(int)
    for p in preds:
        modes[p["mode"]] += 1
    n_cross = sum(len(p["crossings"]) for p in preds)
    errs = sorted({p["error"] for p in preds if "error" in p})
    print(f"  modes: {dict(modes)}; predicted crossings: {n_cross} "
          f"({sum(c['sunlit'] for p in preds for c in p['crossings'])} sunlit) in "
          f"{sum(bool(p['crossings']) for p in preds)} frame(s)")
    for e in errs:
        print(f"  WARNING: {e}")
    for p in preds:
        for c in p["crossings"]:
            print(f"    {p['frame'][:34]:<34} {c['norad']:>6} {c['name'][:18]:<18} {c['length_px']:6.0f} px "
                  f"{c['rate_arcsec_s']:6.1f}\"/s {c['range_km']:8.0f} km {'sunlit' if c['sunlit'] else 'SHADOW'}"
                  + ("  (target)" if c["target"] else ""))
    print(f"  saved {os.path.join(args.out, 'predictions.json')}")
    if args.score:
        score(preds, args)


if __name__ == "__main__":
    main()
