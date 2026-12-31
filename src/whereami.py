"""
Where was NEOSSat really?  Header position against its tracked orbit, then new predictions from the better one.

    python whereami.py --day 2026040 --tle tle/2026040_all.tle

slowtrack.py found the header position ~95 km away from NEOSSat's own catalogue orbit (NORAD 39089).  The predicted
tracks were made from the header position, so they may be in the wrong place.  This script prints, frame by frame:
  header - orbit   in km along the motion, across it, and up
  own motion       does the header position move the way its own velocity says from one frame to the next?
  sets agree       do NEOSSat's separate element sets within 2 days of the frames agree with each other?
RULE, fixed before looking: the orbit is used if its element sets agree within 5 km and the header is more than 20 km
off.  Whether any object is found plays no part.  New predictions go to satlabels_tle/DAY; the old ones are kept.
Test days are refused.
"""
import argparse
import glob
import json
import os
import re
import shutil
from datetime import timedelta
from types import SimpleNamespace

import numpy as np

import neossat_satlabel as nl

TEST_DAYS = ("2026021", "2026067", "2026248")
MU = 398600.4418


def axes(r, v):
    a = v / np.linalg.norm(v)
    c = np.cross(r, v)
    c /= np.linalg.norm(c)
    return np.stack([a, c, np.cross(a, c)])


def coast(r, v, dt):
    """Two-body motion plus Earth's oblateness (J2) for dt seconds (RK4)."""
    def acc(r):
        d = np.linalg.norm(r)
        k = 1.5 * 1.08263e-3 * MU * 6378.137 ** 2 / d ** 5
        s = 5 * r[2] ** 2 / d ** 2
        return -MU * r / d ** 3 + k * np.array([r[0] * (s - 1), r[1] * (s - 1), r[2] * (s - 3)])
    n = max(1, int(abs(dt) / 5))
    h = dt / n
    for _ in range(n):
        k1, l1 = v, acc(r)
        k2, l2 = v + h / 2 * l1, acc(r + h / 2 * k1)
        k3, l3 = v + h / 2 * l2, acc(r + h / 2 * k2)
        k4, l4 = v + h * l3, acc(r + h * k3)
        r, v = r + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4), v + h / 6 * (l1 + 2 * l2 + 2 * l3 + l4)
    return r


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--day", required=True)
    ap.add_argument("--tle", required=True)
    ap.add_argument("--data", default="../real_data/neossat")
    ap.add_argument("--old", default="satlabels")
    ap.add_argument("--out", default="satlabels_tle")
    args = ap.parse_args()
    if any(t in args.day for t in TEST_DAYS):
        raise SystemExit("test day refused: the test days are for the single final run")
    files = sorted(f for f in glob.glob(os.path.join(args.data, args.day, "*_cor.fits*")) if re.search(r"_cor\.fits", f))
    print("reading the catalogue (about a minute) ...", flush=True)
    tles = nl.read_tles([args.tle])
    if 39089 not in tles:
        raise SystemExit("NEOSSat (39089) is not in the element file")
    orb = nl.Orbits(tles, 5.0)

    print("\n=== 1. Header position against the tracked orbit ===")
    print(f"  {'frame':<26}{'along km':>10}{'across km':>10}{'up km':>8}{'own motion km':>15}   header's status")
    rows, last = [], None
    for f in files:
        hd, _ = nl.read_header(f)
        if "FINE_POINT" not in str(hd.get("MODE")) or nl.jpos(hd) is None:
            continue
        t = nl.parse_time(hd)
        p = nl.jpos(hd)[0]
        vh = np.array([float(hd.get(f"JVEL1_{a}", np.nan)) for a in (1, 2, 3)])
        s = orb.sat(39089, t)[0]
        a = orb.gcrs(s, [t - timedelta(seconds=0.5), t, t + timedelta(seconds=0.5)])
        d = axes(a[1], a[2] - a[0]) @ (p - a[1])
        own = np.nan
        if last is not None and np.isfinite(last[2]).all() and (t - last[0]).total_seconds() < 600:
            own = float(np.linalg.norm(coast(last[1], last[2], (t - last[0]).total_seconds()) - p))
        rows.append((*d, own))
        last = (t, p, vh)
        if len(rows) % 4 == 1:
            print(f"  {os.path.basename(f).split('_cor')[0]:<26}{d[0]:>10.1f}{d[1]:>10.1f}{d[2]:>8.1f}{own:>15.2f}   {str(hd.get('M2', '?')).strip()}")
    R = np.array(rows)
    if not len(R):
        raise SystemExit("no steady frames with a position in the header")
    off = float(np.median(np.linalg.norm(R[:, :3], axis=1)))
    t = nl.parse_time(nl.read_header(files[len(files) // 2])[0])
    print(f"  header is {off:.0f} km from the orbit (median of {len(R)} frames)")

    print("\n=== 2. Do NEOSSat's own element sets agree with each other? ===")
    from skyfield.api import EarthSatellite
    pos, seen = [], set()
    for ep, name, l1, l2 in sorted(tles[39089], key=lambda q: q[0]):
        if ep in seen or abs((ep - t).total_seconds()) > 2 * 86400:
            continue
        seen.add(ep)
        pos.append(orb.gcrs(EarthSatellite(l1, l2, name, orb.ts), [t])[0])
        print(f"  epoch {ep:%b %d %H:%M}   {np.linalg.norm(pos[-1] - orb.gcrs(orb.sat(39089, t)[0], [t])[0]):7.2f} km from the set used")
    spread = max(float(np.linalg.norm(p - orb.gcrs(orb.sat(39089, t)[0], [t])[0])) for p in pos)
    print(f"  {len(pos)} sets, at most {spread:.1f} km apart at the time of the frames")

    print("\n=== 3. Which catalogued object is closest to the header's position? ===")
    hp = nl.jpos(nl.read_header(files[len(files) // 2])[0])[0]
    near = []
    for nid in tles:
        s, name, _ = orb.sat(nid, t)
        if s is not None:
            q = orb.gcrs(s, [t])[0]
            if np.isfinite(q).all():
                near.append((float(np.linalg.norm(q - hp)), nid, name))
    for km, nid, name in sorted(near)[:3]:
        print(f"  {km:8.1f} km   {nid:>6} {name}")

    use = len(pos) >= 2 and spread <= 5 and off > 20
    print(f"\n=== 4. Decision by the rule ===\n  " + (
        "use the tracked orbit: its sets agree and the header is far off" if use else
        "keep the header: " + ("the two agree well enough" if off <= 20 else "the element sets do not agree with each other, or there is only one")))
    if not use:
        return
    out = os.path.join(args.out, args.day)
    os.makedirs(out, exist_ok=True)
    for g in glob.glob(os.path.join(args.old, args.day, "gaia_*.json")):
        shutil.copy(g, out)
    nl.jpos = lambda hd: None                                  # predict_frame then takes the observer from the orbit
    a = SimpleNamespace(wcs_dir=None, samples=9, margin=50.0, no_light_time=False, no_aberration=False)
    print("\n=== 5. New predictions (a few minutes) ===", flush=True)
    preds = []
    for f in files:
        s = orb.sat(39089, nl.parse_time(nl.read_header(f)[0]))[0]
        preds.append(nl.predict_frame(f, a, orb, s))
    bad = {p.get("observer") for p in preds} - {"observer TLE"}
    if bad or any("error" in p for p in preds):
        raise SystemExit(f"prediction failed: {bad} {[p['error'] for p in preds if 'error' in p][:2]}")
    with open(os.path.join(out, "predictions.json"), "w") as fh:
        json.dump(preds, fh, indent=1)
    n = [c for p in preds for c in p["crossings"]]
    print(f"  {len(n)} crossings, {sum(c['sunlit'] for c in n)} sunlit, {len({c['norad'] for c in n})} objects")
    for p in preds:
        for c in p["crossings"]:
            print(f"    {p['frame'].split('_cor')[0]:<26}{c['norad']:>7} {c['name'][:18]:<18}{c['length_px']:>7.0f} px{c['range_km']:>8.0f} km  {'sunlit' if c['sunlit'] else 'SHADOW'}")
    print(f"  saved {out}/predictions.json")


if __name__ == "__main__":
    main()
