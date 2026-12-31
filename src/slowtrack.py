"""
A deeper look for the slow catalogued objects that cross several frames in a row (rocket bodies near GEO).

    python slowtrack.py --day 2026040 --tle tle/2026040_all.tle

Written AFTER satcheck.py found nothing on 2026040, so it is EXPLORATORY: report it as a follow-up, never as the
original test.  satcheck.py allowed ~5 px (3 km) of orbit error at 40,000 km, which may be too little.

  1. Is the telescope where its header says?  Header position against NEOSSat's own orbit elements.  1 s of clock error
     moves a predicted track by several px.
  2. How faint could we have seen?  Gaia stars give the camera's zero point; from that, the faintest object that a
     5 sigma streak needs on each predicted track, and the size of a dull sphere that bright.
  3. Stacked search.  The frames an object crosses are lined up along its predicted motion and added.  The object may
     be off by up to --search px, but by the SAME amount in every frame.  Chance control: the same search on frames
     that do not contain the object, played forwards and backwards.
Results: satlabels/DAY/slowtrack.json and slow_*.png.  Test days are refused.
"""
import argparse
import json
import os
from datetime import timedelta

import numpy as np

import satcheck as sc

CAP = 6.0            # one frame cannot add more than this many sigma: one bright artefact is not a track
MARGIN = 1.5         # SEEN needs a stack this many sigma above the best control search
MIN_FRAMES = 1.5     # frames' worth of streak that must be inside the field (OPTUS on 2026040: 1.95)


def observer_check(files, tle):
    """Header position minus the position from NEOSSat's own elements: (seconds along the orbit, km across it)."""
    import neossat_satlabel as nl
    small = tle + ".39089"
    with open(tle) as fh, open(small, "w") as out:
        for ln in fh:
            if ln.startswith(("1 39089", "2 39089")):
                out.write(ln)
    sets = nl.read_tles([small])
    os.remove(small)
    if 39089 not in sets:
        return None
    orb, res = nl.Orbits(sets, 5.0), []
    for f in files:
        hd, _ = nl.read_header(f)
        p, t0, e = nl.jpos(hd), nl.parse_time(hd), float(hd["EXPOSURE"])
        s = orb.sat(39089, t0)[0]
        if p is None or s is None:
            continue
        for j, frac in enumerate((0.0, 0.5, 1.0)):
            t = t0 + timedelta(seconds=e * frac)
            a = orb.gcrs(s, [t - timedelta(seconds=0.5), t, t + timedelta(seconds=0.5)])
            v = a[2] - a[0]
            d = p[j] - a[1]
            u = v / np.linalg.norm(v)
            res.append((float(d @ u / np.linalg.norm(v)), float(np.linalg.norm(d - (d @ u) * u))))
    return np.array(res) if res else None


def response(z, ok, L, th):
    """Matched filter for a streak of length L and direction th, in sigma, for streak centres up to L/2 outside the
    frame; and the share of the streak that is inside.  Both padded by the returned number of px."""
    from scipy.signal import fftconvolve
    h = int(L / 2 + 3)
    gy, gx = np.mgrid[-h:h + 1, -h:h + 1]
    c, s = np.cos(th), np.sin(th)
    k = ((np.abs(gx * c + gy * s) <= L / 2) & (np.abs(-gx * s + gy * c) <= 1.5)).astype(np.float32)[::-1, ::-1]
    cover = fftconvolve(ok.astype(np.float32), k, mode="full")
    r = fftconvolve(np.where(ok, z, 0), k, mode="full") / np.sqrt(np.maximum(cover, 1))
    share = np.clip(cover / k.sum(), 0, 1)
    v = r[share >= 0.6][::7]
    med = np.median(v)
    r = (r - med) / max(1.4826 * np.median(np.abs(v - med)), 1e-9)
    return np.where(share >= 0.25, r, 0).astype(np.float32), np.where(share >= 0.25, share, 0).astype(np.float32), h


def stack(maps, centres, search):
    """Weighted sum over frames for every common offset.  Returns (S with the cap, per-frame values, S without it)."""
    g = np.arange(-search, search + 1)
    num, den, raw, each = 0, 0, 0, []
    for (r, share, h), c in zip(maps, centres):
        x, y = np.round(c[0] + g + h).astype(int), np.round(c[1] + g + h).astype(int)
        X, Y = np.meshgrid(x, y)
        inside = (X >= 0) & (X < r.shape[1]) & (Y >= 0) & (Y < r.shape[0])
        X, Y = np.clip(X, 0, r.shape[1] - 1), np.clip(Y, 0, r.shape[0] - 1)
        w = np.where(inside, share[Y, X], 0)
        v = np.where(inside, r[Y, X], 0)
        num, den, raw = num + np.sqrt(w) * np.minimum(v, CAP), den + w, raw + np.sqrt(w) * v
        each.append((v, w))
    q = np.sqrt(np.maximum(den, 1e-6))
    return np.where(den >= MIN_FRAMES, num / q, -np.inf), each, raw / q


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--day", required=True)
    ap.add_argument("--tle", required=True)
    ap.add_argument("--data", default="../real_data/neossat")
    ap.add_argument("--labels", default="satlabels")
    ap.add_argument("--search", type=int, default=150, help="px of common offset searched each way")
    args = ap.parse_args()
    if any(t in args.day for t in sc.TEST_DAYS):
        raise SystemExit("test day refused: the test days are for the single final run")
    folder = os.path.join(args.labels, args.day)
    with open(os.path.join(folder, "predictions.json")) as fh:
        preds = json.load(fh)
    import neossat_satlabel as nl
    import real_eval as ev
    import terranova_reality_checks as rc
    from astropy.wcs.utils import proj_plane_pixel_scales
    frames, _, _ = sc.prepare(args.day, args.data)
    idx = {f["name"]: i for i, f in enumerate(frames)}
    noise = {}
    for s in ev.load_days([os.path.join(args.data, args.day)], "cor", 600.0)[0]["seqs"]:
        if len(s) < 2:
            continue
        ev.set_darks(s, "loo")
        cal = [rc.calibrate_frame(f["img"], f["dark"], 40) for f in s]
        for k in range(1, len(s)):
            noise[s[k]["name"]] = float(rc.noise_sigma(cal[k] - cal[k - 1]))
    out = dict(day=args.day, exploratory=True, search_px=args.search)

    print("\n=== 1. Is the telescope where its header says? ===")
    ob = observer_check([f["path"] for f in frames], args.tle)
    if ob is None:
        print("  could not check (no NEOSSat elements in the file, or no position in the headers)")
    else:
        t, km = np.median(ob[:, 0]), np.median(ob[:, 1])
        out["observer"] = dict(seconds_along=float(t), km_across=float(km))
        print(f"  header minus orbit: {t:+.2f} s along the orbit, {km:.1f} km across it (spread {np.ptp(ob[:, 0]):.2f} s over {len(ob)} positions)")
        print("  " + ("agrees: a clock error does not explain the missing objects" if abs(t) < 0.5 and km < 5 else
                      "DISAGREES: the predicted tracks may be in the wrong place"))

    print("\n=== 2. How faint could we have seen? ===")
    print(f"  {'frame':<26}{'NORAD':>7} {'name':<18}{'range km':>9}{'phase':>7}{'faintest G (5 sigma)':>22}{'smallest visible sphere':>25}")
    offs, zps, rows = {}, [], []
    for p in preds:
        i = idx.get(p["frame"])
        if i is None or not p["crossings"]:
            continue
        fr = frames[i]
        hd, shape = nl.read_header(fr["path"])
        w = nl.header_wcs(hd)
        oy, ox = nl.crop_offset(shape)
        ny, nx = fr["z"].shape
        scale = float(np.mean(proj_plane_pixel_scales(w)) * 3600)
        ra, dec = (float(v) for v in w.pixel_to_world_values(ox + nx / 2, oy + ny / 2))
        cat = sc.gaia(ra, dec, (np.hypot(nx, ny) / 2 + 300) * scale / 3600, folder)
        o = None
        if cat is not None:
            x, y = w.world_to_pixel_values(cat[:, 0], cat[:, 1])
            q = np.stack([np.asarray(x) - ox, np.asarray(y) - oy], 1)
            m = (q > -100).all(1) & (q[:, 0] < nx + 100) & (q[:, 1] < ny + 100)
            o = sc.star_offset(sc.find_stars(fr["stars"]), q[m][:150])
        d = np.array([o["dx"], o["dy"]]) if o else np.zeros(2)
        offs[p["frame"]] = d
        exp = float(hd["EXPOSURE"])
        if o:
            z = []
            for (x, y), g in zip(q + d, cat[:, 2]):
                xi, yi = int(round(x)), int(round(y))
                if 11 <= g <= 13.5 and 6 <= xi < nx - 6 and 6 <= yi < ny - 6:
                    f = float(fr["stars"][yi - 3:yi + 4, xi - 3:xi + 4].sum())
                    if f > 0 and fr["stars"][yi - 3:yi + 4, xi - 3:xi + 4].max() < 40000:
                        z.append(g + 2.5 * np.log10(f / exp))
            if len(z) >= 5:
                zps.append(float(np.median(z)))
        if not zps:
            continue
        for cr in p["crossings"]:
            tk = sc.track_in_field(cr["path"], d, nx, ny)
            if tk is None or tk["L"] < 3:
                continue
            full = float(np.hypot(*(np.array(cr["path"][-1]) - np.array(cr["path"][0]))))
            use = min(tk["L"], 120.0)
            rate = 5 * noise[p["frame"]] * np.sqrt(3 * use) * full / use / exp       # e-/s for 5 sigma on `use` px
            g = zps[-1] - 2.5 * np.log10(rate)
            phase = 180.0 - cr["phase_deg"]                                          # the file holds 180 deg - phase
            size = 10 ** ((float(rc.apparent_mag(100.0, cr["range_km"], phase)) - g) / 5)
            rows.append(dict(frame=p["frame"], norad=cr["norad"], name=cr["name"], faintest_g=float(g), phase_deg=phase, sphere_m=float(size)))
            print(f"  {p['frame'].split('_cor')[0]:<26}{cr['norad']:>7} {cr['name'][:17]:<18}{cr['range_km']:>9.0f}{phase:>7.0f}{g:>22.1f}{size:>23.2f} m")
    print("  Sphere: matt grey, reflects 15% of the light.  Real debris can be 1-2 magnitudes brighter or fainter.  V taken as G.")
    out["limits"] = rows

    print(f"\n=== 3. Stacked search, common offset up to {args.search} px ===")
    groups = {}
    for p in preds:
        for cr in p["crossings"]:
            if cr["sunlit"] and p["frame"] in idx:
                groups.setdefault(cr["norad"], []).append((idx[p["frame"]], p["frame"], cr))
    out["objects"] = []
    for nid, g in groups.items():
        if len(g) < 3:
            continue
        g.sort(key=lambda q: q[0])
        ks = [q[0] for q in g]
        path = [np.array(q[2]["path"]) + offs[q[1]] for q in g]
        cen = [(a[0] + a[-1]) / 2 for a in path]
        shp = [(float(np.hypot(*(a[-1] - a[0]))), float(np.arctan2(*(a[-1] - a[0])[::-1]))) for a in path]
        u = np.array([np.cos(shp[0][1]), np.sin(shp[0][1])])
        run = lambda order, c: stack([response(frames[k]["z"], frames[k]["ok"], *s) for k, s in zip(order, shp)], c, args.search)
        S, each, raw = run(ks, cen)
        if not np.isfinite(S).any():
            print(f"  {g[0][2]['name']}: never far enough inside the field")
            continue
        j = np.unravel_index(np.argmax(np.where(S >= 0.95 * S.max(), raw, -np.inf)), S.shape)       # bright: the cap flattens the top
        top, dy, dx = float(S.max()), j[0] - args.search, j[1] - args.search
        ctl = []
        for s in range(-ks[0], len(frames) - ks[-1]):
            order = [k + s for k in ks]
            if set(order) & set(ks):
                continue
            for o2 in (order, order[::-1]):
                ctl.append(float(run(o2, cen)[0].max()))
        ctl = np.array(ctl)
        chance = float((1 + (ctl >= top).sum()) / (1 + len(ctl)))
        km = np.hypot(dx, dy) * 3.0 / 206265 * np.mean([q[2]["range_km"] for q in g])
        name = g[0][2]["name"]
        per = [(float(v[j]), float(w[j])) for v, w in each]
        n_good = sum(v >= 2.5 and w >= 0.25 for v, w in per)
        n_in = sum(w >= 0.25 for _, w in per)
        hint = chance <= sc.CHANCE and n_good >= 2 and n_good >= n_in / 2
        found = hint and top >= ctl.max() + MARGIN
        print(f"\n  {name} (NORAD {nid}), {len(g)} frames")
        print(f"    best stack {top:.1f} sigma at offset {dx:+d}, {dy:+d} px ({km:.0f} km at its distance): "
              f"{dx * u[0] + dy * u[1]:+.0f} px along the track, {-dx * u[1] + dy * u[0]:+.0f} px across it")
        print(f"    chance {chance:.3f}  ({len(ctl)} control searches: median {np.median(ctl):.1f}, highest {ctl.max():.1f})")
        print(f"    at the predicted place, no offset: {S[args.search, args.search]:.1f} sigma" if np.isfinite(S[args.search, args.search]) else "")
        cand = []
        for q, a, (v, w) in zip(g, path, per):
            tk = sc.track_in_field(a, np.array([dx, dy]), *frames[q[0]]["z"].shape[::-1])
            hit = [c for c in frames[q[0]]["cands"] if tk is not None and sc.on_track(c, tk, 6.0)]
            bp = max((c["p"] for c in hit), default=None)
            cand.append(bp)
            print(f"      {q[1].split('_cor')[0]}  streak inside {w:4.0%}   {v:5.1f} sigma   pipeline: " +
                  ("-" if w < 0.25 else "no candidate" if bp is None else f"best p {bp:.2f}{' PASSES' if bp >= sc.P_CUT else ''}"))
        print("    -> " + ("SEEN: light in several frames at one common offset" if found else
                          "HINT only: beats the controls, but by too little to claim" if hint else "not seen, even when the frames are added together"))
        out["objects"].append(dict(norad=nid, name=name, stack_sigma=top, offset_px=[int(dx), int(dy)], offset_km=float(km), chance=chance,
                                   control_max=float(ctl.max()), per_frame=per, best_p=cand, seen=bool(found), hint=bool(hint)))
        picture(frames, ks, cen, (dx, dy), S, args.search, f"{name}: {top:.1f} sigma, chance {chance:.3f}", os.path.join(folder, f"slow_{nid}.png"))
    with open(os.path.join(folder, "slowtrack.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    print(f"\n  saved {folder}/slowtrack.json and slow_*.png")


def picture(frames, ks, cen, off, S, search, title, path):
    """Left: the frames shifted along the predicted motion and averaged.  Right: the search map."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    h = search
    tot, n = np.zeros((2 * h, 2 * h)), np.zeros((2 * h, 2 * h))
    for k, c in zip(ks, cen):
        z, ok = frames[k]["z"], frames[k]["ok"]
        y, x = np.mgrid[-h:h, -h:h]
        x, y = x + int(round(c[0])), y + int(round(c[1]))
        m = (x >= 0) & (y >= 0) & (x < z.shape[1]) & (y < z.shape[0])
        m[m] = ok[y[m], x[m]]
        tot[m] += z[y[m], x[m]]
        n[m] += 1
    a = np.where(n > 0, tot / np.sqrt(np.maximum(n, 1)), 0).reshape(h, 2, h, 2).mean((1, 3))
    fig, ax = plt.subplots(1, 2, figsize=(13, 6.8))
    ax[0].imshow(a, cmap="gray", vmin=-1, vmax=2, origin="lower", extent=(-h, h, -h, h))
    ax[0].set_title("frames lined up on the prediction and added")
    im = ax[1].imshow(np.where(np.isfinite(S), S, np.nan), cmap="viridis", vmin=0, origin="lower", extent=(-h, h, -h, h))
    ax[1].set_title("search map: sigma at each offset")
    fig.colorbar(im, ax=ax[1], shrink=0.8)
    for q in ax:
        q.plot(0, 0, "+", color="cyan", ms=12, label="predicted")
        q.plot(*off, "o", mfc="none", color="orange", ms=16, label="best")
        q.set_xlabel("offset, px")
        q.legend(loc="upper right", fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    main()
