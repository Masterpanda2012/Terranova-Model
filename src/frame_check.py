"""
What is the junk in the bad frames: radiation hits, stray light, or flickering detector pixels?
Reads only; trains nothing; test days are refused.  Needs diagnose_days.py and lodo/matched_<day>.json.

    python frame_check.py --data ../real_data/neossat

For every steady frame pair: background, noise, new bright pixels (> 10 sigma, brighter than in the frame before),
their shapes, how clustered they are, how many flicker repeatedly at the same place, false tracks that end there,
and where NEOSSat was (SAA = rough box around the South Atlantic Anomaly).
Also: recall per brightness on each held-out day, and frame_check.png (three frames of the worst day).
"""
import argparse
import glob
import json
import os
from datetime import datetime

import numpy as np
from astropy.io import fits
from scipy import ndimage as nd

import diagnose_days as dd


def ground(path, t):
    """Latitude and longitude under NEOSSat, from the JPOS mid-exposure position."""
    with fits.open(path) as h:
        hd = next(x for x in h if x.data is not None).header
    try:
        r = np.array([float(hd[f"JPOS2_{a}"]) for a in (1, 2, 3)])
    except (KeyError, ValueError, TypeError):
        return None
    if not np.isfinite(r).all() or np.linalg.norm(r) == 0:
        return None
    d = (t - datetime(2000, 1, 1, 12)).total_seconds() / 86400
    lon = np.degrees(np.arctan2(r[1], r[0])) - (280.46062 + 360.98564737 * d)
    return np.degrees(np.arcsin(r[2] / np.linalg.norm(r))), (lon + 180) % 360 - 180


def in_saa(g):
    return g is not None and -50 < g[0] < 0 and -90 < g[1] < 40


def table(seq, paths):
    """One row per frame pair, plus the bright-pixel masks."""
    rows, masks = [], []
    for k in range(1, len(seq)):
        q = seq[k]["a"] - seq[k - 1]["a"]
        ny, nx = q.shape[0] // 40, q.shape[1] // 40                      # block-median background, as the pipeline does
        q = q[:ny * 40, :nx * 40]
        q = q - np.median(q.reshape(ny, 40, nx, 40), axis=(1, 3)).repeat(40, 0).repeat(40, 1)
        s = 1.4826 * np.median(np.abs(q)) + 1e-6
        m = q > 10 * s
        masks.append(m)
        lab, n = nd.label(m, np.ones((3, 3)))
        size = np.bincount(lab.ravel())[1:] if n else np.array([0])
        t = 100
        h, w = m.shape[0] // t * t, m.shape[1] // t * t
        tile = np.sort(m[:h, :w].reshape(h // t, t, w // t, t).sum((1, 3)).ravel())[::-1]
        rows.append(dict(f=seq[k], bg=float(np.median(seq[k]["a"])), noise=float(s), px=int(m.sum()), n=int(n),
                         one=float((size <= 2).mean()), big=float(size[size > 30].sum() / max(m.sum(), 1)),
                         clump=float(tile[:max(1, len(tile) // 10)].sum() / max(tile.sum(), 1)),
                         g=ground(paths[seq[k]["name"]], seq[k]["t"])))
    C = np.sum(masks, 0)
    for r, m in zip(rows, masks):
        r["rep"] = float((C[m] >= 3).mean()) if m.any() else 0.0
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--detail", default="2026265,2026", help="days listed frame by frame")
    args = ap.parse_args()
    days = sorted(os.path.basename(f)[8:-5] for f in glob.glob("lodo/matched_*.json"))
    if not days or any(t in d for d in days for t in dd.TEST_DAYS):
        raise SystemExit(f"no lodo/matched_*.json, or a test day among them: {days}")

    print("=== 1. Recall on each held-out day at the matched threshold (candidate stage -> after classifier) ===")
    print(f"  {'day':<9}" + "".join(f"{'SNR ' + b:>18}" for b in ("5-7", "7-10", "10-20", "20-up")))
    for d in days:
        with open(f"lodo/matched_{d}.json") as fh:
            st = list(json.load(fh)["injection"]["stages"].values())
        cell = lambda b: f"{st[0][b]['recall']:.2f} -> {st[-1][b]['recall']:.2f}" if b in st[0] else "-"
        print(f"  {d:<9}" + "".join(f"{cell(b):>18}" for b in ("5-7", "7-10", "10-20", "20-up")))

    allr, imgs = {}, {}
    for d in days:
        paths = {os.path.basename(p): p for p in glob.glob(os.path.join(args.data, d, "*_cor.fits*"))}
        rows = []
        for i, s in enumerate(dd.sequences([dd.load(p) for p in sorted(paths.values())])):
            if "ACQUIRE" in s[0]["mode"] or np.mean([f["vel"] for f in s]) > 20 or len(s) < 2:
                continue
            for k, r in enumerate(table(s, paths), 1):
                r["seq"], r["k"] = i, k
                rows.append(r)
            if d == args.detail.split(",")[0] and d not in imgs:
                imgs[d] = s
        # tracks are numbered per sequence, and alerts of all sequences are pooled: only use them for one-sequence days
        with open(f"lodo/matched_{d}.json") as fh:
            al = json.load(fh)["false_alarms"]["per_day"][0]["alerts"].get("p>=0/3fr", [])
        if len({r["seq"] for r in rows}) == 1:
            for r in rows:
                r["tr"] = sum(a["k"] == r["k"] for a in al)
        for r in rows:
            r["f"] = {k: v for k, v in r["f"].items() if k != "a"}
        allr[d] = rows

    med = lambda R, k: np.median([r[k] for r in R])
    print("\n=== 2. All days (median per frame pair) ===")
    print(f"  {'day':<9}{'pairs':>6}{'backgr.':>9}{'noise':>7}{'bright px':>11}{'groups':>8}{'1-2 px':>8}{'in big':>8}"
          f"{'clumped':>9}{'repeat':>8}{'in SAA':>8}")
    for d, R in allr.items():
        print(f"  {d:<9}{len(R):>6}{med(R, 'bg'):>9.0f}{med(R, 'noise'):>7.0f}{med(R, 'px'):>11.0f}{med(R, 'n'):>8.0f}"
              f"{med(R, 'one'):>8.0%}{med(R, 'big'):>8.0%}{med(R, 'clump'):>9.0%}{med(R, 'rep'):>8.0%}"
              + (f"{np.mean([in_saa(r['g']) for r in R]):>8.0%}" if any(r["g"] for r in R) else f"{'n/a':>8}"))
    print("  groups = separate bright spots; 1-2 px = share of spots that small; in big = share of bright pixels in blobs")
    print("  over 30 px; clumped = share in the busiest tenth of the frame (even spread: 10-20%); repeat = same pixel")
    print("  bright in 3 or more pairs.")

    for d in args.detail.split(","):
        if d not in allr:
            continue
        print(f"\n=== 3. {d}, frame by frame ===")
        print(f"  {'seq/k':<7}{'UTC':<10}{'backgr.':>8}{'noise':>7}{'bright px':>11}{'groups':>8}{'1-2 px':>8}{'clumped':>9}{'repeat':>8}"
              f"{'tracks':>8}   lat, lon")
        for r in allr[d]:
            print(f"  {r['seq']}/{r['k']:<5}{r['f']['t']:%H:%M:%S}  {r['bg']:>8.0f}{r['noise']:>7.0f}{r['px']:>11}{r['n']:>8}{r['one']:>8.0%}"
                  f"{r['clump']:>9.0%}{r['rep']:>8.0%}{r.get('tr', '-')!s:>8}   "
                  + (f"{r['g'][0]:+.0f}, {r['g'][1]:+.0f}{'  SAA' if in_saa(r['g']) else ''}" if r["g"] else "no position"))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("\n(matplotlib missing: no picture)")
        return
    for d, s in imgs.items():
        R = [r for r in allr[d] if r["seq"] == allr[d][0]["seq"]]
        o = np.argsort([r["px"] for r in R])
        fig, ax = plt.subplots(1, 3, figsize=(18, 6.6))
        for a, j, lab in zip(ax, (o[0], o[len(o) // 2], o[-1]), ("quietest", "typical", "worst")):
            r = R[j]
            q = s[r["k"]]["a"] - s[r["k"] - 1]["a"]
            a.imshow(nd.maximum_filter(q - np.median(q), 2), cmap="gray", vmin=-3 * r["noise"], vmax=12 * r["noise"], origin="lower")
            a.set_title(f"{d} {lab}: k={r['k']}, {r['px']} bright px")
            a.axis("off")
        fig.tight_layout()
        fig.savefig("frame_check.png", dpi=90)
        print("\nsaved frame_check.png")


if __name__ == "__main__":
    main()
