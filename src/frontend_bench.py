"""
Compare candidate generators (v3, v4, v5) on synthetic frame pairs built to look like real NEOSSat
difference images: hundreds of cosmic-ray hits (point, short and long thin oblique ones, bright and faint),
noise that changes across the field, star residual dipoles, and injected streaks with PSF sigma 0.6-1.4 px.

    python frontend_bench.py                                   # 40 frame pairs, 300 cosmic rays each (~5 min)
    python frontend_bench.py --frames 80 --cosmic 600 --workers 6
    python frontend_bench.py --front-ends v4,v5 --size 1000

Each frame pair gets the SAME noise, cosmic rays and streaks for every front end, so differences between
rows are the front end, not luck.  Matching is the strict real_eval.py test.  Read:
  * recall per SNR bin (candidate stage, before any classifier), with 95% Wilson intervals
  * false line candidates per frame: line candidates on no injected streak.  The classifier and the tracker
    must reject these; fewer is better, but recall matters more (it is the ceiling for everything after).
This is a synthetic check that the change does what it should.  The decision is made on real validation days
with real_eval.py (classical-only first, then after retraining the classifier on v5 candidates).
"""
import argparse
import json
import multiprocessing as mp
import time

import numpy as np

import terranova_reality_checks as rc

SNR_BINS = [(3, 5), (5, 7), (7, 10), (10, 20), (20, 1e9)]
BIN_NAMES = [f"{lo:g}-up" if hi > 1e8 else f"{lo:g}-{hi:g}" for lo, hi in SNR_BINS]


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def matches(cd, seg, perp_tol=4.0, ang_tol=np.radians(15.0)):
    """real_eval.py's strict test: on the streak, between its ends, not much longer, aligned."""
    x1, y1, x2, y2 = seg
    d = np.array([x2 - x1, y2 - y1])
    L = max(np.linalg.norm(d), 1e-6)
    u = d / L
    rel = np.array([cd["x"] - x1, cd["y"] - y1])
    along, perp = rel @ u, abs(rel @ np.array([-u[1], u[0]]))
    if perp > perp_tol or along < -perp_tol or along > L + perp_tol:
        return False
    if cd["length"] > 1.5 * L + 12:
        return False
    if cd["length"] >= 8 and L >= 8:
        a = cd["angle"] - np.arctan2(u[1], u[0])
        a = (a + np.pi / 2) % np.pi - np.pi / 2
        if abs(a) > max(ang_tol, np.arctan2(4.0, cd["length"])):
            return False
    return True


# ---------------------------------------------------------------------- synthetic NEOSSat-like pairs
def smooth_field(rng, n, scale, amp):
    from scipy import ndimage as nd
    f = nd.gaussian_filter(rng.normal(0, 1, (n, n)), scale)
    f /= max(np.abs(f).max(), 1e-9)
    return 1.0 + amp * f


def add_cosmics(img, rng, n, sigma):
    ny, nx = img.shape
    for _ in range(rng.poisson(n)):
        x0, y0 = rng.uniform(0, nx), rng.uniform(0, ny)
        amp = sigma * np.exp(rng.uniform(np.log(2.5), np.log(300)))       # many faint, some very bright
        kind = rng.random()
        if kind < 0.55:                                                    # 1-2 px hit
            pts = [(0, 0)] + ([(rng.integers(-1, 2), rng.integers(-1, 2))] if rng.random() < 0.5 else [])
            for dx, dy in pts:
                xi, yi = int(x0 + dx), int(y0 + dy)
                if 0 <= xi < nx and 0 <= yi < ny:
                    img[yi, xi] += amp * rng.uniform(0.5, 1.0)
        else:                                                              # thin oblique track, 3-40 px
            ln = rng.uniform(3, 40) if kind < 0.9 else rng.uniform(3, 8)
            a = rng.uniform(0, np.pi)
            m = int(ln * 1.5) + 1
            t = np.linspace(0, ln, m)
            xs = np.clip((x0 + t * np.cos(a)).astype(int), 0, nx - 1)
            ys = np.clip((y0 + t * np.sin(a)).astype(int), 0, ny - 1)
            img[ys, xs] += amp * rng.uniform(0.3, 1.0, m) / max(1.0, np.sqrt(m) / 2)
    return img


def make_pair(seed, size, cosmic, n_streaks):
    rng = np.random.default_rng(seed)
    sig = 54.0                                                             # e-, NEOSSat per-frame random noise
    field = smooth_field(rng, size, size / 8, 0.6)                         # noise 0.4x-1.6x across the frame
    prev = rng.normal(0, 1, (size, size)) * sig * field
    cur = rng.normal(0, 1, (size, size)) * sig * field
    for img in (prev, cur):
        add_cosmics(img, rng, cosmic, sig)
    # star residuals: the same star in both frames with a slightly different PSF / position -> dipoles
    for _ in range(rng.poisson(size * size / 20000)):
        x, y = rng.uniform(10, size - 10, 2)
        f = sig * np.exp(rng.uniform(np.log(50), np.log(3000)))
        for img, dx, s in ((prev, 0.0, 1.0), (cur, rng.normal(0, 0.15), rng.uniform(0.9, 1.15))):
            rc.render_points(img, np.array([x + dx]), np.array([y]), np.array([f]), sigma=0.9 * s, r=3)
    streaks = []
    tries = 0
    while len(streaks) < n_streaks and tries < 500:
        tries += 1
        L = float(np.exp(rng.uniform(np.log(8), np.log(300))))
        th = rng.uniform(0, np.pi)
        dx, dy = L * np.cos(th) / 2, L * np.sin(th) / 2
        xc = rng.uniform(40 + abs(dx), size - 40 - abs(dx)) if size - 80 > 2 * abs(dx) else None
        yc = rng.uniform(40 + abs(dy), size - 40 - abs(dy)) if size - 80 > 2 * abs(dy) else None
        if xc is None or yc is None:
            continue
        if any(np.hypot(xc - s["xc"], yc - s["yc"]) < (L + s["L"]) / 2 + 40 for s in streaks):
            continue
        snr = float(np.exp(rng.uniform(np.log(3), np.log(60))))
        loc = float(field[int(yc), int(xc)])                               # SNR defined with the LOCAL noise
        nv = (sig * loc) ** 2
        S = 0.5 * (snr ** 2 + np.sqrt(snr ** 4 + 4 * snr ** 2 * 3.0 * (L + 2.0) * nv))
        n = max(int(2 * L), 2)
        t = np.linspace(0, 1, n)
        seg = (xc - dx, yc - dy, xc + dx, yc + dy)
        rc.render_points(cur, seg[0] + t * (seg[2] - seg[0]), seg[1] + t * (seg[3] - seg[1]), np.full(n, S / n),
                         sigma=rng.uniform(0.6, 1.4), r=3)
        streaks.append(dict(xc=xc, yc=yc, L=L, snr=snr, seg=seg))
    return prev.astype(np.float32), cur.astype(np.float32), streaks


# ---------------------------------------------------------------------- one frame, every front end
def _install(fe):
    import frontend_v4
    if fe == "v5":
        import frontend_v5
        frontend_v5.install()
    else:
        frontend_v4.install(fe)


def run_one(job):
    seed, opt = job
    prev, cur, streaks = make_pair(seed, opt["size"], opt["cosmic"], opt["streaks"])
    z = np.zeros(cur.shape, np.float32)
    diff = rc.calibrate_frame(cur, z, 40) - rc.calibrate_frame(prev, z, 40)
    sigma = float(rc.noise_sigma(diff))
    out = {}
    for fe in opt["front_ends"]:
        _install(fe)
        t0 = time.perf_counter()
        cs = rc.line_candidates(diff, sigma, max_cands=opt["max_cands"])
        dt = time.perf_counter() - t0
        hit = [any(matches(cd, s["seg"]) for cd in cs) for s in streaks]
        on_any = [any(matches(cd, s["seg"]) for s in streaks) for cd in cs]
        out[fe] = dict(hit=hit, n_box=sum(cd["stage"] == "box" for cd in cs),
                       n_line=sum(cd["stage"] == "line" for cd in cs),
                       false_line=sum(1 for cd, h in zip(cs, on_any) if cd["stage"] == "line" and not h),
                       seconds=dt)
    return dict(snr=[s["snr"] for s in streaks], L=[s["L"] for s in streaks], res=out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--front-ends", default="v3,v4,v5")
    ap.add_argument("--frames", type=int, default=40, help="frame pairs")
    ap.add_argument("--size", type=int, default=640, help="frame size, px (NEOSSat is ~1000)")
    ap.add_argument("--cosmic", type=float, default=None,
                    help="cosmic-ray hits per frame (default: NEOSSat's ~300 per 1000 x 1000 in 23 s, scaled to --size, x2)")
    ap.add_argument("--streaks", type=int, default=6, help="injected streaks per pair")
    ap.add_argument("--max-cands", type=int, default=1000,
                    help="candidate cap; large so v3's shared cap does not hide its line stage")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=100)
    ap.add_argument("--out", default="frontend_bench.json")
    args = ap.parse_args()
    fes = args.front_ends.split(",")
    if args.cosmic is None:
        args.cosmic = 600.0 * (args.size / 1000.0) ** 2
    opt = dict(size=args.size, cosmic=args.cosmic, streaks=args.streaks, front_ends=fes, max_cands=args.max_cands)
    jobs = [(args.seed + i, opt) for i in range(args.frames)]
    print(f"{args.frames} synthetic pairs, {args.size} px, {args.cosmic:.0f} cosmic rays per frame, "
          f"{args.streaks} streaks each; front ends {', '.join(fes)}; {args.workers} workers")
    t0 = time.time()
    if args.workers > 1:
        with mp.get_context("spawn").Pool(args.workers) as pool:
            res = pool.map(run_one, jobs, chunksize=1)
    else:
        res = [run_one(j) for j in jobs]
    print(f"done in {(time.time() - t0) / 60:.1f} min\n")
    snr = np.array([s for r in res for s in r["snr"]])
    sel = [(snr >= lo) & (snr < hi) for lo, hi in SNR_BINS]
    print(f"candidate-stage recall (strict matching, 95% CI); {len(snr)} streaks")
    print(f"  {'front end':<10}" + "".join(f"{b:>19}" for b in BIN_NAMES) + f"{'false line/frame':>18}{'s/frame':>9}")
    summary = {}
    for fe in fes:
        hit = np.array([h for r in res for h in r["res"][fe]["hit"]])
        cells, js = [], {}
        for b, m in zip(BIN_NAMES, sel):
            n, k = int(m.sum()), int(hit[m].sum())
            lo, hi = wilson(k, n)
            cells.append(f"{k / max(n, 1):5.2f} [{lo:.2f},{hi:.2f}]" if n else f"{'-':>16}")
            js[b] = dict(n=n, recall=k / max(n, 1), ci95=[lo, hi])
        fl = np.mean([r["res"][fe]["false_line"] for r in res])
        sec = np.median([r["res"][fe]["seconds"] for r in res])
        nb = np.mean([r["res"][fe]["n_box"] for r in res])
        print(f"  {fe:<10}" + "".join(f"{c:>19}" for c in cells) + f"{fl:18.1f}{sec:9.2f}")
        summary[fe] = dict(recall=js, false_line_per_frame=float(fl), box_per_frame=float(nb), seconds=float(sec))
    print("\n  box candidates per frame: " + ", ".join(f"{fe} {summary[fe]['box_per_frame']:.0f}" for fe in fes)
          + " (the same box stage in every version)")
    with open(args.out, "w") as fh:
        json.dump(dict(args=vars(args), summary=summary), fh, indent=1)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
