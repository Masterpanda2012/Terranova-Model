"""
Terranova on real NEOSSat frames, measured the way survey pipelines report performance.

    python real_eval.py --dir ../real_data/neossat/2026001 --product cor \
        --onnx runs/run1/terranova_classifier.onnx --inject 2000

Several days at once (each --dir is one day; results are also broken down per day):
    python real_eval.py --dir D1 --dir D2 --dir D3 --product cor --onnx ... --inject 3000

Compared with terranova_real.py --inject, this script:
  * matches strictly: a candidate counts only if it lies on the injected streak (<= 4 px across, within
    its ends), points the same way (+-15 deg, for streaks and candidates >= 8 px) and is not much longer.
    The chance rate (same test on the same frame with nothing injected) drops from ~0.25 to a few %,
    and recall is chance-corrected properly: (r - c) / (1 - c).
  * gives every recall a 95% confidence interval (Wilson), and fits the completeness curve
    P(detect | SNR) to report SNR50 and SNR90 with bootstrap intervals.
  * uses a leave-one-out median dark (each frame's dark = median of the OTHER frames in its steady
    sequence), so a frame never subtracts itself.  --dark seq reproduces the Nov 13 run6 dark.
  * masks a border (--border px) where the image edge makes artefacts, plus dropped-packet pixels.
  * skips slewing sequences (ST_ACQUIRE or AVG_VEL > --max-slew): smeared stars are real streaks.
  * reports false tracks with a 95% Poisson upper bound per difference frame.
  * --front-end v4 runs the improved candidate generator (frontend_v4.py); v3 is your current one.
  * --repeat R repeats the injection with R different random seeds and reports the spread: the
    consistency check.  --workers spreads the work over CPU cores.
"""
import argparse
import json
import multiprocessing as mp
import os
import time

import numpy as np

import frontend_v4
import terranova_real as tr
import terranova_reality_checks as rc
import terranova_tracking as tt

frontend_v4.install_from_env()

SNR_BINS = tt.SNR_BINS


def load_frame_safe(path):
    """terranova_real.load_frame, with defaults for fields that older versions of it do not return."""
    f = tr.load_frame(path)
    f.setdefault("bad", np.zeros(f["img"].shape, bool))
    f.setdefault("mode", "?")
    f.setdefault("slew", 0.0)
    f.setdefault("name", os.path.basename(path))
    return f
BIN_NAMES = [tt.bin_name(*b) for b in SNR_BINS]


# ---------------------------------------------------------------------- statistics
def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def fit_completeness(snr, hit, chance):
    """P(hit) = c + (1 - c) * sigmoid(a + b * ln SNR), c fixed at the chance rate.  Returns (a, b)."""
    from scipy.optimize import minimize
    x = np.log(snr)
    c = float(np.clip(chance, 0, 0.5))

    from scipy.special import expit

    def nll(p):
        q = c + (1 - c) * expit(p[0] + p[1] * x)
        q = np.clip(q, 1e-6, 1 - 1e-6)
        return -np.sum(hit * np.log(q) + (1 - hit) * np.log(1 - q))

    r = minimize(nll, x0=np.array([-5.0, 2.0]), method="Nelder-Mead", options=dict(maxiter=4000, xatol=1e-4))
    return r.x


def snr_at_level(a, b, level):
    if b <= 0:
        return np.inf
    return float(np.exp((np.log(level / (1 - level)) - a) / b))


def completeness(snr, hit, chance, n_boot=200, seed=0):
    """SNR50 and SNR90 with 95% bootstrap intervals.  inf = not reached."""
    out = {}
    if len(snr) < 30 or hit.sum() < 5:
        return {lvl: dict(value=np.nan, lo=np.nan, hi=np.nan) for lvl in ("snr50", "snr90")}
    a, b = fit_completeness(snr, hit, chance)
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        i = rng.integers(0, len(snr), len(snr))
        boots.append(fit_completeness(snr[i], hit[i], chance))
    for lvl, q in (("snr50", 0.5), ("snr90", 0.9)):
        bs = np.array([snr_at_level(ab[0], ab[1], q) for ab in boots])
        bs = np.where(np.isfinite(bs), bs, 1e9)
        out[lvl] = dict(value=snr_at_level(a, b, q), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)))
    return out


def fmt_snr(v):
    return "  n/a" if not np.isfinite(v) and np.isnan(v) else (">200" if (not np.isfinite(v) or v > 200) else f"{v:5.1f}")


# ---------------------------------------------------------------------- frames, darks, masks
def border_mask(shape, px):
    m = np.zeros(shape, bool)
    if px > 0:
        m[:px] = m[-px:] = True
        m[:, :px] = m[:, -px:] = True
    return m


def steady(seq, max_slew):
    m = seq[0]["mode"]
    return ("FINE_POINT" in m or m == "?") and np.mean([f["slew"] for f in seq]) <= max_slew


def set_darks(seq, how):
    imgs = np.stack([f["img"] for f in seq])
    z = np.zeros(imgs.shape[1:], np.float32)
    if how == "seq" and len(seq) >= 3:
        tpl = np.median(imgs, axis=0).astype(np.float32)
        for f in seq:
            f["dark"] = tpl
        return "sequence median"
    if how == "loo" and len(seq) >= 4:
        for i, f in enumerate(seq):
            f["dark"] = np.median(np.delete(imgs, i, axis=0), axis=0).astype(np.float32)
        return f"leave-one-out median of {len(seq) - 1} frames"
    for f in seq:
        f["dark"] = z
    return "none (sequence too short)" if how != "none" else "none"


def load_days(dirs, product, max_gap):
    days = []
    for d in dirs:
        files = tr.find_files(d, product)
        if not files:
            print(f"  WARNING: no {product} files in {d}")
            continue
        frames = [load_frame_safe(f) for f in files]
        days.append(dict(dir=d, label=os.path.basename(os.path.normpath(d)), seqs=tr.sequences(frames, max_gap)))
    if not days:
        raise SystemExit("no frames found")
    return days


def keep_unmasked(cands, mask):
    ny, nx = mask.shape
    return [cd for cd in cands
            if not mask[int(np.clip(round(cd["y"]), 0, ny - 1)), int(np.clip(round(cd["x"]), 0, nx - 1))]]


# ---------------------------------------------------------------------- strict matching
def matches(cd, s, perp_tol=4.0, ang_tol=np.radians(15.0)):
    """Candidate cd lies on injected streak s: across <= perp_tol, between its ends (+- perp_tol),
    no more than 1.5 x longer (+12 px), and aligned when both are >= 8 px long."""
    x1, y1, x2, y2 = s["seg"]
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


# ---------------------------------------------------------------------- false alarms
def false_alarms(days, args, model, c, ps, ns):
    print("\n=== 1. False alarms on real frames (nothing injected) ===")
    tot_frames, rows, per_day = 0, {}, []
    for day in days:
        n_day, day_rows = 0, {}
        for si, seq in enumerate(day["seqs"]):
            tag = f"{day['label']} seq {si}: {len(seq)} frames, {seq[0]['mode']}, {seq[0]['t']:%H:%M}-{seq[-1]['t']:%H:%M}"
            if not steady(seq, args.max_slew):
                print(f"  {tag}: SKIPPED (slewing: alerts inhibited by design)")
                continue
            if len(seq) < 2:
                print(f"  {tag}: skipped (one frame)")
                continue
            dk = set_darks(seq, args.dark)
            ny, nx = seq[0]["img"].shape
            fe = tt.FrontEnd(c, seq[0]["dark"], 0.0, model=model, detector="line", max_cands=args.max_cands)
            frames, passing = [], []
            for k, f in enumerate(seq):
                fe.dark = f["dark"]
                cs = fe.step(f["img"])
                if k == 0:
                    continue
                mask = f["bad"] | seq[k - 1]["bad"] | border_mask((ny, nx), args.border)
                cs = keep_unmasked(tt._strip(cs), mask)
                frames.append((k, cs))
                pv = np.array([cd["p"] for cd in cs], float)
                passing.append([len(cs)] + [int(np.sum(pv >= p)) for p in ps if p > 0])
            n_day += len(frames)
            line = []
            for p in ps:
                for nc in ns:
                    t = tt.run_tracker(frames, 0.0, nx, ny, p_min=p, n_confirm=nc, max_miss=args.max_miss)
                    n_t = sum(a["kind"] == "track" for a in t.alerts)
                    key = f"p>={p:g}/{nc}fr"
                    day_rows.setdefault(key, []).extend({k: v for k, v in a.items() if k != "u"} for a in t.alerts)
                    rows.setdefault(key, 0)
                    rows[key] += n_t
                    line.append(f"{key}: {n_t}")
            pm = np.median(np.array(passing), axis=0) if passing else []
            print(f"  {tag}; dark: {dk}")
            print(f"    candidates/frame (median) {pm[0]:.0f}" + "".join(
                f", p>={p:g}: {v:.0f}" for p, v in zip([p for p in ps if p > 0], pm[1:])) if len(pm) else "")
            print("    tracks: " + "; ".join(line))
        per_day.append(dict(day=day["label"], diff_frames=n_day,
                            tracks={k: len(v) for k, v in day_rows.items()}, alerts=day_rows))
        tot_frames += n_day
    print(f"\n  total: {tot_frames} difference frames from {len(days)} day(s)")
    print(f"  {'setting':<14} {'false tracks':>12} {'per 100 frames':>15} {'95% upper / 100 frames':>23}")
    summary = []
    for key, n in rows.items():
        up = tt.poisson_upper(n) / max(tot_frames, 1) * 100
        print(f"  {key:<14} {n:12d} {100 * n / max(tot_frames, 1):15.2f} {up:23.2f}")
        summary.append(dict(setting=key, false_tracks=n, per_100_frames=100 * n / max(tot_frames, 1),
                            upper95_per_100_frames=up))
    print("  With 0 false tracks the bound is 300 / frames per 100 frames: more frames, tighter bound.")
    return dict(diff_frames=tot_frames, table=summary, per_day=per_day)


# ---------------------------------------------------------------------- injection (workers)
_W = {}


def _init_worker(pairs, opt):
    os.environ["TERRANOVA_FRONTEND"] = opt["front_end"]
    frontend_v4.install(opt["front_end"])
    _W.update(pairs=pairs, opt=opt, cache={}, model=tt._get_model(opt["onnx"]) if opt["onnx"] else None)


def _pair_state(pi):
    if pi in _W["cache"]:
        return _W["cache"][pi]
    p = _W["pairs"][pi]
    opt = _W["opt"]
    c = rc.CAMERAS[opt["camera"]]
    ny, nx = p["cur"].shape
    fe = tt.FrontEnd(c, p["dprev"], 0.0, model=_W["model"], detector="line", max_cands=opt["max_cands"])
    fe.step(p["prev"])
    prev_cal = fe.prev.copy()
    fe.dark = p["dcur"]
    base = keep_unmasked(tt._strip(fe.step(p["cur"])), p["mask"])
    z = np.zeros((ny, nx), np.float32)
    dcal = rc.calibrate_frame(p["cur"], z, 40) - rc.calibrate_frame(p["prev"], z, 40)
    noise_var = float(rc.noise_sigma(dcal) ** 2 / 2.0)
    _W["cache"][pi] = (fe, prev_cal, base, noise_var)
    return _W["cache"][pi]


def _best(pool, s):
    on = [cd for cd in pool if matches(cd, s)]
    pv = [cd["p"] for cd in on if np.isfinite(cd["p"])]
    return bool(on), (max(pv) if pv else (np.inf if on else np.nan))


def _trial(job):
    pi, seed = job
    p = _W["pairs"][pi]
    opt = _W["opt"]
    fe, prev_cal, base, noise_var = _pair_state(pi)
    rng = np.random.default_rng(seed)
    ny, nx = p["cur"].shape
    mask = p["mask"]
    st = []
    for s in tr.place_streaks(rng, nx, ny, opt["per_frame"] + 4, margin=max(30, opt["border"] + 10)):
        xs = np.clip(np.linspace(s["seg"][0], s["seg"][2], 25).astype(int), 0, nx - 1)
        ys = np.clip(np.linspace(s["seg"][1], s["seg"][3], 25).astype(int), 0, ny - 1)
        if not mask[ys, xs].any():
            st.append(s)
    st = st[:opt["per_frame"]]
    fe.prev = prev_cal.copy()
    fe.dark = p["dcur"]
    cs = keep_unmasked(tt._strip(fe.step(tr.inject(p["cur"], st, noise_var, rng))), mask)
    out = []
    for s in st:
        h, bp = _best(cs, s)
        ch, cp = _best(base, s)
        out.append((s["snr"], s["L"], h, bp, ch, cp, pi))
    return out


def run_injection(pairs, args, seed, ps):
    per = args.per_frame
    n_trials = max(1, int(np.ceil(args.inject / per)))
    jobs = [(t % len(pairs), seed * 1_000_003 + t) for t in range(n_trials)]
    opt = dict(front_end=args.front_end, onnx=args.onnx, camera=args.camera, max_cands=args.max_cands,
               per_frame=per, border=args.border)
    t0 = time.time()
    if args.workers > 1:
        ctx = mp.get_context("spawn")
        with ctx.Pool(args.workers, initializer=_init_worker, initargs=(pairs, opt)) as pool:
            res = []
            for i, r in enumerate(pool.imap_unordered(_trial, jobs, chunksize=2)):
                res.append(r)
                if (i + 1) % 50 == 0:
                    print(f"    {i + 1}/{n_trials} frames ({(time.time() - t0) / 60:.1f} min)")
    else:
        _init_worker(pairs, opt)
        res = []
        for i, j in enumerate(jobs):
            res.append(_trial(j))
            if (i + 1) % 20 == 0:
                print(f"    {i + 1}/{n_trials} frames ({(time.time() - t0) / 60:.1f} min)")
    rows = np.array([r for rr in res for r in rr], float)
    return rows


def summarize_injection(rows, ps, label=""):
    snr, L, hit, bp, ch, cp = (rows[:, i] for i in range(6))
    hit, ch = hit.astype(bool), ch.astype(bool)
    sel = [(snr >= lo) & (snr < hi) for lo, hi in SNR_BINS]
    stages = [("candidates", hit, ch)] + [(f"p>={p:g}", hit & (bp >= p), ch & (cp >= p)) for p in ps if p > 0]
    out = dict(n=int(len(snr)), stages={})
    print(f"\n  {label}{len(snr)} injected streaks.  Each cell: chance-corrected recall [95% CI]  (chance rate)")
    print(f"  {'stage':<12}" + "".join(f"{b:>22}" for b in BIN_NAMES) + f"{'SNR50':>8}{'SNR90':>8}")
    for name, h, cfalse in stages:
        cells, js = [], {}
        for b, m in zip(BIN_NAMES, sel):
            n, k, kc = int(m.sum()), int(h[m].sum()), int(cfalse[m].sum())
            c = kc / n if n else np.nan
            r = k / n if n else np.nan
            lo, hi = wilson(k, n)
            corr = lambda v: (v - c) / (1 - c) if c < 1 else np.nan
            cells.append(f"{corr(r):5.2f} [{max(corr(lo), 0):.2f},{corr(hi):.2f}] ({c:.2f})" if n else f"{'-':>20}")
            js[b] = dict(n=n, recall_raw=r, chance=c, recall=corr(r), ci95=[corr(lo), corr(hi)])
        cmp = completeness(snr, h.astype(float), float(cfalse.mean()))
        js.update(cmp)
        out["stages"][name] = js
        print(f"  {name:<12}" + "".join(f"{x:>22}" for x in cells)
              + f"{fmt_snr(cmp['snr50']['value']):>8}{fmt_snr(cmp['snr90']['value']):>8}")
    for name, h, _ in (stages[:1] + stages[-1:] if len(stages) > 1 else stages):
        s5 = out["stages"][name]["snr50"]
        print(f"  {name}: SNR50 = {fmt_snr(s5['value']).strip()} (95% CI {fmt_snr(s5['lo']).strip()}-{fmt_snr(s5['hi']).strip()})")
    return out


def injection(days, args, ps):
    pairs = []
    for day in days:
        for seq in day["seqs"]:
            if not steady(seq, args.max_slew) or len(seq) < 2:
                continue
            set_darks(seq, args.dark)
            ny, nx = seq[0]["img"].shape
            for k in range(1, len(seq)):
                a, b = seq[k - 1], seq[k]
                pairs.append(dict(prev=a["img"], cur=b["img"], dprev=a["dark"], dcur=b["dark"],
                                  mask=a["bad"] | b["bad"] | border_mask((ny, nx), args.border), day=day["label"]))
    if not pairs:
        print("\n--inject: no steady frame pairs")
        return None
    print(f"\n=== 2. Injection-recovery: {args.inject} streaks x {args.repeat} repeat(s), {args.per_frame} per frame, "
          f"{len(pairs)} real frame pairs, front end {args.front_end}, {args.workers} worker(s) ===")
    runs = []
    for r in range(args.repeat):
        print(f"  repeat {r + 1}/{args.repeat} (seed {args.seed + r})")
        rows = run_injection(pairs, args, args.seed + r, ps)
        runs.append(rows)
    allrows = np.concatenate(runs)
    out = summarize_injection(allrows, ps, "all repeats: ")
    if args.repeat > 1:
        print("\n  consistency across repeats (SNR50 per repeat):")
        last = [p for p in ps if p > 0]
        stage = f"p>={last[0]:g}" if last else "candidates"
        vals = []
        for i, rows in enumerate(runs):
            snr, hit, bp, ch, cp = rows[:, 0], rows[:, 2].astype(bool), rows[:, 3], rows[:, 4].astype(bool), rows[:, 5]
            h = hit & (bp >= last[0]) if last else hit
            c = (ch & (cp >= last[0])).mean() if last else ch.mean()
            a, b = fit_completeness(snr, h.astype(float), c)
            vals.append(snr_at_level(a, b, 0.5))
        print(f"    {stage}: " + ", ".join(fmt_snr(v).strip() for v in vals)
              + f"   (spread {np.nanstd(np.where(np.isfinite(vals), vals, np.nan)):.2f})")
        out["snr50_per_repeat"] = vals
    days_l = sorted({p["day"] for p in pairs})
    if len(days_l) > 1:
        print("\n  per day:")
        pi_day = np.array([pairs[int(i)]["day"] for i in allrows[:, 6]])
        out["per_day"] = {}
        for d in days_l:
            out["per_day"][d] = summarize_injection(allrows[pi_day == d], ps, f"{d}: ")
    return out


# ---------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", action="append", required=True, help="folder of NEOSSat FITS for one day; repeat")
    ap.add_argument("--product", default="cor", choices=("raw", "cor"))
    ap.add_argument("--onnx", help="classifier, e.g. runs/run1/terranova_classifier.onnx (none = classical only)")
    ap.add_argument("--front-end", default="v3", choices=("v3", "v4", "v5"))
    ap.add_argument("--camera", default="B 50mm f/1.4, 5.86um", choices=list(rc.CAMERAS))
    ap.add_argument("--dark", default="loo", choices=("loo", "seq", "none"))
    ap.add_argument("--border", type=int, default=8, help="px at the frame edge where candidates are ignored")
    ap.add_argument("--max-slew", type=float, default=20.0, help='AVG_VEL ("/s) above which a sequence is skipped')
    ap.add_argument("--max-cands", type=int, default=None, help="candidate cap (v3: shared with box; v4: line only)")
    ap.add_argument("--max-gap", type=float, default=600.0)
    ap.add_argument("--p-grid", default="0,0.3,0.5")
    ap.add_argument("--confirm-grid", default="3,4")
    ap.add_argument("--max-miss", type=int, default=1)
    ap.add_argument("--inject", type=int, default=0, metavar="N")
    ap.add_argument("--per-frame", type=int, default=5)
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--skip-false-alarms", action="store_true")
    ap.add_argument("--out", default="real_eval.json")
    args = ap.parse_args()

    frontend_v4.use(args.front_end)
    model = tt._get_model(args.onnx) if args.onnx else None
    c = rc.CAMERAS[args.camera]
    ps = [float(x) for x in args.p_grid.split(",")] if model else [0.0]
    ns = [int(x) for x in args.confirm_grid.split(",")]
    days = load_days(args.dir, args.product, args.max_gap)
    print(f"front end {args.front_end} ({rc.DETECTOR_VERSION}); classifier {args.onnx or 'none'}; dark {args.dark}; "
          f"border {args.border} px; {sum(len(s) for d in days for s in d['seqs'])} frames from {len(days)} day(s)")
    out = dict(args=vars(args), detector=rc.DETECTOR_VERSION)
    if not args.skip_false_alarms:
        out["false_alarms"] = false_alarms(days, args, model, c, ps, ns)
    if args.inject:
        out["injection"] = injection(days, args, ps)
    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=1, default=lambda o: float(o) if np.isscalar(o) else str(o))
    print(f"\nsaved {args.out}")


if __name__ == "__main__":
    main()
