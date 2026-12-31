"""
Two repairs that need no CNN retraining, compared at EQUAL false tracks on days the models never saw.

    python fusion_test.py --data ../real_data/neossat

Why: the CNN sees 64 x 64 px, so it sees only a slice of a long streak, and it is never told how long or bright the
candidate is; and most bright pixels in the difference images keep coming back at the same place.

  wide views   the same CNN also looks at 128 and 256 px areas (binned to 64) and at two more spots along the streak;
               a small logistic model joins those scores with the candidate's length and SNR.  For each day it is
               fitted on the OTHER normal days only.
  clean        pixels that jumped up by > 6 sigma in 2+ OTHER frame pairs of the sequence are blanked before detection.
               (A moving object never does that.  In flight: a running map of recent frames.)
Trains no CNN; test days are refused; the comet day never enters any fit.  Results: lodo/fusion_test.json, .npz per day.
"""
import argparse
import glob
import json
import multiprocessing as mp
import os

import numpy as np

import frontend_v4

TEST_DAYS = ("2026021", "2026067", "2026248")
COMET = "2026265"
VARIANTS = (("now", "raw", None), ("size+SNR", "raw", "small"), ("wide views", "raw", "all"),
            ("clean", "clean", None), ("clean + wide", "clean", "all"))


def views(rc, cur, prev, diff, sigma, cs):
    """[n, 5, 3, 64, 64]: normal, 128 px, 256 px, and two spots along the streak."""
    n = len(cs)
    out = np.zeros((n, 5, 3, 64, 64), np.float32)
    if not n:
        return out
    out[:, 0] = rc.make_cutouts(cur, prev, diff, sigma, cs, 64, 3)
    for j, b in ((1, 2), (2, 4)):
        x = rc.make_cutouts(cur, prev, diff, sigma, cs, 64 * b, 3)
        out[:, j] = np.clip(x.reshape(n, 3, 64, b, 64, b).mean((3, 5)) * b, -50, 50)      # mean x b keeps the noise at 1
    for j, sgn in ((3, -1), (4, 1)):
        q = [dict(cd, x=cd["x"] + sgn * cd["length"] / 3 * np.cos(cd["angle"]), y=cd["y"] + sgn * cd["length"] / 3 * np.sin(cd["angle"])) for cd in cs]
        out[:, j] = rc.make_cutouts(cur, prev, diff, sigma, q, 64, 3)
    return out


def run_day(job):
    d, data, n_inject = job
    frontend_v4.use("v5")
    import onnxruntime as ort
    import real_eval as ev
    import terranova_real as tr
    import terranova_reality_checks as rc
    import terranova_tracking as tt
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    sess = ort.InferenceSession(f"runs/lodo_{d}_s0/terranova_classifier.onnx", so, providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0].name

    def logit(x):
        if not len(x):
            return np.zeros(0)
        p = np.concatenate([sess.run(None, {inp: x[i:i + 256].astype(np.float32)})[0][:, 1] for i in range(0, len(x), 256)])
        p = np.clip(p.astype(float), 1e-7, 1 - 1e-7)
        return np.log(p / (1 - p))

    # temperature-free scale: 0 = the 12% cut on the common simulated artefacts, -1 = their median
    with np.load(sorted(glob.glob("data_cache/test_*_seed2002_line5.npz"))[0]) as z:
        q50, q88 = np.quantile(logit(z["x"][z["y"] == 0]), [0.5, 0.88])

    c = rc.CAMERAS["B 50mm f/1.4, 5.86um"]
    seqs = [s for s in ev.load_days([os.path.join(data, d)], "cor", 600.0)[0]["seqs"] if ev.steady(s, 20.0) and len(s) >= 2]
    reps = max(1, int(np.ceil(n_inject / 5 / sum(len(s) - 1 for s in seqs))))
    rng = np.random.default_rng(11)
    F = {"raw": [], "clean": []}            # rows: kind (0 artefact, 1 streak), seq*1000+k or streak id, x, y, snr, length, angle, 5 scores
    streaks, blank = [], []
    for si, s in enumerate(seqs):
        ev.set_darks(s, "loo")
        ny, nx = s[0]["img"].shape
        z = np.zeros((ny, nx), np.float32)
        fe = tt.FrontEnd(c, s[0]["dark"], 0.0, model=None, detector="line")
        cal = [rc.calibrate_frame(f["img"], f["dark"], 40) for f in s]
        up = np.zeros((len(s), ny, nx), bool)
        for k in range(1, len(s)):
            q = cal[k] - cal[k - 1]
            up[k] = q > 6 * float(rc.noise_sigma(q))
        total = up.sum(0).astype(np.int16)
        for k in range(1, len(s)):
            a, b = s[k - 1], s[k]
            mask = a["bad"] | b["bad"] | ev.border_mask((ny, nx), 8)
            near = up[max(1, k - 1):k + 2].sum(0)                 # this pair and its neighbours do not vote
            rep = (total - near) >= 2
            blank.append(float(rep.mean()))
            nv = float(rc.noise_sigma(rc.calibrate_frame(b["img"], z, 40) - rc.calibrate_frame(a["img"], z, 40)) ** 2 / 2)

            def process(cur0, how):
                cur, prev = cur0, cal[k - 1]
                if how == "clean":
                    cur, prev = np.where(rep, 0, cur).astype(np.float32), np.where(rep, 0, prev).astype(np.float32)
                diff = cur - prev
                sg = float(rc.noise_sigma(diff))
                cs = ev.keep_unmasked(tt._strip([dict(q, p=np.nan) for q in fe.candidates(diff, sg)]), mask)
                X = views(rc, cur, prev, diff, sg, cs)
                L = (logit(X.reshape(-1, 3, 64, 64)).reshape(-1, 5) - q88) / (q88 - q50)
                return cs, L

            def row(kind, ident, cd, l):
                return [kind, ident, cd["x"], cd["y"], cd["snr"], cd["length"], cd["angle"], *l]

            for how in F:
                cs, L = process(cal[k], how)
                F[how] += [row(0, si * 1000 + k, cd, l) for cd, l in zip(cs, L)]
            for _ in range(reps):
                st = []
                for q in tr.place_streaks(rng, nx, ny, 9, margin=30):
                    xs = np.clip(np.linspace(q["seg"][0], q["seg"][2], 25).astype(int), 0, nx - 1)
                    ys = np.clip(np.linspace(q["seg"][1], q["seg"][3], 25).astype(int), 0, ny - 1)
                    if not mask[ys, xs].any():
                        st.append(q)
                st = st[:5]
                cur = rc.calibrate_frame(tr.inject(b["img"], st, nv, rng), b["dark"], 40)
                n0 = len(streaks)
                streaks += [(q["snr"], q["L"]) for q in st]
                for how in F:
                    cs, L = process(cur, how)
                    F[how] += [row(1, n0 + i, cd, l) for cd, l in zip(cs, L) for i, q in enumerate(st) if ev.matches(cd, q)]
    out = dict(day=d, streaks=np.array(streaks, float), blank=np.mean(blank), size=np.array([nx, ny]),
               pairs=np.array([si * 1000 + k for si, s in enumerate(seqs) for k in range(1, len(s))]),
               **{h: np.array(v, float).reshape(-1, 12) for h, v in F.items()})
    np.savez_compressed(f"lodo/fusion_{d}.npz", **out)
    return out


# ---------------------------------------------------------------------- the small logistic model
def features(R, kind):
    L, S = np.log(R[:, 5] + 1), np.log(np.maximum(R[:, 4], 1e-3))
    z = np.clip(R[:, 7:12], -6, 12)
    cols = [z[:, 0], L, S, L * L, S * S, L * S, z[:, 0] * L]
    if kind == "all":
        cols += [z[:, 1], z[:, 2], z[:, 3:5].mean(1), z[:, 3:5].min(1), z[:, 1] * L, z[:, 2] * L]
    return np.stack(cols, 1)


def fit_logistic(X, y, w, ridge=1.0):
    mu, sd = X.mean(0), X.std(0) + 1e-9
    A = np.c_[np.ones(len(X)), (X - mu) / sd]
    b = np.zeros(A.shape[1])
    P = ridge * np.eye(len(b))
    P[0, 0] = 0
    w = w * len(w) / w.sum()
    for _ in range(60):
        p = 1 / (1 + np.exp(-np.clip(A @ b, -30, 30)))
        H = A.T @ (A * (w * np.maximum(p * (1 - p), 1e-6))[:, None]) + P
        step = np.linalg.solve(H, A.T @ (w * (y - p)) - P @ b)
        b += np.clip(step, -3, 3)
        if np.abs(step).max() < 1e-6:
            break
    return lambda Q: np.c_[np.ones(len(Q)), (Q - mu) / sd] @ b


def scored(D, how, kind):
    """Score of every candidate per day; the logistic model for a day never uses that day or the comet day."""
    if kind is None:
        return {d: r[how][:, 7] for d, r in D.items()}
    out = {}
    for d in D:
        X, y, w = [], [], []
        for e in D:
            if e in (d, COMET):
                continue
            R = D[e][how]
            keep = R[:, 0] == 0
            pos = R[:, 0] == 1
            pos[pos] = D[e]["streaks"][R[pos, 1].astype(int), 0] >= 5
            for m in (keep, pos):
                if m.any():
                    X.append(features(R[m], kind))
                    y.append(np.full(m.sum(), float(m is pos)))
                    w.append(np.full(m.sum(), 1 / m.sum()))
        f = fit_logistic(np.concatenate(X), np.concatenate(y), np.concatenate(w))
        out[d] = f(features(D[d][how], kind)) if len(D[d][how]) else np.zeros(0)
    return out


def false_tracks(r, how, sc, t, n_confirm=3):
    import terranova_tracking as tt
    R = r[how]
    n = 0
    neg = R[:, 0] == 0
    for si in sorted({int(p) // 1000 for p in r["pairs"]}):
        fr = []
        for p in r["pairs"][r["pairs"] // 1000 == si]:
            j = np.flatnonzero(neg & (R[:, 1] == p))
            fr.append((int(p) % 1000, [dict(x=R[i, 2], y=R[i, 3], snr=R[i, 4], length=R[i, 5], angle=R[i, 6], p=float(sc[i])) for i in j]))
        q = tt.run_tracker(fr, 0.0, int(r["size"][0]), int(r["size"][1]), p_min=t, n_confirm=n_confirm, max_miss=1)
        n += sum(a["kind"] == "track" for a in q.alerts)
    return n


def best(r, how, sc):
    """Highest score on each injected streak (-inf if the front end missed it)."""
    b = np.full(len(r["streaks"]), -np.inf)
    m = r[how][:, 0] == 1
    np.maximum.at(b, r[how][m, 1].astype(int), sc[m])
    return b


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--inject", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    days = sorted(os.path.basename(f)[5:-3] for f in glob.glob("runs/lodo_*_s0"))
    if not days or any(t in d for d in days for t in TEST_DAYS):
        raise SystemExit(f"no fold models, or a test day among them: {days}")
    D = {}
    with mp.get_context("spawn").Pool(min(args.workers, len(days))) as pool:
        for r in pool.imap_unordered(run_day, [(d, args.data, args.inject) for d in days], chunksize=1):
            D[r["day"]] = r
            print(f"{r['day']} done", flush=True)
    D = {d: D[d] for d in days}
    frontend_v4.use("v5")
    norm = [d for d in days if d != COMET]
    print("\n=== 1. Pixels blanked by 'clean', and medium streaks (SNR 10-20) the front end finds: raw -> clean ===")
    mid = {d: (r["streaks"][:, 0] >= 10) & (r["streaks"][:, 0] < 20) for d, r in D.items()}
    for d, r in D.items():
        g = [np.isfinite(best(r, h, r[h][:, 7]))[mid[d]].mean() for h in ("raw", "clean")]
        print(f"  {d:<9}{r['blank']:>8.2%}   {g[0]:.2f} -> {g[1]:.2f}")
    res = []
    for target in (2, 7):
        print(f"\n=== {2 if target == 2 else 3}. Every variant set to at most {target} false tracks (3 frames) over the {len(norm)} normal days ===")
        print(f"  {'variant':<14}{'false 3fr/4fr':>14}{'7-10':>7}{'10-20':>7}{'20+':>7}   {'10-20 by length: <15 / 15-60 / >60 px':<40}{'comet: false | 7-10 / 10-20 / 20+':>34}")
        for name, how, kind in VARIANTS:
            sc = scored(D, how, kind)
            pool = np.concatenate([sc[d][D[d][how][:, 0] == 0] for d in norm])
            t = None
            for u in np.quantile(pool, 1 - np.geomspace(0.0005, 0.7, 45)) if len(pool) else []:
                if sum(false_tracks(D[d], how, sc[d], u) for d in norm) > target:
                    break
                t = float(u)
            if t is None:
                print(f"  {name:<14} never at or below {target} false tracks")
                continue
            B = {d: best(D[d], how, sc[d]) >= t for d in D}
            rec = lambda ds, lo, hi, l0=0, l1=1e9: float(np.mean([B[d][(D[d]["streaks"][:, 0] >= lo) & (D[d]["streaks"][:, 0] < hi) & (D[d]["streaks"][:, 1] >= l0) & (D[d]["streaks"][:, 1] < l1)].mean() for d in ds]))
            f3, f4 = (sum(false_tracks(D[d], how, sc[d], t, n) for d in norm) for n in (3, 4))
            row = dict(target=target, variant=name, threshold=t, false3=f3, false4=f4, recall=[rec(norm, 7, 10), rec(norm, 10, 20), rec(norm, 20, 1e9)],
                       by_length=[rec(norm, 10, 20, 0, 15), rec(norm, 10, 20, 15, 60), rec(norm, 10, 20, 60)],
                       per_day={d: rec([d], 10, 20) for d in D})
            line = (f"  {name:<14}{f'{f3}/{f4}':>14}" + "".join(f"{q:>7.2f}" for q in row["recall"]) + "   "
                    + f"{' / '.join(f'{q:.2f}' for q in row['by_length']):<40}")
            if COMET in D:
                row["comet"] = [false_tracks(D[COMET], how, sc[COMET], t)] + [rec([COMET], *q) for q in ((7, 10), (10, 20), (20, 1e9))]
                line += f"{row['comet'][0]:>14} | " + " / ".join(f"{q:.2f}" for q in row["comet"][1:])
            print(line, flush=True)
            res.append(row)
    print("\n=== 4. Medium streaks found per day, at most 2 false tracks ===")
    print(f"  {'variant':<14}" + "".join(f"{d:>10}" for d in D))
    for r in res:
        if r["target"] == 2:
            print(f"  {r['variant']:<14}" + "".join(f"{r['per_day'][d]:>10.2f}" for d in D))
    with open("lodo/fusion_test.json", "w") as fh:
        json.dump(res, fh, indent=1)


if __name__ == "__main__":
    main()
