"""
Is the classifier fed differently at evaluation than in training?  Scores the SAME candidates four ways.
Trains nothing; each day is scored by the leave-one-day-out model that never saw it; test days are refused.

    python scale_test.py --data ../real_data/neossat

Training (data.py) cuts 256 x 256 patches: background removed in 32 px blocks and noise measured INSIDE the patch.
Evaluation (real_eval.py) uses 40 px blocks and one noise value for the whole 1000 x 1000 frame.  If noise varies
across the frame, the classifier sees cut-outs on a scale it was not trained on.

  now        as real_eval.py does today
  local      same cut-outs, divided by the noise of the 256 px patch around the candidate
  as-train   exactly the training recipe on that patch (32 px blocks + patch noise)
  no-context as-train, but previous/current frames replaced by plain noise: does the surrounding clutter matter?
"""
import argparse
import glob
import json
import multiprocessing as mp
import os

import numpy as np

import frontend_v4

TEST_DAYS = ("2026021", "2026067", "2026248")
VARIANTS = ("now", "local", "as-train", "no-context")
CUTS = (0.12, 0.2, 0.3)
P = 256


def patch_origin(cd, nx, ny):
    return int(np.clip(round(cd["x"]) - P // 2, 0, nx - P)), int(np.clip(round(cd["y"]) - P // 2, 0, ny - P))


def cutouts(rc, prev, cur, dprev, dcur, cprev, ccur, diff, sigma, cands, rng):
    """{variant: [n, 3, 64, 64]} for the same candidates."""
    ny, nx = cur.shape
    out = {"now": rc.make_cutouts(ccur, cprev, diff, sigma, cands, 64, 3)}
    loc, trn, noc, ratio = [], [], [], []
    for cd in cands:
        x0, y0 = patch_origin(cd, nx, ny)
        s = (slice(y0, y0 + P), slice(x0, x0 + P))
        q = [dict(cd, x=cd["x"] - x0, y=cd["y"] - y0)]
        sl = float(rc.noise_sigma(diff[s]))
        ratio.append(sl / sigma)
        loc.append(rc.make_cutouts(ccur[s], cprev[s], diff[s], sl, q, 64, 3)[0])
        a = rc.calibrate_frame(np.ascontiguousarray(prev[s]), np.ascontiguousarray(dprev[s]), 32)
        b = rc.calibrate_frame(np.ascontiguousarray(cur[s]), np.ascontiguousarray(dcur[s]), 32)
        d = b - a
        st = float(rc.noise_sigma(d))
        trn.append(rc.make_cutouts(b, a, d, st, q, 64, 3)[0])
        z = rng.normal(0, 0.7, (64, 64)).astype(np.float32)
        noc.append(np.clip(np.stack([z, z + trn[-1][2], trn[-1][2]]), -50, 50))
    out.update({"local": np.array(loc), "as-train": np.array(trn), "no-context": np.array(noc)})
    return {k: np.asarray(v, np.float32).reshape(-1, 3, 64, 64) for k, v in out.items()}, ratio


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

    def score(x):
        return np.concatenate([sess.run(None, {inp: x[i:i + 256].astype(np.float32)})[0][:, 1]
                               for i in range(0, len(x), 256)]).astype(float) if len(x) else np.zeros(0)

    with np.load(sorted(glob.glob("data_cache/test_*_seed2002_line5.npz"))[0]) as z:
        neg = z["x"][z["y"] == 0]
    pn = score(neg)
    thr = [float(np.quantile(pn, 1 - c)) for c in CUTS]
    del neg

    c = rc.CAMERAS["B 50mm f/1.4, 5.86um"]
    seqs = [s for s in ev.load_days([os.path.join(data, d)], "cor", 600.0)[0]["seqs"] if ev.steady(s, 20.0) and len(s) >= 2]
    n_pairs = sum(len(s) - 1 for s in seqs)
    reps = max(1, int(np.ceil(n_inject / 5 / n_pairs)))
    rng = np.random.default_rng(11)
    tracks = {v: np.zeros((len(CUTS), 2), int) for v in VARIANTS}
    negp, hits, ratios, spread = {v: [] for v in VARIANTS}, [], [], []
    for s in seqs:
        ev.set_darks(s, "loo")
        ny, nx = s[0]["img"].shape
        z = np.zeros((ny, nx), np.float32)
        fe = tt.FrontEnd(c, s[0]["dark"], 0.0, model=None, detector="line")
        frames = {v: [] for v in VARIANTS}
        for k in range(1, len(s)):
            a, b = s[k - 1], s[k]
            mask = a["bad"] | b["bad"] | ev.border_mask((ny, nx), 8)
            cprev = rc.calibrate_frame(a["img"], a["dark"], 40)
            nd_ = rc.calibrate_frame(b["img"], z, 40) - rc.calibrate_frame(a["img"], z, 40)
            nv = float(rc.noise_sigma(nd_) ** 2 / 2)

            def process(img):
                ccur = rc.calibrate_frame(img, b["dark"], 40)
                diff = ccur - cprev
                sg = float(rc.noise_sigma(diff))
                cs = [dict(q, p=np.nan) for q in fe.candidates(diff, sg)]
                cs = ev.keep_unmasked(tt._strip(cs), mask)
                X, ra = cutouts(rc, a["img"], img, a["dark"], b["dark"], cprev, ccur, diff, sg, cs, rng)
                return cs, {v: score(X[v]) for v in VARIANTS}, ra, diff, sg

            cs, ps, ra, diff, sg = process(b["img"])
            ratios += ra
            g = [float(rc.noise_sigma(diff[y:y + P, x:x + P])) / sg for y in range(0, ny - P + 1, P) for x in range(0, nx - P + 1, P)]
            spread.append((min(g), max(g)))
            for v in VARIANTS:
                frames[v].append((k, [dict(q, p=float(p)) for q, p in zip(cs, ps[v])]))
                negp[v] += ps[v].tolist()
            for _ in range(reps):
                st = []
                for q in tr.place_streaks(rng, nx, ny, 9, margin=30):
                    xs = np.clip(np.linspace(q["seg"][0], q["seg"][2], 25).astype(int), 0, nx - 1)
                    ys = np.clip(np.linspace(q["seg"][1], q["seg"][3], 25).astype(int), 0, ny - 1)
                    if not mask[ys, xs].any():
                        st.append(q)
                st = st[:5]
                cs, ps, _, _, _ = process(tr.inject(b["img"], st, nv, rng))
                for q in st:
                    on = [j for j, cd in enumerate(cs) if ev.matches(cd, q)]
                    hits.append([q["snr"], q["L"], bool(on)] + [max((ps[v][j] for j in on), default=-1.0) for v in VARIANTS])
        for v in VARIANTS:
            for i, t in enumerate(thr):
                for j, nc in enumerate((3, 4)):
                    r = tt.run_tracker(frames[v], 0.0, nx, ny, p_min=t, n_confirm=nc, max_miss=1)
                    tracks[v][i, j] += sum(q["kind"] == "track" for q in r.alerts)
    H = np.array(hits, float)
    out = dict(day=d, pairs=n_pairs, thr=thr, ratio=np.percentile(ratios, [5, 50, 95]).tolist() if ratios else [np.nan] * 3,
               spread=np.median(np.array(spread), 0).tolist(), n_neg=len(ratios), var={})
    mid = (H[:, 0] >= 10) & (H[:, 0] < 20)
    for m, v in enumerate(VARIANTS):
        pv, n = H[:, 3 + m], np.array(negp[v])
        rec = [[float((pv[w] >= t).mean()) for w in ((H[:, 0] >= 7) & (H[:, 0] < 10), mid, H[:, 0] >= 20)] for t in thr]
        pos = pv[mid & (H[:, 2] > 0)]
        auc = float((pos[:, None] > n[None]).mean() + 0.5 * (pos[:, None] == n[None]).mean()) if len(pos) and len(n) else np.nan
        length = [float((pv[mid & (H[:, 1] >= lo) & (H[:, 1] < hi)] >= thr[1]).mean()) for lo, hi in ((4, 15), (15, 60), (60, 1e9))]
        out["var"][v] = dict(tracks=tracks[v].tolist(), recall=rec, auc=auc, length=length)
    out["cand"] = [float(H[w, 2].mean()) for w in ((H[:, 0] >= 7) & (H[:, 0] < 10), mid, H[:, 0] >= 20)]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--inject", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    days = sorted(os.path.basename(f)[5:-3] for f in glob.glob("runs/lodo_*_s0"))
    if not days or any(t in d for d in days for t in TEST_DAYS):
        raise SystemExit(f"no fold models, or a test day among them: {days}")
    res = []
    with mp.get_context("spawn").Pool(min(args.workers, len(days))) as pool:
        for r in pool.imap_unordered(run_day, [(d, args.data, args.inject) for d in days], chunksize=1):
            res.append(r)
            print(f"{r['day']} done", flush=True)
    res.sort(key=lambda r: r["day"])
    with open("lodo/scale_test.json", "w") as fh:
        json.dump(res, fh, indent=1)
    print("\n=== 1. Noise around the candidates / noise of the whole frame (1.00 = no mismatch) ===")
    print(f"  {'day':<9}{'candidates 5% / median / 95%':>32}{'quietest-noisiest patch':>27}")
    for r in res:
        print(f"  {r['day']:<9}{' / '.join(f'{q:.2f}' for q in r['ratio']):>32}{r['spread'][0]:>19.2f} - {r['spread'][1]:.2f}")
    print("\n=== 2. Medium streaks (SNR 10-20): share kept, and false tracks 3fr/4fr, at three cuts ===")
    print(f"  {'day':<9}{'variant':<12}{'separation':>11}" + "".join(f"{'cut ' + format(c, '.0%'):>18}" for c in CUTS) + f"{'front end':>12}")
    for r in res:
        for v in VARIANTS:
            q = r["var"][v]
            print(f"  {r['day']:<9}{v:<12}{q['auc']:>11.3f}" + "".join(
                f"{q['recall'][i][1]:>9.2f} | {'/'.join(map(str, q['tracks'][i])):<6}" for i in range(len(CUTS))) + f"{r['cand'][1]:>12.2f}")
    for name, sel in (("all days except the comet day", [r for r in res if r["day"] != "2026265"]), ("comet day", [r for r in res if r["day"] == "2026265"])):
        if not sel:
            continue
        print(f"\n=== 3. Summary, {name} ===")
        print(f"  {'variant':<12}" + "".join(f"{'cut ' + format(c, '.0%') + ': 7-10 / 10-20 / 20+ | false':>42}" for c in CUTS))
        for v in VARIANTS:
            row = ""
            for i in range(len(CUTS)):
                m = np.mean([r["var"][v]["recall"][i] for r in sel], 0)
                t = np.sum([r["var"][v]["tracks"][i] for r in sel], 0)
                row += f"{' / '.join(f'{q:.2f}' for q in m) + ' | ' + '/'.join(map(str, t)):>42}"
            print(f"  {v:<12}{row}")
    print("\n=== 4. Medium streaks kept by length, cut 20%: 4-15 px / 15-60 px / over 60 px ===")
    for r in res:
        print(f"  {r['day']:<9}" + "   ".join(f"{v}: " + " / ".join(f"{q:.2f}" for q in r["var"][v]["length"]) for v in ("now", "as-train")))
    print("\n  separation = AUC of found SNR 10-20 streaks against that day's own artefacts (1 = perfect, 0.5 = coin toss)")


if __name__ == "__main__":
    main()
