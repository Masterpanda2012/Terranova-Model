"""
Length + brightness add-on for the classifier (Dec 27, 2026).  The CNN is unchanged.

    python addon.py build                      # fit, pick the cutoff, check on the 2 validation days
    python addon.py eval ADDON.json ...        # real_eval.py with the add-on; "..." = real_eval.py arguments

p_new = sigmoid( b0 + b . features ), features = CNN score, log length, log SNR and their products (7 terms).
Fitted on the leave-one-day-out scores saved by fusion_test.py: each day was scored by a CNN that never saw it.
The comet day (2026265) is never used in a fit.  Test days are refused.
Two versions are written to runs/ens_v5_addon/:
    addon_check.json   fitted WITHOUT the validation days 2026046 and 2026270: used for the check below
    addon.json         fitted on all six normal days: the one to fly if the check passes
In other code: import addon; addon.install("runs/ens_v5_addon/addon.json") before scoring.
"""
import glob
import json
import os
import subprocess
import sys

import numpy as np

import terranova_reality_checks as rc

ENS, OUT = "runs/ens_v5/terranova_classifier.onnx", "runs/ens_v5_addon"
VAL, COMET = ("2026046", "2026270"), "2026265"
TEST_DAYS = ("2026021", "2026067", "2026248")
_score = rc.OnnxModel.score


def features(z, length, snr):
    z, L, S = np.clip(z, -6, 12), np.log(np.asarray(length, float) + 1), np.log(np.maximum(snr, 1e-3))
    return np.stack([z, L, S, L * L, S * S, L * S, z * L], 1)


def combine(a, z, length, snr):
    """Log-odds of 'real' from the temperature-free CNN score z."""
    return a["b"][0] + ((features(z, length, snr) - np.array(a["mu"])) / np.array(a["sd"])) @ np.array(a["b"][1:])


def logit(p):
    p = np.clip(np.asarray(p, float), 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


def install(path):
    """From here on every rc.OnnxModel returns the add-on's p."""
    with open(path) as fh:
        a = json.load(fh)

    def score(self, cur, prev_s, diff, sigma, cands, cut):
        p = _score(self, cur, prev_s, diff, sigma, cands, cut)
        if not len(cands):
            return p
        z = (logit(p) - a["q88"]) / (a["q88"] - a["q50"])
        return 1 / (1 + np.exp(-np.clip(combine(a, z, [c["length"] for c in cands], [c["snr"] for c in cands]), -30, 30)))
    rc.OnnxModel.score = score


if __name__ in ("__main__", "__mp_main__") and os.environ.get("TERRANOVA_ADDON"):
    install(os.environ["TERRANOVA_ADDON"])                    # also reached by real_eval.py's worker processes


def evaluate(path, argv, **kw):
    if any(t in a for a in argv for t in TEST_DAYS) and os.environ.get("TERRANOVA_FINAL") != "1":
        raise SystemExit("test day refused: the test days are for the single final run")
    return subprocess.run([sys.executable, os.path.abspath(__file__), "_run"] + argv, env={**os.environ, "TERRANOVA_ADDON": path}, **kw)


def build():
    import frontend_v4
    frontend_v4.use("v5")
    import onnxruntime as ort
    import fusion_test as ft
    D = {}
    for f in sorted(glob.glob("lodo/fusion_2*.npz")):
        with np.load(f) as z:
            D[os.path.basename(f)[7:-4]] = {k: z[k] for k in z.files}
    if len(D) != 7 or any(t in D for t in TEST_DAYS):
        raise SystemExit(f"expected the 7 non-test days in lodo/fusion_*.npz, found {sorted(D)}")
    s = ort.InferenceSession(ENS, providers=["CPUExecutionProvider"])
    with np.load(sorted(glob.glob("data_cache/test_*_seed2002_line5.npz"))[0]) as z:
        x = z["x"][z["y"] == 0]
    l0 = logit(np.concatenate([s.run(None, {s.get_inputs()[0].name: x[i:i + 512].astype(np.float32)})[0][:, 1] for i in range(0, len(x), 512)]))
    q50, q88 = np.quantile(l0, [0.5, 0.88])
    os.makedirs(OUT, exist_ok=True)

    def fit(days, name):
        X, y, w = [], [], []
        for d in days:
            R = D[d]["raw"]
            neg, pos = R[:, 0] == 0, R[:, 0] == 1
            pos[pos] = D[d]["streaks"][R[pos, 1].astype(int), 0] >= 5
            for m, lab in ((neg, 0.0), (pos, 1.0)):
                if m.any():
                    X.append(features(R[m, 7], R[m, 5], R[m, 4]))
                    y.append(np.full(m.sum(), lab))
                    w.append(np.full(m.sum(), 1 / m.sum()))
        X = np.concatenate(X)
        f = ft.fit_logistic(X, np.concatenate(y), np.concatenate(w))
        mu, sd = X.mean(0), X.std(0) + 1e-9
        b0 = float(f(mu[None])[0])
        b = [float(f((mu + sd * e)[None])[0]) - b0 for e in np.eye(len(mu))]
        a = dict(b=[b0] + b, mu=mu.tolist(), sd=sd.tolist(), q50=float(q50), q88=float(q88), fitted_on=list(days), cnn=ENS)
        assert np.allclose(combine(a, X[:50, 0], np.exp(X[:50, 1]) - 1, np.exp(X[:50, 2])), f(X[:50]), atol=1e-6)
        return a
    norm = [d for d in D if d != COMET]
    final, check = fit(norm, "addon"), fit([d for d in norm if d not in VAL], "addon_check")
    sc = {d: combine(final, D[d]["raw"][:, 7], D[d]["raw"][:, 5], D[d]["raw"][:, 4]) for d in D}
    pool, cut = np.concatenate([sc[d][D[d]["raw"][:, 0] == 0] for d in norm]), {}
    for lim in (0, 2, 7):
        for u in np.quantile(pool, 1 - np.geomspace(0.0005, 0.7, 60)):
            if sum(ft.false_tracks(D[d], "raw", sc[d], u) for d in norm) > lim:
                break
            cut[lim] = float(1 / (1 + np.exp(-u)))
    if 2 not in cut:
        raise SystemExit("no cutoff reaches 2 false tracks")
    for a, n in ((final, "addon"), (check, "addon_check")):
        a["threshold"], a["cutoffs_by_false_tracks"] = cut[2], cut
        with open(f"{OUT}/{n}.json", "w") as fh:
            json.dump(a, fh, indent=1)
    print("cutoffs from the six normal days (false tracks allowed: p): " + ", ".join(f"{k}: {v:.4f}" for k, v in cut.items()), flush=True)
    grid = sorted({round(v, 5) for v in cut.values()})
    data = sys.argv[2] if len(sys.argv) > 2 else "../real_data/neossat"
    argv = sum((["--dir", os.path.join(data, d)] for d in VAL), []) + ["--front-end", "v5", "--onnx", ENS, "--inject", "3000", "--repeat", "2",
            "--workers", "6", "--p-grid", ",".join(["0"] + [repr(g) for g in grid]), "--out", "val_v5_addon.json"]
    with open("val_v5_addon.log", "w") as fh:
        if evaluate(f"{OUT}/addon_check.json", argv, stdout=fh, stderr=subprocess.STDOUT).returncode:
            raise SystemExit("evaluation failed, see val_v5_addon.log")
    with open("val_v5_addon.json") as fh:
        r = json.load(fh)
    n = {q["setting"]: q["false_tracks"] for q in r["false_alarms"]["table"]}
    print(f"\n=== Validation days {' + '.join(VAL)}, {r['false_alarms']['diff_frames']} difference frames (add-on fitted without them) ===")
    print(f"  {'setting':<30}{'false 3fr / 4fr':>17}{'SNR50 [95% CI]':>22}{'SNR90':>7}{'7-10':>7}{'10-20':>7}{'20+':>7}")
    print(f"  {'ens_v5, p>=0.35 (Dec 15)':<30}{'0 / 0':>17}{'11.4':>22}{'18.5':>7}{'0.23':>7}{'0.71':>7}{'0.98':>7}")
    for g in grid:
        q, k = r["injection"]["stages"][f"p>={g:g}"], f"p>={g:g}"
        c = q["snr50"]
        name = f"with add-on, p>={g:.3f}" + ("  <- chosen" if g == round(cut[2], 5) else "")
        ci = f"{c['value']:.1f} [{c['lo']:.1f}, {c['hi']:.1f}]"
        fa = f"{n[k + '/3fr']} / {n[k + '/4fr']}"
        print(f"  {name:<30}{fa:>17}{ci:>22}{q['snr90']['value']:>7.1f}"
              + "".join(f"{q[b]['recall']:>7.2f}" for b in ("7-10", "10-20", "20-up")))


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "build":
        build()
    elif mode == "eval":
        sys.exit(evaluate(sys.argv[2], sys.argv[3:]).returncode)
    elif mode == "_run":
        import real_eval
        sys.argv = ["real_eval.py"] + sys.argv[2:]
        real_eval.main()
    else:
        print(__doc__)
