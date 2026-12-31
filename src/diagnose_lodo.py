"""
Follow-up to diagnose_days.py (Dec 25, 2026).  Trains nothing, never opens a test day.

    python diagnose_lodo.py --data ../real_data/neossat

2. Matched thresholds.  The leave-one-day-out models have temperatures from 0.28 to 237, so p >= 0.35 means a
   different cut for each of them.  For every fold this finds the p that lets through the same share of artefacts
   as the reference model (ens_v5) does at p >= 0.35, on one common simulated set.
3. Re-scores each held-out day at its matched p (real_eval.py; results in lodo/matched_<day>.json).
1. (printed first) Bad days: noise level, bright difference pixels, motion of the false tracks, and a second star-motion test with
   the fixed detector pattern removed.
"""
import argparse
import glob
import json
import os
import subprocess
import sys

import numpy as np

import diagnose_days as dd

TEST_DAYS = dd.TEST_DAYS


def scores(onnx, x):
    import onnxruntime as ort
    s = ort.InferenceSession(onnx, providers=["CPUExecutionProvider"])
    n = s.get_inputs()[0].name
    return np.concatenate([s.run(None, {n: x[i:i + 512].astype(np.float32)})[0][:, 1] for i in range(0, len(x), 512)])


def matched(args, days):
    print("=== 2. Matched thresholds ===")
    c = sorted(glob.glob("data_cache/test_*_seed2002_line5.npz"))
    if not c:
        raise SystemExit("no data_cache/test_*_seed2002_line5.npz; paste `ls data_cache` in the chat")
    with np.load(c[0]) as z:
        x, y = z["x"], z["y"]
    ref = scores(args.ref, x)
    fpr = float((ref[y == 0] >= args.p).mean())
    print(f"  common set {c[0]}: {int((y == 0).sum())} artefacts, {int((y == 1).sum())} streaks (all SNR)")
    print(f"  reference {args.ref}: p >= {args.p:g} passes {fpr:.1%} of artefacts, {(ref[y == 1] >= args.p).mean():.1%} of streaks")
    print(f"  {'held-out day':<14}{'artefacts passed at p>=' + format(args.p, 'g'):>32}{'matched p':>12}{'streaks kept there':>20}")
    out = {}
    for d in days:
        p = scores(f"runs/lodo_{d}_s0/terranova_classifier.onnx", x).astype(float)
        t = float(np.quantile(p[y == 0], 1 - fpr))
        out[d] = t
        print(f"  {d:<14}{(p[y == 0] >= args.p).mean():>32.1%}{t:>12.5f}{(p[y == 1] >= t).mean():>20.1%}")
    return out


def rescore(args, thr):
    print("\n=== 3. Held-out days at the matched threshold (3-frame confirmation) ===", flush=True)
    rows = []
    for d, t in thr.items():
        out, log = f"lodo/matched_{d}.json", f"lodo/matched_{d}.log"
        cmd = [sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "real_eval.py"), "--dir", os.path.join(args.data, d), "--front-end", "v5",
               "--onnx", f"runs/lodo_{d}_s0/terranova_classifier.onnx", "--p-grid", f"0,{t!r}", "--confirm-grid", "3,4",
               "--inject", str(args.inject), "--workers", str(args.workers), "--out", out]
        with open(log, "w") as fh:
            if subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT).returncode:
                print(f"  {d}: FAILED, see {log}")
                continue
        with open(out) as fh:
            r = json.load(fh)
        fa = r["false_alarms"]
        n = {q["setting"]: q["false_tracks"] for q in fa["table"]}
        k = [k for k in n if k.endswith("/3fr") and not k.startswith("p>=0/")][0]
        st = r["injection"]["stages"]
        s50 = [v["snr50"]["value"] for v in st.values()]
        old = "-"
        if os.path.exists(f"lodo/eval_{d}.json"):
            with open(f"lodo/eval_{d}.json") as fh:
                old = {q["setting"]: q["false_tracks"] for q in json.load(fh)["false_alarms"]["table"]}.get(f"p>={args.p:g}/3fr", "-")
        rows.append((d, fa["diff_frames"], n["p>=0/3fr"], old, n[k], n[k[:-3] + "4fr"], s50[0], s50[-1]))
    print(f"  {'day':<9}{'frames':>7}{'no classifier':>15}{'old p>=' + format(args.p, 'g'):>13}{'MATCHED':>9}{'4-frame':>9}"
          f"{'SNR50 cand':>12}{'SNR50 matched':>15}")
    for r in rows:
        print(f"  {r[0]:<9}{r[1]:>7}{r[2]:>15}{r[3]!s:>13}{r[4]:>9}{r[5]:>9}{r[6]:>12.1f}{r[7]:>15.1f}")


def star_test(seq):
    """Remove everything fixed on the detector (median of the other frames), then look for a shared offset
    between consecutive frames.  Fixed stars and warm pixels vanish; moving stars survive and vote together."""
    A = np.stack([f["a"] for f in seq])
    S = [dd.sources((A[i] - np.median(np.delete(A, i, 0), 0)).astype(np.float32)) for i in range(len(A))]
    v = [dd.vote(S[i - 1], S[i], 40.0) for i in range(1, len(S))]
    good = [q for q in v if dd.real(q) and np.hypot(q[0], q[1]) > 0.3]
    return good, len(v), np.median([len(s) for s in S])


def bad_days(args, days):
    print("\n=== 1. What is different about the bad days ===")
    for d in days:
        fs = [dd.load(f) for f in sorted(glob.glob(os.path.join(args.data, d, "*_cor.fits*")))]
        print(f"\n  {d}")
        for i, s in enumerate(dd.sequences(fs)):
            if "ACQUIRE" in s[0]["mode"] or np.mean([f["vel"] for f in s]) > 20 or len(s) < 4:
                continue
            bg = [np.median(f["a"]) for f in s]
            sg, hot = [], []
            for a, b in zip(s[:-1], s[1:]):
                q = b["a"] - a["a"]
                q = q - np.median(q)
                m = 1.4826 * np.median(np.abs(q)) + 1e-6
                sg.append(m)
                hot.append(int((np.abs(q) > 10 * m).sum()))
            g, n, ns = star_test(s)
            print(f"    seq {i} ({len(s)} frames, {s[0]['obj']}): background {np.median(bg):.0f} ADU ({min(bg):.0f}-{max(bg):.0f}), "
                  f"difference noise {np.median(sg):.1f} ADU ({min(sg):.1f}-{max(sg):.1f})")
            print(f"      pixels beyond 10 sigma per difference: median {np.median(hot):.0f}, max {max(hot)}")
            txt = (f"offset {np.median([q[0] for q in g]):+.2f}, {np.median([q[1] for q in g]):+.2f} px" if g else "no shared motion")
            print(f"      moving-star test: {len(g)} of {n} frame pairs show stars moving ({txt}; {ns:.0f} sources/frame left)")
        p = f"lodo/eval_{d}.json"
        if not os.path.exists(p):
            print(f"    no {p}")
            continue
        with open(p) as fh:
            al = json.load(fh)["false_alarms"]["per_day"][0]["alerts"].get("p>=0/3fr", [])
        al = [a for a in al if a["kind"] == "track"]
        if len(al) < 5:
            print(f"    false tracks without classifier: {len(al)}")
            continue
        V = np.array([(np.array(a["pts"][-1]) - a["pts"][0]) / (a["frames"][-1] - a["frames"][0]) for a in al])
        near = np.array([(np.hypot(*(V - v).T) <= 1.0).sum() for v in V])
        k = np.array([a["k"] for a in al])
        cnt = np.sort(np.bincount(k))[::-1]
        sp = np.hypot(*V.T)
        print(f"    false tracks without classifier: {len(al)}; speed median {np.median(sp):.1f} px/frame; "
              f"SNR median {np.median([a['snr'] for a in al]):.1f}")
        print(f"      same velocity (+-1 px/frame): {near.max() / len(al):.0%} at ({V[near.argmax()][0]:+.1f}, {V[near.argmax()][1]:+.1f}); "
              f"busiest 3 frames hold {cnt[:3].sum() / len(al):.0%}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--ref", default="runs/ens_v5/terranova_classifier.onnx")
    ap.add_argument("--p", type=float, default=0.35)
    ap.add_argument("--inject", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    days = sorted(os.path.basename(f)[5:-3] for f in glob.glob("runs/lodo_*_s0"))
    if not days or any(t in d for d in days for t in TEST_DAYS):
        raise SystemExit(f"no fold models, or a test day among them: {days}")
    bad_days(args, [d for d in ("2026040", "2026", "2026265") if d in days])
    print()
    rescore(args, matched(args, days))


if __name__ == "__main__":
    main()
