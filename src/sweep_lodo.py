"""
How much recall can be won back without retraining?  Looser classifier cut + more frames to confirm.
Trains nothing; uses only the leave-one-day-out models on the day each one never saw; test days are refused.
Needs diagnose_days.py and diagnose_lodo.py.

    python sweep_lodo.py --data ../real_data/neossat

"Cut 12%" = the p that lets 12% of simulated artefacts through (what ens_v5 does at p >= 0.35).  Each fold gets its own
p for each cut, so the folds are comparable whatever their temperature is.  Results: lodo/sweep_<day>.json.
"""
import argparse
import glob
import json
import os
import subprocess
import sys

import numpy as np

import diagnose_lodo as dl

COMET = "2026265"
BINS = ("7-10", "10-20", "20-up")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--ref", default="runs/ens_v5/terranova_classifier.onnx")
    ap.add_argument("--p", type=float, default=0.35)
    ap.add_argument("--cuts", default="0.2,0.3,0.4,0.6", help="shares of artefacts passed, besides the reference")
    ap.add_argument("--inject", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    days = sorted(os.path.basename(f)[5:-3] for f in glob.glob("runs/lodo_*_s0"))
    if not days or any(t in d for d in days for t in dl.TEST_DAYS):
        raise SystemExit(f"no fold models, or a test day among them: {days}")
    with np.load(sorted(glob.glob("data_cache/test_*_seed2002_line5.npz"))[0]) as z:
        x, y = z["x"], z["y"]
    neg = x[y == 0]
    ref = float((dl.scores(args.ref, neg) >= args.p).mean())
    cuts = [ref] + [float(c) for c in args.cuts.split(",") if float(c) > ref]

    res = {}
    for d in days:
        onnx = f"runs/lodo_{d}_s0/terranova_classifier.onnx"
        p = dl.scores(onnx, neg).astype(float)
        thr = [float(np.quantile(p, 1 - c)) for c in cuts]                    # falling p, loosening cut
        if len({f"{t:g}" for t in thr} | {"0"}) < len(thr) + 1:
            print(f"{d}: thresholds too close together to tell apart, skipped: {thr}")
            continue
        out, log = f"lodo/sweep_{d}.json", f"lodo/sweep_{d}.log"
        cmd = [sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "real_eval.py"), "--dir", os.path.join(args.data, d), "--front-end", "v5", "--onnx", onnx,
               "--p-grid", ",".join(["0"] + [repr(t) for t in thr]), "--confirm-grid", "3,4,5",
               "--inject", str(args.inject), "--workers", str(args.workers), "--out", out]
        with open(log, "w") as fh:
            if subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT).returncode:
                print(f"{d}: FAILED, see {log}")
                continue
        with open(out) as fh:
            r = json.load(fh)
        n = {q["setting"]: q["false_tracks"] for q in r["false_alarms"]["table"]}
        st = r["injection"]["stages"]
        res[d] = dict(frames=r["false_alarms"]["diff_frames"],
                      ft=[[n[f"p>={t:g}/{c}fr"] for c in (3, 4, 5)] for t in thr],
                      rec=[[st[f"p>={t:g}"][b]["recall"] for b in BINS] for t in thr],
                      s50=[st[f"p>={t:g}"]["snr50"]["value"] for t in thr],
                      cand=[st["candidates"][b]["recall"] for b in BINS])
        print(f"{d} done", flush=True)

    norm = [d for d in res if d != COMET]
    if not norm:
        raise SystemExit("no finished day")
    fr = sum(res[d]["frames"] for d in norm)
    print(f"\n=== 1. All days except the comet day ({len(norm)} days, {fr} difference frames) ===")
    print(f"  {'cut':<11}{'false tracks 3fr / 4fr / 5fr':>30}{'recall 7-10':>13}{'10-20':>8}{'20+':>7}{'worst day 10-20':>18}{'SNR50 median':>14}")
    for i, c in enumerate(cuts):
        ft = np.sum([res[d]["ft"][i] for d in norm], 0)
        R = np.array([res[d]["rec"][i] for d in norm], float)
        m = R.mean(0)
        print(f"  {c:<11.0%}{' / '.join(map(str, ft)):>30}{m[0]:>13.2f}{m[1]:>8.2f}{m[2]:>7.2f}{R[:, 1].min():>18.2f}"
              f"{np.median([res[d]['s50'][i] for d in norm]):>14.1f}")
    m = np.mean([res[d]["cand"] for d in norm], 0)
    print(f"  {'(ceiling)':<11}{'candidate stage alone':>30}{m[0]:>13.2f}{m[1]:>8.2f}{m[2]:>7.2f}")
    print("\n=== 2. Each day: false tracks 3fr/4fr/5fr | recall SNR 10-20 ===")
    print(f"  {'day':<9}" + "".join(f"{'cut ' + format(c, '.0%'):>22}" for c in cuts))
    for d, r in res.items():
        print(f"  {d:<9}" + "".join(f"{'/'.join(map(str, r['ft'][i])) + ' | ' + format(r['rec'][i][1], '.2f'):>22}" for i in range(len(cuts))))
    print("\n  Recall is per frame.  More confirmation frames cut false tracks but also need the object to be seen more times.")


if __name__ == "__main__":
    main()
