"""
Leave-one-day-out (LODO) evaluation: a false-alarm and recall estimate from ALL your non-test days instead of
the 2 validation days, and the operating point p chosen from it.

Why: on 2 validation days (56 difference frames) 0 false tracks gives a 95% upper bound of 5.4 per 100 frames,
and 0 vs 1 false track cannot be told apart; day 2026046 is also clearly harder than 2026270.  With 7 days
(~240 difference frames) the bound drops to ~1.3 per 100 frames, and the spread of SNR50 across days says how
consistent the pipeline is from one day to the next.

For each day D of --days, one fold:
    train on the other days except one (the fold's inner validation day V, chosen in turn), validate on V
    (checkpoint, temperature), then run real_eval.py on D, a day this fold's model has never seen.
Pooled over folds: false tracks per setting on every held-out frame, recall per SNR bin, SNR50 per day.
The operating point is the lowest p with 0 pooled false tracks (as UPGRADE.md step 7), reported together
with its neighbours so you can see how thin the margin is.

    python lodo.py --days $R/2026001 $R/2026039 $R/2026040 $R/2026102 $R/2026265 $R/2026046 $R/2026270 \
        --front-end v5 --init runs/run1/model.pt --dry-run            # print every command first
    python lodo.py ... (same)                                         # run; resumable (finished steps are skipped)
    python lodo.py ... --aggregate-only                               # re-make the summary from finished folds

NEVER pass a test day (2026021, 2026067, 2026248).  The script refuses days listed in --test-days.
Cost: one training run per fold (about 1 hour each on an M2 at --steps 3000) plus real_eval.py per day.
Caveat to state: the chosen p is measured for models trained this way on 5 days; the final model is trained on
the usual split, so it is a slightly different model.  This is the standard cross-validation compromise.
"""
import argparse
import glob
import json
import os
import shlex
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BINS = ["3-5", "5-7", "7-10", "10-20", "20-up"]


def poisson_upper(k, cl=0.95):
    from scipy.stats import chi2
    return chi2.ppf(cl, 2 * (k + 1)) / 2


def day_label(d):
    return os.path.basename(os.path.normpath(d))


def run(cmd, log, dry):
    print("  $ " + " ".join(shlex.quote(c) for c in cmd) + (f" > {log}" if log else ""))
    if dry:
        return 0
    t0 = time.time()
    with open(log, "w") if log else open(os.devnull, "w") as fh:
        r = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, cwd=os.getcwd())
    print(f"    exit {r.returncode} after {(time.time() - t0) / 60:.1f} min" + (f" (log {log})" if log else ""))
    if r.returncode:
        raise SystemExit(f"step failed: see {log}")
    return r.returncode


def folds(days):
    """Fold i: held-out day i, inner validation day i+1 (cyclic), training = the rest."""
    n = len(days)
    out = []
    for i, d in enumerate(days):
        v = days[(i + 1) % n]
        out.append(dict(held=d, val=v, train=[x for x in days if x not in (d, v)]))
    return out


def fold_steps(f, args):
    py = sys.executable
    w = args.work
    hl, vl = day_label(f["held"]), day_label(f["val"])
    tag = f"lodo_{hl}"
    steps = []
    btrain, bval = f"{w}/banks/{tag}_train", f"{w}/banks/{tag}_val_{vl}"
    steps.append(("bank train", f"{btrain}/meta.json",
                  [py, os.path.join(HERE, "real_bank.py")] + sum((["--dir", d] for d in f["train"]), [])
                  + ["--product", args.product, "--out", btrain], f"{w}/logs/{tag}_bank_train.log"))
    steps.append(("bank val", f"{bval}/meta.json",
                  [py, os.path.join(HERE, "real_bank.py"), "--dir", f["val"], "--product", args.product, "--out", bval],
                  f"{w}/logs/{tag}_bank_val.log"))
    runs = []
    for s in args.seeds:
        name = f"{tag}_s{s}"
        runs.append(f"runs/{name}")
        cmd = [py, os.path.join(HERE, "train.py"), "--name", name, "--seed", str(s), "--front-end", args.front_end,
               "--steps", str(args.steps), "--lr", str(args.lr), "--real-bank", btrain, "--real-frac",
               str(args.real_frac), "--real-val", bval]
        if args.init:
            cmd += ["--init", args.init]
        if args.extra_train:
            cmd += shlex.split(args.extra_train)
        steps.append((f"train seed {s}", f"runs/{name}/terranova_classifier.onnx", cmd, f"{w}/logs/{name}.log"))
    onnx = f"runs/{tag}_s{args.seeds[0]}/terranova_classifier.onnx"
    if len(args.seeds) > 1:
        ens = f"runs/{tag}_ens"
        steps.append(("ensemble", f"{ens}/terranova_classifier.onnx",
                      [py, os.path.join(HERE, "ensemble.py"), "--runs"] + runs + ["--out", ens, "--calib",
                       f"data_cache/realval_{os.path.basename(bval)}_{args.real_n}_seed3003_{args.detector}.npz"],
                      f"{w}/logs/{tag}_ens.log"))
        onnx = f"{ens}/terranova_classifier.onnx"
    ev = f"{w}/eval_{hl}.json"
    steps.append(("evaluate held-out day", ev,
                  [py, os.path.join(HERE, "real_eval.py"), "--dir", f["held"], "--product", args.product,
                   "--front-end", args.front_end, "--onnx", onnx, "--p-grid", args.p_grid, "--confirm-grid",
                   args.confirm_grid, "--inject", str(args.inject), "--repeat", str(args.repeat), "--out", ev],
                  f"{w}/logs/{tag}_eval.log"))
    return steps


# ---------------------------------------------------------------------- aggregation
def aggregate(args):
    files = sorted(glob.glob(os.path.join(args.work, "eval_*.json")))
    if not files:
        raise SystemExit(f"no finished folds in {args.work} (eval_*.json)")
    fa, frames, rec, snr50, per_day = {}, 0, {}, {}, []
    for fp in files:
        with open(fp) as fh:
            r = json.load(fh)
        day = os.path.basename(fp)[5:-5]
        row = dict(day=day)
        if "false_alarms" in r:
            n = r["false_alarms"]["diff_frames"]
            frames += n
            row["diff_frames"] = n
            for t in r["false_alarms"]["table"]:
                fa[t["setting"]] = fa.get(t["setting"], 0) + int(t["false_tracks"])
                row[t["setting"]] = int(t["false_tracks"])
        inj = r.get("injection") or {}
        for stage, js in (inj.get("stages") or {}).items():
            for b in BINS:
                c = js.get(b)
                if c and c.get("n"):
                    a = rec.setdefault(stage, {}).setdefault(b, [0.0, 0])
                    a[0] += (c["recall"] if c["recall"] is not None else 0.0) * c["n"]
                    a[1] += c["n"]
            v = (js.get("snr50") or {}).get("value")
            if v is not None:
                snr50.setdefault(stage, []).append(float(v))
                row[f"snr50 {stage}"] = float(v)
        per_day.append(row)

    settings = sorted(fa, key=lambda k: (int(k.split("/")[1][:-2]), float(k.split("/")[0][3:])))
    lines = [f"# Leave-one-day-out summary ({time.strftime('%Y-%m-%d')})", "",
             f"{len(files)} held-out days, {frames} difference frames, front end {args.front_end}. "
             f"Each day was evaluated with a model that never saw it.", "",
             "## False tracks, pooled over held-out days", "",
             "| setting | false tracks | per 100 frames | 95% upper / 100 frames |", "|---|---|---|---|"]
    for k in settings:
        n = fa[k]
        lines.append(f"| {k} | {n} | {100 * n / max(frames, 1):.2f} | {100 * poisson_upper(n) / max(frames, 1):.2f} |")
    choice = None
    for nc in sorted({k.split('/')[1] for k in settings}):
        ps = sorted((float(k.split("/")[0][3:]), fa[k]) for k in settings if k.endswith("/" + nc))
        # lowest p from which every higher p also has 0 (tracking can make the counts non-monotonic)
        zero = [p for i, (p, n) in enumerate(ps) if p > 0 and all(m == 0 for _, m in ps[i:])]
        if zero:
            p0 = min(zero)
            below = [n for p, n in ps if p < p0 and p > 0]
            lines += ["", f"**Operating point ({nc} confirmation): p >= {p0:g}**, the lowest p with 0 pooled false tracks"
                      + (f"; the next lower p had {below[-1]} false track(s)." if below else ".")]
            if nc == "3fr":
                choice = p0
    lines += ["", "## Recall per SNR bin, pooled (chance-corrected, weighted by streaks per day)", "",
              "| stage | " + " | ".join(BINS) + " | SNR50 per day (mean, spread) |", "|---|" + "---|" * (len(BINS) + 1)]
    for stage in sorted(rec, key=lambda s: (s != "candidates", s)):
        cells = [f"{rec[stage][b][0] / rec[stage][b][1]:.2f}" if b in rec[stage] and rec[stage][b][1] else "-" for b in BINS]
        v = np.array(snr50.get(stage, []), float)
        v = v[np.isfinite(v) & (v < 1e3)]
        sp = f"{v.mean():.1f} ({v.std():.1f})" if len(v) else "-"
        lines.append(f"| {stage} | " + " | ".join(cells) + f" | {sp} |")
    lines += ["", "## Per day", "", "```", json.dumps(per_day, indent=1), "```", "",
              "Read: a day whose SNR50 is far from the others, or that holds most of the false tracks, is where to "
              "look next (open its frames in the studio).  Final numbers still come from ONE run on the locked "
              "test days."]
    md = os.path.join(args.work, "lodo_summary.md")
    with open(md, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    with open(os.path.join(args.work, "lodo_summary.json"), "w") as fh:
        json.dump(dict(frames=frames, false_tracks=fa, recall={s: {b: v[0] / v[1] for b, v in d.items() if v[1]}
                                                               for s, d in rec.items()},
                       snr50_per_day=snr50, per_day=per_day, operating_point_3fr=choice), fh, indent=1)
    print("\n".join(lines[:12 + len(settings)]))
    print(f"\nsaved {md}")
    return choice


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--days", nargs="+", required=True, help="day folders (train + validation days, never test)")
    ap.add_argument("--test-days", default="2026021,2026067,2026248", help="refused if passed in --days")
    ap.add_argument("--front-end", default="v5", choices=("v3", "v4", "v5"))
    ap.add_argument("--product", default="cor")
    ap.add_argument("--init", help="model.pt to fine-tune from, e.g. runs/run1/model.pt")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0], help="one seed per fold by default (3 = ensemble)")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--real-frac", type=float, default=0.5)
    ap.add_argument("--real-n", type=int, default=3000)
    ap.add_argument("--extra-train", default="", help='extra train.py arguments, e.g. "--hard-neg hn.npz"')
    ap.add_argument("--p-grid", default="0,0.2,0.25,0.3,0.35,0.4,0.5")
    ap.add_argument("--confirm-grid", default="3,4")
    ap.add_argument("--inject", type=int, default=2000)
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--work", default="lodo")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--aggregate-only", action="store_true")
    args = ap.parse_args()
    args.detector = {"v3": "line3", "v4": "line4", "v5": "line5"}[args.front_end]
    if "--hard-neg" in args.extra_train:
        print("NOTE: hard negatives mined on a day that is held out in a fold leak into that fold.  Mine them "
              "per fold, or leave --hard-neg out of the LODO run.")
    bad = [d for d in args.days if day_label(d) in args.test_days.split(",")]
    if bad:
        raise SystemExit(f"test day(s) in --days: {bad}.  The test days are only for the single final run.")
    if len(args.days) < 3:
        raise SystemExit("need at least 3 days (held-out, inner validation, >= 1 training)")
    if args.aggregate_only:
        aggregate(args)
        return
    for sub in ("banks", "logs"):
        os.makedirs(os.path.join(args.work, sub), exist_ok=True)
    fl = folds(args.days)
    print(f"{len(fl)} folds, front end {args.front_end}, seeds {args.seeds}, {args.steps} steps each"
          + (" (dry run)" if args.dry_run else ""))
    for i, f in enumerate(fl):
        print(f"\nfold {i + 1}/{len(fl)}: hold out {day_label(f['held'])}, validate on {day_label(f['val'])}, "
              f"train on {', '.join(day_label(d) for d in f['train'])}")
        for what, done_file, cmd, log in fold_steps(f, args):
            if os.path.exists(done_file) and not args.dry_run:
                print(f"  {what}: done ({done_file})")
                continue
            run(cmd, log, args.dry_run)
    if not args.dry_run:
        aggregate(args)


if __name__ == "__main__":
    main()
