"""
Overnight pilot: does "clutter mixing" make the classifier hold up on days it has never seen?

    python pilot_v6.py --smoke                                  # 60 steps: checks that training runs
    python pilot_v6.py --data ../real_data/neossat              # 2 folds, 3000 steps each, then scores both

What changes against the Dec 17 leave-one-day-out models (same banks, start model, steps and seed):
  * Clutter mixing.  Half of the training cut-outs get a second, artefact-only cut-out added on top (rescaled so the
    noise stays at 1 sigma).  A streak lying in clutter stays labelled "real"; an artefact stays "artefact".
  * Bounded temperature.  The temperature is searched between 0.2 and 5 only, so one bad validation day cannot
    flatten every score (the 2026102 fold had 236.7).
Folds: 2026039 (loses the most on a normal day) and 2026265 (the comet day).
Test days are never read.  Nothing existing is overwritten: models go to runs/pilot_*, scores to lodo/pilot_*.
Finished steps are skipped if you start it again.
"""
import argparse
import glob
import json
import os
import subprocess
import sys

import numpy as np
import torch

import train

FOLDS = ("2026039", "2026265")
TEST_DAYS = ("2026021", "2026067", "2026248")
MIX_P, MIX_LO, MIX_HI = 0.5, 0.3, 1.0
_Base = train.StreamDataset


class MixStream(_Base):
    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        rng = np.random.default_rng(self.seed + 15485863 * ((info.id if info else 0) + 1))
        pool = []
        for x, y in super().__iter__():
            clean = x
            if len(pool) >= 32 and rng.random() < MIX_P:
                w = float(rng.uniform(MIX_LO, MIX_HI))
                n = torch.rot90(pool[int(rng.integers(len(pool)))], int(rng.integers(4)), (1, 2))
                x = ((x + w * n) / (1 + w * w) ** 0.5).clamp(-50, 50)
            if y == 0:                                   # keep unmixed artefacts only
                if len(pool) < 512:
                    pool.append(clean)
                else:
                    pool[int(rng.integers(512))] = clean
            yield x, y


def bounded_temperature(logits, y):
    t = torch.from_numpy(np.asarray(y)).long()
    grid = np.geomspace(0.2, 5.0, 161)
    loss = [float(torch.nn.functional.cross_entropy(logits / T, t)) for T in grid]
    T = float(grid[int(np.argmin(loss))])
    if T in (grid[0], grid[-1]):
        print(f"WARNING: temperature stopped at its limit ({T:.2f}): the validation day fits this model badly")
    return T


def train_one(argv):
    train.StreamDataset = MixStream
    train.fit_temperature = bounded_temperature
    sys.argv = ["train.py"] + argv
    train.main()


def bank(day, kind):
    b = sorted(glob.glob(f"lodo/banks/lodo_{day}_{kind}*"))
    if len(b) != 1:
        raise SystemExit(f"expected one lodo/banks/lodo_{day}_{kind}* folder, found {b}")
    if any(t in b[0] for t in TEST_DAYS):
        raise SystemExit(f"test day in {b[0]}")
    return b[0]


def fit(day, name, steps, log):
    cmd = [sys.executable, os.path.abspath(__file__), "--train-one", "--name", name, "--seed", "0", "--front-end", "v5",
           "--steps", str(steps), "--lr", "0.0003", "--real-bank", bank(day, "train"), "--real-frac", "0.5",
           "--real-val", bank(day, "val"), "--init", "runs/run1/model.pt"]
    with open(log, "w") as fh:
        if subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT).returncode:
            with open(log) as f2:
                print("".join(f2.readlines()[-15:]))
            raise SystemExit(f"training failed, see {log}")


def read(path):
    """Per cut (tightest first): false tracks at 3/4/5 frames and recall per bin.  Order as written by real_eval.py."""
    with open(path) as fh:
        r = json.load(fh)
    n = [q["false_tracks"] for q in r["false_alarms"]["table"]][3:]
    st = list(r["injection"]["stages"].values())[1:]
    return [(n[3 * i:3 * i + 3], [s[b]["recall"] for b in ("7-10", "10-20", "20-up")]) for i, s in enumerate(st)]


def main():
    if "--train-one" in sys.argv:
        return train_one([a for a in sys.argv[1:] if a != "--train-one"])
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    if args.smoke:
        fit(FOLDS[0], "pilot_smoke", 60, "lodo/logs/pilot_smoke.log")
        print("SMOKE TEST OK")
        return
    if not args.data:
        raise SystemExit("add --data ../real_data/neossat")
    import diagnose_lodo as dl
    with np.load(sorted(glob.glob("data_cache/test_*_seed2002_line5.npz"))[0]) as z:
        neg = z["x"][z["y"] == 0]
    cuts = [float((dl.scores("runs/ens_v5/terranova_classifier.onnx", neg) >= 0.35).mean()), 0.2, 0.3, 0.4, 0.6]
    for d in FOLDS:
        onnx = f"runs/pilot_{d}_s0/terranova_classifier.onnx"
        if not os.path.exists(onnx):
            print(f"training without {d} ...", flush=True)
            fit(d, f"pilot_{d}_s0", args.steps, f"lodo/logs/pilot_{d}.log")
        out = f"lodo/pilot_{d}.json"
        if not os.path.exists(out):
            p = dl.scores(onnx, neg).astype(float)
            grid = ",".join(["0"] + [repr(float(np.quantile(p, 1 - c))) for c in cuts])
            cmd = [sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "real_eval.py"), "--dir", os.path.join(args.data, d), "--front-end", "v5", "--onnx", onnx,
                   "--p-grid", grid, "--confirm-grid", "3,4,5", "--inject", "1000", "--workers", str(args.workers), "--out", out]
            with open(f"lodo/logs/pilot_{d}_eval.log", "w") as fh:
                if subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT).returncode:
                    raise SystemExit(f"scoring failed, see lodo/logs/pilot_{d}_eval.log")
        with open(f"runs/pilot_{d}_s0/model_card.json") as fh:
            T = json.load(fh)["temperature"]
        print(f"\n=== {d}, never seen in training (new temperature {T:.2f}) ===")
        print(f"  {'cut':<6}{'OLD false 3/4/5fr':>19}{'7-10':>7}{'10-20':>7}{'20+':>6}   |{'NEW false 3/4/5fr':>19}{'7-10':>7}{'10-20':>7}{'20+':>6}")
        for c, (fo, ro), (fn, rn) in zip(cuts, read(f"lodo/sweep_{d}.json"), read(out)):
            print(f"  {c:<6.0%}{'/'.join(map(str, fo)):>19}{ro[0]:>7.2f}{ro[1]:>7.2f}{ro[2]:>6.2f}   |"
                  f"{'/'.join(map(str, fn)):>19}{rn[0]:>7.2f}{rn[1]:>7.2f}{rn[2]:>6.2f}", flush=True)
    print("\nCompare rows with similar false tracks, not only rows with the same cut.")


if __name__ == "__main__":
    main()
