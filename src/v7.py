"""
v7 pilot: a classifier that SEES the whole streak and is TOLD its length and brightness.

    python v7.py --smoke                              # tiny run of every step
    python v7.py --data ../real_data/neossat          # 2 folds (2026039, 2026265), then the comparison

The candidate finder, the frames, the start model (run1), steps and seed are those of the Dec 17 leave-one-day-out models.
Only the classifier changes:
    input    64 px cut-out (as before) + the 128 px area around it at half resolution + candidate length and SNR
    network  two copies of the 23,714-parameter TinyCNN, one per view, joined by a small layer (~52,000 parameters)
    temperature searched between 0.2 and 5 only
Needs fusion_test.py and lodo/fusion_<day>.npz (same streaks, same candidates: a paired comparison).
Test days are never read.  Nothing is overwritten: runs/v7_*, data_cache_v7/, lodo/v7_*.  Finished steps are skipped.
"""
import argparse
import glob
import json
import os
import subprocess
import sys

import numpy as np

import terranova_reality_checks as rc

FOLDS = {"2026039": (1, 3, 9), "2026265": (4, 9, 22)}          # day: false-track limits to compare at
TEST_DAYS = ("2026021", "2026067", "2026248")

# ---- cut-outs with 8 channels.  Done at import, so worker processes (which import this file) do the same.
_near = rc.make_cutouts


def wide_cutouts(cur, prev_s, diff, sigma, cands, size=64, ch=3, clip=50.0):
    n = len(cands)
    out = np.zeros((n, 8, size, size), np.float32)
    if n:
        out[:, :3] = _near(cur, prev_s, diff, sigma, cands, size, 3, clip)
        w = _near(cur, prev_s, diff, sigma, cands, 2 * size, 3, clip)
        out[:, 3:6] = np.clip(w.reshape(n, 3, size, 2, size, 2).mean((3, 5)) * 2, -clip, clip)
        out[:, 6] = ((np.log([cd["length"] + 1 for cd in cands]) - 3) / 1.5)[:, None, None]
        out[:, 7] = (np.log([max(cd["snr"], 1e-3) for cd in cands]) - 2)[:, None, None]
    return out


if __name__ in ("__main__", "__mp_main__"):
    rc.make_cutouts = wide_cutouts

import torch                                                                    # noqa: E402
import torch.nn as nn                                                           # noqa: E402
import torch.nn.functional as F                                                 # noqa: E402

import train                                                                    # noqa: E402
from model import TinyCNN                                                       # noqa: E402

_Base, _fixed_set, _export = train.StreamDataset, train.fixed_set, torch.onnx.export


class V7Net(nn.Module):
    """Starts out giving exactly the answers of the model it is initialised from."""

    def __init__(self):
        super().__init__()
        self.near, self.wide = TinyCNN(), TinyCNN()
        self.join = nn.Sequential(nn.Linear(64 + 64 + 2, 32), nn.ReLU(), nn.Linear(32, 2))
        nn.init.zeros_(self.join[2].weight)
        nn.init.zeros_(self.join[2].bias)
        for p in self.wide.head.parameters():                                   # only the wide view's features are used
            p.requires_grad = False

    def forward(self, x):
        pool = lambda q: torch.flatten(F.adaptive_avg_pool2d(q, 1), 1)
        a, b = pool(self.near.features(x[:, :3])), pool(self.wide.features(x[:, 3:6]))
        return self.near.head(a) + self.join(torch.cat([a, b, x[:, 6:8, 0, 0]], 1))

    def load_state_dict(self, sd, *a, **k):
        if "features.0.weight" in sd:                                           # a plain TinyCNN: start both views from it
            self.near.load_state_dict(sd)
            return self.wide.load_state_dict(sd)
        return super().load_state_dict(sd, *a, **k)


class V7Stream(_Base):
    def _augment(self, x, rng):
        s = x[6:].copy()                                                        # length and SNR are not scaled
        y = np.array(_Base._augment(self, x, rng), np.float32)
        y[6:] = s
        return y


def bounded_temperature(logits, y):
    t = torch.from_numpy(np.asarray(y)).long()
    grid = np.geomspace(0.2, 5.0, 161)
    T = float(grid[int(np.argmin([float(F.cross_entropy(logits / q, t)) for q in grid]))])
    if T in (grid[0], grid[-1]):
        print(f"WARNING: temperature stopped at its limit ({T:.2f})")
    return T


def train_one(argv):
    def fixed(*a, **k):
        return _fixed_set(*a, **{**k, "cache": "data_cache_v7"})

    def export(net, dummy, *a, **k):
        return _export(net, torch.zeros(1, 8, 64, 64), *a, **k)
    train.TinyCNN, train.StreamDataset = V7Net, V7Stream
    train.fit_temperature, train.fixed_set, torch.onnx.export = bounded_temperature, fixed, export
    sys.argv = ["train.py"] + argv
    train.main()


def bank(day, kind):
    b = sorted(glob.glob(f"lodo/banks/lodo_{day}_{kind}*"))
    if len(b) != 1 or any(t in b[0] for t in TEST_DAYS):
        raise SystemExit(f"expected one lodo/banks/lodo_{day}_{kind}* folder without test days, found {b}")
    return b[0]


def fit(day, name, steps, extra=()):
    log = f"lodo/logs/{name}.log"
    cmd = [sys.executable, os.path.abspath(__file__), "--train-one", "--name", name, "--seed", "0", "--front-end", "v5",
           "--steps", str(steps), "--lr", "0.0003", "--real-bank", bank(day, "train"), "--real-frac", "0.5",
           "--real-val", bank(day, "val"), "--init", "runs/run1/model.pt", *extra]
    with open(log, "w") as fh:
        bad = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT).returncode
    if bad:
        with open(log) as fh:
            print("".join(fh.readlines()[-25:]))
        raise SystemExit(f"training failed, see {log}")


def score_day(day, data, onnx, n_inject=1000, max_pairs=0):
    """Same frames, streaks and candidates as fusion_test.py ('raw'), scored by the new model."""
    import frontend_v4
    frontend_v4.use("v5")
    rc.make_cutouts = wide_cutouts
    import onnxruntime as ort
    import real_eval as ev
    import terranova_real as tr
    import terranova_tracking as tt
    sess = ort.InferenceSession(onnx, providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0].name
    c = rc.CAMERAS["B 50mm f/1.4, 5.86um"]
    seqs = [s for s in ev.load_days([os.path.join(data, day)], "cor", 600.0)[0]["seqs"] if ev.steady(s, 20.0) and len(s) >= 2]
    reps = max(1, int(np.ceil(n_inject / 5 / sum(len(s) - 1 for s in seqs))))
    rng = np.random.default_rng(11)
    rows, n_st = [], 0
    for si, s in enumerate(seqs):
        ev.set_darks(s, "loo")
        ny, nx = s[0]["img"].shape
        z = np.zeros((ny, nx), np.float32)
        fe = tt.FrontEnd(c, s[0]["dark"], 0.0, model=None, detector="line")
        for k in range(1, len(s)):
            if max_pairs and k > max_pairs:
                break
            a, b = s[k - 1], s[k]
            mask = a["bad"] | b["bad"] | ev.border_mask((ny, nx), 8)
            prev = rc.calibrate_frame(a["img"], a["dark"], 40)
            nv = float(rc.noise_sigma(rc.calibrate_frame(b["img"], z, 40) - rc.calibrate_frame(a["img"], z, 40)) ** 2 / 2)

            def process(img):
                cur = rc.calibrate_frame(img, b["dark"], 40)
                diff = cur - prev
                sg = float(rc.noise_sigma(diff))
                cs = ev.keep_unmasked(tt._strip([dict(q, p=np.nan) for q in fe.candidates(diff, sg)]), mask)
                if not cs:
                    return cs, np.zeros(0)
                p = np.clip(sess.run(None, {inp: rc.make_cutouts(cur, prev, diff, sg, cs)})[0][:, 1].astype(float), 1e-7, 1 - 1e-7)
                return cs, np.log(p / (1 - p))
            cs, L = process(b["img"])
            rows += [[0, si * 1000 + k, cd["x"], cd["y"], l] for cd, l in zip(cs, L)]
            for _ in range(reps):
                st = []
                for q in tr.place_streaks(rng, nx, ny, 9, margin=30):
                    xs = np.clip(np.linspace(q["seg"][0], q["seg"][2], 25).astype(int), 0, nx - 1)
                    ys = np.clip(np.linspace(q["seg"][1], q["seg"][3], 25).astype(int), 0, ny - 1)
                    if not mask[ys, xs].any():
                        st.append(q)
                st = st[:5]
                cs, L = process(tr.inject(b["img"], st, nv, rng))
                rows += [[1, n_st + i, cd["x"], cd["y"], l] for cd, l in zip(cs, L) for i, q in enumerate(st) if ev.matches(cd, q)]
                n_st += len(st)
    return np.array(rows, float).reshape(-1, 5)


def compare(day, new):
    import fusion_test as ft
    D = {}
    for f in sorted(glob.glob("lodo/fusion_2*.npz")):
        with np.load(f) as z:
            D[os.path.basename(f)[7:-4]] = {k: z[k] for k in z.files}
    r = D[day]
    if len(new) != len(r["raw"]) or not np.allclose(new[:, :4], r["raw"][:, :4], atol=0.01):
        raise SystemExit(f"{day}: candidates differ from lodo/fusion_{day}.npz; cannot compare one to one")
    S = {"now": ft.scored(D, "raw", None)[day], "size+SNR": ft.scored(D, "raw", "small")[day],
         "wide views": ft.scored(D, "raw", "all")[day], "v7": new[:, 4]}
    snr, L = r["streaks"].T
    print(f"\n=== {day}, never seen in training: medium streaks (SNR 10-20) found at equal false tracks (3 frames) ===")
    print(f"  {'limit':<7}{'variant':<12}{'false':>6}{'7-10':>8}{'10-20':>8}{'20+':>8}   10-20 by length: <15 / 15-60 / >60 px")
    out = []
    for lim in FOLDS[day]:
        for name, sc in S.items():
            t = None
            for u in np.quantile(sc[r["raw"][:, 0] == 0], 1 - np.geomspace(0.0005, 0.8, 60)):
                if ft.false_tracks(r, "raw", sc, u) > lim:
                    break
                t = float(u)
            if t is None:
                print(f"  <= {lim:<4}{name:<12} never this low")
                continue
            hit = ft.best(r, "raw", sc) >= t
            rec = lambda lo, hi, a=0, b=1e9: float(hit[(snr >= lo) & (snr < hi) & (L >= a) & (L < b)].mean())
            q = [rec(7, 10), rec(10, 20), rec(20, 1e9), rec(10, 20, 0, 15), rec(10, 20, 15, 60), rec(10, 20, 60)]
            n = ft.false_tracks(r, "raw", sc, t)
            out.append(dict(limit=lim, variant=name, false=n, recall=q))
            print(f"  <= {lim:<4}{name:<12}{n:>6}{q[0]:>8.2f}{q[1]:>8.2f}{q[2]:>8.2f}   {q[3]:.2f} / {q[4]:.2f} / {q[5]:.2f}", flush=True)
    with open(f"lodo/v7_{day}.json", "w") as fh:
        json.dump(out, fh, indent=1)


def main():
    if "--train-one" in sys.argv:
        return train_one([a for a in sys.argv[1:] if a != "--train-one"])
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="../real_data/neossat")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--steps", type=int, default=3000)
    args = ap.parse_args()
    os.makedirs("lodo/logs", exist_ok=True)
    missing = [d for d in FOLDS if not os.path.exists(f"lodo/fusion_{d}.npz") or not os.path.isdir(os.path.join(args.data, d))]
    if missing:
        raise SystemExit(f"missing lodo/fusion_<day>.npz or frames for {missing}")
    if args.smoke:
        fit("2026039", "v7_smoke", 60, ["--val", "200", "--test", "200", "--real-n", "200"])
        r = score_day("2026039", args.data, "runs/v7_smoke/terranova_classifier.onnx", n_inject=5, max_pairs=2)
        print(f"SMOKE TEST OK ({len(r)} candidates scored)")
        return
    for d in FOLDS:
        name = f"v7_{d}_s0"
        onnx, npy = f"runs/{name}/terranova_classifier.onnx", f"lodo/v7_scores_{d}.npy"
        if not os.path.exists(f"runs/{name}/model_card.json"):
            print(f"training without {d} ...", flush=True)
            fit(d, name, args.steps, ["--test", "3000"])
        if not os.path.exists(npy):
            np.save(npy, score_day(d, args.data, onnx))
        with open(f"runs/{name}/model_card.json") as fh:
            print(f"\n{d}: temperature {json.load(fh)['temperature']:.2f}")
        compare(d, np.load(npy))


if __name__ == "__main__":
    main()
