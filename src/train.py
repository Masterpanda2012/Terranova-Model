"""
Train, calibrate, evaluate and export the Terranova classifier.

    python train.py                          # full run on simulated data (about 20-40 min on a MacBook Air M2)
    python train.py --steps 300 --val 1000 --test 2000     # 2-minute smoke test

With real NEOSSat backgrounds (banks from real_bank.py, split by day) and the v5 front end:
    python train.py --name real_v5_s0 --front-end v5 --init runs/run1/model.pt --steps 3000 --lr 3e-4 \
        --real-bank banks/train --real-frac 0.5 --real-val banks/val --seed 0 \
        --hard-neg hardneg/train_v5.npz --hard-frac 0.1

    --real-bank   train on a mix: --real-frac of the samples are real crops with injected streaks
    --real-val    real validation set: picks the best checkpoint, fits the temperature and the thresholds
                  (the conditions the model will actually run in)
    --real-test   real test set from days never used for anything else: reported, never tuned on.
                  Leave it out until the single final run.
    --init        start from an existing model.pt (fine-tuning; use a lower --lr, e.g. 3e-4)
    --front-end   v3, v4 or v5 (frontend_v5.py); the cached sets are rebuilt when it changes
    --hard-neg    (Dec 2026) npz from hard_negatives.py, mined on TRAINING banks only: --hard-frac of each
                  batch is replaced by these (augmented), so the model sees the artefacts it got wrong

Outputs in runs/<name>/:
    model.pt                    PyTorch weights
    terranova_classifier.onnx   calibrated model: input "cutouts" [N,3,64,64] -> "prob" [N,2]
    model_card.json             settings, temperature, thresholds and every metric
    reliability.png             calibration plot (if matplotlib is installed)
"""
import argparse
import json
import math
import os
import platform
import time
from multiprocessing import Pool

import numpy as np
import torch
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

import data
import frontend_v4
import terranova_reality_checks as rc
from model import CalibratedModel, TinyCNN, focal_loss

SNR_BINS = [(3, 5), (5, 7), (7, 10), (10, 20), (20, 1e9)]


# ---------------------------------------------------------------- data
def load_hard_negatives(path):
    """Cut-outs from hard_negatives.py (all label 0) and the settings they were mined with."""
    z = np.load(path, allow_pickle=False)
    meta = json.loads(str(z["meta"])) if "meta" in z else {}
    return z["x"], meta


class StreamDataset(IterableDataset):
    """Endless stream of freshly made cut-outs; negatives thinned to ~45% positives.  With hard negatives,
    each yielded sample is a hard negative with probability hard_frac (on top of the balancing)."""

    def __init__(self, camera, seed, keep_neg=0.4, bank=None, real_frac=0.0, hard=None, hard_frac=0.0):
        self.camera, self.seed, self.keep_neg = camera, seed, keep_neg
        self.bank, self.real_frac = bank, real_frac
        self.hard, self.hard_frac = hard, hard_frac

    def _augment(self, x, rng):
        if rng.random() < 0.5:                       # augmentation: flips and 90-degree turns
            x = x[:, :, ::-1]
        x = np.rot90(x, rng.integers(4), axes=(1, 2))
        return x * rng.uniform(0.8, 1.2)             # +-20% gain error

    def __iter__(self):
        info = get_worker_info()
        wid = info.id if info else 0
        s = self.seed + 7919 * wid
        if self.bank and self.real_frac >= 1.0:
            sim = data.RealBackgroundSimulator(self.bank, self.camera, seed=s)
        elif self.bank and self.real_frac > 0:
            sim = data.MixedSimulator(self.camera, s, self.bank, self.real_frac)
        else:
            sim = data.SceneSimulator(self.camera, seed=s)
        rng = np.random.default_rng(self.seed + 104729 * wid)
        hard = load_hard_negatives(self.hard)[0] if (self.hard and self.hard_frac > 0) else None
        n_pos, n_neg = 1, 1
        for x, y, _ in sim.samples():
            if self.bank:
                # real crops have many more negatives (cosmic rays): keep negatives at the rate that
                # holds the stream near 45% positives
                n_pos, n_neg = n_pos + (y == 1), n_neg + (y == 0)
                keep = min(1.0, max(0.02, (0.55 / 0.45) * n_pos / n_neg))
            else:
                keep = self.keep_neg
            if y == 0 and rng.random() > keep:
                continue
            if hard is not None and len(hard) and rng.random() < self.hard_frac:
                xh = hard[int(rng.integers(len(hard)))].astype(np.float32)
                yield torch.from_numpy(np.ascontiguousarray(self._augment(xh, rng), dtype=np.float32)), 0
            yield torch.from_numpy(np.ascontiguousarray(self._augment(x, rng), dtype=np.float32)), y


def _chunk(args):
    n, seed, camera, bank, front_end = args
    frontend_v4.use(front_end)                           # Pool workers may be spawned fresh
    return data.make_fixed_set(n, seed, camera, bank)


def fixed_set(name, n, seed, camera, cache="data_cache", workers=4, bank=None, front_end="v3"):
    """Validation / test sets: generated once, saved as float16 .npz, never trained on."""
    os.makedirs(cache, exist_ok=True)
    tag = f"_{os.path.basename(os.path.normpath(bank))}" if bank else ""
    path = os.path.join(cache, f"{name}{tag}_{n}_seed{seed}_{rc.DETECTOR_VERSION}.npz")   # rebuilt if the detector changes
    if os.path.exists(path):
        z = np.load(path)
        return z["x"], z["y"], z["snr"], z["stats"]
    t0 = time.time()
    k = max(1, workers)
    sizes = [n // k + (1 if i < n % k else 0) for i in range(k)]
    with Pool(k) as pool:
        parts = pool.map(_chunk, [(s, seed * 1000 + i, camera, bank, front_end) for i, s in enumerate(sizes)])
    x = np.concatenate([p[0] for p in parts])
    y = np.concatenate([p[1] for p in parts])
    snr = np.concatenate([p[2] for p in parts])
    stats = np.concatenate([p[3] for p in parts])
    np.savez_compressed(path, x=x, y=y, snr=snr, stats=stats)
    print(f"  built {name}{tag} set: {n} cut-outs in {time.time() - t0:.0f} s -> {path}")
    return x, y, snr, stats


# ---------------------------------------------------------------- metrics
def predict_logits(net, x, device, batch=1024):
    net.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(x), batch):
            xb = torch.from_numpy(x[i:i + batch].astype(np.float32)).to(device)
            out.append(net(xb).float().cpu())
    return torch.cat(out)


def auc(score, y):
    order = np.argsort(score)
    ranks = np.empty(len(score))
    ranks[order] = np.arange(1, len(score) + 1)
    n1, n0 = y.sum(), len(y) - y.sum()
    return (ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def threshold_at_fpr(score, y, fpr):
    neg = np.sort(score[y == 0])
    return float(neg[min(len(neg) - 1, int(math.ceil((1 - fpr) * len(neg))))])


def ece(prob, y, bins=15):
    """Expected calibration error on P(real), equal-count bins."""
    order = np.argsort(prob)
    total = 0.0
    rows = []
    for idx in np.array_split(order, bins):
        if len(idx) == 0:
            continue
        conf, acc = prob[idx].mean(), y[idx].mean()
        total += len(idx) / len(prob) * abs(conf - acc)
        rows.append((float(conf), float(acc)))
    return float(total), rows


def fit_temperature(logits, y):
    """Temperature scaling (Guo et al. 2017): one scalar T minimising validation NLL."""
    log_t = torch.zeros(1, requires_grad=True)
    target = torch.from_numpy(y)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=200)

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(logits / log_t.exp(), target)
        loss.backward()
        return loss

    opt.step(closure)
    return float(log_t.detach().exp())


def report(prob, y, snr, thresholds):
    out = {"auc": float(auc(prob, y)), "ece": ece(prob, y)[0], "recall_by_snr": {}}
    for name, thr in thresholds.items():
        fp = float(((prob >= thr) & (y == 0)).sum() / max((y == 0).sum(), 1))
        row = {"threshold": thr, "false_positive_rate": fp}
        for lo, hi in SNR_BINS:
            m = (y == 1) & (snr >= lo) & (snr < hi)
            row[f"snr_{lo}-{hi if hi < 1e8 else 'up'}"] = (float((prob[m] >= thr).mean()) if m.any() else None,
                                                          int(m.sum()))
        out["recall_by_snr"][name] = row
    return out


def candidate_recall(stats):
    rows = {}
    for lo, hi in SNR_BINS:
        m = (stats[:, 0] >= lo) & (stats[:, 0] < hi)
        rows[f"snr_{lo}-{hi if hi < 1e8 else 'up'}"] = (float(stats[m, 2].mean()) if m.any() else None,
                                                       int(m.sum()))
    return rows


def print_report(title, test, cand=None):
    print(f"\n{title}: AUC {test['auc']:.4f}; ECE {test['ece']:.3f}")
    for name, row in test["recall_by_snr"].items():
        cells = "  ".join(f"{k[4:]}: {v[0]:.2f}" for k, v in row.items() if k.startswith("snr") and v[0] is not None)
        print(f"  recall at {name} (FPR {row['false_positive_rate']:.4f}):  {cells}")
    if cand:
        print("  candidate stage recall (before the classifier): "
              + "  ".join(f"{k[4:]}: {v[0]:.2f}" for k, v in cand.items() if v[0] is not None))


# ---------------------------------------------------------------- main
def pick_device(name):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="v1")
    ap.add_argument("--camera", default="B 50mm f/1.4, 5.86um")
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--workers", type=int, default=max(1, min(6, (os.cpu_count() or 2) - 2)))
    ap.add_argument("--val", type=int, default=4000)
    ap.add_argument("--test", type=int, default=8000)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--device", default="auto", help="auto, cpu, mps or cuda")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--front-end", default="v3", choices=("v3", "v4", "v5"))
    ap.add_argument("--init", help="start from this model.pt (fine-tuning)")
    ap.add_argument("--real-bank", help="bank folder (real_bank.py) to mix into training")
    ap.add_argument("--real-frac", type=float, default=0.5, help="share of training samples from --real-bank")
    ap.add_argument("--real-val", help="bank folder for real validation (checkpoint, temperature, thresholds)")
    ap.add_argument("--real-test", help="bank folder for the real test set (held-out days)")
    ap.add_argument("--real-n", type=int, default=3000, help="cut-outs in each real val / test set")
    ap.add_argument("--hard-neg", help="hard negatives from hard_negatives.py (training banks only)")
    ap.add_argument("--hard-frac", type=float, default=0.1, help="share of samples drawn from --hard-neg")
    args = ap.parse_args()

    frontend_v4.use(args.front_end)                       # also sets TERRANOVA_FRONTEND for workers
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = pick_device(args.device)
    out = os.path.join("runs", args.name)
    os.makedirs(out, exist_ok=True)
    print(f"device {device}, {args.workers} data workers, torch {torch.__version__}, {platform.platform()}")
    print(f"front end {args.front_end} ({rc.DETECTOR_VERSION}); training data: "
          + (f"{args.real_frac:.0%} real crops from {args.real_bank}, rest simulated" if args.real_bank else "simulated"))
    hard_meta = None
    if args.hard_neg:
        hx, hard_meta = load_hard_negatives(args.hard_neg)
        if hard_meta.get("detector") and hard_meta["detector"] != rc.DETECTOR_VERSION:
            raise SystemExit(f"{args.hard_neg} was mined with front end {hard_meta['detector']}, "
                             f"but this run uses {rc.DETECTOR_VERSION}: mine again with --front-end {args.front_end}")
        for b in hard_meta.get("banks", []):
            for vb in (args.real_val, args.real_test):
                if vb and os.path.abspath(b) == os.path.abspath(vb):
                    raise SystemExit(f"hard negatives were mined on {b}, which is also --real-val/--real-test: leak")
        print(f"hard negatives: {len(hx)} from {args.hard_neg} ({hard_meta.get('banks')}), "
              f"{args.hard_frac:.0%} of samples")

    print("Fixed validation and test sets (built once, then cached):")
    fs = lambda name, n, seed, bank=None: fixed_set(name, n, seed, args.camera, workers=args.workers, bank=bank,
                                                     front_end=args.front_end)
    xv, yv, sv, _ = fs("val", args.val, 1001)
    xt, yt, st, stats_t = fs("test", args.test, 2002)
    real_val = fs("realval", args.real_n, 3003, args.real_val) if args.real_val else None
    real_test = fs("realtest", args.real_n, 4004, args.real_test) if args.real_test else None
    sel_x, sel_y = (real_val[0], real_val[1]) if real_val else (xv, yv)
    sel_name = "real val" if real_val else "val"

    net = TinyCNN().to(device)
    if args.init:
        net.load_state_dict(torch.load(args.init, map_location=device))
        print(f"initialised from {args.init}")
    print(f"model: TinyCNN, {sum(p.numel() for p in net.parameters()):,} parameters")
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.steps, pct_start=0.05)
    loader = DataLoader(StreamDataset(args.camera, args.seed, bank=args.real_bank,
                                      real_frac=args.real_frac if args.real_bank else 0.0,
                                      hard=args.hard_neg, hard_frac=args.hard_frac if args.hard_neg else 0.0),
                        batch_size=args.batch, num_workers=args.workers, persistent_workers=args.workers > 0)

    best, history, t0, step, run_loss = -1.0, [], time.time(), 0, 0.0
    net.train()
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        loss = focal_loss(net(xb), yb)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        step += 1
        run_loss += loss.item()
        if step % args.eval_every == 0 or step == args.steps:
            pv = torch.softmax(predict_logits(net, sel_x, device), 1)[:, 1].numpy()
            thr = threshold_at_fpr(pv, sel_y, 0.01)
            rec = float((pv[sel_y == 1] >= thr).mean())
            psyn = torch.softmax(predict_logits(net, xv, device), 1)[:, 1].numpy()
            history.append(dict(step=step, loss=run_loss / args.eval_every, select_auc=auc(pv, sel_y),
                                select_recall_at_1pct_fpr=rec, synthetic_val_auc=auc(psyn, yv)))
            print(f"  step {step:>5}/{args.steps}  loss {run_loss / args.eval_every:.4f}  {sel_name} AUC {auc(pv, sel_y):.4f}  "
                  f"recall@1%FPR {rec:.3f}  (synthetic val AUC {auc(psyn, yv):.4f}; {(time.time() - t0) / 60:.1f} min)")
            run_loss = 0.0
            if rec > best:
                best = rec
                torch.save(net.state_dict(), os.path.join(out, "model.pt"))
            net.train()
        if step >= args.steps:
            break

    # ---- calibrate on (real) validation, evaluate on the locked test sets
    net.load_state_dict(torch.load(os.path.join(out, "model.pt"), map_location=device))
    lv = predict_logits(net, sel_x, device)
    T = fit_temperature(lv, sel_y)
    pv = torch.softmax(lv / T, 1)[:, 1].numpy()
    thresholds = {"fpr_1pct": threshold_at_fpr(pv, sel_y, 0.01), "fpr_0.1pct": threshold_at_fpr(pv, sel_y, 0.001),
                  "p_0.3": 0.3, "p_0.5": 0.5}
    pt = torch.softmax(predict_logits(net, xt, device) / T, 1)[:, 1].numpy()
    raw_ece = ece(torch.softmax(predict_logits(net, xt, device), 1)[:, 1].numpy(), yt)[0]
    test = report(pt, yt, st, thresholds)
    test["ece_before_temperature"] = raw_ece
    cand = candidate_recall(stats_t)
    rtest = rcand = None
    if real_test:
        prt = torch.softmax(predict_logits(net, real_test[0], device) / T, 1)[:, 1].numpy()
        rtest = report(prt, real_test[1], real_test[2], thresholds)
        rcand = candidate_recall(real_test[3])

    # ---- export ONNX (calibrated probabilities) and check it matches PyTorch
    cal = CalibratedModel(net.cpu().eval(), T)
    onnx_path = os.path.join(out, "terranova_classifier.onnx")
    dummy = torch.zeros(1, 3, data.CUT, data.CUT)
    kw = dict(input_names=["cutouts"], output_names=["prob"], opset_version=13,
              dynamic_axes={"cutouts": {0: "N"}, "prob": {0: "N"}})
    try:
        torch.onnx.export(cal, dummy, onnx_path, dynamo=False, **kw)
    except TypeError:                                   # older torch without the dynamo argument
        torch.onnx.export(cal, dummy, onnx_path, **kw)
    onnx_check = None
    try:
        import onnxruntime as ort
        s = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
        xs = xt[:256].astype(np.float32)
        diff = np.abs(s.run(None, {"cutouts": xs})[0] - cal(torch.from_numpy(xs)).detach().numpy()).max()
        onnx_check = float(diff)
    except ImportError:
        pass

    card = dict(model="TinyCNN v1", parameters=sum(p.numel() for p in net.parameters()),
                camera=args.camera, input="3x64x64: previous, current, difference (units of noise sigma, clip +-50)",
                output="prob[:,1] = calibrated P(real object)", temperature=T, calibrated_on=sel_name,
                thresholds_from_val=thresholds, test_set=test, candidate_stage_recall=cand,
                real_test_set=rtest, real_candidate_stage_recall=rcand,
                candidate_detector=rc.DETECTOR_VERSION, training=vars(args), hard_negatives=hard_meta,
                history=history, onnx_max_abs_diff_vs_torch=onnx_check, torch=torch.__version__,
                note="Real test = held-out NEOSSat days with injected streaks; still not real debris.")
    with open(os.path.join(out, "model_card.json"), "w") as f:
        json.dump(card, f, indent=2)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(4.5, 4.5))
        ax.plot([0, 1], [0, 1], "--", color="0.6", label="perfect")
        rows = ece(pt, yt)[1]
        ax.plot([r[0] for r in rows], [r[1] for r in rows], "o-", label=f"synthetic test, ECE {test['ece']:.3f}")
        if real_test:
            rows = ece(prt, real_test[1])[1]
            ax.plot([r[0] for r in rows], [r[1] for r in rows], "s-", label=f"real test, ECE {rtest['ece']:.3f}")
        ax.set_xlabel("predicted P(real)")
        ax.set_ylabel("observed fraction real")
        ax.set_title(f"Reliability (temperature fitted on {sel_name})")
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(out, "reliability.png"), dpi=150)
    except ImportError:
        pass

    print(f"\nTemperature {T:.3f} (fitted on {sel_name}); synthetic test ECE before temperature {raw_ece:.3f}")
    print_report("Synthetic test", test, cand)
    if rtest:
        print_report("REAL test (held-out days)", rtest, rcand)
    print(f"ONNX vs PyTorch max difference: {onnx_check}")
    print(f"Saved to {out}/")


if __name__ == "__main__":
    main()
