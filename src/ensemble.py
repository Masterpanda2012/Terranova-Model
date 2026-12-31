"""
Average several trained classifiers into one ONNX model (an ensemble), optionally recalibrated on
real validation data.  Models trained with different --seed make different mistakes, so the average
is steadier: fewer confident errors and less run-to-run variation.

    python ensemble.py --runs runs/real_s0 runs/real_s1 runs/real_s2 --out runs/ens3 \
        --calib data_cache/realval_val_3000_seed3003_line4.npz \
        --test data_cache/realtest_test_3000_seed4004_line4.npz

--calib   a cached real validation set made by train.py --real-val (data_cache/realval_*.npz):
          one extra temperature is fitted on it so the averaged probability is calibrated.
--test    a cached real test set (data_cache/realtest_*.npz) to report on.  Never use it for --calib.

Output runs/<out>/terranova_classifier.onnx has the same input and output as a single model
("cutouts" [N,3,64,64] -> "prob" [N,2]), so every script takes it with --onnx unchanged.
Cost onboard: K x a 23,714-parameter CNN per candidate, still tiny.
"""
import argparse
import json
import os

import numpy as np
import torch
import torch.nn as nn

from model import TinyCNN


class Ensemble(nn.Module):
    def __init__(self, nets, temps, t_ens=1.0):
        super().__init__()
        self.nets = nn.ModuleList(nets)
        self.register_buffer("temps", torch.tensor(temps, dtype=torch.float32))
        self.register_buffer("t_ens", torch.tensor(float(t_ens)))

    def p_avg(self, x):
        ps = [torch.softmax(n(x) / self.temps[i], dim=1)[:, 1] for i, n in enumerate(self.nets)]
        return torch.stack(ps, 0).mean(0)

    def forward(self, x):
        p = self.p_avg(x).clamp(1e-6, 1 - 1e-6)
        p1 = torch.sigmoid(torch.log(p / (1 - p)) / self.t_ens)
        return torch.stack([1 - p1, p1], dim=1)


def load(z):
    d = np.load(z)
    return d["x"].astype(np.float32), d["y"], d["snr"]


def ece(p, y, bins=15):
    o = np.argsort(p)
    return float(sum(len(i) / len(p) * abs(p[i].mean() - y[i].mean()) for i in np.array_split(o, bins) if len(i)))


def auc(s, y):
    o = np.argsort(s)
    r = np.empty(len(s))
    r[o] = np.arange(1, len(s) + 1)
    n1, n0 = y.sum(), len(y) - y.sum()
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def recall_at_fpr(p, y, fpr=0.01):
    neg = np.sort(p[y == 0])
    thr = neg[min(len(neg) - 1, int(np.ceil((1 - fpr) * len(neg))))]
    return float((p[y == 1] >= thr).mean())


def predict(m, x, batch=2048):
    with torch.no_grad():
        return np.concatenate([m(torch.from_numpy(x[i:i + batch]))[:, 1].numpy() for i in range(0, len(x), batch)])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--calib")
    ap.add_argument("--test")
    args = ap.parse_args()

    nets, temps = [], []
    for r in args.runs:
        net = TinyCNN()
        net.load_state_dict(torch.load(os.path.join(r, "model.pt"), map_location="cpu"))
        nets.append(net.eval())
        with open(os.path.join(r, "model_card.json")) as fh:
            temps.append(float(json.load(fh)["temperature"]))
    ens = Ensemble(nets, temps).eval()
    print(f"{len(nets)} models, temperatures {', '.join(f'{t:.3f}' for t in temps)}")

    sets = {}
    if args.calib:
        sets["calib"] = load(args.calib)
    if args.test:
        sets["test"] = load(args.test)
    if args.calib:
        x, y, _ = sets["calib"]
        with torch.no_grad():
            p = torch.cat([ens.p_avg(torch.from_numpy(x[i:i + 2048])) for i in range(0, len(x), 2048)])
        logit = torch.log(p.clamp(1e-6, 1 - 1e-6) / (1 - p.clamp(1e-6, 1 - 1e-6)))
        log_t = torch.zeros(1, requires_grad=True)
        opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=200)
        tgt = torch.from_numpy(y.astype(np.float32))

        def closure():
            opt.zero_grad()
            loss = nn.functional.binary_cross_entropy_with_logits(logit / log_t.exp(), tgt)
            loss.backward()
            return loss

        opt.step(closure)
        ens.t_ens.fill_(float(log_t.exp()))
        print(f"ensemble temperature fitted on {args.calib}: {float(ens.t_ens):.3f}")

    for name, (x, y, _) in sets.items():
        print(f"\n{name} set ({len(y)} cut-outs):  {'AUC':>7} {'recall@1%FPR':>13} {'ECE':>6}")
        for r, net, t in zip(args.runs, nets, temps):
            with torch.no_grad():
                p = np.concatenate([torch.softmax(net(torch.from_numpy(x[i:i + 2048])) / t, 1)[:, 1].numpy()
                                    for i in range(0, len(x), 2048)])
            print(f"  {os.path.basename(r):<20} {auc(p, y):7.4f} {recall_at_fpr(p, y):13.3f} {ece(p, y):6.3f}")
        p = predict(ens, x)
        print(f"  {'ENSEMBLE':<20} {auc(p, y):7.4f} {recall_at_fpr(p, y):13.3f} {ece(p, y):6.3f}")

    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, "terranova_classifier.onnx")
    kw = dict(input_names=["cutouts"], output_names=["prob"], opset_version=13,
              dynamic_axes={"cutouts": {0: "N"}, "prob": {0: "N"}})
    dummy = torch.zeros(1, 3, 64, 64)
    try:
        torch.onnx.export(ens, dummy, path, dynamo=False, **kw)
    except TypeError:
        torch.onnx.export(ens, dummy, path, **kw)
    check = None
    try:
        import onnxruntime as ort
        s = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        xs = np.random.default_rng(0).normal(0, 3, (64, 3, 64, 64)).astype(np.float32)
        check = float(np.abs(s.run(None, {"cutouts": xs})[0] - ens(torch.from_numpy(xs)).detach().numpy()).max())
    except ImportError:
        pass
    with open(os.path.join(args.out, "model_card.json"), "w") as fh:
        json.dump(dict(model="ensemble of TinyCNN", members=args.runs, member_temperatures=temps,
                       ensemble_temperature=float(ens.t_ens), calibrated_on=args.calib,
                       temperature=1.0, onnx_max_abs_diff_vs_torch=check), fh, indent=2)
    print(f"\nsaved {path} (ONNX vs PyTorch max difference {check})")


if __name__ == "__main__":
    main()
