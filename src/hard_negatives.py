"""
Mine hard negatives: real-background cut-outs that contain NO injected streak but that the current classifier
still scores high.  These are the cosmic rays, hot pixels, star residuals and readout patterns it confuses
with real objects; adding them to training (train.py --hard-neg) teaches it exactly those.

    python hard_negatives.py --bank banks/train --onnx runs/ens_v4/terranova_classifier.onnx \
        --front-end v5 --scenes 20000 --out hardneg/train_v5.npz

ONLY mine TRAINING banks.  Mining validation or test days and training on the result leaks those days into
the model, and every number measured on them afterwards is optimistic.

What is kept
  * every candidate from a real crop with nothing injected whose calibrated p >= --min-p (default 0.2: the
    region around your operating point, where the decisions are made), as a float16 3 x 64 x 64 cut-out;
  * EXCEPT p >= --max-p (default 0.97): a near-certain "real object" on a real frame may BE a real object
    (a satellite or asteroid that happened to be in the bank frames).  Those go to <out>_review.npz with
    their bank position; look at them (terranova_studio.py, or plot them) before training on any of them.
The front end must be the one you will train with: candidates differ between v4 and v5.
The output also records the bank, model, front end and settings, and train.py copies them into the model card.
"""
import argparse
import json
import os
import time

import numpy as np

import data
import frontend_v4
import terranova_reality_checks as rc


class _Tagged(data.RealBackgroundSimulator):
    """RealBackgroundSimulator that remembers which pair and crop each candidate came from."""

    def samples_tagged(self):
        while True:
            state = self.rng.bit_generator.state
            prev, cur, dprev, dcur, bad, truth = self._scene()
            pipe = rc.OnboardPipeline(self.c, dprev, 0.0, block=32)
            pipe.step(prev)
            pipe.dark = dcur
            cands, _, _ = pipe.step(cur)
            P = data.PATCH
            cands = [cd for cd in cands
                     if not bad[int(np.clip(round(cd["y"]), 0, P - 1)), int(np.clip(round(cd["x"]), 0, P - 1))]]
            if not cands:
                continue
            x = rc.make_cutouts(*pipe.last, cands, data.CUT, 3)
            yield x, cands, state


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bank", action="append", required=True, help="TRAINING bank folder (real_bank.py); repeat")
    ap.add_argument("--onnx", required=True, help="current classifier (calibrated ONNX, e.g. runs/ens_v4/...)")
    ap.add_argument("--front-end", default="v5", choices=("v3", "v4", "v5"))
    ap.add_argument("--scenes", type=int, default=20000, help="256 x 256 real crops to scan (~0.1 s each)")
    ap.add_argument("--min-p", type=float, default=0.2)
    ap.add_argument("--max-p", type=float, default=0.97)
    ap.add_argument("--max-keep", type=int, default=20000, help="stop after this many hard negatives")
    ap.add_argument("--seed", type=int, default=9009)
    ap.add_argument("--camera", default="B 50mm f/1.4, 5.86um")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    for b in args.bank:
        if any(k in os.path.basename(os.path.normpath(b)).lower() for k in ("val", "test")):
            raise SystemExit(f"{b} looks like a validation or test bank: mine training banks only")
    frontend_v4.use(args.front_end)
    import onnxruntime as ort
    sess = ort.InferenceSession(args.onnx, providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name
    keep_x, keep_p, keep_info, rev_x, rev_p, rev_info = [], [], [], [], [], []
    n_cands, t0 = 0, time.time()
    per_bank = max(1, args.scenes // len(args.bank))
    for bi, bank in enumerate(args.bank):
        sim = _Tagged(bank, args.camera, seed=args.seed + 101 * bi, p_object=0.0)
        gen = sim.samples_tagged()
        for s in range(per_bank):
            x, cands, _ = next(gen)
            n_cands += len(cands)
            p = sess.run(None, {name: x.astype(np.float32)})[0][:, 1]
            for xi, pi, cd in zip(x, p, cands):
                if pi < args.min_p:
                    continue
                info = (bi, s, float(cd["x"]), float(cd["y"]), float(cd["snr"]), float(cd["length"]),
                        1.0 if cd.get("stage") == "line" else 0.0)
                xs_, ps_, is_ = (rev_x, rev_p, rev_info) if pi >= args.max_p else (keep_x, keep_p, keep_info)
                xs_.append(xi.astype(np.float16))
                ps_.append(float(pi))
                is_.append(info)
            if (s + 1) % 1000 == 0:
                print(f"  {os.path.basename(os.path.normpath(bank))}: {s + 1}/{per_bank} crops, {n_cands} candidates, "
                      f"{len(keep_x)} hard negatives, {len(rev_x)} to review ({(time.time() - t0) / 60:.1f} min)")
            if len(keep_x) >= args.max_keep:
                break
        if len(keep_x) >= args.max_keep:
            break
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    meta = dict(banks=args.bank, onnx=args.onnx, front_end=args.front_end, detector=rc.DETECTOR_VERSION,
                min_p=args.min_p, max_p=args.max_p, scenes=args.scenes, candidates_scanned=n_cands,
                seed=args.seed, made=time.strftime("%Y-%m-%d %H:%M"))
    cols = "bank,crop,x,y,snr,length,is_line"
    x = np.stack(keep_x) if keep_x else np.zeros((0, 3, 64, 64), np.float16)
    np.savez_compressed(args.out, x=x, p=np.array(keep_p, np.float32), info=np.array(keep_info, np.float32),
                        info_cols=cols, meta=json.dumps(meta))
    if rev_x:
        rp = args.out.replace(".npz", "") + "_review.npz"
        np.savez_compressed(rp, x=np.stack(rev_x), p=np.array(rev_p, np.float32), info=np.array(rev_info, np.float32),
                            info_cols=cols, meta=json.dumps(meta))
        print(f"  {len(rev_x)} candidates with p >= {args.max_p} saved to {rp}: possibly real objects, review first")
    pv = np.array(keep_p)
    rate = len(keep_x) / max(n_cands, 1)
    print(f"\nscanned {n_cands} candidates from {args.scenes} real crops with nothing injected")
    print(f"kept {len(keep_x)} hard negatives ({100 * rate:.2f}% of candidates) with {args.min_p} <= p < {args.max_p}"
          + (f"; p quartiles {np.percentile(pv, [25, 50, 75]).round(2).tolist()}" if len(pv) else ""))
    if len(keep_info):
        li = np.array(keep_info)[:, 6]
        print(f"  line-stage candidates among them: {li.mean():.0%} (box stage: {1 - li.mean():.0%})")
    print(f"saved {args.out}\nnext: python train.py ... --hard-neg {args.out} --hard-frac 0.1")


if __name__ == "__main__":
    main()
