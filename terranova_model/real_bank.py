"""
Build a bank of real NEOSSat backgrounds for training and testing the classifier.

    python real_bank.py --dir ../real_data/neossat/2026001 --dir ../real_data/neossat/2026014 --out banks/train
    python real_bank.py --dir ../real_data/neossat/2026032 --out banks/val
    python real_bank.py --dir ../real_data/neossat/2026045 --out banks/test

SPLIT BY DAY.  Never put frames from the same day in two banks: neighbouring frames share the same
detector pattern and stars, so a test set from a training day measures memory, not skill.

Each bank is a folder of .npy files (memory-mapped by the training workers, so they share one copy):
    imgs.npy   [N, H, W] float32  frames in electrons (as terranova_real.load_frame gives them)
    darks.npy  [N, H, W] float32  leave-one-out median dark of the frame's steady sequence
    bad.npy    [N, H, W] bool     dropped-packet pixels (grown) + border
    pairs.npy  [M, 2]    int      consecutive frames (prev, cur) inside one sequence
    noise_var.npy [M]    float    per-frame random noise variance of each pair (e-^2): sigma(diff)^2 / 2
    meta.json                     frame names, days, settings
Only steady sequences (not ST_ACQUIRE, AVG_VEL <= --max-slew) with >= 4 frames are used, so every
frame has a leave-one-out dark of >= 3 other frames.
"""
import argparse
import json
import os

import numpy as np

import terranova_real as tr
import terranova_reality_checks as rc


def load_frame_safe(path):
    """terranova_real.load_frame, with defaults for fields that older versions of it do not return."""
    f = tr.load_frame(path)
    f.setdefault("bad", np.zeros(f["img"].shape, bool))
    f.setdefault("mode", "?")
    f.setdefault("slew", 0.0)
    f.setdefault("name", os.path.basename(path))
    return f


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", action="append", required=True)
    ap.add_argument("--product", default="cor", choices=("raw", "cor"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--border", type=int, default=8)
    ap.add_argument("--max-slew", type=float, default=20.0)
    ap.add_argument("--max-gap", type=float, default=600.0)
    ap.add_argument("--min-frames", type=int, default=4)
    ap.add_argument("--tile", type=int, default=480, help="frames are cut into tiles of this size (px), so full frames "
                                                          "and 512 x 512 windows fit in one bank")
    args = ap.parse_args()

    imgs, darks, bads, pairs, nvar, names, days = [], [], [], [], [], [], []
    shape = None
    for d in args.dir:
        files = tr.find_files(d, args.product)
        frames = [load_frame_safe(f) for f in files]
        day = os.path.basename(os.path.normpath(d))
        used = 0
        for seq in tr.sequences(frames, args.max_gap):
            if not ("FINE_POINT" in seq[0]["mode"] or seq[0]["mode"] == "?") or np.mean([f["slew"] for f in seq]) > args.max_slew:
                continue
            if len(seq) < args.min_frames:
                continue
            if any(f["img"].shape != seq[0]["img"].shape for f in seq):
                print(f"  {day}: skipping a sequence whose frames change size")
                continue
            H, W = seq[0]["img"].shape
            T = args.tile
            if H < T or W < T:
                print(f"  {day}: skipping {H}x{W} frames, smaller than --tile {T}")
                continue
            shape = (T, T)
            stack = np.stack([f["img"] for f in seq])
            border = np.zeros((H, W), bool)
            b = args.border
            if b:
                border[:b] = border[-b:] = True
                border[:, :b] = border[:, -b:] = True
            full_darks = [np.median(np.delete(stack, i, axis=0), axis=0).astype(np.float32) for i in range(len(seq))]
            # cut every frame into T x T tiles so frames of different sizes (full 1024 frames, 512 windows)
            # share one bank; each tile position is its own sequence of frames
            ys = np.linspace(0, H - T, max(1, H // T)).round().astype(int)
            xs = np.linspace(0, W - T, max(1, W // T)).round().astype(int)
            z = np.zeros(shape, np.float32)
            for y0 in ys:
                for x0 in xs:
                    sl = (slice(y0, y0 + T), slice(x0, x0 + T))
                    i0 = len(imgs)
                    for i, f in enumerate(seq):
                        imgs.append(np.ascontiguousarray(f["img"][sl]))
                        darks.append(np.ascontiguousarray(full_darks[i][sl]))
                        bads.append(np.ascontiguousarray((f["bad"] | border)[sl]))
                        names.append(f"{f['name']}[{y0}:{y0 + T},{x0}:{x0 + T}]")
                        days.append(day)
                    for k in range(1, len(seq)):
                        a, bb = i0 + k - 1, i0 + k
                        dcal = rc.calibrate_frame(imgs[bb], z, 40) - rc.calibrate_frame(imgs[a], z, 40)
                        pairs.append((a, bb))
                        nvar.append(float(rc.noise_sigma(dcal) ** 2 / 2.0))
            used += len(seq)
        print(f"  {day}: {len(frames)} frames, {used} in steady sequences of >= {args.min_frames}")
    if not pairs:
        raise SystemExit("no usable sequences: need steady sequences with >= --min-frames frames")
    os.makedirs(args.out, exist_ok=True)
    np.save(os.path.join(args.out, "imgs.npy"), np.stack(imgs).astype(np.float32))
    np.save(os.path.join(args.out, "darks.npy"), np.stack(darks).astype(np.float32))
    np.save(os.path.join(args.out, "bad.npy"), np.stack(bads))
    np.save(os.path.join(args.out, "pairs.npy"), np.array(pairs, np.int64))
    np.save(os.path.join(args.out, "noise_var.npy"), np.array(nvar, np.float64))
    with open(os.path.join(args.out, "meta.json"), "w") as fh:
        json.dump(dict(dirs=args.dir, product=args.product, frames=names, days=days, shape=list(shape),
                       border=args.border, n_frames=len(imgs), n_pairs=len(pairs),
                       noise_sigma_median_e=float(np.sqrt(np.median(nvar)))), fh, indent=1)
    print(f"saved {args.out}: {len(imgs)} frames, {len(pairs)} pairs, days {sorted(set(days))}, "
          f"per-frame noise ~{np.sqrt(np.median(nvar)):.0f} e-")


if __name__ == "__main__":
    main()
