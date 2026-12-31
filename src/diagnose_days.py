"""
Two checks before the next Terranova training run.  Reads only; changes nothing.

    python diagnose_days.py --days $R/2026040 $R/2026001 $R/2026265

1. Fold health: every number in runs/lodo_*/model_card.json whose name mentions temperature, AUC, ECE or recall.
2. Star motion: for each steady sequence, do the stars move between frames, and by how much?

How star motion is measured.  Bright compact sources are found in every frame, and the first frame is compared
with each later one.  Every pair of sources votes for the offset between them: real stars all vote for the same
offset, cosmic rays vote at random, and hot pixels vote for exactly (0, 0), so
single-pixel sources are dropped first.  A drift therefore shows up as a peak
that moves away from (0, 0) in proportion to the frame number.  Comparing over many frames makes slow drifts (well
under 1 px per frame) measurable.  Hot pixels are why plain phase correlation is not used here: it locks onto them
and reports 0.
"""
import argparse
import glob
import json
import os
import re
from datetime import datetime

import numpy as np
from astropy.io import fits
from scipy import ndimage as nd

TEST_DAYS = ("2026021", "2026067", "2026248")


def load(path):
    with fits.open(path) as h:
        x = next(x for x in h if x.data is not None)
        hd, a = x.header, np.asarray(x.data, np.float32)
    return dict(name=os.path.basename(path), a=a, t=datetime.fromisoformat(str(hd["DATE-OBS"]).strip()),
                mode=str(hd.get("MODE", "?")).strip(), vel=float(hd.get("AVG_VEL", 0) or 0),
                obj=str(hd.get("OBJECT", "?")).strip())


def sequences(frames, gap=600.0):
    out = []
    for f in sorted(frames, key=lambda f: f["t"]):
        if out and f["mode"] == out[-1][-1]["mode"] and (f["t"] - out[-1][-1]["t"]).total_seconds() <= gap:
            out[-1].append(f)
        else:
            out.append([f])
    return out


def sources(a, n=300, border=12):
    """Centroids of the n brightest compact sources."""
    r = a - nd.median_filter(a[::4, ::4], 15).repeat(4, 0).repeat(4, 1)[:a.shape[0], :a.shape[1]]
    s = 1.4826 * np.median(np.abs(r - np.median(r))) + 1e-6
    g = nd.gaussian_filter(r, 1.0)
    pk = (g == nd.maximum_filter(g, 7)) & (g > 2.0 * s)
    pk[:border] = pk[-border:] = False
    pk[:, :border] = pk[:, -border:] = False
    y, x = np.nonzero(pk)
    # hot pixels and most cosmic rays put nearly all their light in one pixel; stars do not
    box = 25 * nd.uniform_filter(np.clip(r, 0, None), 5)
    ok = nd.maximum_filter(r, 3)[y, x] < 0.7 * np.maximum(box[y, x] - 25 * 0.4 * s, 1e-6)
    y, x = y[ok], x[ok]
    i = np.argsort(-g[y, x])[:n]
    yy, xx = np.mgrid[-2:3, -2:3]
    out = []
    for yi, xi in zip(y[i], x[i]):
        w = np.clip(r[yi - 2:yi + 3, xi - 2:xi + 3], 0, None)
        out.append((xi + (w * xx).sum() / w.sum(), yi + (w * yy).sum() / w.sum()))
    return np.array(out).reshape(-1, 2)


def vote(p, q, rmax, exclude=0.0):
    """Most common offset q - p within rmax px: (dx, dy, votes, votes expected by chance)."""
    d = (q[None] - p[:, None]).reshape(-1, 2)
    d = d[np.hypot(*d.T) <= rmax]
    keep = np.hypot(*d.T) > exclude
    e = d[keep]
    if len(e) < 5:
        return 0.0, 0.0, 0, 0.0
    b = np.arange(-rmax - 1, rmax + 1.5, 0.5)
    H = nd.uniform_filter(np.histogram2d(e[:, 0], e[:, 1], [b, b])[0], 3, mode="constant") * 9
    i, j = np.unravel_index(np.argmax(H), H.shape)
    c = np.array([b[i] + 0.25, b[j] + 0.25])
    for _ in range(4):
        m = np.hypot(*(e - c).T) <= 0.8
        if not m.any():
            break
        c = np.median(e[m], 0)
    m = np.hypot(*(e - c).T) <= 0.8
    return float(c[0]), float(c[1]), int(m.sum()), len(e) * 0.8 ** 2 / rmax ** 2


def real(v):
    return v[2] >= 8 and v[2] > v[3] + 5 * np.sqrt(v[3] + 1)


def drift(seq, rmax):
    """Track the moving peak through the sequence; per-frame drift by a fit through the origin."""
    S = [sources(f["a"]) for f in seq]
    K, D, zero, nv = [], [], [], []
    for k in range(1, len(seq)):
        z = np.hypot(*(S[k][None] - S[0][:, None]).reshape(-1, 2).T)
        zero.append(int((z <= 0.5).sum()))
        v = vote(S[0], S[k], rmax, exclude=0.9)
        if real(v):
            K.append(k)
            D.append(v[:2])
            nv.append(v[2])
    if len(K) < 2:
        return None, np.median(zero), 0, np.median([len(s) for s in S])
    K, D = np.array(K, float), np.array(D)
    rate = np.median(D / K[:, None], 0)
    ok = np.hypot(*(D - K[:, None] * rate).T) <= 1.0
    if ok.sum() < 2 or ok.mean() < 0.6:
        return "irregular", np.median(zero), np.median(nv), np.median([len(s) for s in S])
    rate = (K[ok, None] * D[ok]).sum(0) / (K[ok] ** 2).sum()
    return rate, np.median(zero), np.median(nv), np.median([len(s) for s in S])


def cards():
    print("=== 1. Leave-one-day-out fold health ===")
    fs = sorted(glob.glob("runs/lodo_*/model_card.json"))
    if not fs:
        print("  no runs/lodo_*/model_card.json here (run this from the terranova_model folder)")

    def walk(o, pre=""):
        if isinstance(o, dict):
            for k, v in o.items():
                yield from walk(v, f"{pre}.{k}" if pre else str(k))
        elif isinstance(o, (int, float)) and not isinstance(o, bool):
            yield pre, o
    for f in fs:
        with open(f) as fh:
            it = [(k, v) for k, v in walk(json.load(fh)) if re.search(r"temp|auc|ece|recall", k, re.I)]
        print(f"  {f.split('/')[1]}")
        for k, v in it[:14]:
            print(f"      {k} = {v:.4g}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--days", nargs="+", required=True)
    ap.add_argument("--rmax", type=float, default=40.0, help="largest total offset searched, px")
    args = ap.parse_args()
    bad = [d for d in args.days if any(t in d for t in TEST_DAYS)]
    if bad:
        raise SystemExit(f"test day(s) refused: {bad}")
    cards()
    print("\n=== 2. Star motion ===")
    for d in args.days:
        fs = sorted(glob.glob(os.path.join(d, "*_cor.fits*")))
        print(f"\n{d}: {len(fs)} _cor frames")
        for i, s in enumerate(sequences([load(f) for f in fs])):
            head = (f"  seq {i}: {len(s)} frames, {s[0]['mode']}, target {s[0]['obj']}, "
                    f"AVG_VEL {np.mean([f['vel'] for f in s]):.1f}")
            if "ACQUIRE" in s[0]["mode"] or np.mean([f["vel"] for f in s]) > 20:
                print(head + " -> slewing, skipped by the evaluation")
                continue
            if len(s) < 4:
                print(head + " -> too short to measure")
                continue
            r, z, v, n = drift(s, args.rmax)
            print(head)
            print(f"      sources/frame {n:.0f}; matched at zero offset {z:.0f}; matched at a moving offset {v:.0f}")
            if r is None:
                print("      RESULT: stars look FIXED" if z >= 20 else
                      "      RESULT: UNCLEAR, too few stars matched; do not read this as 'no drift'")
            elif isinstance(r, str):
                print("      RESULT: stars shift IRREGULARLY (jitter or repointing) -> needs per-pair registration")
            else:
                print(f"      RESULT: stars DRIFT {np.hypot(*r):.2f} px/frame (dx {r[0]:+.2f}, dy {r[1]:+.2f})"
                      " -> needs per-pair registration")


if __name__ == "__main__":
    main()
