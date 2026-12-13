"""
Terranova on REAL images: NEOSSat FITS frames through the same front end, classifier and tracker.

Imports terranova_tracking.py and terranova_reality_checks.py unchanged; only the frame source
changes (real NEOSSat frames instead of SequenceSim).

    python terranova_real.py --dir "../real_data/neossat/2026 (001 bottom twentyimages)" \
        --onnx runs/run1/terranova_classifier.onnx --png
    python terranova_real.py --dir ... --onnx ... --inject 300      # + injection-recovery test

What it does
  1. Loads frames, converts ADU -> electrons (overscan bias per row, GAIN from header), trims the
     overscan, replaces dropped-packet zeros with the frame median, crops to a multiple of 40 px.
  2. Splits frames into sequences by pointing mode (FINE_POINT vs ST_ACQUIRE = slewing) and time gap.
  3. False alarms on real data: runs FrontEnd + classifier on each sequence; prints candidates per
     frame and how many pass each p_min, then the tracker's track / edge alerts.  Star drift = 0
     because NEOSSat holds the stars fixed.
  4. --inject N: draws N synthetic streaks (SNR 3-60, 4-300 px, your simulator's PSF) onto the real
     frames and measures recall per SNR bin, before and after the classifier.  Compare with the
     per-frame rows of your synthetic --recall run.

Differences from the flight camera that matter when reading the numbers
  NEOSSat: 15 cm telescope, 3"/px, 1024x1020 CCD, 23 s exposures ~110 s apart.
  Terranova: 50 mm lens, ~24"/px, 1920x1200 CMOS, 0.1 s exposures at 10 fps.
  So this tests real noise, hot pixels, radiation hits, compression and stray light against the
  single-frame stages (front end + CNN).  It cannot test 10 fps track confirmation: a real LEO
  object crosses this field in well under one exposure.
"""
import argparse
import glob
import json
import os
import re
from datetime import datetime

import numpy as np
from astropy.io import fits

import terranova_reality_checks as rc
import terranova_tracking as tt

BLOCK = 40


# ---------------------------------------------------------------------- loading
def _sec(s):
    """FITS section '[x1:x2,y1:y2]' (1-based, inclusive) -> numpy (rows, cols) slices."""
    x1, x2, y1, y2 = map(int, re.findall(r"\d+", s))
    return slice(y1 - 1, y2), slice(x1 - 1, x2)


def load_frame(path):
    with fits.open(path) as h:
        i = next(k for k, x in enumerate(h) if x.data is not None)
        hd = h[i].header
        data = h[i].data.astype(np.float32)
    gain = float(hd.get("GAIN", 1.1))
    product = str(hd.get("PRODUCT", "raw")).strip()
    n_zero = 0
    if product == "raw" and "TRIMSEC" in hd:
        bias = np.median(data[_sec(hd["BIASSEC"])], axis=1, keepdims=True) if "BIASSEC" in hd else 0.0
        trim = _sec(hd["TRIMSEC"])
        raw = data[trim]
        zero = raw <= 0                                   # dropped packets
        n_zero = int(zero.sum())
        img = (raw - bias[trim[0]]) * gain if np.ndim(bias) else (raw - bias) * gain
        if n_zero:
            img[zero] = np.median(img[~zero])
    else:                                                 # _cor: already trimmed and bias-subtracted
        img = data * gain
    ny, nx = img.shape
    cy, cx = (ny // BLOCK) * BLOCK, (nx // BLOCK) * BLOCK
    oy, ox = (ny - cy) // 2, (nx - cx) // 2
    img = np.ascontiguousarray(img[oy:oy + cy, ox:ox + cx], dtype=np.float32)
    t = datetime.fromisoformat(str(hd["DATE-OBS"]).strip())
    return dict(path=path, name=os.path.basename(path), img=img, t=t, product=product,
                mode=str(hd.get("MODE", "?")).strip(), exp=float(hd.get("EXPOSURE", np.nan)),
                slew=float(hd.get("AVG_VEL", 0.0)), n_zero=n_zero, gain=gain,
                rn=float(hd.get("RDNOISE", 8.0)), n_sat=int(hd.get("NBSATPIX", 0)))


def find_files(d, product):
    fs = sorted(glob.glob(os.path.join(d, "*.fits*")))
    if product == "raw":
        return [f for f in fs if not re.search(r"_cord?\.fits", f)]
    return [f for f in fs if re.search(rf"_{product}\.fits", f)]


def sequences(frames, max_gap):
    frames = sorted(frames, key=lambda f: f["t"])
    seqs, cur = [], []
    for f in frames:
        if cur and (f["mode"] != cur[-1]["mode"] or (f["t"] - cur[-1]["t"]).total_seconds() > max_gap):
            seqs.append(cur)
            cur = []
        cur.append(f)
    if cur:
        seqs.append(cur)
    return seqs


# ---------------------------------------------------------------------- real-data false alarms
def run_sequence(seq, args, model, c):
    ny, nx = seq[0]["img"].shape
    fe = tt.FrontEnd(c, np.zeros((ny, nx), np.float32), 0.0, model=model, detector=args.detector)
    out, per_frame = [], []
    for k, f in enumerate(seq):
        cands = fe.step(f["img"])
        if k > 0:
            cs = tt._strip(cands)
            out.append((k, cs))
            per_frame.append((f, cs))
    return out, per_frame, (nx, ny)


def report_sequence(si, seq, args, model, c, ps, ns):
    mode = seq[0]["mode"]
    print(f"\n--- sequence {si}: {len(seq)} frames, {mode}, {seq[0]['t']:%H:%M:%S}-{seq[-1]['t']:%H:%M:%S} UTC, "
          f"{seq[0]['img'].shape[1]}x{seq[0]['img'].shape[0]} px, slew {np.mean([f['slew'] for f in seq]):.1f}\"/s ---")
    if len(seq) < 2:
        print("  only one frame: nothing to difference, skipped")
        return None
    frames, per_frame, (nx, ny) = run_sequence(seq, args, model, c)
    thr = [0.1, 0.3, 0.5, 0.9] if model else []
    print(f"  {'frame':<34} {'cands':>5} " + " ".join(f"{'p>=' + str(p):>7}" for p in thr) + "   notes")
    rows = []
    for f, cs in per_frame:
        pv = np.array([cd["p"] for cd in cs], float)
        npass = [int(np.sum(pv >= p)) for p in thr]
        note = []
        if f["n_zero"]:
            note.append(f"{f['n_zero']} dropped px filled")
        if f["slew"] > 5:
            note.append("SLEWING: stars are streaks")
        print(f"  {f['name']:<34} {len(cs):5d} " + " ".join(f"{n:7d}" for n in npass) + "   " + ", ".join(note))
        rows.append(dict(frame=f["name"], candidates=len(cs), passing=dict(zip(map(str, thr), npass)),
                         top=sorted(cs, key=lambda cd: -(cd["p"] if np.isfinite(cd["p"]) else -1))[:10]))
        if args.png:
            save_png(f, cs, args)
    edge = args.edge_snr if args.edge_snr > 0 else None
    alerts = []
    for p in ps:
        for nc in ns:
            tr = tt.run_tracker(frames, 0.0, nx, ny, p_min=p, n_confirm=nc, max_miss=args.max_miss,
                                edge_snr=edge, edge_p=args.edge_p, edge_margin=args.edge_margin)
            nt = sum(a["kind"] == "track" for a in tr.alerts)
            ne = sum(a["kind"] == "edge" for a in tr.alerts)
            alerts.append(dict(p_min=p, n_confirm=nc, track_alerts=nt, edge_alerts=ne,
                               alerts=[{k: v for k, v in a.items() if k != "u"} for a in tr.alerts]))
    if len(frames) >= min(ns):
        print(f"  tracker (drift 0): " + "; ".join(
            f"p>={a['p_min']:g}/{a['n_confirm']}fr: {a['track_alerts']} tracks" +
            (f", {a['edge_alerts']} edge" if edge else "") for a in alerts))
    else:
        print(f"  tracker: only {len(frames)} difference frame(s), fewer than {min(ns)} needed to confirm a track"
              + (f"; edge alerts at p>={ps[-1]:g}: {alerts[-1]['edge_alerts']}" if edge else ""))
    return dict(mode=mode, frames=[f["name"] for f in seq], per_frame=rows, tracker=alerts)


def save_png(f, cs, args):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  (matplotlib not installed: pip install matplotlib for --png)")
        args.png = False
        return
    img = f["img"]
    lo, hi = np.percentile(img, [5, 99.5])
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.imshow(img, cmap="gray", vmin=lo, vmax=hi, origin="lower")
    for cd in cs:
        p = cd["p"]
        col = "lime" if (np.isfinite(p) and p >= 0.3) else "red"
        ax.add_patch(plt.Circle((cd["x"], cd["y"]), max(8, cd["length"] / 2 + 4), fill=False, color=col, lw=0.8))
    ax.set_title(f"{f['name']}  {f['mode']}\nred: candidate rejected (p<0.3)   green: passes p>=0.3", fontsize=9)
    ax.set_axis_off()
    os.makedirs(args.png_dir, exist_ok=True)
    out = os.path.join(args.png_dir, f["name"].split(".")[0] + ".png")
    fig.savefig(out, dpi=110, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------- injection-recovery
def streak_flux(snr, L, noise_var):
    """Same definition as SequenceSim.signal_for_snr: matched-filter SNR over a 3-px band."""
    B = 3.0 * (L + 2.0) * noise_var
    return 0.5 * (snr ** 2 + np.sqrt(snr ** 4 + 4 * snr ** 2 * B))


def place_streaks(rng, nx, ny, n, margin=30):
    out, tries = [], 0
    while len(out) < n and tries < 1000:
        tries += 1
        L = float(np.exp(rng.uniform(np.log(4), np.log(300))))
        th = rng.uniform(0, np.pi)
        dx, dy = L * np.cos(th) / 2, L * np.sin(th) / 2
        xc = rng.uniform(margin + abs(dx), nx - margin - abs(dx))
        yc = rng.uniform(margin + abs(dy), ny - margin - abs(dy))
        if any(np.hypot(xc - o["xc"], yc - o["yc"]) < (L + o["L"]) / 2 + 40 for o in out):
            continue
        out.append(dict(xc=xc, yc=yc, L=L, seg=(xc - dx, yc - dy, xc + dx, yc + dy),
                        snr=float(np.exp(rng.uniform(np.log(3), np.log(60))))))
    return out


def inject(img, streaks, noise_var, rng):
    add = np.zeros(img.shape, np.float64)
    for s in streaks:
        x1, y1, x2, y2 = s["seg"]
        n = max(int(2 * s["L"]), 2)
        tt_ = np.linspace(0, 1, n)
        S = streak_flux(s["snr"], s["L"], noise_var)
        rc.render_points(add, x1 + tt_ * (x2 - x1), y1 + tt_ * (y2 - y1), np.full(n, S / n))
    return (img + rng.poisson(np.clip(add, 0, None))).astype(np.float32)


def mode_inject(seqs, args, model, c, ps):
    pairs = [(s[k - 1], s[k]) for s in seqs if s[0]["slew"] <= 5 for k in range(1, len(s))]
    if not pairs:
        print("\n--inject: no steady (non-slewing) frame pairs")
        return None
    per = args.inject_per_frame
    n_trials = max(1, int(np.ceil(args.inject / per)))
    rng = np.random.default_rng(7)
    print(f"\n=== Injection-recovery on real NEOSSat backgrounds: {n_trials * per} synthetic streaks, "
          f"{per} per frame, over {len(pairs)} real frame pairs (SNR 3-60, 4-300 px) ===")
    print("  this runs the front end once per trial; expect a few seconds each")
    snr, L, cand_hit, best_p = [], [], [], []
    for t in range(n_trials):
        prev, cur = pairs[t % len(pairs)]
        ny, nx = cur["img"].shape
        fe = tt.FrontEnd(c, np.zeros((ny, nx), np.float32), 0.0, model=model, detector=args.detector)
        fe.step(prev["img"])
        # per-pixel noise measured on the real frame itself (robust to stars and hot pixels)
        cal = rc.calibrate_frame(cur["img"], np.zeros((ny, nx), np.float32), BLOCK)
        noise_var = float((1.4826 * np.median(np.abs(cal - np.median(cal)))) ** 2)
        st = place_streaks(rng, nx, ny, per)
        cs = fe.step(inject(cur["img"], st, noise_var, rng))
        for s in st:
            on = [cd for cd in cs if tt.near_segment((cd["x"], cd["y"]), s["seg"])]
            snr.append(s["snr"])
            L.append(s["L"])
            cand_hit.append(bool(on))
            pv = [cd["p"] for cd in on if np.isfinite(cd["p"])]
            best_p.append(max(pv) if pv else (np.nan if not on else np.inf))   # inf: found, no classifier
        if (t + 1) % 10 == 0:
            print(f"  {t + 1}/{n_trials} trials")
    snr, L, cand_hit, best_p = map(np.array, (snr, L, cand_hit, best_p))
    hdr = "  ".join(f"{tt.bin_name(*b):>6}" for b in tt.SNR_BINS)
    print(f"  per-frame recall by injected SNR:\n  {'stage':<16} {hdr}")
    sel = [(snr >= lo) & (snr < hi) for lo, hi in tt.SNR_BINS]
    rows = {"candidates": [float(cand_hit[m].mean()) if m.any() else np.nan for m in sel]}
    print(f"  {'candidates':<16} " + "  ".join(f"{x:6.2f}" for x in rows["candidates"]))
    for p in (ps if model else []):
        if p <= 0:
            continue
        ok = cand_hit & (best_p >= p)
        rows[f"p>={p:g}"] = [float(ok[m].mean()) if m.any() else np.nan for m in sel]
        print(f"  {'classifier p>=' + format(p, 'g'):<16} " + "  ".join(f"{x:6.2f}" for x in rows[f'p>={p:g}']))
    print(f"  counts per bin: " + ", ".join(f"{tt.bin_name(*b)}: {int(m.sum())}" for b, m in zip(tt.SNR_BINS, sel)))
    print("  Compare with the 'per frame' rows of your synthetic --recall run.  A big drop here means the")
    print("  front end or the CNN does not carry over from the simulator to real noise.")
    return dict(n=int(len(snr)), recall_by_bin={k: dict(zip([tt.bin_name(*b) for b in tt.SNR_BINS], v))
                                                for k, v in rows.items()})


# ---------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", required=True, help="folder with NEOSSat .fits / .fits.gz files")
    ap.add_argument("--product", default="raw", choices=("raw", "cor"),
                    help="raw (default, what a flight camera would see) or CSA's bias-corrected _cor files")
    ap.add_argument("--onnx", help="runs/run1/terranova_classifier.onnx")
    ap.add_argument("--detector", default="line", choices=("line", "box"))
    ap.add_argument("--camera", default="B 50mm f/1.4, 5.86um", choices=list(rc.CAMERAS))
    ap.add_argument("--max-gap", type=float, default=600.0, help="s between frames that starts a new sequence")
    ap.add_argument("--p-grid", default="0,0.1,0.3")
    ap.add_argument("--confirm-grid", default="3,4")
    ap.add_argument("--max-miss", type=int, default=1)
    ap.add_argument("--edge-snr", type=float, default=15.0, help="single-frame edge-to-edge path (0 = off)")
    ap.add_argument("--edge-p", type=float, default=0.99)
    ap.add_argument("--edge-margin", type=float, default=10.0)
    ap.add_argument("--inject", type=int, default=0, metavar="N", help="injection-recovery with N synthetic streaks")
    ap.add_argument("--inject-per-frame", type=int, default=3)
    ap.add_argument("--png", action="store_true", help="save each frame with candidates circled")
    ap.add_argument("--png-dir", default="real_png")
    ap.add_argument("--out", default="real_neossat.json")
    args = ap.parse_args()

    files = find_files(args.dir, args.product)
    if not files:
        raise SystemExit(f"no {args.product} FITS files in {args.dir}")
    frames = [load_frame(f) for f in files]
    model = tt._get_model(args.onnx) if args.onnx else None
    c = rc.CAMERAS[args.camera]
    ps = [float(x) for x in args.p_grid.split(",")] if model else [0.0]
    ns = [int(x) for x in args.confirm_grid.split(",")]
    print(f"{len(frames)} {args.product} frames from {args.dir}")
    print(f"classifier: {args.onnx or 'none (classical only)'};  front end: {tt.front_end_label(argparse.Namespace(detector=args.detector, cosmic=2.0))}")
    f0 = frames[0]
    print(f"electrons: gain {f0['gain']} e-/ADU, read noise {f0['rn']} e-; median background "
          f"{np.median([np.median(f['img']) for f in frames]):.0f} e- per {f0['exp']:.0f} s exposure")

    seqs = sequences(frames, args.max_gap)
    summary = dict(dir=args.dir, product=args.product, onnx=args.onnx, detector=args.detector, sequences=[])
    print("\n=== Real-data false alarms (no debris injected; every alert needs a look) ===")
    for si, s in enumerate(seqs):
        r = report_sequence(si, s, args, model, c, ps, ns)
        if r:
            summary["sequences"].append(r)
    if args.png:
        print(f"\n  images with candidates circled: {args.png_dir}/")
    if args.inject:
        summary["inject"] = mode_inject(seqs, args, model, c, ps)
    with open(args.out, "w") as fh:
        json.dump(summary, fh, indent=1, default=lambda o: float(o) if np.isscalar(o) else str(o))
    print(f"\nsaved {args.out}")


if __name__ == "__main__":
    main()
