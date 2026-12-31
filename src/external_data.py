"""
Public labelled (and label-able) streak data, fetched and turned into tests for the Terranova pipeline.

    python external_data.py list                                   # what exists and what each one can test
    python external_data.py fetch streaksyolo --out ext/streaksyolo
    python external_data.py fetch frigate --out ext/frigate --max-files 200
    python external_data.py fetch hst-trails --out ext/hst
    python external_data.py streaksyolo --dir ext/streaksyolo --front-ends v3,v4,v5      # line stage on real streaks
    python external_data.py frigate --dir ext/frigate --onnx runs/ens_v5/terranova_classifier.onnx \
        --front-end v5 --crop center --write-crops ext/frigate_crops   # 3-frame tracking on a real wide-field sequence

Why these (Dec 2026 search; NEOSSat stays the main real-noise source):
  frigate      2,000 consecutive 16-bit FITS frames of a wide LEO field, 28 mm f/1.4 lens, 3.76 um pixels =
               ~27.7"/px, 0.5 s exposures (Scientific Data 2025, figshare 10.6084/m9.figshare.29545667).  The
               closest public match to Terranova's own camera (~24"/px, 0.1 s): short exposures, wide field, real
               satellites crossing, and CONSECUTIVE frames, so it is the only public data here that exercises the
               3-frame track confirmation NEOSSat's 110 s cadence cannot.  Not labelled: every confirmed track is
               a real satellite or a false alarm, so review the alerts (studio) and/or label them with TLEs.
  streaksyolo  smart-telescope frames (Stellina, 80 mm, IMX178) with YOLO boxes around every streak (Zenodo
               10.5281/zenodo.14047944, CC BY 4.0).  640 x 640 JPEG single frames, so no difference image and no
               classifier test; but real streak shapes, so a fair test of whether the LINE STAGE finds real
               streaks (recall) and how many elongated false candidates it makes per frame.  JPEG quantisation
               costs faint-streak sensitivity: read it as relative (v4 vs v5), not absolute.
  hst-trails   114,607 HST exposures flagged by citizen science + ML, 3,228 satellite trails (Zenodo 7474191).
               A catalogue table, not images; useful for a sanity check of trail rates, not for this pipeline.
Not public but worth asking for: the DRDC NEOSSat set of >30,000 labelled images (Ryall et al., AMOS 2024).
Every download link here comes from the dataset's own API at run time; if one fails, open the DOI in a browser.
"""
import argparse
import glob
import json
import os
import re
import sys
import time

import numpy as np

DATASETS = {
    "streaksyolo": dict(kind="zenodo", id="14047944", doi="10.5281/zenodo.14047944",
                        what="640x640 JPEG + YOLO boxes, Stellina smart telescope", license="CC BY 4.0"),
    "frigate": dict(kind="figshare", id="29545667", doi="10.6084/m9.figshare.29545667",
                    what="2000 consecutive 16-bit FITS, 9600x6422, ~27.7\"/px, 0.5 s", license="see figshare page"),
    "hst-trails": dict(kind="zenodo", id="7474191", doi="10.5281/zenodo.7474191",
                       what="CSV of satellite-trail classifications in 114,607 HST exposures", license="see Zenodo"),
}


# ---------------------------------------------------------------------- download
def _files(name):
    import requests
    d = DATASETS[name]
    if d["kind"] == "zenodo":
        r = requests.get(f"https://zenodo.org/api/records/{d['id']}", timeout=60)
        r.raise_for_status()
        return [(f["key"], f["links"]["self"], f.get("size", 0)) for f in r.json()["files"]]
    r = requests.get(f"https://api.figshare.com/v2/articles/{d['id']}/files", params=dict(page_size=1000), timeout=60)
    r.raise_for_status()
    return [(f["name"], f["download_url"], f.get("size", 0)) for f in r.json()]


def fetch(args):
    import requests
    files = _files(args.dataset)
    if args.match:
        files = [f for f in files if re.search(args.match, f[0])]
    files = files[:args.max_files] if args.max_files else files
    total = sum(f[2] for f in files) / 1e9
    print(f"{args.dataset}: {len(files)} file(s), {total:.2f} GB -> {args.out}")
    os.makedirs(args.out, exist_ok=True)
    s = requests.Session()
    for i, (name, url, size) in enumerate(files):
        path = os.path.join(args.out, name)
        if os.path.exists(path) and (not size or os.path.getsize(path) == size):
            continue
        for attempt in range(3):
            try:
                with s.get(url, stream=True, timeout=300) as r:
                    r.raise_for_status()
                    with open(path + ".part", "wb") as fh:
                        for chunk in r.iter_content(1 << 20):
                            fh.write(chunk)
                os.replace(path + ".part", path)
                break
            except Exception as e:
                print(f"  retry {name}: {e}")
                time.sleep(5)
        if path.endswith(".zip") and os.path.exists(path):
            import zipfile
            with zipfile.ZipFile(path) as z:
                z.extractall(args.out)
            print(f"  unzipped {name}")
        print(f"  {i + 1}/{len(files)} {name}")
    with open(os.path.join(args.out, "SOURCE.txt"), "w") as fh:
        fh.write(f"{args.dataset}: doi {DATASETS[args.dataset]['doi']}, licence {DATASETS[args.dataset]['license']}\n"
                 f"fetched {time.strftime('%Y-%m-%d')} by external_data.py; cite the dataset if you use it\n")


# ---------------------------------------------------------------------- shared
def _install(fe):
    import frontend_v4
    frontend_v4.use(fe)


def _angle_diff(a, b):
    d = (a - b + np.pi / 2) % np.pi - np.pi / 2
    return abs(d)


# ---------------------------------------------------------------------- StreaksYoloDataset: line stage on real streaks
def load_yolo_pairs(root):
    imgs = [p for p in glob.glob(os.path.join(root, "**", "*"), recursive=True)
            if p.lower().endswith((".jpg", ".jpeg", ".png", ".tif", ".tiff", ".fits", ".fit"))]
    out = []
    for p in sorted(imgs):
        stem = os.path.splitext(p)[0]
        lab = stem + ".txt"
        if not os.path.exists(lab):
            alt = re.sub(r"([/\\])images([/\\])", r"\1labels\2", stem) + ".txt"
            lab = alt if os.path.exists(alt) else None
        out.append((p, lab))
    return out


def read_grey(path):
    if path.lower().endswith((".fits", ".fit")):
        from astropy.io import fits
        with fits.open(path) as h:
            a = np.asarray(next(x for x in h if x.data is not None).data, np.float32)
        return a if a.ndim == 2 else a.reshape(-1, *a.shape[-2:])[0]
    from PIL import Image
    im = Image.open(path)
    a = np.asarray(im.convert("RGB") if im.mode not in ("L", "I;16", "I") else im, np.float32)
    return a if a.ndim == 2 else 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]


def streaksyolo(args):
    import terranova_reality_checks as rc
    pairs = load_yolo_pairs(args.dir)
    if args.limit:
        pairs = pairs[:args.limit]
    if not pairs:
        raise SystemExit(f"no images under {args.dir}")
    fes = args.front_ends.split(",")
    res = {fe: dict(found=0, streaks=0, false_long=[], neg_false=[]) for fe in fes}
    n_pos = 0
    t0 = time.time()
    for i, (img_p, lab_p) in enumerate(pairs):
        img = read_grey(img_p)
        H, W = img.shape
        boxes = []
        if lab_p:
            for ln in open(lab_p):
                v = ln.split()
                if len(v) >= 5:
                    _, xc, yc, w, h = map(float, v[:5])
                    boxes.append((xc * W, yc * H, w * W, h * H))
        n_pos += bool(boxes)
        B = 40 if min(H, W) >= 80 else max(8, min(H, W) // 4)
        cal = rc.calibrate_frame(img, np.zeros_like(img), B)
        sigma = float(rc.noise_sigma(cal))
        if sigma <= 0:
            continue
        for fe in fes:
            _install(fe)
            cs = rc.line_candidates(cal, sigma, max_cands=args.max_cands)
            longc = [cd for cd in cs if cd["length"] >= 8]
            matched = set()
            for xc, yc, w, h in boxes:
                diag = [np.arctan2(h, w), np.arctan2(-h, w)]
                ok = False
                for j, cd in enumerate(cs):
                    if abs(cd["x"] - xc) <= w / 2 + 4 and abs(cd["y"] - yc) <= h / 2 + 4:
                        if cd["length"] < 8 or min(_angle_diff(cd["angle"], a) for a in diag) <= np.radians(20):
                            ok = True
                            matched.add(j)
                res[fe]["found"] += ok
                res[fe]["streaks"] += 1
            fl = sum(1 for j, cd in enumerate(longc) if not any(
                abs(cd["x"] - xc) <= w / 2 + 4 and abs(cd["y"] - yc) <= h / 2 + 4 for xc, yc, w, h in boxes))
            (res[fe]["false_long"] if boxes else res[fe]["neg_false"]).append(fl)
        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{len(pairs)} images ({(time.time() - t0) / 60:.1f} min)")
    print(f"\n{len(pairs)} images ({n_pos} with streak boxes); single frames, no differencing; JPEG")
    print(f"  {'front end':<10} {'streaks found':>16} {'elongated false / image':>26}")
    for fe in fes:
        r = res[fe]
        allf = r["false_long"] + r["neg_false"]
        print(f"  {fe:<10} {r['found']:>6}/{r['streaks']:<6} ({r['found'] / max(r['streaks'], 1):.2f})"
              f" {np.mean(allf) if allf else float('nan'):>20.2f}")
    with open(args.out, "w") as fh:
        json.dump({fe: dict(found=r["found"], streaks=r["streaks"],
                            false_long_per_image=float(np.mean(r["false_long"] + r["neg_false"]) if (r["false_long"] + r["neg_false"]) else np.nan))
                   for fe, r in res.items()}, fh, indent=1)
    print(f"saved {args.out}.  A streak counts as found if a candidate lies inside its box (+4 px) and, if >= 8 px "
          f"long, points along a box diagonal (+-20 deg).")


# ---------------------------------------------------------------------- Frigate: tracking on a real sequence
def phase_shift(a, b):
    """Sub-pixel (dy, dx) such that scipy.ndimage.shift(a, (dy, dx)) lines a up with b (phase correlation on the
    central part of the frame, parabolic peak interpolation)."""
    ny, nx = a.shape
    s = (slice(ny // 8, ny - ny // 8), slice(nx // 8, nx - nx // 8))
    A, Bf = np.fft.fft2(np.clip(a[s], -50, 50)), np.fft.fft2(np.clip(b[s], -50, 50))
    R = Bf * np.conj(A)
    r = np.fft.ifft2(R / np.maximum(np.abs(R), 1e-9)).real
    n0, n1 = r.shape
    iy, ix = np.unravel_index(np.argmax(r), r.shape)

    def interp(m, c, p):
        den = m - 2 * c + p
        return 0.5 * (m - p) / den if abs(den) > 1e-12 else 0.0
    fy = iy + interp(r[(iy - 1) % n0, ix], r[iy, ix], r[(iy + 1) % n0, ix])
    fx = ix + interp(r[iy, (ix - 1) % n1], r[iy, ix], r[iy, (ix + 1) % n1])
    d = np.array([fy - n0 if fy > n0 / 2 else fy, fx - n1 if fx > n1 / 2 else fx])
    # refine with two Lucas-Kanade steps on the stars (the peak interpolation is biased by ~0.1-0.2 px)
    from scipy import ndimage as nd
    a_, b_ = np.clip(a[s], -50, 50), np.clip(b[s], -50, 50)
    for _ in range(2):
        w = nd.shift(a_, d, order=1, mode="nearest", prefilter=False)
        gy, gx = np.gradient(w)
        m = (np.abs(gy) + np.abs(gx)) > 1.0
        if m.sum() < 50:
            break
        G = np.stack([gy[m], gx[m]], 1)
        step = np.linalg.lstsq(G, -(b_ - w)[m], rcond=None)[0]
        d = d + step
        if np.abs(step).max() < 0.01:
            break
    return float(d[0]), float(d[1])


def frigate(args):
    import frontend_v4
    frontend_v4.use(args.front_end)
    import terranova_reality_checks as rc
    import terranova_tracking as tt
    from astropy.io import fits
    from scipy import ndimage as nd
    files = sorted(glob.glob(os.path.join(args.dir, "**", "*.fit*"), recursive=True))[::args.stride]
    if args.limit:
        files = files[:args.limit]
    if len(files) < 3:
        raise SystemExit(f"need >= 3 FITS frames under {args.dir}")
    model = tt._get_model(args.onnx) if args.onnx else None

    def load(p):
        with fits.open(p) as h:
            hdu = next(x for x in h if x.data is not None)
            a = np.asarray(hdu.data, np.float32)
        a = a if a.ndim == 2 else a.reshape(-1, *a.shape[-2:])[0]
        H, W = a.shape
        if args.crop == "full":
            return a
        if args.crop == "center":
            w, h = min(1920, W), min(1200, H)
            x0, y0 = (W - w) // 2, (H - h) // 2
        else:
            x0, y0, w, h = map(int, args.crop.split(","))
        return np.ascontiguousarray(a[y0:y0 + h, x0:x0 + w])

    imgs = [load(p) for p in files]
    ny, nx = imgs[0].shape
    print(f"{len(files)} frames, crop {nx} x {ny}, front end {args.front_end}, classifier {args.onnx or 'none'}")
    if args.write_crops:
        os.makedirs(args.write_crops, exist_ok=True)
        for p, a in zip(files, imgs):
            fits.PrimaryHDU(a).writeto(os.path.join(args.write_crops, os.path.basename(p).split(".")[0] + "_crop.fits"),
                                       overwrite=True)
        print(f"  cropped frames written to {args.write_crops} (drop them into terranova_studio.py)")
    z = np.zeros((ny, nx), np.float32)
    cal = [rc.calibrate_frame(a, z, 40) for a in imgs]
    norm = [c / max(float(rc.noise_sigma(c)), 1e-9) for c in cal]          # registration works in sigma units
    frames_c, counts, shifts = [], [], []
    for k in range(1, len(cal)):
        dy, dx = phase_shift(norm[k - 1], norm[k])                  # star motion between the two frames
        shifts.append((dy, dx))
        prev_s = nd.shift(cal[k - 1], (dy, dx), order=1, mode="nearest", prefilter=False)
        diff = (cal[k] - prev_s).astype(np.float32)
        sigma = float(rc.noise_sigma(diff))
        cs = rc.line_candidates(diff, sigma, max_cands=args.max_cands)
        b = args.border + int(np.ceil(max(abs(dy), abs(dx))))
        cs = [cd for cd in cs if b <= cd["x"] < nx - b and b <= cd["y"] < ny - b]
        if model is not None and cs:
            p = model.score(cal[k], prev_s, diff, sigma, cs, 64)
        else:
            p = np.full(len(cs), np.nan)
        for cd, pv in zip(cs, p):
            cd["p"] = float(pv)
        frames_c.append((k, tt._strip(cs)))
        counts.append(len(cs))
        if k % 20 == 0:
            print(f"  frame {k}/{len(cal) - 1}: {len(cs)} candidates, star shift ({dx:+.2f}, {dy:+.2f}) px")
    ps = [float(v) for v in args.p_grid.split(",")] if model is not None else [0.0]
    rows, alerts_out = [], {}
    for p in ps:
        tr = tt.run_tracker(frames_c, 0.0, nx, ny, p_min=p, n_confirm=args.confirm, max_miss=1)
        al = [a for a in tr.alerts if a["kind"] == "track"]
        rows.append((p, len(al)))
        alerts_out[f"p>={p:g}"] = [dict(frames=[files[i] for i in a["frames"]], pts=a["pts"],
                                        speed_px_per_frame=a["speed_px_per_frame"], snr=a["snr"], p=a["p"]) for a in al]
    print(f"\n  median star shift between frames: dx {np.median([s[1] for s in shifts]):+.2f}, "
          f"dy {np.median([s[0] for s in shifts]):+.2f} px; candidates per frame median {np.median(counts):.0f}")
    print(f"  confirmed tracks ({args.confirm} frames) in {len(frames_c)} difference frames:")
    for p, n in rows:
        print(f"    p >= {p:g}: {n}")
    print("  Unlabelled data: each track is a real satellite or a false alarm.  Open the frames listed in the JSON in")
    print("  the studio (--write-crops) and mark them; with the site's location and TLEs they can be labelled exactly.")
    with open(args.out, "w") as fh:
        json.dump(dict(files=len(files), crop=[nx, ny], front_end=args.front_end, onnx=args.onnx,
                       candidates_per_frame=counts, star_shift=shifts, tracks=dict(rows), alerts=alerts_out), fh, indent=1)
    print(f"  saved {args.out}")


# ---------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    f = sub.add_parser("fetch")
    f.add_argument("dataset", choices=list(DATASETS))
    f.add_argument("--out", required=True)
    f.add_argument("--max-files", type=int, default=0)
    f.add_argument("--match", help="regex on file names, e.g. 'Capture_0(1[0-9]{2})' for frames 100-199")
    s = sub.add_parser("streaksyolo")
    s.add_argument("--dir", required=True)
    s.add_argument("--front-ends", default="v3,v4,v5")
    s.add_argument("--max-cands", type=int, default=500)
    s.add_argument("--limit", type=int, default=0)
    s.add_argument("--out", default="streaksyolo_eval.json")
    g = sub.add_parser("frigate")
    g.add_argument("--dir", required=True)
    g.add_argument("--front-end", default="v5", choices=("v3", "v4", "v5"))
    g.add_argument("--onnx")
    g.add_argument("--p-grid", default="0.2,0.35,0.5")
    g.add_argument("--confirm", type=int, default=3)
    g.add_argument("--crop", default="center", help="center (1920x1200, Terranova's sensor), full, or x0,y0,w,h")
    g.add_argument("--stride", type=int, default=1, help="use every Nth frame")
    g.add_argument("--limit", type=int, default=0)
    g.add_argument("--max-cands", type=int, default=64)
    g.add_argument("--border", type=int, default=8)
    g.add_argument("--write-crops", help="also write the cropped frames as FITS here (for the studio)")
    g.add_argument("--out", default="frigate_eval.json")
    args = ap.parse_args()
    if args.cmd == "list":
        for k, d in DATASETS.items():
            print(f"{k:<12} doi {d['doi']:<28} {d['what']} ({d['license']})")
        print("\n" + __doc__.split("Why these")[1].split("Every download")[0])
    elif args.cmd == "fetch":
        fetch(args)
    elif args.cmd == "streaksyolo":
        streaksyolo(args)
    else:
        frigate(args)


if __name__ == "__main__":
    main()
