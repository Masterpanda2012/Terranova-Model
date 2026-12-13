"""
Test the Terranova classifier on your own camera frames.

    python evaluate_real.py --frames night1/frames --darks night1/darks --out night1/out \
        --model runs/v1/terranova_classifier.onnx \
        --wcs night1/wcs.fits --tle night1/active.txt --lat 49.26 --lon -123.25 --elev 80

What it does
  1. Builds a master dark from --darks (median).
  2. Runs every pair of consecutive frames through the SAME onboard pipeline used in
     training (terranova_reality_checks.OnboardPipeline) and cuts 3 x 64 x 64 cut-outs.
  3. Auto-labels candidates that lie on a catalogued satellite's predicted track
     (needs --wcs, --tle, --lat/--lon and frame times). Everything else is "artifact".
  4. Writes out/review.html: open it in a browser, check or fix each label, press
     "Download labels.csv" and save that file into the out folder.
  5. Scores the model (if --model is given) and saves out/real_testset.npz.
Rerun the same command after saving labels.csv: your labels override the automatic ones.

Frames: 16-bit FITS, TIFF or PNG, one file per frame, in time order by filename.
Never use JPEG or video files: compression destroys faint streaks.

Frame times (needed for auto-labelling), first match wins:
  --times times.csv     columns: filename,time_utc  (ISO, e.g. 2026-11-20T02:14:05.130)
  FITS header DATE-OBS  (exposure start; --exposure is added / 2 to get mid-exposure)
  --start ISO --fps N   start time of the first frame and the frame rate

Pointing (--wcs): upload one frame to https://nova.astrometry.net, download its "new-image"
or "wcs.fits" file, and say which frame it was with --wcs-frame (default 0). For a camera on
a fixed tripod the script moves the pointing with Earth's rotation; add --tracking if the
mount follows the stars.

Satellite orbits (--tle): download a TLE file from CelesTrak for the same night, e.g.
https://celestrak.org/NORAD/elements/gp.php?GROUP=active&FORMAT=tle  (save as active.txt).
"""
import argparse
import base64
import csv
import glob
import io
import json
import os

import numpy as np

import terranova_reality_checks as rc

FITS_EXT = (".fits", ".fit", ".fts")
IMG_EXT = FITS_EXT + (".tif", ".tiff", ".png")
SIDEREAL_DEG_PER_S = 15.041067 / 3600.0
MAX_CANDS_PER_FRAME = 128


# ---------------------------------------------------------------- loading
def list_images(folder):
    files = sorted(f for f in glob.glob(os.path.join(folder, "*")) if f.lower().endswith(IMG_EXT))
    if not files:
        raise SystemExit(f"no FITS/TIFF/PNG images in {folder}")
    return files


def load_image(path):
    if path.lower().endswith(FITS_EXT):
        from astropy.io import fits
        with fits.open(path) as h:
            hdu = next(x for x in h if x.data is not None)
            img, hdr = hdu.data.astype(np.float32), dict(hdu.header)
    else:
        from PIL import Image
        img, hdr = np.asarray(Image.open(path)).astype(np.float32), {}
    if img.ndim == 3:
        print(f"  warning: {os.path.basename(path)} is colour; averaging channels (use mono frames)")
        img = img.mean(axis=2 if img.shape[2] <= 4 else 0)
    return img, hdr


def master_dark(folder, shape):
    if not folder:
        print("  no --darks given: hot pixels will only be removed by frame differencing")
        return np.zeros(shape, np.float32)
    stack = [load_image(f)[0] for f in list_images(folder)]
    if stack[0].shape != shape:
        raise SystemExit(f"dark frames are {stack[0].shape}, light frames are {shape}")
    print(f"  master dark from {len(stack)} frames")
    return np.median(np.stack(stack), axis=0).astype(np.float32)


def frame_times(files, headers, args):
    """Mid-exposure times as astropy Time, or None."""
    from astropy.time import Time, TimeDelta
    half = TimeDelta(args.exposure / 2, format="sec")
    if args.times:
        with open(args.times) as f:
            table = {os.path.basename(r["filename"]): r["time_utc"] for r in csv.DictReader(f)}
        missing = [os.path.basename(p) for p in files if os.path.basename(p) not in table]
        if missing:
            raise SystemExit(f"{len(missing)} frames missing from {args.times}, e.g. {missing[0]}")
        return [Time(table[os.path.basename(p)], scale="utc") for p in files]   # assumed mid-exposure
    if headers and all("DATE-OBS" in h for h in headers):
        return [Time(h["DATE-OBS"], scale="utc") + half for h in headers]
    if args.start:
        t0 = Time(args.start, scale="utc") + half
        return [t0 + TimeDelta(i / args.fps, format="sec") for i in range(len(files))]
    return None


# ---------------------------------------------------------------- candidates
def find_candidates(files, dark, drift, cap=MAX_CANDS_PER_FRAME):
    """Run the onboard pipeline over consecutive frames; return records and cut-outs."""
    pipe = rc.OnboardPipeline(rc.CAMERAS["B 50mm f/1.4, 5.86um"], dark, drift)
    records, cuts = [], []
    pipe.step(load_image(files[0])[0])
    for i in range(1, len(files)):
        cands, _, _ = pipe.step(load_image(files[i])[0])
        cands = sorted(cands, key=lambda d: -d["snr"])[:cap]
        if cands:
            cuts.append(rc.make_cutouts(*pipe.last, cands).astype(np.float16))
        for cd in cands:
            records.append(dict(id=len(records), frame=i, file=os.path.basename(files[i]),
                                x=round(cd["x"], 2), y=round(cd["y"], 2), length=round(cd["length"], 1),
                                angle=round(cd["angle"], 4), snr=round(cd["snr"], 2)))
        if i % 50 == 0:
            print(f"  frame {i}/{len(files) - 1}: {len(records)} candidates so far")
    x = np.concatenate(cuts) if cuts else np.zeros((0, 3, 64, 64), np.float16)
    return records, x


# ---------------------------------------------------------------- auto-labelling
def seg_distance(px, py, x0, y0, x1, y1, extend):
    """Perpendicular distance from point to segment (x0,y0)-(x1,y1) extended by `extend` px at
    each end; inf if beyond the extended ends."""
    dx, dy = x1 - x0, y1 - y0
    L = np.hypot(dx, dy)
    if L < 1e-6:
        return np.hypot(px - x0, py - y0)
    ux, uy = dx / L, dy / L
    along = (px - x0) * ux + (py - y0) * uy
    perp = abs(-(px - x0) * uy + (py - y0) * ux)
    return perp if -extend <= along <= L + extend else np.inf


def auto_label(records, times, shape, args):
    """Label candidates on catalogued satellite tracks.  Returns (labels, names, crossings)."""
    from astropy.io import fits
    from astropy.wcs import WCS
    from skyfield.api import load, wgs84

    w0 = WCS(fits.getheader(args.wcs), naxis=2)
    t_ref = times[args.wcs_frame]
    ts = load.timescale()
    sats = load.tle_file(args.tle)
    obs = wgs84.latlon(args.lat, args.lon, elevation_m=args.elev)
    frames = sorted({r["frame"] for r in records} | set(range(1, len(times))))
    half = args.exposure / 2
    from astropy.time import Time, TimeDelta
    tt = Time([times[i] for i in frames])
    t_start = ts.from_astropy(tt - TimeDelta(half, format="sec"))
    t_end = ts.from_astropy(tt + TimeDelta(half, format="sec"))
    t_mid = ts.from_astropy(times[len(times) // 2])
    ny, nx = shape
    margin = 200

    # keep satellites above the horizon at mid-session
    up = [s for s in sats if (s - obs).at(t_mid).altaz()[0].degrees > 0]
    print(f"  {len(sats)} satellites in {os.path.basename(args.tle)}, {len(up)} above the horizon")

    tracks = {f: [] for f in frames}           # frame -> list of (name, x0, y0, x1, y1)
    for s in up:
        ra0, dec0, _ = (s - obs).at(t_start).radec()
        ra1, dec1, _ = (s - obs).at(t_end).radec()
        for k, f in enumerate(frames):
            w = w0.deepcopy()
            if not args.tracking:
                w.wcs.crval[0] += (times[f] - t_ref).sec * SIDEREAL_DEG_PER_S
            x0, y0 = w.world_to_pixel_values(ra0._degrees[k], dec0.degrees[k])
            x1, y1 = w.world_to_pixel_values(ra1._degrees[k], dec1.degrees[k])
            if all(np.isfinite([x0, y0, x1, y1])) and \
                    max(min(x0, x1), -margin) < nx + margin and max(x0, x1) > -margin and \
                    min(y0, y1) < ny + margin and max(y0, y1) > -margin:
                tracks[f].append((s.name, float(x0), float(y0), float(x1), float(y1)))

    labels, names = [], []
    matched = set()
    for r in records:
        best, who = np.inf, ""
        for name, x0, y0, x1, y1 in tracks.get(r["frame"], []):
            d = seg_distance(r["x"], r["y"], x0, y0, x1, y1, args.tol_along)
            if d < best:
                best, who = d, name
        hit = best <= args.tol
        labels.append(1 if hit else 0)
        names.append(who if hit else "")
        if hit:
            matched.add((r["frame"], who))
    crossings = [(f, name) for f, tl in tracks.items() for (name, *_r) in tl
                 if 0 <= (_r[0] + _r[2]) / 2 < nx and 0 <= (_r[1] + _r[3]) / 2 < ny]
    missed = [c for c in crossings if c not in matched]
    print(f"  predicted satellite crossings in view: {len(crossings)}; "
          f"with a candidate: {len(crossings) - len(missed)} (the rest may be unlit, too faint, or off-track)")
    return labels, names, crossings


# ---------------------------------------------------------------- review page
def thumb(arr, vmin, vmax):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.image as mpimg
    buf = io.BytesIO()
    mpimg.imsave(buf, np.clip(arr, vmin, vmax), cmap="gray", vmin=vmin, vmax=vmax, format="png")
    return base64.b64encode(buf.getvalue()).decode()


def write_review(path, records, x):
    cards = []
    for r, xi in zip(records, x.astype(np.float32)):
        lab = r.get("label", -1)
        sel = {1: "real", 0: "artifact"}.get(lab, "skip")
        info = f"#{r['id']} frame {r['frame']} SNR {r['snr']}"
        if r.get("prob") is not None:
            info += f" &middot; P(real) {r['prob']:.2f}"
        if r.get("satellite"):
            info += f"<br>{r['satellite']}"
        radios = "".join(
            f"<label><input type='radio' name='c{r['id']}' value='{v}' {'checked' if sel == n else ''}>{n}</label>"
            for n, v in (("real", 1), ("artifact", 0), ("skip", -1)))
        cards.append(f"<div class='card {sel}'><img src='data:image/png;base64,{thumb(xi[1], -3, 15)}' title='current'>"
                     f"<img src='data:image/png;base64,{thumb(xi[2], -5, 15)}' title='difference'>"
                     f"<div class='info'>{info}</div><div class='r'>{radios}</div></div>")
    html = f"""<!doctype html><html><head><meta charset='utf-8'><title>Terranova label review</title>
<style>
body{{font:14px system-ui,sans-serif;margin:16px;background:#fafafa;color:#222}}
.bar{{position:sticky;top:0;background:#fafafa;padding:8px 0;border-bottom:1px solid #ddd;margin-bottom:12px}}
button{{font-size:14px;padding:6px 12px}} .grid{{display:flex;flex-wrap:wrap;gap:10px}}
.card{{background:#fff;border:2px solid #ccc;border-radius:8px;padding:6px;width:280px}}
.card.real{{border-color:#2a8a3e}} .card.artifact{{border-color:#c0392b}}
img{{width:128px;height:128px;image-rendering:pixelated;margin-right:4px}}
.info{{font-size:12px;margin:4px 0}} .r label{{margin-right:10px}}
</style></head><body>
<div class='bar'><b>{len(records)} candidates.</b> Left: current frame. Right: difference from the previous frame
(a real object is a bright line or dot; star leftovers are dark-and-bright pairs; cosmic rays are tiny sharp spots).
Pre-filled from catalogue matching. <button onclick='dl()'>Download labels.csv</button>
then save it into this folder and rerun evaluate_real.py.</div>
<div class='grid'>{''.join(cards)}</div>
<script>
document.querySelectorAll('input[type=radio]').forEach(e=>e.addEventListener('change',ev=>{{
 const c=ev.target.closest('.card');c.className='card '+ev.target.parentElement.textContent.trim();}}));
function dl(){{let s='id,label\\n';
 document.querySelectorAll('.card').forEach(c=>{{const i=c.querySelector('input:checked');
  if(i) s+=i.name.slice(1)+','+i.value+'\\n';}});
 const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([s],{{type:'text/csv'}}));
 a.download='labels.csv';a.click();}}
</script></body></html>"""
    with open(path, "w") as f:
        f.write(html)


# ---------------------------------------------------------------- scoring
def auc(score, y):
    order = np.argsort(score)
    ranks = np.empty(len(score))
    ranks[order] = np.arange(1, len(score) + 1)
    n1, n0 = y.sum(), len(y) - y.sum()
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def ece(prob, y, bins=10):
    order = np.argsort(prob)
    return float(sum(len(i) / len(prob) * abs(prob[i].mean() - y[i].mean())
                     for i in np.array_split(order, min(bins, len(prob))) if len(i)))


def run_model(path, x):
    import onnxruntime as ort
    s = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    out = [s.run(None, {"cutouts": x[i:i + 512].astype(np.float32)})[0] for i in range(0, len(x), 512)]
    return np.concatenate(out)[:, 1] if out else np.zeros(0)


def score(records, prob, model_path, n_frames):
    lab = np.array([r["label"] for r in records])
    keep = lab >= 0
    y, p = lab[keep], prob[keep]
    print(f"\n=== Real-data results: {keep.sum()} labelled candidates "
          f"({int(y.sum())} real, {int((y == 0).sum())} artifact) from {n_frames} frames ===")
    if y.sum() == 0 or (y == 0).sum() == 0:
        print("  need at least one real and one artifact label to score; review and label more candidates")
        return {}
    thr = {"0.5": 0.5}
    card = os.path.join(os.path.dirname(model_path), "model_card.json")
    if os.path.exists(card):
        thr.update(json.load(open(card)).get("thresholds_from_val", {}))
    res = {"auc": auc(p, y), "ece": ece(p, y), "n_real": int(y.sum()), "n_artifact": int((y == 0).sum()),
           "operating_points": {}}
    print(f"  AUC {res['auc']:.3f}   ECE {res['ece']:.3f}   (synthetic test set: see the model card)")
    snr = np.array([r["snr"] for r in records])[keep]
    for name, t in thr.items():
        rec = float((p[y == 1] >= t).mean())
        fpr = float((p[y == 0] >= t).mean())
        fa_frame = float(((p >= t) & (y == 0)).sum() / max(n_frames - 1, 1))
        by = []
        for lo, hi in ((0, 10), (10, 20), (20, 1e9)):
            m = (y == 1) & (snr >= lo) & (snr < hi)
            if m.any():
                by.append(f"SNR {lo}-{hi if hi < 1e8 else 'up'}: {(p[m] >= t).mean():.2f} (n={m.sum()})")
        res["operating_points"][name] = dict(threshold=t, recall=rec, false_positive_rate=fpr,
                                             false_candidates_per_frame=fa_frame)
        print(f"  threshold {name} ({t:.3f}): recall {rec:.2f}, artifacts passed {fpr:.3f}, "
              f"false candidates per frame {fa_frame:.2f}   " + "  ".join(by))
    print("  SNR here is the candidate stage's SNR, not the matched-filter SNR used for synthetic data.")
    return res


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frames", required=True)
    ap.add_argument("--darks")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", help="ONNX classifier, e.g. runs/v1/terranova_classifier.onnx")
    ap.add_argument("--exposure", type=float, default=0.1, help="exposure time, s")
    ap.add_argument("--drift", type=float, default=0.0,
                    help="star motion between frames along x, px (about 0 on the ground; ~0.94 in orbit)")
    ap.add_argument("--times")
    ap.add_argument("--start")
    ap.add_argument("--fps", type=float, default=10.0)
    ap.add_argument("--wcs")
    ap.add_argument("--wcs-frame", type=int, default=0)
    ap.add_argument("--tracking", action="store_true")
    ap.add_argument("--tle")
    ap.add_argument("--lat", type=float)
    ap.add_argument("--lon", type=float)
    ap.add_argument("--elev", type=float, default=0.0)
    ap.add_argument("--tol", type=float, default=15.0, help="max distance across a predicted track, px")
    ap.add_argument("--tol-along", type=float, default=80.0,
                    help="allowed slip along a predicted track, px (orbit and clock errors)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    files = list_images(args.frames)
    first, _ = load_image(files[0])
    headers = [load_image(f)[1] for f in files] if files[0].lower().endswith(FITS_EXT) else []
    print(f"{len(files)} frames of {first.shape[1]} x {first.shape[0]} from {args.frames}")
    dark = master_dark(args.darks, first.shape)

    cache = os.path.join(args.out, "candidates.npz")
    if os.path.exists(cache):
        z = np.load(cache, allow_pickle=True)
        x, records = z["x"], list(z["records"])
        print(f"  reusing {len(records)} candidates from {cache} (delete it to recompute)")
    else:
        records, x = find_candidates(files, dark, args.drift)
        np.savez_compressed(cache, x=x, records=np.array(records, dtype=object))
        print(f"  {len(records)} candidates from {len(files) - 1} frame pairs")

    for r in records:
        r.update(label=-1, auto_label=-1, satellite="", prob=None)
    times = frame_times(files, headers, args)
    if args.wcs and args.tle and args.lat is not None and args.lon is not None:
        if times is None:
            print("  auto-labelling skipped: no frame times (use --times, DATE-OBS or --start/--fps)")
        else:
            labels, names, _ = auto_label(records, times, first.shape, args)
            for r, l, n in zip(records, labels, names):
                r.update(auto_label=l, label=l, satellite=n)
            print(f"  auto-labelled: {sum(labels)} real (on a satellite track), {len(labels) - sum(labels)} artifact")
    else:
        print("  auto-labelling off (needs --wcs, --tle, --lat, --lon); label everything on the review page")

    lab_path = os.path.join(args.out, "labels.csv")
    if os.path.exists(lab_path):
        with open(lab_path) as f:
            manual = {int(r["id"]): int(r["label"]) for r in csv.DictReader(f)}
        for r in records:
            if r["id"] in manual:
                r["label"] = manual[r["id"]]
        print(f"  applied {len(manual)} labels from {lab_path}")

    prob = np.full(len(records), np.nan)
    if args.model and len(records):
        prob = run_model(args.model, x)
        for r, p in zip(records, prob):
            r["prob"] = float(p)

    write_review(os.path.join(args.out, "review.html"), records, x)
    with open(os.path.join(args.out, "candidates.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(records[0].keys()) if records else ["id"])
        wr.writeheader()
        wr.writerows(records)

    keep = np.array([r["label"] >= 0 for r in records], bool)
    if keep.any():
        np.savez_compressed(os.path.join(args.out, "real_testset.npz"), x=x[keep],
                            y=np.array([r["label"] for r in records])[keep].astype(np.int64),
                            snr=np.array([r["snr"] for r in records], np.float32)[keep])
    res = score(records, prob, args.model, len(files)) if args.model and keep.any() else {}
    if res:
        with open(os.path.join(args.out, "results.json"), "w") as f:
            json.dump(res, f, indent=2)
    print(f"\nWrote {args.out}/review.html, candidates.csv"
          + (", real_testset.npz" if keep.any() else "") + (", results.json" if res else ""))
    print("Open review.html, fix labels, download labels.csv into that folder, and rerun this command.")


if __name__ == "__main__":
    main()
