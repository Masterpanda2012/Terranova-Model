"""
Fetch NEOSSat frames from the Canadian Astronomy Data Centre (CADC) by day, ready for real_eval.py
and real_bank.py.  Public data: no account or API key needed.

    pip install astroquery requests

    python neossat_fetch.py --probe                                   # 1. check the connection + file naming
    python neossat_fetch.py --scan 2026 --from 1 --to 120             # 2. which days have long steady runs
    python neossat_fetch.py --days 2026014 2026032 2026060 --out ../real_data/neossat     # 3. download

--scan lists, per day, how many frames CADC has, the longest run of frames of ONE target less than
--max-gap s apart (steady sequences need >= 4), and the targets.  Dark frames (target DARK / BIAS:
shutter closed, no sky) are left out unless --include-darks.  It downloads nothing.  Pick days with long runs and
different targets.
--days downloads each day into <out>/<day>/ (skips files you already have), checks each file opens as
FITS, and prints how many frames are steady FINE_POINT, read from the headers.  By default it takes only
the day's longest run of one target, up to --max-frames (40): ~170 MB per day instead of up to 1.7 GB.
--all takes every frame; --target picks frames by target name (e.g. tle-39088 for a satellite).

If --probe or --scan fails or finds nothing, paste its output to Claude: the archive's naming may differ
from what this script expects, and the query is easy to adjust.
"""
import argparse
import os
import re
import sys
import time
from collections import defaultdict
from datetime import datetime

COLLECTION = "NEOSSAT"
FILE_RE = re.compile(r"NEOS_SCI_(\d{7})(\d{6})")      # NEOS_SCI_<YYYYDDD><HHMMSS>
MINOC = "https://ws-cadc.canfar.net/minoc/files/"      # CADC file service (fallback download route)


def cadc():
    try:
        from astroquery.cadc import Cadc
    except ImportError:
        sys.exit("astroquery is not installed: pip install astroquery requests")
    return Cadc()


def query(c, adql):
    for attempt in range(3):
        try:
            return c.exec_sync(adql)
        except Exception as e:                           # network hiccups: retry, then give up loudly
            if attempt == 2:
                sys.exit(f"CADC query failed: {e}\nquery was:\n{adql}")
            time.sleep(5)


def artifact_query(pattern, product):
    return f"""
SELECT o.observationID, o.target_name, p.productID, p.publisherID, a.uri, a.contentLength
FROM caom2.Observation AS o
JOIN caom2.Plane AS p ON p.obsID = o.obsID
JOIN caom2.Artifact AS a ON a.planeID = p.planeID
WHERE o.collection = '{COLLECTION}'
  AND a.uri LIKE '%NEOS_SCI_{pattern}%{product_suffix(product)}'
"""


def product_suffix(product):
    return {"raw": ".fits%", "cor": "_cor.fits%", "cord": "_cord.fits%"}[product]


def keep_product(name, product):
    if product == "raw":
        return not re.search(r"_(cor|cord|clean)\.fits", name)
    return re.search(rf"_{product}\.fits", name) is not None


def is_dark(target):
    t = str(target).strip().upper()
    return t.startswith("DARK") or t.startswith("BIAS")


def fname(uri):
    return uri.split("/")[-1]


def stamp(name):
    m = FILE_RE.search(name)
    return datetime.strptime(m.group(1) + m.group(2), "%Y%j%H%M%S") if m else None


def longest_run(times, max_gap):
    times = sorted(times)
    best = cur = 1 if times else 0
    for a, b in zip(times, times[1:]):
        cur = cur + 1 if (b - a).total_seconds() <= max_gap else 1
        best = max(best, cur)
    return best


# ---------------------------------------------------------------------- modes
def probe(args):
    c = cadc()
    print("connecting to CADC ...")
    cols = c.get_collections()
    print(f"  {len(cols)} collections; NEOSSAT present: {COLLECTION in cols}")
    if COLLECTION in cols:
        print(f"  {COLLECTION}: {cols[COLLECTION]}")
    t = query(c, f"""
SELECT TOP 8 o.observationID, o.target_name, p.productID, a.uri, a.contentLength
FROM caom2.Observation AS o
JOIN caom2.Plane AS p ON p.obsID = o.obsID
JOIN caom2.Artifact AS a ON a.planeID = p.planeID
WHERE o.collection = '{COLLECTION}' AND a.uri LIKE '%NEOS_SCI_2026%'
""")
    print(f"\nsample of 2026 artifacts ({len(t)} rows):")
    for r in t:
        print(f"  obs {r['observationID']}  target {r['target_name']}  product {r['productID']}  uri {r['uri']}  "
              f"{int(r['contentLength'] or 0) / 1e6:.1f} MB")
    if len(t) == 0:
        print("  nothing matched NEOS_SCI_2026: paste this output to Claude.")
    else:
        print("\nOK: file names look as expected.  Next: --scan.")


def scan(args):
    c = cadc()
    per_day = defaultdict(lambda: dict(times=[], targets=defaultdict(list)))
    n_dark = 0
    # one query per 10 days (prefix YYYYDD), so no single result is huge
    prefixes = sorted({f"{args.scan}{d:03d}"[:6] for d in range(args.from_, args.to + 1)})
    for i, pre in enumerate(prefixes):
        t = query(c, artifact_query(pre, args.product))
        for r in t:
            n = fname(str(r["uri"]))
            if not keep_product(n, args.product):
                continue
            if is_dark(r["target_name"]) and not args.include_darks:
                n_dark += 1
                continue
            ts = stamp(n)
            if ts is None:
                continue
            day = ts.strftime("%Y%j")
            if not (args.from_ <= int(day[4:]) <= args.to):
                continue
            per_day[day]["times"].append(ts)
            per_day[day]["targets"][str(r["target_name"]).strip()].append(ts)
        print(f"  queried {pre}x ({i + 1}/{len(prefixes)}): {len(t)} artifacts", file=sys.stderr)
    if not per_day:
        print("no frames found in that range: paste this output to Claude")
        return
    if n_dark:
        print(f"  ({n_dark} dark frames left out; --include-darks to keep them)", file=sys.stderr)
    print(f"\n{'day':<9} {'date':<11} {'frames':>6} {'longest run':>12}  {'(target)':<22} all targets")
    good = []
    for day in sorted(per_day):
        d = per_day[day]
        runs = {t: longest_run(v, args.max_gap) for t, v in d["targets"].items()}
        best_t = max(runs, key=runs.get)
        run = runs[best_t]
        date = datetime.strptime(day, "%Y%j").strftime("%Y-%m-%d")
        tg = ", ".join(sorted(d["targets"]))[:50]
        flag = "  <- usable" if run >= 4 else ""
        print(f"{day:<9} {date:<11} {len(d['times']):6d} {run:12d}  {best_t[:22]:<22} {tg}{flag}")
        if run >= 4:
            good.append(day)
    print(f"\n{len(good)} day(s) with a run of >= 4 frames (gap <= {args.max_gap:g} s).  The run length uses file times "
          f"only; FINE_POINT vs slewing is checked from the headers after download.")
    if good:
        print("to download them:\n  python neossat_fetch.py --out ../real_data/neossat --days " + " ".join(good[:15]))


def best_run(rows, max_gap, max_frames):
    """Rows of the longest run of one target with gaps <= max_gap, at most max_frames of it."""
    by_t = defaultdict(list)
    for r in rows:
        by_t[str(r["target_name"]).strip()].append(r)
    best = []
    for rs in by_t.values():
        rs = sorted(rs, key=lambda r: stamp(fname(str(r["uri"]))))
        cur = [rs[0]]
        for a, b in zip(rs, rs[1:]):
            gap = (stamp(fname(str(b["uri"]))) - stamp(fname(str(a["uri"])))).total_seconds()
            if gap <= max_gap:
                cur.append(b)
            else:
                best = cur if len(cur) > len(best) else best
                cur = [b]
        best = cur if len(cur) > len(best) else best
    return best[:max_frames]


def download_one(session, urls, path):
    tmp = path + ".part"
    for url in urls:
        for attempt in range(3):
            try:
                with session.get(url, stream=True, timeout=120) as r:
                    if r.status_code != 200:
                        break                                # try the next URL
                    with open(tmp, "wb") as fh:
                        for chunk in r.iter_content(1 << 20):
                            fh.write(chunk)
                os.replace(tmp, path)
                return True
            except Exception:
                time.sleep(3)
    if os.path.exists(tmp):
        os.remove(tmp)
    return False


def fetch(args):
    import requests
    from astropy.io import fits
    c = cadc()
    s = requests.Session()
    for day in args.days:
        if not re.fullmatch(r"\d{7}", day):
            print(f"skipping {day!r}: days are YYYYDDD, e.g. 2026014")
            continue
        out = os.path.join(args.out, day)
        os.makedirs(out, exist_ok=True)
        t = query(c, artifact_query(day, args.product))
        rows = [r for r in t if keep_product(fname(str(r["uri"])), args.product)
                and (args.include_darks or not is_dark(r["target_name"]))
                and stamp(fname(str(r["uri"]))) is not None
                and (not args.target or args.target.lower() in str(r["target_name"]).lower())]
        n_all = len(rows)
        if not args.all and rows:
            rows = best_run(rows, args.max_gap, args.max_frames)
            tgt = str(rows[0]["target_name"]).strip()
            print(f"\n{day}: {n_all} {args.product} files at CADC; taking the longest steady run: {len(rows)} frames of "
                  f"{tgt} -> {out}/")
        else:
            print(f"\n{day}: {len(rows)} {args.product} files at CADC -> {out}/")
        if not rows:
            continue
        # preferred route: CADC datalink URLs for these planes; fallback: the file service by URI
        links = defaultdict(list)
        try:
            for u in c.get_data_urls(t):
                links[fname(u.split("?")[0])].append(u)
        except Exception as e:
            print(f"  (datalink lookup failed: {e}; using the file service)")
        ok = skip = bad = 0
        for i, r in enumerate(rows):
            uri = str(r["uri"])
            n = fname(uri)
            path = os.path.join(out, n)
            if os.path.exists(path):
                skip += 1
                continue
            if download_one(s, links.get(n, []) + [MINOC + uri], path):
                ok += 1
            else:
                bad += 1
                print(f"  FAILED {n}")
            if (i + 1) % 20 == 0:
                print(f"  {i + 1}/{len(rows)}")
        # check every file and summarise pointing modes from the headers
        modes, broken = defaultdict(int), []
        for n in sorted(os.listdir(out)):
            if ".fits" not in n:
                continue
            try:
                with fits.open(os.path.join(out, n)) as h:
                    hd = next(x.header for x in h if x.data is not None)
                    modes[str(hd.get("MODE", "?")).strip()] += 1
            except Exception:
                broken.append(n)
        for n in broken:
            os.remove(os.path.join(out, n))
        print(f"  downloaded {ok}, already had {skip}, failed {bad}, removed {len(broken)} unreadable")
        print("  modes: " + ", ".join(f"{m}: {k}" for m, k in sorted(modes.items())))
    print("\nnext: python real_eval.py --dir <day folder> ...  or  python real_bank.py --dir ... --out banks/...")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--probe", action="store_true", help="test the connection and show sample file names")
    ap.add_argument("--scan", type=int, metavar="YEAR", help="list days in YEAR with frame counts and run lengths")
    ap.add_argument("--from", dest="from_", type=int, default=1, help="first day of year for --scan")
    ap.add_argument("--to", type=int, default=366, help="last day of year for --scan")
    ap.add_argument("--days", nargs="+", metavar="YYYYDDD", help="days to download, e.g. 2026014 2026032")
    ap.add_argument("--product", default="cor", choices=("cor", "cord", "raw"))
    ap.add_argument("--out", default="../real_data/neossat")
    ap.add_argument("--all", action="store_true", help="download every frame of the day, not just the longest run")
    ap.add_argument("--max-frames", type=int, default=40, help="frames to take from the longest run (default 40)")
    ap.add_argument("--target", help="only frames whose target name contains this, e.g. tle-39088")
    ap.add_argument("--include-darks", action="store_true", help="also count / download DARK and BIAS frames")
    ap.add_argument("--max-gap", type=float, default=600.0, help="s between frames that still counts as one run")
    args = ap.parse_args()
    if args.probe:
        probe(args)
    elif args.scan:
        scan(args)
    elif args.days:
        fetch(args)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
