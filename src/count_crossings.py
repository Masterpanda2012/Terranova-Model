import collections, contextlib, glob, io, json, sys
from astropy.coordinates import SkyCoord
from astropy.wcs import WCS
import neossat_satlabel as n

DAY = "2026270"
def rough(hd):
    c = SkyCoord(str(hd["RA"]), str(hd["DEC"]), unit=("hourangle", "deg"))
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.crval = [c.ra.deg, c.dec.deg]
    w.wcs.crpix = [hd["NAXIS1"] / 2, hd["NAXIS2"] / 2]
    w.wcs.cdelt = [-2.997 / 3600, 2.997 / 3600]
    return w
n.header_wcs = rough
out = f"satlabels/{DAY}_count"
sys.argv = ["x", "--dir", f"../real_data/neossat/{DAY}", "--tle", f"tle/{DAY}_all.tle", "--out", out]
with contextlib.redirect_stdout(io.StringIO()):
    n.main()
P = [p for p in json.load(open(out + "/predictions.json")) if "FINE_POINT" in p["mode"]]
C = [(p, c) for p in P for c in p["crossings"]]
lit = [(p, c) for p, c in C if c["sunlit"]]
kind = lambda c: "debris" if "DEB" in c["name"] else "rocket body" if "R/B" in c["name"] else "other"
print(f"steady frames: {len(P)}; errors: {sorted({p['error'] for p in P if 'error' in p})}")
print(f"crossings (approximate): {len(C)}, sunlit: {len(lit)}, types: {dict(collections.Counter(kind(c) for _, c in lit))}")
for p, c in sorted(lit, key=lambda q: q[1]["range_km"])[:25]:
    print(f"  {p['time'][11:19]}  {c['norad']:>6}  {c['name'][:22]:<22} {c['range_km']:>7.0f} km  {c['length_px']:>6.0f} px  {c['rate_arcsec_s']:>7.0f} arcsec/s")
print("\nheader of one steady frame:")
f = next(f for f in sorted(glob.glob(f"../real_data/neossat/{DAY}/*_cor.fits*")) if "FINE_POINT" in str(n.read_header(f)[0].get("MODE")))
for k in n.read_header(f)[0].cards:
    print("  ", k.keyword, "=", str(k.value)[:60], "/", str(k.comment)[:50])
