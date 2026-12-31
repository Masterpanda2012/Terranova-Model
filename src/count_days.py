import collections, glob, os
from datetime import datetime, timezone
from types import SimpleNamespace

p = "neossat_satlabel.py"
s = open(p).read()
a = '    for i in (1, 2):\n        if f"CTYPE{i}" not in hd:\n'
b = ('    for i in (1, 2):\n        hd[f"CUNIT{i}"] = "deg"\n        if "CD1_1" in hd:\n'
     '            for k in (f"CDELT{i}", f"CROTA{i}"):\n                hd.remove(k, ignore_missing=True)\n'
     '        if f"CTYPE{i}" not in hd:\n')
if b not in s:
    assert s.count(a) == 1, "text not found"
    open(p, "w").write(s.replace(a, b))

import neossat_satlabel as n
real = n.parse_time
def shifted(hd):                 # same time of day, moved to a date the saved orbits cover: an ESTIMATE only
    t = real(hd)
    return datetime(2026, 9, 26, t.hour, t.minute, t.second, t.microsecond, tzinfo=timezone.utc)
n.parse_time = shifted
orbits = n.Orbits(n.read_tles(["tle/2026270_all.tle"]), 5.0)
args = SimpleNamespace(wcs_dir=None, samples=9, margin=0.0, no_light_time=False, no_aberration=False)
print("day       frames  exposure s   size         crossings  sunlit  sunlit debris")
for d in ("2026", "2026039", "2026040", "2026046", "2026102", "2026265", "2026270"):
    exp, size, n_all, lit, deb, k, err = collections.Counter(), collections.Counter(), 0, 0, 0, 0, set()
    for f in sorted(glob.glob(f"../real_data/neossat/{d}/*_cor.fits*")):
        hd, shape = n.read_header(f)
        if "FINE_POINT" not in str(hd.get("MODE")):
            continue
        k += 1
        exp[round(float(hd["EXPOSURE"]), 1)] += 1
        size["x".join(map(str, shape))] += 1
        r = n.predict_frame(f, args, orbits, None)
        if "error" in r:
            err.add(r["error"])
        n_all += len(r["crossings"])
        lit += sum(c["sunlit"] for c in r["crossings"])
        deb += sum(c["sunlit"] and "DEB" in c["name"] for c in r["crossings"])
    print(f"{d:<9} {k:>6}  {str(dict(exp)):<12} {'/'.join(size):<12} {n_all:>9} {lit:>7} {deb:>14}  {'; '.join(err)}", flush=True)
