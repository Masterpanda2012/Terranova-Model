import json, sys, numpy as np
d, nid = sys.argv[1], int(sys.argv[2])
r = next(q for q in json.load(open(f"{d}/satcheck.json"))["rows"] if q["norad"] == nid and q["verdict"] == "FOUND")
p = next(q for q in json.load(open(f"{d}/predictions.json")) if q["frame"] == r["frame"])
o = r["star_check"] or dict(dx=0, dy=0)
c = [q for q in r["matching_candidates"] if q["p"] >= 0.5551]
print(r["frame"], "-", len(c), "passing pieces of the streak, longest", round(max(q["length"] for q in c)), "px")
for cr in p["crossings"]:
    P = np.array(cr["path"]) + [o["dx"], o["dy"]]
    v = P[-1] - P[0]; u = v / np.hypot(*v); n = np.array([-u[1], u[0]])
    off = np.array([(np.array([q["x"], q["y"]]) - P[0]) @ n for q in c])
    b = max(c, key=lambda q: q["length"])
    a = (np.degrees(b["angle"] - np.arctan2(u[1], u[0])) + 90) % 180 - 90
    m = np.median(off)
    print(f"  {cr['norad']} {cr['name']:<16} streak is {m:+.0f} px ({abs(m) * 3 / 206265 * cr['range_km']:.1f} km) from its track, "
          f"pieces spread {np.ptp(off):.0f} px, angle off by {a:+.1f} deg")
