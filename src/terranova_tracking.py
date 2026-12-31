"""
Terranova multi-frame track confirmation and system-level false-alarm measurement.

Sits next to terranova_reality_checks.py and imports its physics (cameras, radiometry,
PSF rendering), its front-end stages (calibrate, register, box and line candidates) and,
if you pass --onnx, its OnnxModel, so cut-outs are made exactly the way the trained
classifier expects and the measured front end is the one that is timed and would fly.

    python terranova_tracking.py --speed                              # front-end stage times, box vs line
    python terranova_tracking.py --recall 600 --onnx runs/run1/terranova_classifier.onnx
    python terranova_tracking.py --false-alarm 150000 --onnx runs/run1/terranova_classifier.onnx
    python terranova_tracking.py --fast 300 --onnx runs/run1/terranova_classifier.onnx
    python terranova_tracking.py --length-check --onnx runs/run1/terranova_classifier.onnx
    python terranova_tracking.py --all --onnx runs/run1/terranova_classifier.onnx     # all five

--detector line   (default) the v3 front end: box filter + oriented line filters, max 64 candidates.
                  This is what run1 was trained on and what would fly.
--detector box    the v2 box-only front end used for the Nov 2026 measurements (loss 1.23,
                  0 false tracks in 150,000 frames).  Use it to reproduce those numbers.
--recall N        N moving objects, each followed across several frames; recall per SNR bin
                  after the classifier alone and after track confirmation, and the measured
                  detector loss to copy into DETECTORS[...]["loss"] in terranova_reality_checks.py.
--false-alarm N   N frames with NO debris (stars, sky, read noise, hot pixels, cosmic rays).
                  Every confirmed track is a false alert.  One orbit of observing at 10 fps and
                  85% duty is 48,450 frames; with 0 false tracks you need >= 145,350 frames to
                  show < 1 per orbit at 95%.
--fast N          N objects that cross the whole field within one exposure: too fast for 3-frame
                  tracking, so they can only be caught by the single-frame edge-to-edge path
                  (--edge-snr, --edge-p).  Measures that path's recall.
--cosmic R        cosmic-ray hits per frame (default 2, a quiet orbit).  Use 50-200 to stress the
                  false-alarm rate as in a South Atlantic Anomaly pass.
--length-check    Classifier confidence against streak length.
--speed           Front-end stage times on this computer for both detectors.

NOT simulated, so a clean false-alarm result here is a floor, not the flight number:
other satellites (real moving objects; they need rejection against a public catalogue
using the host's position and attitude), glints and stray light from the Earth limb,
Moon and Sun, and attitude jitter that blurs stars into short streaks.

Both --recall and --false-alarm sweep the classifier threshold (--p-grid) and the number of
frames needed to confirm (--confirm-grid) from one pass over the frames, so you can pick the
operating point from the table.  Use --workers to spread frames over CPU cores.
"""
import argparse
import json
import multiprocessing as mp
import os
import time

import numpy as np

import terranova_reality_checks as rc

T_EXP = rc.T_EXP
FPS = 1.0 / T_EXP
FRAMES_PER_ORBIT = rc.ORBIT_S * FPS * getattr(rc, "GEOM_DUTY", 0.85)
SNR_BINS = [(3, 5), (5, 7), (7, 10), (10, 20), (20, 1e9)]


def bin_name(lo, hi):
    return f"{lo:g}-up" if hi > 1e8 else f"{lo:g}-{hi:g}"


# ====================================================================== sequence simulator
class SequenceSim:
    """A continuous run of frames: drifting stars, sky, dark current, hot pixels, read noise,
    cosmic rays, plus any number of debris objects moving at constant image velocity.
    Unlike rc.synth_frames, each object persists from frame to frame, which tracking needs.
    Exposure fills the frame time, so an object moving v px/frame leaves a streak v px long."""

    def __init__(self, c, rng, n_frames, objects=(), full_well=30000.0, cosmic_per_frame=2.0):
        self.c, self.rng, self.n = c, rng, n_frames
        self.cam = cam = rc.camera_derived(c)
        self.nx, self.ny = c["nx"], c["ny"]
        self.drift = (2 * np.pi / rc.ORBIT_S) * T_EXP / cam["ifov"]      # px/frame, +x
        area_deg2 = np.degrees(cam["fov_x"]) * np.degrees(cam["fov_y"])
        pad = int(self.drift * n_frames) + 10
        n_st = rng.poisson(25.0 * area_deg2 * (self.nx + pad) / self.nx)
        self.sx, self.sy = rng.uniform(-pad, self.nx, n_st), rng.uniform(0, self.ny, n_st)
        smag = 11.0 + np.log10(rng.uniform(1e-4, 1, n_st)) / 0.45
        self.sflux = rc.electrons_per_s(smag, cam) * T_EXP
        self.dark = np.full((self.ny, self.nx), c["dark"] * T_EXP, np.float32)
        self.dark[rng.random((self.ny, self.nx)) < 1e-4] *= 100.0
        self.noise_var = c["rn"] ** 2 + (cam["sky"] + c["dark"]) * T_EXP   # per pixel per frame
        self.objects = list(objects)     # dicts: x0, y0, vx, vy (px/frame), S (e- per frame), k0
        self.full_well, self.cosmic = full_well, cosmic_per_frame

    def signal_for_snr(self, snr, L):
        """Electrons per frame giving matched-filter SNR `snr` for a streak L px long
        (same 3-px-wide band as rc.frame_snr)."""
        npix = 3.0 * (L + 2.0)
        B = npix * self.noise_var
        return 0.5 * (snr ** 2 + np.sqrt(snr ** 4 + 4 * snr ** 2 * B))

    def segment(self, ob, k):
        """Start and end of object ob's streak in frame k (None before it appears)."""
        if k < ob["k0"]:
            return None
        t = k - ob["k0"]
        return (ob["x0"] + ob["vx"] * t, ob["y0"] + ob["vy"] * t,
                ob["x0"] + ob["vx"] * (t + 1), ob["y0"] + ob["vy"] * (t + 1))

    def in_frame(self, x, y, margin=0.0):
        return margin <= x < self.nx - margin and margin <= y < self.ny - margin

    def frame(self, k):
        rng = self.rng
        img = np.full((self.ny, self.nx), self.cam["sky"] * T_EXP, np.float64) + self.dark
        rc.render_points(img, self.sx + self.drift * k, self.sy, self.sflux)
        for ob in self.objects:
            seg = self.segment(ob, k)
            if seg is None:
                continue
            x1, y1, x2, y2 = seg
            L = np.hypot(x2 - x1, y2 - y1)
            n = max(int(2 * L), 2)
            tt = np.linspace(0.0, 1.0, n)
            px, py = x1 + tt * (x2 - x1), y1 + tt * (y2 - y1)
            ok = (px > -3) & (px < self.nx + 3) & (py > -3) & (py < self.ny + 3)
            if ok.any():
                rc.render_points(img, px[ok], py[ok], np.full(ok.sum(), ob["S"] / n))
        img = rng.poisson(img).astype(np.float32)
        img += rng.normal(0, self.c["rn"], img.shape).astype(np.float32)
        for _ in range(rng.poisson(self.cosmic)):
            x0, y0, a, ln = rng.uniform(0, self.nx), rng.uniform(0, self.ny), rng.uniform(0, np.pi), rng.uniform(1, 6)
            m = int(ln * 2) + 1
            xs = np.clip((x0 + np.linspace(0, ln, m) * np.cos(a)).astype(int), 0, self.nx - 1)
            ys = np.clip((y0 + np.linspace(0, ln, m) * np.sin(a)).astype(int), 0, self.ny - 1)
            img[ys, xs] += rng.uniform(500, 3000)
        return np.clip(img, 0, self.full_well)


# ====================================================================== front end
class FrontEnd:
    """calibrate -> background -> register and subtract previous frame -> candidates -> classifier.
    Uses the shared stages in terranova_reality_checks.py, so it is the same code as
    rc.OnboardPipeline and as the training-data generator.
    detector="line": v3, box + line filters, at most 64 candidates (box candidates always kept).
    detector="box":  v2, box filter only, the brightest max_cands (default 256) kept."""

    def __init__(self, c, dark, drift, model=None, detector="line", k_sigma=2.5, min_pix=6, snr_min=6.0,
                 block=40, cut=64, max_cands=None, k_line=4.75, k_grow=3.5):
        self.c, self.dark, self.drift, self.model = c, dark, drift, model
        self.detector = detector
        self.k, self.min_pix, self.snr_min, self.B, self.cut = k_sigma, min_pix, snr_min, block, cut
        self.max_cands = max_cands if max_cands is not None else (64 if detector == "line" else 256)
        self.k_line, self.k_grow = k_line, k_grow
        self.prev = None
        self.times = {}

    def _t(self, key, t0):
        self.times.setdefault(key, []).append((time.perf_counter() - t0) * 1e3)

    def candidates(self, diff, sigma):
        if self.detector == "line":
            return rc.line_candidates(diff, sigma, self.k, self.min_pix, self.snr_min,
                                      self.k_line, self.k_grow, self.max_cands)
        return rc.box_candidates(diff, sigma, self.k, self.min_pix, self.snr_min, max_cands=self.max_cands)

    def step(self, raw):
        t0 = time.perf_counter()
        cur = rc.calibrate_frame(raw, self.dark, self.B)
        self._t("calibrate + background", t0)
        if self.prev is None:
            self.prev = cur
            return []
        t0 = time.perf_counter()
        prev_s = rc.register_shift(self.prev, self.drift)
        diff = cur - prev_s
        sigma = rc.noise_sigma(diff)
        self._t("register + subtract stars", t0)
        t0 = time.perf_counter()
        cands = self.candidates(diff, sigma)
        self._t("streak candidates", t0)
        t0 = time.perf_counter()
        if self.model is not None and cands:
            p = np.asarray(self.model.score(cur, prev_s, diff, sigma, cands, self.cut), float)
        else:
            p = np.full(len(cands), np.nan)
        for cd, pv in zip(cands, p):
            cd["p"] = float(pv)
        self._t("classifier", t0)
        self.prev = cur
        return cands


# ====================================================================== tracker
class Tracker:
    """Multi-frame confirmation.  A debris object moves in a straight line at constant speed
    across consecutive frames, and because the exposure fills the frame time its streak is
    as long as its frame-to-frame step and points along it.  Random false candidates
    (noise, cosmic rays, CNN mistakes) almost never line up like that; star residuals and
    hot pixels move at the star drift or not at all and are vetoed explicitly.

    Seeding (frames k-1, k): candidates a, b with step d = b - a.
      |d| >= v_min and |d - star drift| >= v_min
      streak angle of a and b within ang_tol of d   (only for streaks >= 8 px)
      |d| no shorter than 0.5 x the longer streak - 6 px (faint streaks fragment, so only a lower bound)
    Extending: a candidate within perp_tol px of the track line, ahead of the last point by
      0.4 - 1.6 x the expected step (+- 6 px), with a matching angle.
    Confirmation: n_confirm frames with hits, at most max_miss missed frames in a row.

    Objects that cross the whole field in under n_confirm frames cannot be confirmed this way;
    the optional single-frame path (edge_snr) alerts on very strong edge-to-edge streaks.
    Its recall is measured by --fast."""

    def __init__(self, drift, nx, ny, p_min=0.5, n_confirm=3, max_miss=1, v_min=2.0,
                 perp_tol=4.0, ang_tol_deg=10.0, edge_snr=None, edge_p=0.99, edge_margin=10.0,
                 edge_join=True, join_min_len=16.0, edge_min_len=300.0,
                 step_ratio=2.0, step_pad=10.0, static_tol=2.5):
        self.drift = np.array([drift, 0.0])
        self.nx, self.ny = nx, ny
        self.p_min, self.n_confirm, self.max_miss = p_min, n_confirm, max_miss
        self.v_min, self.perp_tol, self.ang_tol = v_min, perp_tol, np.radians(ang_tol_deg)
        self.edge_snr, self.edge_p, self.edge_margin = edge_snr, edge_p, edge_margin
        self.edge_join, self.join_min_len, self.edge_min_len = edge_join, join_min_len, edge_min_len
        self.step_ratio, self.step_pad, self.static_tol = step_ratio, step_pad, static_tol
        self.tracks, self.prev_free, self.alerts = [], [], []
        self.history, self.static_frames = [], 5
        self.n_seeds, self.n_static = 0, 0

    def _angle_ok(self, cd, u):
        if cd["length"] < 8:
            return True
        tol = max(self.ang_tol, np.arctan2(4.0, cd["length"]))
        a = cd["angle"] - np.arctan2(u[1], u[0])
        a = (a + np.pi / 2) % np.pi - np.pi / 2                # streak angle is defined mod pi
        return abs(a) <= tol

    def _passes(self, cd):
        p = cd.get("p", np.nan)
        return np.isnan(p) or p >= self.p_min

    def _edge_to_edge(self, cd):
        """Both ends at the frame edge AND a real crossing: at least edge_min_len px long.  Without the
        length test, short candidates sitting on the border (registration edge, clipped stars) pass."""
        if cd["length"] < self.edge_min_len:
            return False
        h = cd["length"] / 2
        m = self.edge_margin
        ends = [(cd["x"] + s * h * np.cos(cd["angle"]), cd["y"] + s * h * np.sin(cd["angle"])) for s in (-1, 1)]
        near = lambda x, y: x < m or y < m or x > self.nx - m or y > self.ny - m
        return all(near(*e) for e in ends)

    def _join(self, cands):
        """A fast streak crossing the whole field is usually broken into several fragments (only the
        brightest stretches pass the candidate threshold).  Group oriented candidates (>= 8 px) that lie
        on one line with matching angles, seeded by fragments >= join_min_len px, and return one joined
        candidate per group (singles are returned as they are): extent from the first to the last
        fragment, SNR added in quadrature, highest classifier p."""
        orient = [j for j in range(len(cands)) if cands[j]["length"] >= 8]
        orient.sort(key=lambda j: -cands[j]["length"])
        used, out = set(), []
        for i in orient:
            a = cands[i]
            if i in used or a["length"] < self.join_min_len:
                continue
            u = np.array([np.cos(a["angle"]), np.sin(a["angle"])])
            nrm = np.array([-u[1], u[0]])
            c0 = np.array([a["x"], a["y"]])
            mem = [i]
            for j in orient:
                if j == i or j in used:
                    continue
                b = cands[j]
                rel = np.array([b["x"], b["y"]]) - c0
                if abs(rel @ nrm) <= self.perp_tol + 0.01 * abs(rel @ u) and self._angle_ok(b, u):
                    mem.append(j)
            if len(mem) < 2:
                continue
            used.update(mem)
            lo, hi = np.inf, -np.inf
            for j in mem:
                b = cands[j]
                t = (np.array([b["x"], b["y"]]) - c0) @ u
                lo, hi = min(lo, t - b["length"] / 2), max(hi, t + b["length"] / 2)
            ctr = c0 + u * (lo + hi) / 2
            ps = [cands[j].get("p", np.nan) for j in mem]
            out.append(dict(x=float(ctr[0]), y=float(ctr[1]), length=float(hi - lo), angle=a["angle"],
                            snr=float(np.sqrt(sum(cands[j]["snr"] ** 2 for j in mem))),
                            p=float(np.nanmax(ps)) if np.isfinite(ps).any() else np.nan, n_frag=len(mem)))
        return out + [cd for j, cd in enumerate(cands) if j not in used]

    def _static(self, cands):
        """Candidates that reappear where a previous-frame candidate was (moved by the star drift
        or not at all): star residuals and hot pixels.  Checked on all candidates, before the
        classifier cut, so a residual the classifier rejected last frame still counts."""
        P = np.array([[cd["x"], cd["y"]] for cd in cands]).reshape(-1, 2)
        st = np.zeros(len(cands), bool)
        for age, Q in enumerate(reversed(self.history), start=1):      # age = frames ago
            if not len(P) or not len(Q):
                continue
            for shift in (self.drift * age, np.zeros(2)):
                d = np.hypot((P[:, None, 0] - Q[None, :, 0] - shift[0]), (P[:, None, 1] - Q[None, :, 1] - shift[1]))
                st |= d.min(axis=1) <= self.static_tol + 0.5 * (age - 1)
        self.history = (self.history + [P])[-self.static_frames:]
        return st

    def step(self, k, cands):
        st = self._static(cands)
        self.n_static += int(st.sum())
        cands = [cd for cd, s in zip(cands, st) if not s and self._passes(cd)]
        used = np.zeros(len(cands), bool)
        P = np.array([[cd["x"], cd["y"]] for cd in cands]).reshape(-1, 2)

        # 1. extend existing tracks, most-established first
        for tr in sorted(self.tracks, key=lambda t: -len(t["pts"])):
            if len(P) == 0:
                break
            gap = k - tr["k"][-1]
            last = np.array(tr["pts"][-1])
            rel = P - last
            along = rel @ tr["u"]
            perp = np.abs(rel @ np.array([-tr["u"][1], tr["u"][0]]))
            exp = tr["s"] * gap
            ok = (~used) & (perp <= self.perp_tol + 0.02 * np.abs(along)) & \
                 (along >= 0.4 * exp - 6) & (along <= 1.6 * exp + 6)
            ok &= np.array([self._angle_ok(cd, tr["u"]) and cd["length"] <= 1.6 * exp + 10 for cd in cands])
            if ok.any():
                j = np.flatnonzero(ok)[np.argmin(np.abs(along[ok] - exp))]
                used[j] = True
                tr["pts"].append(P[j].tolist())
                tr["k"].append(k)
                tr["p"].append(cands[j].get("p", np.nan))
                tr["snr"].append(cands[j]["snr"])
                pts, ks = np.array(tr["pts"]), np.array(tr["k"], float)
                d = pts[-1] - pts[0]
                tr["u"] = d / max(np.linalg.norm(d), 1e-9)
                tr["s"] = float(np.polyfit(ks, (pts - pts[0]) @ tr["u"], 1)[0])
                v = tr["u"] * tr["s"]
                if len(tr["k"]) >= self.n_confirm and not tr["confirmed"] and \
                        np.linalg.norm(v - self.drift) >= self.v_min and tr["s"] >= self.v_min:
                    tr["confirmed"] = True
                    self.alerts.append(dict(kind="track", k=k, pts=tr["pts"][:], frames=tr["k"][:],
                                            u=tr["u"].tolist(), speed_px_per_frame=tr["s"],
                                            snr=float(np.median(tr["snr"])),
                                            p=float(np.nanmean(tr["p"])) if np.isfinite(tr["p"]).any() else None))

        # 2. drop tracks that have missed too many frames
        self.tracks = [t for t in self.tracks if k - t["k"][-1] <= self.max_miss]

        # 3. seed new tracks from unused candidates in the previous frame paired with this frame
        free = [(P[j], cands[j]) for j in range(len(cands)) if not used[j]]
        for pa, ca in self.prev_free:
            for j, (pb, cb) in enumerate(free):
                d = pb - pa
                s = np.linalg.norm(d)
                if s < self.v_min or np.linalg.norm(d - self.drift) < self.v_min:
                    continue
                Lmax = max(ca["length"], cb["length"])
                if s < 0.5 * Lmax - 6 or s > self.step_ratio * Lmax + self.step_pad:
                    continue
                u = d / s
                if not (self._angle_ok(ca, u) and self._angle_ok(cb, u)):
                    continue
                self.tracks.append(dict(pts=[pa.tolist(), pb.tolist()], k=[k - 1, k], u=u, s=s,
                                        p=[ca.get("p", np.nan), cb.get("p", np.nan)],
                                        snr=[ca["snr"], cb["snr"]], confirmed=False))
                self.n_seeds += 1
        if len(self.tracks) > 5000:                            # runaway guard
            self.tracks = sorted(self.tracks, key=lambda t: -len(t["k"]))[:5000]

        # 4. optional single-frame path for streaks too fast to see in n_confirm frames
        if self.edge_snr is not None:
            for cd in (self._join(cands) if self.edge_join else cands):
                p = cd.get("p", np.nan)
                if cd["snr"] >= self.edge_snr and (np.isnan(p) or p >= self.edge_p) and self._edge_to_edge(cd):
                    self.alerts.append(dict(kind="edge", k=k, pts=[[cd["x"], cd["y"]]], frames=[k],
                                            snr=cd["snr"], p=None if np.isnan(p) else p,
                                            fragments=cd.get("n_frag", 1)))
        self.prev_free = free


def run_tracker(frames_cands, drift, nx, ny, **kw):
    """frames_cands: list of (k, candidates) for one continuous sequence."""
    tr = Tracker(drift, nx, ny, **kw)
    for k, cands in frames_cands:
        tr.step(k, cands)
    return tr


# ====================================================================== workers
_MODEL = None


def _get_model(onnx_path):
    global _MODEL
    if onnx_path and _MODEL is None:
        try:
            import onnxruntime as ort
            ort.set_default_logger_severity(3)
        except ImportError:
            pass
        _MODEL = rc.OnnxModel(onnx_path)
        if getattr(_MODEL, "mode", "cut-outs") != "cut-outs":
            raise SystemExit("--onnx must be the cut-out classifier (input <= 128 px), not a tile detector")
    return _MODEL


def _strip(cands):
    keys = ("x", "y", "snr", "length", "angle", "p")
    return [{k: cd[k] for k in keys} for cd in cands]


def _run_sequence(sim, opt):
    fe = FrontEnd(sim.c, sim.dark, sim.drift, model=_get_model(opt["onnx"]), detector=opt["detector"])
    out = []
    for k in range(sim.n):
        cands = fe.step(sim.frame(k))
        if k > 0:
            out.append((k, _strip(cands)))
    return out, {k: float(np.median(v)) for k, v in fe.times.items()}


def empty_chunk(job):
    """One continuous debris-free sequence. Returns the candidates per frame."""
    seed, n_frames, opt = job
    rng = np.random.default_rng(seed)
    sim = SequenceSim(rc.CAMERAS[opt["camera"]], rng, n_frames + 1, cosmic_per_frame=opt["cosmic"])
    out, times = _run_sequence(sim, opt)
    return dict(seed=seed, drift=sim.drift, frames=out, times=times)


def make_objects(sim, rng, n_obj, snr_lo=3.0, snr_hi=60.0, min_frames=5):
    """Objects that stay fully in the field for at least min_frames frames from their first frame."""
    obs = []
    while len(obs) < n_obj:
        L = float(np.exp(rng.uniform(np.log(4), np.log(300))))       # px per frame = streak length
        th = rng.uniform(0, 2 * np.pi)
        vx, vy = L * np.cos(th), L * np.sin(th)
        x0, y0 = rng.uniform(20, sim.nx - 20), rng.uniform(20, sim.ny - 20)
        if not sim.in_frame(x0 + vx * min_frames, y0 + vy * min_frames, 20):
            continue
        snr = float(np.exp(rng.uniform(np.log(snr_lo), np.log(snr_hi))))
        obs.append(dict(x0=x0, y0=y0, vx=vx, vy=vy, L=L, snr=snr, S=float(sim.signal_for_snr(snr, L)),
                        k0=int(rng.integers(1, 3))))
    return obs


def recall_chunk(job):
    """A short sequence with a few moving objects.  Returns candidates per frame and the truth."""
    seed, n_frames, n_obj, opt = job
    rng = np.random.default_rng(seed)
    sim = SequenceSim(rc.CAMERAS[opt["camera"]], rng, n_frames + 1, cosmic_per_frame=opt["cosmic"])
    sim.objects = make_objects(sim, rng, n_obj, min_frames=n_frames - 2)
    out, _ = _run_sequence(sim, opt)
    segs = [[sim.segment(ob, k) for k in range(n_frames + 1)] for ob in sim.objects]
    return dict(seed=seed, drift=sim.drift, frames=out, objects=sim.objects, segs=segs,
                nx=sim.nx, ny=sim.ny)


def chord(nx, ny, xc, yc, u):
    """Entry and exit distances along unit vector u of the line through (xc, yc) across the frame."""
    lo, hi = -np.inf, np.inf
    for p, d, n in ((xc, u[0], nx), (yc, u[1], ny)):
        if abs(d) < 1e-9:
            continue
        a, b = (0 - p) / d, (n - p) / d
        lo, hi = max(lo, min(a, b)), min(hi, max(a, b))
    return lo, hi


def make_fast_object(sim, rng, snr):
    """An object whose streak spans the field edge to edge within one frame (it crosses in less
    than one exposure).  S is set so the part inside the field has matched-filter SNR `snr`."""
    while True:
        th = rng.uniform(0, 2 * np.pi)
        u = np.array([np.cos(th), np.sin(th)])
        xc, yc = rng.uniform(0.25, 0.75) * sim.nx, rng.uniform(0.25, 0.75) * sim.ny
        lo, hi = chord(sim.nx, sim.ny, xc, yc, u)
        ch = hi - lo
        if ch < 300:
            continue
        L = ch * rng.uniform(1.05, 3.0)
        t0 = lo - rng.uniform(0, L - ch)                  # streak [t0, t0 + L] covers the chord
        S = float(sim.signal_for_snr(snr, ch)) * L / ch
        return dict(x0=xc + u[0] * t0, y0=yc + u[1] * t0, vx=u[0] * L, vy=u[1] * L, L=L, chord=ch,
                    snr=snr, S=S, k0=1)


def fast_chunk(job):
    """Frame 0 empty, the object crosses during frame 1, frame 2 empty again."""
    seed, snr, opt = job
    rng = np.random.default_rng(seed)
    sim = SequenceSim(rc.CAMERAS[opt["camera"]], rng, 3, cosmic_per_frame=opt["cosmic"])
    sim.objects = [make_fast_object(sim, rng, snr)]
    out, _ = _run_sequence(sim, opt)
    return dict(seed=seed, drift=sim.drift, frames=out, obj=sim.objects[0], seg=sim.segment(sim.objects[0], 1),
                nx=sim.nx, ny=sim.ny)


def pmap(fn, jobs, workers):
    if workers <= 1:
        return [fn(j) for j in jobs]
    ctx = mp.get_context("spawn")
    with ctx.Pool(workers) as pool:
        return pool.map(fn, jobs, chunksize=1)


def near_segment(pt, seg, tol=6.0):
    if seg is None:
        return False
    x1, y1, x2, y2 = seg
    d = np.array([x2 - x1, y2 - y1])
    Ls = np.linalg.norm(d)
    rel = np.array(pt) - np.array([x1, y1])
    if Ls < 1e-6:
        return np.linalg.norm(rel) <= tol
    u = d / Ls
    along, perp = rel @ u, abs(rel @ np.array([-u[1], u[0]]))
    return perp <= tol and -tol <= along <= Ls + tol


def poisson_upper(k, cl=0.95):
    from scipy.stats import chi2
    return chi2.ppf(cl, 2 * (k + 1)) / 2


def options(args):
    return dict(camera=args.camera, onnx=args.onnx, detector=args.detector, cosmic=args.cosmic)


def front_end_label(args):
    return ("v3 box + line filters" if args.detector == "line" else "v2 box only") + \
           (f", {args.cosmic:g} cosmic rays/frame" if args.cosmic != 2.0 else "")


# ====================================================================== modes
def mode_speed(args):
    print("=== Front-end stage times on this computer (same frames, no classifier) ===")
    c = rc.CAMERAS[args.camera]
    rng = np.random.default_rng(3)
    sim = SequenceSim(c, rng, 6)
    sim.objects = make_objects(sim, rng, 1, 20, 25, 4)
    frames = [sim.frame(k) for k in range(6)]
    out = {}
    for det in ("box", "line"):
        fe = FrontEnd(c, sim.dark, sim.drift, detector=det)
        ncand = [len(fe.step(f)) for f in frames][1:]
        tot = sum(np.median(v) for v in fe.times.values())
        print(f"  {det} ({'v3' if det == 'line' else 'v2'}):")
        for k, v in fe.times.items():
            print(f"    {k:<28} {np.median(v):7.1f} ms")
        print(f"    {'total':<28} {tot:7.1f} ms per frame -> {1e3/tot:.1f} frames/s; candidates {ncand}")
        out[det] = dict(total_ms=float(tot), stages={k: float(np.median(v)) for k, v in fe.times.items()},
                        candidates=ncand)
    print("  The v3 line stage is shifts and adds over 160 oriented filters; single-threaded numpy is far")
    print("  from flight speed.  Port it to the GPU / FPGA on the flight board and time it there.")
    return out


def sweep_grid(args):
    ps = [float(x) for x in args.p_grid.split(",")] if args.onnx else [0.0]
    ns = [int(x) for x in args.confirm_grid.split(",")]
    return ps, ns


def mode_false_alarm(args):
    n = args.false_alarm
    chunk = args.chunk
    opt = options(args)
    jobs = [(10_000 + i, min(chunk, n - i * chunk), opt) for i in range((n + chunk - 1) // chunk)]
    print(f"\n=== False alarms: {n} debris-free frames ({n/FRAMES_PER_ORBIT:.2f} orbits of observing), "
          f"{len(jobs)} sequences of up to {chunk} frames, {front_end_label(args)}, {args.workers} workers ===")
    t0 = time.time()
    res = pmap(empty_chunk, jobs, args.workers)
    el = time.time() - t0
    nfr = sum(len(r["frames"]) for r in res)
    ncand = np.array([len(cs) for r in res for _, cs in r["frames"]])
    print(f"  simulated and processed in {el/60:.1f} min ({el/nfr*1e3:.0f} ms per frame across workers)")
    print(f"  front-end stage times, median of sequence medians: " +
          ", ".join(f"{k} {np.median([r['times'][k] for r in res]):.1f} ms" for k in res[0]["times"]))
    print(f"  candidates per frame before the classifier: median {np.median(ncand):.0f}, mean {ncand.mean():.1f}, "
          f"max {ncand.max()}")
    ps, ns = sweep_grid(args)
    rows = []
    edge = None if args.edge_snr <= 0 else args.edge_snr
    nx, ny = rc.CAMERAS[args.camera]["nx"], rc.CAMERAS[args.camera]["ny"]
    print(f"  {'p_min':>6} {'confirm':>7} {'cands/frame':>11} {'seeds/frame':>11} {'false tracks':>12} "
          f"{'per orbit':>10} {'95% upper/orbit':>15}" + (f" {'edge alerts':>11}" if edge else ""))
    for p in ps:
        kept = np.array([sum(1 for cd in cs if np.isnan(cd["p"]) or cd["p"] >= p) for r in res for _, cs in r["frames"]])
        for nc in ns:
            n_false, n_edge, seeds = 0, 0, 0
            for r in res:
                tr = run_tracker(r["frames"], r["drift"], nx, ny, p_min=p, n_confirm=nc, max_miss=args.max_miss,
                                 edge_snr=edge, edge_p=args.edge_p, edge_margin=args.edge_margin,
                                 edge_join=not args.no_edge_join)
                n_false += sum(a["kind"] == "track" for a in tr.alerts)
                n_edge += sum(a["kind"] == "edge" for a in tr.alerts)
                seeds += tr.n_seeds
            per_orbit = n_false / nfr * FRAMES_PER_ORBIT
            up = poisson_upper(n_false) / nfr * FRAMES_PER_ORBIT
            rows.append(dict(p_min=p, n_confirm=nc, cands_per_frame=float(kept.mean()), seeds_per_frame=seeds / nfr,
                             false_tracks=n_false, per_orbit=per_orbit, upper95_per_orbit=up, edge_alerts=n_edge))
            print(f"  {p:6.2f} {nc:7d} {kept.mean():11.2f} {seeds/nfr:11.3f} {n_false:12d} {per_orbit:10.2f} {up:15.2f}"
                  + (f" {n_edge:11d}" if edge else ""))
    print(f"  An orbit of observing is {FRAMES_PER_ORBIT:,.0f} frames.  With 0 false tracks the 95% upper bound is "
          f"3.0 / frames run; to show < 1 per orbit you need at least {3*FRAMES_PER_ORBIT:,.0f} clean frames.")
    print("  Not simulated: other satellites, glints, stray light, attitude jitter (see the file header).")
    return dict(frames=nfr, minutes=el / 60, cands_per_frame_mean=float(ncand.mean()), table=rows)


def mode_recall(args):
    n_obj, per = args.recall, args.objects_per_seq
    nf = args.seq_frames
    opt = options(args)
    jobs = [(20_000 + i, nf, per, opt) for i in range((n_obj + per - 1) // per)]
    print(f"\n=== Recall: {len(jobs)*per} moving objects, {per} per {nf}-frame sequence, "
          f"SNR 3-60 per frame, streaks 4-300 px/frame, {front_end_label(args)}, {args.workers} workers ===")
    t0 = time.time()
    res = pmap(recall_chunk, jobs, args.workers)
    print(f"  done in {(time.time()-t0)/60:.1f} min")
    nx, ny = res[0]["nx"], res[0]["ny"]
    snr = np.array([ob["snr"] for r in res for ob in r["objects"]])
    L = np.array([ob["L"] for r in res for ob in r["objects"]])

    # per-frame recall: object's streak has a candidate on it in a frame where it is fully visible
    def frame_hits(p_min):
        hit, tot = np.zeros(len(snr)), np.zeros(len(snr))
        i = 0
        for r in res:
            fr = dict(r["frames"])
            for oi, ob in enumerate(r["objects"]):
                for k, cs in fr.items():
                    seg = r["segs"][oi][k]
                    if seg is None or not (0 <= min(seg[0], seg[2]) and max(seg[0], seg[2]) < nx
                                           and 0 <= min(seg[1], seg[3]) and max(seg[1], seg[3]) < ny):
                        continue
                    tot[i] += 1
                    hit[i] += any(near_segment((cd["x"], cd["y"]), seg) and (np.isnan(cd["p"]) or cd["p"] >= p_min)
                                  for cd in cs)
                i += 1
        return hit, tot

    ps, ns = sweep_grid(args)
    out = dict(rows=[])
    hdr = "  ".join(f"{bin_name(*b):>6}" for b in SNR_BINS)
    print(f"  per-frame recall = fraction of frames in which the object passes the classifier;")
    print(f"  track recall = fraction of objects confirmed as a track; latency = frames from first appearance")
    print(f"  {'p_min':>6} {'stage':<14} {hdr}   {'SNR50':>6} {'loss':>5} {'latency':>7}")
    cand_hit, cand_tot = frame_hits(-1.0)
    cr = [np.sum(cand_hit[(snr >= lo) & (snr < hi)]) / max(np.sum(cand_tot[(snr >= lo) & (snr < hi)]), 1)
          for lo, hi in SNR_BINS]
    print(f"  {'':>6} {'candidates':<14} " + "  ".join(f"{x:6.2f}" for x in cr))
    for p in ps:
        h, t = frame_hits(p)
        fr = [np.sum(h[(snr >= lo) & (snr < hi)]) / max(np.sum(t[(snr >= lo) & (snr < hi)]), 1) for lo, hi in SNR_BINS]
        print(f"  {p:6.2f} {'per frame':<14} " + "  ".join(f"{x:6.2f}" for x in fr))
        for nc in ns:
            found = np.zeros(len(snr), bool)
            lat = np.full(len(snr), np.nan)
            n_false = 0
            i0 = 0
            for r in res:
                tr = run_tracker(r["frames"], r["drift"], nx, ny, p_min=p, n_confirm=nc, max_miss=args.max_miss)
                for a in tr.alerts:
                    match = None
                    for oi in range(len(r["objects"])):
                        votes = sum(near_segment(pt, r["segs"][oi][k], tol=8.0) for pt, k in zip(a["pts"], a["frames"]))
                        if votes >= (len(a["pts"]) + 1) // 2:
                            match = oi
                            break
                    if match is None:
                        n_false += 1
                    elif not found[i0 + match]:
                        found[i0 + match] = True
                        lat[i0 + match] = a["k"] - r["objects"][match]["k0"] + 1
                i0 += len(r["objects"])
            rec = [found[(snr >= lo) & (snr < hi)].mean() if np.any((snr >= lo) & (snr < hi)) else np.nan
                   for lo, hi in SNR_BINS]
            snr50 = snr_at(snr, found, 0.5)
            loss = snr50 / rc.SNR_THRESHOLD if np.isfinite(snr50) else np.nan
            print(f"  {p:6.2f} {'track, ' + str(nc) + ' fr':<14} " + "  ".join(f"{x:6.2f}" for x in rec)
                  + f"   {snr50:6.1f} {loss:5.2f} {nanmed(lat):7.1f}"
                  + (f"   ({n_false} unmatched tracks)" if n_false else ""))
            out["rows"].append(dict(p_min=p, n_confirm=nc, recall_by_bin=dict(zip([bin_name(*b) for b in SNR_BINS], rec)),
                                    snr50=snr50, loss=loss, latency_frames=nanmed(lat),
                                    unmatched_tracks=n_false))
            for lo_L, hi_L, what in ((0, 15, "short (< 15 px/frame)"), (100, 1e9, "long (> 100 px/frame)")):
                sel = (snr >= 20) & (L >= lo_L) & (L < hi_L)
                if sel.sum() >= 5 and found[sel].mean() < 0.8:
                    print(f"         note: SNR >= 20 objects with {what} streaks confirmed only {found[sel].mean():.0%}")
    print(f"  SNR50 = per-frame matched-filter SNR at which half of the objects are confirmed; "
          f"loss = SNR50 / {rc.SNR_THRESHOLD:g}, the number for DETECTORS[...]['loss'].")
    out["candidate_recall_by_bin"] = dict(zip([bin_name(*b) for b in SNR_BINS], cr))
    return out


def mode_fast(args):
    n = args.fast
    opt = options(args)
    edge_snr = args.edge_snr if args.edge_snr > 0 else 15.0
    rng = np.random.default_rng(31)
    snrs = np.exp(rng.uniform(np.log(5), np.log(200), n))
    jobs = [(30_000 + i, float(s), opt) for i, s in enumerate(snrs)]
    print(f"\n=== Fast crossers: {n} objects that cross the whole field within one exposure, "
          f"SNR 5-200 over the in-field streak, {front_end_label(args)}, {args.workers} workers ===")
    t0 = time.time()
    res = pmap(fast_chunk, jobs, args.workers)
    print(f"  done in {(time.time()-t0)/60:.1f} min")
    bins = [(5, 10), (10, 20), (20, 50), (50, 100), (100, 1e9)]
    on, edge, track, best_snr, best_p, longest = [], [], [], [], [], []
    for r in res:
        cs = dict(r["frames"]).get(1, [])
        hits = [cd for cd in cs if near_segment((cd["x"], cd["y"]), r["seg"], tol=8.0)]
        on.append(bool(hits))
        best_snr.append(max((cd["snr"] for cd in hits), default=np.nan))
        best_p.append(max((cd["p"] for cd in hits), default=np.nan))
        longest.append(max((cd["length"] for cd in hits), default=0.0) / r["obj"]["chord"])
        tr = run_tracker(r["frames"], r["drift"], r["nx"], r["ny"], p_min=0.0, n_confirm=3,
                         edge_snr=edge_snr, edge_p=args.edge_p, edge_margin=args.edge_margin,
                         edge_join=not args.no_edge_join)
        edge.append(any(a["kind"] == "edge" and near_segment(a["pts"][0], r["seg"], tol=8.0) for a in tr.alerts))
        track.append(any(a["kind"] == "track" for a in tr.alerts))
    snr = np.array([r["obj"]["snr"] for r in res])
    on, edge, longest = np.array(on), np.array(edge), np.array(longest)
    print(f"  edge path: candidate SNR >= {edge_snr:g}, classifier p >= {args.edge_p:g} (if --onnx), "
          f"both ends within {args.edge_margin:g} px of the frame edge, "
          f"{'collinear fragments joined' if not args.no_edge_join else 'fragments NOT joined'}")
    print(f"  {'SNR bin':>9} {'objects':>8} {'candidate on streak':>20} {'longest cand / chord':>21} {'edge alert':>11}")
    rows = []
    for lo, hi in bins:
        m = (snr >= lo) & (snr < hi)
        if not m.any():
            continue
        r = dict(bin=bin_name(lo, hi), n=int(m.sum()), cand=float(on[m].mean()),
                 frac_len=float(np.median(longest[m])), edge=float(edge[m].mean()))
        rows.append(r)
        print(f"  {r['bin']:>9} {r['n']:8d} {r['cand']:20.2f} {r['frac_len']:21.2f} {r['edge']:11.2f}")
    print(f"  track alerts on these sequences: {sum(track)} (should be 0: the object is in one frame only)")
    print("  'longest cand / chord' near 1 means the front end sees the streak as one piece; well below 1 means it")
    print("  is in fragments, and only the collinear join lets the edge path fire.  Check the edge-alert column")
    print("  of --false-alarm with the same --edge-snr before trusting a recall gain here.")
    return dict(edge_snr=edge_snr, edge_p=args.edge_p, rows=rows)


def nanmed(a):
    a = np.asarray(a, float)
    return float(np.median(a[np.isfinite(a)])) if np.isfinite(a).any() else float("nan")


def snr_at(snr, found, level):
    """SNR where the recall curve (log-spaced bins) first crosses `level`."""
    edges = np.geomspace(3, 60, 13)
    mids, rec = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (snr >= lo) & (snr < hi)
        if m.sum() >= 5:
            mids.append(np.sqrt(lo * hi))
            rec.append(found[m].mean())
    mids, rec = np.array(mids), np.array(rec)
    for i in range(len(rec)):
        if rec[i] >= level:
            if i == 0:
                return mids[0]
            f = (level - rec[i - 1]) / max(rec[i] - rec[i - 1], 1e-9)
            return float(np.exp(np.log(mids[i - 1]) + f * (np.log(mids[i]) - np.log(mids[i - 1]))))
    return np.nan


def mode_length_check(args):
    if not args.onnx:
        print("\n--length-check needs --onnx")
        return None
    c = rc.CAMERAS[args.camera]
    model = _get_model(args.onnx)
    lengths = [8, 16, 32, 48, 64, 96, 128, 192, 300, 500]
    print(f"\n=== Classifier confidence against streak length (SNR {args.length_snr:g} per frame, "
          f"{args.length_n} streaks each, cut-out {model.h} px, {front_end_label(args)}) ===")
    print(f"  {'length px':>9} {'median p':>9} " + " ".join(f"{'p>=' + str(p):>8}" for p in (0.5, 0.9)) + f" {'found':>6}")
    rows = []
    rng = np.random.default_rng(99)
    for L in lengths:
        ps, found = [], 0
        for i in range(args.length_n):
            sim = SequenceSim(c, rng, 2)
            th = rng.uniform(0, 2 * np.pi)
            vx, vy = L * np.cos(th), L * np.sin(th)
            xm, ym = rng.uniform(L / 2 + 40, sim.nx - L / 2 - 40), rng.uniform(min(L / 2 + 40, sim.ny / 2 - 1),
                                                                               max(sim.ny - L / 2 - 40, sim.ny / 2))
            sim.objects = [dict(x0=xm - 1.5 * vx, y0=ym - 1.5 * vy, vx=vx, vy=vy, k0=0,
                                S=float(sim.signal_for_snr(args.length_snr, L)))]
            fe = FrontEnd(c, sim.dark, sim.drift, model=model, detector=args.detector)
            fe.step(sim.frame(0))
            cs = fe.step(sim.frame(1))
            seg = sim.segment(sim.objects[0], 1)
            on = [cd for cd in cs if near_segment((cd["x"], cd["y"]), seg)]
            if on:
                found += 1
                ps.append(max(cd["p"] for cd in on))
        ps = np.array(ps) if ps else np.array([np.nan])
        r = dict(length=L, median_p=float(np.nanmedian(ps)), frac_p50=float(np.mean(ps >= 0.5)),
                 frac_p90=float(np.mean(ps >= 0.9)), found=found / args.length_n)
        rows.append(r)
        print(f"  {L:9d} {r['median_p']:9.3f} {r['frac_p50']:8.2f} {r['frac_p90']:8.2f} {r['found']:6.2f}")
    print("  run1 (Nov 2026) showed no drop for long streaks; its dip is at 16-32 px (median p 0.67-0.79),")
    print("  streaks a few times the PSF that look most like cosmic rays.  More 10-40 px examples in training help.")
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", default="B 50mm f/1.4, 5.86um", choices=list(rc.CAMERAS))
    ap.add_argument("--onnx", help="trained cut-out classifier, e.g. runs/run1/terranova_classifier.onnx")
    ap.add_argument("--detector", default="line", choices=("line", "box"),
                    help="front end: line = v3 box + line filters (default, what run1 was trained on), box = v2")
    ap.add_argument("--speed", action="store_true")
    ap.add_argument("--recall", type=int, default=0, metavar="N_OBJECTS")
    ap.add_argument("--false-alarm", type=int, default=0, metavar="N_FRAMES")
    ap.add_argument("--fast", type=int, default=0, metavar="N_OBJECTS")
    ap.add_argument("--length-check", action="store_true")
    ap.add_argument("--all", action="store_true",
                    help="--speed, --length-check, --recall 600, --fast 300, --false-alarm 150000")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--chunk", type=int, default=500, help="frames per continuous empty sequence")
    ap.add_argument("--cosmic", type=float, default=2.0,
                    help="cosmic-ray hits per frame (2 = quiet orbit; 50-200 to stress for the South Atlantic Anomaly)")
    ap.add_argument("--objects-per-seq", type=int, default=3)
    ap.add_argument("--seq-frames", type=int, default=8)
    ap.add_argument("--p-grid", default="0,0.1,0.3,0.5,0.7,0.9",
                    help="classifier thresholds to sweep (0 = classical + tracking, classifier ignored)")
    ap.add_argument("--confirm-grid", default="3,4", help="frames needed to confirm a track")
    ap.add_argument("--max-miss", type=int, default=1, help="missed frames allowed inside a track")
    ap.add_argument("--edge-snr", type=float, default=0.0,
                    help="also alert on single-frame edge-to-edge streaks above this SNR (0 = off; --fast uses 15)")
    ap.add_argument("--edge-p", type=float, default=0.99, help="classifier threshold for the edge path")
    ap.add_argument("--edge-margin", type=float, default=10.0, help="px from the frame edge that counts as 'at the edge'")
    ap.add_argument("--no-edge-join", action="store_true",
                    help="edge path tests single candidates only (Nov 2026 behaviour), no collinear joining")
    ap.add_argument("--length-snr", type=float, default=30.0)
    ap.add_argument("--length-n", type=int, default=40)
    ap.add_argument("--out", default="tracking_results.json")
    args = ap.parse_args()
    if args.all:
        args.speed, args.length_check = True, True
        args.recall = args.recall or 600
        args.fast = args.fast or 300
        args.false_alarm = args.false_alarm or 150000
    if not (args.speed or args.recall or args.false_alarm or args.fast or args.length_check):
        ap.print_help()
        return
    if args.onnx:
        m = _get_model(args.onnx)
        print(f"classifier {args.onnx}: input {m.ch}x{m.h}x{m.w}, provider {m.provider}")
    else:
        print("no --onnx: classical candidates + tracking only (every candidate passes the classifier)")
    print(f"front end: {front_end_label(args)} (detector version {rc.DETECTOR_VERSION})")
    summary = dict(camera=args.camera, onnx=args.onnx, detector=args.detector,
                   detector_version=rc.DETECTOR_VERSION, cosmic_per_frame=args.cosmic)
    if args.speed:
        summary["speed"] = mode_speed(args)
    if args.length_check:
        summary["length_check"] = mode_length_check(args)
    if args.recall:
        summary["recall"] = mode_recall(args)
    if args.fast:
        summary["fast"] = mode_fast(args)
    if args.false_alarm:
        summary["false_alarm"] = mode_false_alarm(args)
    with open(args.out, "w") as f:
        json.dump(summary, f, indent=1, default=float)
    print(f"\nsaved {args.out}")


if __name__ == "__main__":
    main()
