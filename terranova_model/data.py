"""
Labelled training data for the Terranova classifier, generated on the fly.

No hand annotation: each sample comes from a small scene with a debris streak sometimes injected at a
known place.  The scene is run through the SAME onboard pipeline the satellite uses
(terranova_reality_checks.OnboardPipeline), and each candidate it finds becomes one 3 x 64 x 64 cut-out:

    label 1 = the candidate lies on the injected streak (a real object)
    label 0 = anything else (star residual, cosmic ray, hot pixel, noise)

Two scene sources:
    SceneSimulator           fully simulated scenes (stars, sky, dark current, hot pixels, read noise,
                             cosmic rays, host drift), conditions randomised widely.
    RealBackgroundSimulator  (new) 256 x 256 crops of REAL frame pairs from a bank made by real_bank.py,
                             with the streak injected into the real current frame.  Its negatives are real
                             cosmic rays, hot pixels, readout patterns and star residuals: the hard
                             negatives the simulator does not make.
    MixedSimulator           draws from both (real_frac of samples from the real bank).

The front end is chosen with the environment variable TERRANOVA_FRONTEND (v3 default, v4 = frontend_v4.py),
so DataLoader worker processes use the same one as the main process.
"""
import json
import os

import numpy as np

import frontend_v4
import terranova_reality_checks as rc

frontend_v4.install_from_env()

PATCH = 256          # scene size in pixels (a small piece of the 1920 x 1200 frame)
CUT = 64             # classifier input size


def _streak(rng, snr_range, len_range):
    snr = np.exp(rng.uniform(*np.log(snr_range)))
    L = np.exp(rng.uniform(*np.log(len_range)))
    ang = rng.uniform(0, np.pi)
    xc, yc = rng.uniform(CUT / 2, PATCH - CUT / 2, 2)
    n = max(int(2 * L), 1)
    tt = np.linspace(-0.5, 0.5, n) if n > 1 else np.zeros(1)
    flick = 1 + rng.uniform(0, 1) * np.sin(2 * np.pi * rng.uniform(0, 5) * tt + rng.uniform(0, 6.3))
    w = np.clip(flick, 0.05, None)
    return snr, L, ang, xc, yc, tt, w


class SceneSimulator:
    def __init__(self, camera="B 50mm f/1.4, 5.86um", seed=0, p_object=0.75,
                 snr_range=(3.0, 100.0), len_range=(1.0, 600.0)):
        self.c = rc.CAMERAS[camera]
        self.cam = rc.camera_derived(self.c)
        self.rng = np.random.default_rng(seed)
        self.p_object = p_object
        self.snr_range, self.len_range = snr_range, len_range
        self.drift0 = (2 * np.pi / rc.ORBIT_S) * rc.T_EXP / self.cam["ifov"]   # px/frame
        deg_per_px = np.degrees(self.cam["ifov"])
        self.stars_per_patch = 25.0 * (PATCH * deg_per_px) ** 2    # ~25 stars/deg^2 to V=11 (ASSUMPTION)
        self.stats = []      # (SNR, length, found by candidate stage)

    def _scene(self):
        rng, c, cam = self.rng, self.c, self.cam
        rn = rng.uniform(1.5, 8.0)                              # read noise e- (ASSUMPTION range)
        dark_rate = c["dark"] * rng.uniform(0.3, 4.0)           # temperature effect
        sky = cam["sky"] * rc.T_EXP * rng.uniform(0.5, 5.0)     # stray light raises the sky
        psf = rng.uniform(0.6, 1.2)
        drift = self.drift0 * rng.uniform(0.5, 1.5)
        drift_known = drift + rng.normal(0, 0.03)               # attitude knowledge error, px
        n_st = rng.poisson(self.stars_per_patch * rng.uniform(0.5, 2.0))
        sx = rng.uniform(-4, PATCH + 4, n_st)
        sy = rng.uniform(-4, PATCH + 4, n_st)
        smag = np.maximum(11.0 + np.log10(rng.uniform(1e-4, 1, n_st)) / 0.45, 3.0)
        sflux = rc.electrons_per_s(smag, cam) * rc.T_EXP
        dark = np.full((PATCH, PATCH), dark_rate * rc.T_EXP, np.float32)
        dark[rng.random((PATCH, PATCH)) < 10 ** rng.uniform(-5, -3)] *= 100.0   # hot pixels
        var_pix = sky + dark_rate * rc.T_EXP + rn ** 2

        truth = None
        frames = []
        for k in range(2):
            img = np.full((PATCH, PATCH), sky, np.float64) + dark
            if n_st:
                rc.render_points(img, sx + drift * k, sy, sflux, sigma=psf)
            if k == 1 and rng.random() < self.p_object:
                snr, L, ang, xc, yc, tt, w = _streak(rng, self.snr_range, self.len_range)
                npix = 3.0 * (L + 2.0)
                S = 0.5 * (snr ** 2 + snr * np.sqrt(snr ** 2 + 4 * npix * var_pix))   # inverts frame_snr
                rc.render_points(img, xc + tt * L * np.cos(ang), yc + tt * L * np.sin(ang),
                                 S * w / w.sum(), sigma=psf)
                truth = (xc, yc, ang, L, snr)
            img = rng.poisson(img).astype(np.float32) + rng.normal(0, rn, img.shape).astype(np.float32)
            n_cr = rng.poisson(5.0 if rng.random() < 0.05 else 0.5)   # cosmic rays; 5% of scenes in a storm
            for _ in range(n_cr):
                x0, y0, a, ln = rng.uniform(0, PATCH), rng.uniform(0, PATCH), rng.uniform(0, np.pi), rng.uniform(0, 6)
                m = int(ln * 2) + 1
                xs = np.clip((x0 + np.linspace(0, ln, m) * np.cos(a)).astype(int), 0, PATCH - 1)
                ys = np.clip((y0 + np.linspace(0, ln, m) * np.sin(a)).astype(int), 0, PATCH - 1)
                img[ys, xs] += rng.uniform(200, 3000)
            frames.append(np.clip(img, 0, 30000.0))
        return frames, dark, drift_known, truth

    def samples(self):
        """Yield (cut-out float32 [3,64,64], label 0/1, SNR of the injected object or 0) forever."""
        while True:
            frames, dark, drift_known, truth = self._scene()
            pipe = rc.OnboardPipeline(self.c, dark, drift_known, block=32)
            pipe.step(frames[0])
            cands, _, _ = pipe.step(frames[1])
            labels = [int(truth is not None and rc.on_segment(cd, truth[:4])) for cd in cands]
            if truth is not None:
                self.stats.append((truth[4], truth[3], any(labels)))
            if not cands:
                continue
            x = rc.make_cutouts(*pipe.last, cands, CUT, 3)
            snr = truth[4] if truth is not None else 0.0
            for xi, yi in zip(x, labels):
                yield xi, yi, (snr if yi else 0.0)


# ---------------------------------------------------------------------- real backgrounds
def load_bank(path):
    """A bank folder from real_bank.py, memory-mapped (workers share the pages)."""
    b = {k: np.load(os.path.join(path, f"{k}.npy"), mmap_mode="r") for k in ("imgs", "darks", "bad")}
    b["pairs"] = np.load(os.path.join(path, "pairs.npy"))
    b["noise_var"] = np.load(os.path.join(path, "noise_var.npy"))
    with open(os.path.join(path, "meta.json")) as fh:
        b["meta"] = json.load(fh)
    return b


class RealBackgroundSimulator:
    """Scenes cut from real frame pairs.  The streak is added to the real current frame with Poisson
    noise; its SNR uses the pair's measured per-frame noise, the same definition as the simulator and
    real_eval.py.  Drift is 0 (NEOSSat holds the stars fixed); each frame uses its own leave-one-out
    median dark.  Real moving objects already in the frames get label 0: rare, but label noise."""

    def __init__(self, bank, camera="B 50mm f/1.4, 5.86um", seed=0, p_object=0.75,
                 snr_range=(3.0, 100.0), len_range=(1.0, 600.0), psf_range=(0.6, 1.4)):
        self.bank = load_bank(bank) if isinstance(bank, str) else bank
        self.c = rc.CAMERAS[camera]
        self.rng = np.random.default_rng(seed)
        self.p_object = p_object
        self.snr_range, self.len_range, self.psf_range = snr_range, len_range, psf_range
        self.stats = []

    def _scene(self):
        rng, b = self.rng, self.bank
        H, W = b["imgs"].shape[1:]
        while True:
            pi = int(rng.integers(len(b["pairs"])))
            ia, ib = b["pairs"][pi]
            y0, x0 = int(rng.integers(0, H - PATCH + 1)), int(rng.integers(0, W - PATCH + 1))
            sl = (slice(y0, y0 + PATCH), slice(x0, x0 + PATCH))
            bad = np.asarray(b["bad"][ia][sl]) | np.asarray(b["bad"][ib][sl])
            if bad.mean() < 0.3:
                break
        prev = np.array(b["imgs"][ia][sl], np.float32)
        cur = np.array(b["imgs"][ib][sl], np.float32)
        dprev = np.array(b["darks"][ia][sl], np.float32)
        dcur = np.array(b["darks"][ib][sl], np.float32)
        k = int(rng.integers(4))                                   # same rotation / flip for every array
        flip = rng.random() < 0.5
        aug = lambda a: np.ascontiguousarray(np.rot90(a[:, ::-1] if flip else a, k))
        prev, cur, dprev, dcur, bad = map(aug, (prev, cur, dprev, dcur, bad))
        truth = None
        if rng.random() < self.p_object:
            snr, L, ang, xc, yc, tt, w = _streak(rng, self.snr_range, self.len_range)
            nv = float(b["noise_var"][pi])
            npix = 3.0 * (L + 2.0)
            S = 0.5 * (snr ** 2 + np.sqrt(snr ** 4 + 4 * snr ** 2 * npix * nv))
            add = np.zeros((PATCH, PATCH), np.float64)
            rc.render_points(add, xc + tt * L * np.cos(ang), yc + tt * L * np.sin(ang), S * w / w.sum(),
                             sigma=rng.uniform(*self.psf_range))
            cur = (cur + rng.poisson(np.clip(add, 0, None))).astype(np.float32)
            truth = (xc, yc, ang, L, snr)
        return prev, cur, dprev, dcur, bad, truth

    def samples(self):
        while True:
            prev, cur, dprev, dcur, bad, truth = self._scene()
            pipe = rc.OnboardPipeline(self.c, dprev, 0.0, block=32)
            pipe.step(prev)
            pipe.dark = dcur
            cands, _, _ = pipe.step(cur)
            cands = [cd for cd in cands
                     if not bad[int(np.clip(round(cd["y"]), 0, PATCH - 1)), int(np.clip(round(cd["x"]), 0, PATCH - 1))]]
            labels = [int(truth is not None and rc.on_segment(cd, truth[:4])) for cd in cands]
            if truth is not None:
                self.stats.append((truth[4], truth[3], any(labels)))
            if not cands:
                continue
            x = rc.make_cutouts(*pipe.last, cands, CUT, 3)
            snr = truth[4] if truth is not None else 0.0
            for xi, yi in zip(x, labels):
                yield xi, yi, (snr if yi else 0.0)


class MixedSimulator:
    """real_frac of the samples from a real bank, the rest from the simulator."""

    def __init__(self, camera, seed, bank, real_frac=0.5):
        self.sim = SceneSimulator(camera, seed=seed)
        self.real = RealBackgroundSimulator(bank, camera, seed=seed + 1)
        self.rng = np.random.default_rng(seed + 2)
        self.real_frac = real_frac

    @property
    def stats(self):
        return self.sim.stats + self.real.stats

    def samples(self):
        gs, gr = self.sim.samples(), self.real.samples()
        while True:
            yield next(gr) if self.rng.random() < self.real_frac else next(gs)


def make_fixed_set(n, seed, camera="B 50mm f/1.4, 5.86um", bank=None):
    """A fixed, reproducible set of n samples (for validation and test), balanced 50/50.
    bank=None: simulated scenes; bank=<folder>: real backgrounds from that bank only."""
    sim = RealBackgroundSimulator(bank, camera, seed=seed) if bank else SceneSimulator(camera, seed=seed)
    xs, ys, snrs = [], [], []
    n_pos = n_neg = 0
    for x, y, s in sim.samples():
        if y == 1 and n_pos < n // 2:
            n_pos += 1
        elif y == 0 and n_neg < n - n // 2:
            n_neg += 1
        else:
            if n_pos >= n // 2 and n_neg >= n - n // 2:
                break
            continue
        xs.append(x.astype(np.float16))
        ys.append(y)
        snrs.append(s)
    stats = np.array(sim.stats, dtype=np.float32).reshape(-1, 3)      # candidate-stage recall data
    return np.stack(xs), np.array(ys, np.int64), np.array(snrs, np.float32), stats
