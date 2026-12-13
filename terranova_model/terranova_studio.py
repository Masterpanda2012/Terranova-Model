"""
Terranova Studio: watch the pipeline annotate your frames step by step, tell it where it is right
or wrong, and let it learn from your answers.

    pip install flask pillow
    python terranova_studio.py --run runs/run1                    # open http://127.0.0.1:8765
    python terranova_studio.py --run runs/real_v4_s0 --front-end v4

Put this file and studio_ui.html in the terranova_model folder (next to terranova_reality_checks.py,
model.py, frontend_v4.py, terranova_real.py, data.py).  It runs the SAME code as training and
real_eval.py, so what you see is what the model does.

What you do
  1. Drop in 2 or more consecutive frames (FITS from NEOSSat or your camera; 16-bit TIFF / PNG also
     work).  Each consecutive pair is one difference image.
  2. Watch the stages play: raw frame -> calibrated -> difference -> box scan -> line filters ->
     classifier scoring each candidate.  Speed 0.25x to instant.
  3. Review.  The list starts with the candidates the model is least sure about (closest to the
     threshold): those are the labels that teach it most.  R = real object, A = artifact,
     U = clear.  M = draw a line over a streak the pipeline MISSED.
  4. Learning, from your labels:
       * threshold      suggested from your labels (and auto-applied if you tick it)
       * confidence     "Recalibrate" refits the temperature on your labels
       * weights        "Learn now" (or every N labels automatically) fine-tunes the CNN on your
                        labels, mixed with simulated examples and pulled toward the old weights so
                        it does not forget.  The new model is only KEPT if it is not worse on
                        (a) your 'check' labels, which it never trains on, and (b) the synthetic
                        validation set in data_cache/.  Every kept model is a new version
                        (studio_data/versions/vNNN, with an ONNX file); roll back any time.
       * front end      a missed streak is diagnosed: was there no candidate (front-end miss: the
                        line-filter peak is shown against k_line) or did the classifier reject it?
                        The k_line slider previews how many candidates a new setting gives.

Honest limits
  * Your labels are a biased sample (you label what you look at).  The threshold and temperature
    suggestions are only as good as how representative those frames are.
  * Fine-tuning on a few dozen labels can overfit; that is why the check labels and the guard set
    decide.  Final numbers still come from real_eval.py on held-out days, not from this tool.
  * Never label frames from your locked TEST days here: anything the model learns from them stops
    being a test.
"""
import argparse
import base64
import copy
import glob
import hashlib
import io
import json
import os
import re
import threading
import time
import uuid
from datetime import datetime

import numpy as np

import terranova_reality_checks as rc

try:
    import frontend_v4
except ImportError:                       # v3 only
    frontend_v4 = None

HERE = os.path.dirname(os.path.abspath(__file__))
CUT = 64
BLOCK = 40
ANALYSIS_LOCK = threading.Lock()          # front-end install is global: one analysis at a time


# ====================================================================== small helpers
def now():
    return datetime.now().isoformat(timespec="seconds")


def sha(s, n=12):
    return hashlib.sha1(s.encode()).hexdigest()[:n]


def png_b64(arr):
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG", optimize=False, compress_level=3)
    return base64.b64encode(buf.getvalue()).decode()


def robust(v):
    v = v[np.isfinite(v)]
    med = float(np.median(v))
    return med, float(1.4826 * np.median(np.abs(v - med))) or 1e-9


def stretch_asinh(img, sig_lo=2.0, sig_hi=40.0):
    """Display stretch: median -> dark grey, asinh up to sig_hi noise sigmas."""
    s = img[::4, ::4]
    med, mad = robust(s)
    z = np.clip((img - med) / mad, -sig_lo, sig_hi)
    lo, hi = np.arcsinh(-sig_lo / 2.0), np.arcsinh(sig_hi / 2.0)
    v = (np.arcsinh(z / 2.0) - lo) / (hi - lo)
    return (np.clip(v, 0, 1) * 255).astype(np.uint8)


def stretch_diff(diff, sigma):
    """Difference image: 0 -> mid grey, positive brighter, negative darker (tanh of sigma units)."""
    return (127.5 + 127.5 * np.tanh(diff / (4.0 * max(sigma, 1e-9)))).astype(np.uint8)


def heat_rgba(S, k_lo, k_hi):
    """Line-filter significance as a transparent colour map: invisible below k_lo."""
    S = np.where(np.isfinite(S), S, -99.0)
    t = np.clip((S - k_lo) / max(k_hi - k_lo, 1e-6), 0, 1)
    stops = np.array([[60, 20, 110], [190, 40, 120], [250, 120, 40], [255, 230, 90]], float)
    pos = t * (len(stops) - 1)
    i = np.clip(pos.astype(int), 0, len(stops) - 2)
    f = (pos - i)[..., None]
    rgb = stops[i] * (1 - f) + stops[i + 1] * f
    a = np.where(S >= k_lo, 70 + 185 * t, 0)
    return np.dstack([rgb, a]).astype(np.uint8)


def thumb(cut):
    """3 x 64 x 64 cut-out (prev, cur, diff in sigma units) -> one 196 x 64 grey PNG strip."""
    out = np.full((CUT, 3 * CUT + 4), 40, np.uint8)
    for c in range(3):
        out[:, c * (CUT + 2):c * (CUT + 2) + CUT] = (127.5 + 127.5 * np.tanh(cut[c].astype(np.float32) / 5.0)).astype(np.uint8)
    return png_b64(out)


def seg_of(cd):
    h = max(cd["length"], 1.0) / 2.0
    c, s = np.cos(cd["angle"]), np.sin(cd["angle"])
    return (cd["x"] - h * c, cd["y"] - h * s, cd["x"] + h * c, cd["y"] + h * s)


def near_segment(x, y, seg, tol=6.0):
    x1, y1, x2, y2 = seg
    d = np.array([x2 - x1, y2 - y1], float)
    L = np.linalg.norm(d)
    rel = np.array([x - x1, y - y1], float)
    if L < 1e-6:
        return float(np.linalg.norm(rel)) <= tol
    u = d / L
    along, perp = rel @ u, abs(rel @ np.array([-u[1], u[0]]))
    return perp <= tol and -tol <= along <= L + tol


def peak_near(S, seg, tol_binned=3.0):
    """Highest line significance within tol of a segment in native pixels (S is 2 x 2-binned)."""
    x1, y1, x2, y2 = [v / 2.0 for v in seg]
    ny, nx = S.shape
    x0, x1b = int(max(min(x1, x2) - tol_binned - 1, 0)), int(min(max(x1, x2) + tol_binned + 2, nx))
    y0, y1b = int(max(min(y1, y2) - tol_binned - 1, 0)), int(min(max(y1, y2) + tol_binned + 2, ny))
    if x1b <= x0 or y1b <= y0:
        return float("nan")
    yy, xx = np.mgrid[y0:y1b, x0:x1b]
    d = np.array([x2 - x1, y2 - y1])
    L = max(np.linalg.norm(d), 1e-6)
    u = d / L
    along = (xx - x1) * u[0] + (yy - y1) * u[1]
    perp = np.abs(-(xx - x1) * u[1] + (yy - y1) * u[0])
    m = (perp <= tol_binned) & (along >= -tol_binned) & (along <= L + tol_binned)
    sub = S[y0:y1b, x0:x1b][m]
    sub = sub[np.isfinite(sub)]
    return float(sub.max()) if sub.size else float("nan")


def auc(score, y):
    y = np.asarray(y)
    if y.min() == y.max():
        return float("nan")
    order = np.argsort(score)
    ranks = np.empty(len(score))
    ranks[order] = np.arange(1, len(score) + 1)
    n1, n0 = y.sum(), len(y) - y.sum()
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def log_loss(p, y):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def balanced_acc(p, y, thr):
    y = np.asarray(y)
    tpr = float((p[y == 1] >= thr).mean()) if (y == 1).any() else np.nan
    tnr = float((p[y == 0] < thr).mean()) if (y == 0).any() else np.nan
    return float(np.nanmean([tpr, tnr])), tpr, tnr


def suggest_threshold(p, y):
    """Threshold with the best balanced accuracy on the labels (ties -> the middle of the best run)."""
    y = np.asarray(y)
    if len(y) < 6 or y.min() == y.max():
        return None
    grid = np.linspace(0.02, 0.98, 97)
    ba = np.array([balanced_acc(p, y, t)[0] for t in grid])
    best = np.flatnonzero(ba >= ba.max() - 1e-9)
    return float(grid[best[len(best) // 2]])


# ====================================================================== frames
def load_any(path):
    """FITS via terranova_real.load_frame (NEOSSat: ADU -> e-, overscan, dropped packets) with a
    generic astropy fallback; TIFF / PNG / JPEG via Pillow (converted to one grey channel)."""
    name = os.path.basename(path)
    low = name.lower()
    if re.search(r"\.(fits?|fts)(\.gz)?$", low):
        try:
            import terranova_real as tr
            f = tr.load_frame(path)
            f.setdefault("bad", np.zeros(f["img"].shape, bool))
            return dict(name=name, img=f["img"], t=f.get("t"), bad=f["bad"], mode=f.get("mode", "?"),
                        source="NEOSSat loader")
        except Exception:
            from astropy.io import fits
            with fits.open(path) as h:
                i = next(k for k, x in enumerate(h) if x.data is not None)
                img = np.asarray(h[i].data, np.float32)
                hd = h[i].header
            if img.ndim > 2:
                img = img.reshape(-1, *img.shape[-2:])[0]
            t = None
            try:
                t = datetime.fromisoformat(str(hd["DATE-OBS"]).strip())
            except Exception:
                pass
            return dict(name=name, img=img, t=t, bad=np.zeros(img.shape, bool), mode="?", source="FITS")
    from PIL import Image
    im = Image.open(path)
    if im.mode in ("RGB", "RGBA", "P", "LA", "CMYK"):
        im = im.convert("RGB")
        a = np.asarray(im, np.float32)
        img = 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]
    else:
        img = np.asarray(im).astype(np.float32)
    note = "8-bit image: noise is quantised; use 16-bit FITS/TIFF for real tests" if im.mode in ("L", "RGB", "RGBA", "P") else ""
    return dict(name=name, img=np.ascontiguousarray(img), t=None, bad=np.zeros(img.shape, bool), mode="?",
                source="image", note=note)


def set_darks(frames, how):
    imgs = np.stack([f["img"] for f in frames])
    n = len(frames)
    if how == "auto":
        how = "loo" if n >= 4 else ("seq" if n >= 3 else "none")
    if how == "loo" and n >= 4:
        for i, f in enumerate(frames):
            f["dark"] = np.median(np.delete(imgs, i, axis=0), axis=0).astype(np.float32)
        return f"leave-one-out median of {n - 1} frames"
    if how == "seq" and n >= 3:
        d = np.median(imgs, axis=0).astype(np.float32)
        for f in frames:
            f["dark"] = d
        return f"median of all {n} frames"
    z = np.zeros(imgs.shape[1:], np.float32)
    for f in frames:
        f["dark"] = z
    return "none"


# ====================================================================== model + learning
class Models:
    """Scores cut-outs with the ACTIVE version, fine-tunes, keeps versions."""

    def __init__(self, run, onnx_path, store, guard_path=None, anchor_path=None, use_anchor=True, camera=None):
        self.store = store
        self.vdir = os.path.join(store, "versions")
        os.makedirs(self.vdir, exist_ok=True)
        self.lock = threading.RLock()
        self.camera = camera or "B 50mm f/1.4, 5.86um"
        self.torch_ok = False
        self.net = self.onnx = None
        self.T = 1.0
        self.reason = ""
        vfile = os.path.join(store, "versions.json")
        if os.path.exists(vfile):
            with open(vfile) as fh:
                st = json.load(fh)
            self.versions, self.active = st["versions"], st["active"]
        else:
            self.versions, self.active = [], None
        base_pt = os.path.join(run, "model.pt") if run else None
        base_T = 1.0
        if run and os.path.exists(os.path.join(run, "model_card.json")):
            with open(os.path.join(run, "model_card.json")) as fh:
                base_T = float(json.load(fh).get("temperature", 1.0))
        if base_pt and os.path.exists(base_pt):
            if not any(v["id"] == "v000" for v in self.versions):
                self.versions.insert(0, dict(id="v000", weights=os.path.abspath(base_pt), T=base_T, time=now(),
                                             note=f"starting model ({run})", report=None))
            if self.active is None:
                self.active = "v000"
        try:
            import torch  # noqa: F401
            from model import TinyCNN  # noqa: F401
            self.torch_ok = bool(self.versions)
        except Exception as e:
            self.reason = f"PyTorch / model.py not importable ({e})"
        if not self.versions:
            if onnx_path:
                import onnxruntime as ort
                self.onnx = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
                self.reason = "ONNX only: scoring works, learning needs --run with model.pt"
            else:
                self.reason = "no model: candidates are shown without classifier scores"
        if self.torch_ok:
            self._load(self.active)
        self.guard = self._load_guard(guard_path)
        self.anchor_path, self.use_anchor = anchor_path, use_anchor
        self.anchor = None
        self.status = dict(running=False, phase="idle", step=0, steps=0, message="", last=None, runs=0)
        self.save()

    # ---------------------------------------------------------------- versions
    def save(self):
        with open(os.path.join(self.store, "versions.json"), "w") as fh:
            json.dump(dict(versions=self.versions, active=self.active), fh, indent=1)

    def version(self, vid):
        return next(v for v in self.versions if v["id"] == vid)

    def _new_net(self):
        from model import TinyCNN
        return TinyCNN()

    def _load(self, vid):
        import torch
        v = self.version(vid)
        net = self._new_net()
        net.load_state_dict(torch.load(v["weights"], map_location="cpu"))
        net.eval()
        with self.lock:
            self.net, self.T, self.active = net, float(v["T"]), vid

    def use(self, vid):
        self._load(vid)
        self.save()

    def label(self):
        if self.torch_ok:
            return self.active
        return "onnx" if self.onnx is not None else "none"

    # ---------------------------------------------------------------- inference
    def _logits(self, net, x, batch=512):
        import torch
        out = []
        with torch.no_grad():
            for i in range(0, len(x), batch):
                out.append(net(torch.from_numpy(np.asarray(x[i:i + batch], np.float32))).float().numpy())
        return np.concatenate(out) if out else np.zeros((0, 2), np.float32)

    @staticmethod
    def _prob(logits, T):
        z = logits / T
        z = z - z.max(axis=1, keepdims=True)
        e = np.exp(z)
        return (e[:, 1] / e.sum(axis=1)).astype(np.float64)

    def predict(self, x):
        if len(x) == 0:
            return np.zeros(0)
        with self.lock:
            if self.net is not None:
                return self._prob(self._logits(self.net, x), self.T)
            if self.onnx is not None:
                return self.onnx.run(None, {self.onnx.get_inputs()[0].name: np.asarray(x, np.float32)})[0][:, 1].astype(np.float64)
        return np.full(len(x), np.nan)

    # ---------------------------------------------------------------- guard / anchor sets
    def _load_guard(self, path):
        cands = [path] if path else []
        det = getattr(rc, "DETECTOR_VERSION", "")
        for d in (os.path.join(HERE, "data_cache"), "data_cache"):
            cands += sorted(glob.glob(os.path.join(d, f"val_*seed1001*{det}.npz")))
            cands += sorted(glob.glob(os.path.join(d, "val_*seed1001*.npz")))
        cands += sorted(glob.glob(os.path.join(HERE, "val_*seed1001*.npz")))
        for p in cands:
            if p and os.path.exists(p):
                try:
                    z = np.load(p)
                    x, y = z["x"][:2000], z["y"][:2000]
                    return dict(path=p, x=x, y=y.astype(np.int64))
                except Exception:
                    continue
        return None

    def _get_anchor(self):
        """Simulated replay examples so fine-tuning does not forget: --anchor npz, or 1500 cut-outs made
        once with data.make_fixed_set (seed 5005, never used for validation or test) and cached."""
        if self.anchor is not None or not self.use_anchor:
            return self.anchor
        det = getattr(rc, "DETECTOR_VERSION", "line3")
        path = self.anchor_path or os.path.join(self.store, f"anchor_1500_seed5005_{det}.npz")
        if os.path.exists(path):
            z = np.load(path)
            self.anchor = dict(x=z["x"], y=z["y"].astype(np.int64), path=path)
            return self.anchor
        try:
            import data
            self.status.update(phase="anchor", message="making 1500 simulated replay examples (once, ~1-3 min) ...")
            out = data.make_fixed_set(1500, 5005, self.camera)
            x, y = out[0], out[1]
            np.savez_compressed(path, x=x, y=y)
            self.anchor = dict(x=x, y=y.astype(np.int64), path=path)
        except Exception as e:
            self.status["message"] = f"no simulated replay set ({e}); using weight anchoring only"
            self.use_anchor = False
        return self.anchor

    # ---------------------------------------------------------------- temperature
    def recalibrate(self, x, y):
        """Refit the temperature on labelled cut-outs; saved as a new version (same weights)."""
        import torch
        with self.lock:
            lg = torch.from_numpy(self._logits(self.net, x))
        t = torch.from_numpy(np.asarray(y, np.int64))
        log_t = torch.zeros(1, requires_grad=True)
        opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=200)

        def closure():
            opt.zero_grad()
            loss = torch.nn.functional.cross_entropy(lg / log_t.exp(), t)
            loss.backward()
            return loss
        opt.step(closure)
        T_new = float(np.clip(log_t.detach().exp().item(), 0.2, 10.0))
        old = self.version(self.active)
        before = log_loss(self._prob(lg.numpy(), self.T), np.asarray(y))
        after = log_loss(self._prob(lg.numpy(), T_new), np.asarray(y))
        vid = f"v{len(self.versions):03d}"
        self.versions.append(dict(id=vid, weights=old["weights"], T=T_new, time=now(), parent=old["id"],
                                  note=f"temperature {self.T:.2f} -> {T_new:.2f}, refit on {len(y)} labels",
                                  report=dict(kind="temperature", n=len(y), log_loss_before=before, log_loss_after=after)))
        self.use(vid)
        return self.versions[-1]

    # ---------------------------------------------------------------- fine-tuning
    def finetune(self, train, check, thr, steps=200, lr=1e-4, lam=0.01, force=False):
        import torch
        from model import CalibratedModel, focal_loss
        st = self.status
        st.update(running=True, phase="prepare", step=0, steps=steps, message="preparing ...")
        try:
            Xtr, ytr = train
            anchor = self._get_anchor()
            st.update(phase="train", message="fine-tuning on your labels ...")
            with self.lock:
                base = copy.deepcopy(self.net)
                T, parent = self.T, self.active
            net = copy.deepcopy(base)
            net.train()
            ref = [p.detach().clone() for p in net.parameters()]
            opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.0)
            rng = np.random.default_rng(int(time.time()))
            pos, neg = np.flatnonzero(ytr == 1), np.flatnonzero(ytr == 0)
            bf = 32
            for s in range(steps):
                # your labels, class-balanced when both classes exist, with flips / turns / gain
                if len(pos) and len(neg):
                    idx = np.concatenate([rng.choice(pos, bf // 2), rng.choice(neg, bf - bf // 2)])
                else:
                    idx = rng.integers(0, len(ytr), bf)
                xb, yb = augment(Xtr[idx], rng), ytr[idx]
                if anchor is not None:
                    ia = rng.integers(0, len(anchor["y"]), bf)
                    xb = np.concatenate([xb, augment(anchor["x"][ia], rng)])
                    yb = np.concatenate([yb, anchor["y"][ia]])
                xt, yt = torch.from_numpy(xb), torch.from_numpy(yb.astype(np.int64))
                loss = focal_loss(net(xt), yt)
                loss = loss + lam * sum(((p - r) ** 2).sum() for p, r in zip(net.parameters(), ref))
                opt.zero_grad()
                loss.backward()
                opt.step()
                st["step"] = s + 1
            net.eval()
            st.update(phase="check", message="comparing old and new model ...")
            rep = dict(kind="finetune", parent=parent, n_train=int(len(ytr)), n_train_real=int((ytr == 1).sum()),
                       steps=steps, lr=lr, anchor=bool(anchor is not None), threshold=thr, time=now())
            p_old_tr, p_new_tr = self._prob(self._logits(base, Xtr), T), self._prob(self._logits(net, Xtr), T)
            rep["train_labels"] = dict(acc_before=balanced_acc(p_old_tr, ytr, thr)[0], acc_after=balanced_acc(p_new_tr, ytr, thr)[0])
            verdicts, ok = [], True
            Xc, yc = check
            if len(yc) >= 6 and yc.min() != yc.max():
                po, pn = self._prob(self._logits(base, Xc), T), self._prob(self._logits(net, Xc), T)
                c = dict(n=int(len(yc)), log_loss_before=log_loss(po, yc), log_loss_after=log_loss(pn, yc),
                         acc_before=balanced_acc(po, yc, thr)[0], acc_after=balanced_acc(pn, yc, thr)[0])
                rep["check_labels"] = c
                good = c["log_loss_after"] <= c["log_loss_before"] + 1e-4
                ok &= good
                verdicts.append(("better" if good else "WORSE") + f" on your {c['n']} check labels "
                                f"(log loss {c['log_loss_before']:.3f} -> {c['log_loss_after']:.3f})")
            else:
                rep["check_labels"] = None
                verdicts.append("not verified on your own data: label some uploads as 'check' (or keep labelling; "
                                "1 pair in 5 becomes check automatically)")
            if self.guard is not None:
                g = self.guard
                ao = auc(self._prob(self._logits(base, g["x"]), T), g["y"])
                an = auc(self._prob(self._logits(net, g["x"]), T), g["y"])
                rep["guard"] = dict(path=g["path"], n=int(len(g["y"])), auc_before=ao, auc_after=an)
                good = an >= ao - 0.005
                ok &= good
                verdicts.append(("kept" if good else "LOST") + f" accuracy on the synthetic validation set "
                                f"(AUC {ao:.4f} -> {an:.4f})")
            else:
                rep["guard"] = None
                verdicts.append("no synthetic validation set found (data_cache/val_*seed1001*.npz): forgetting not checked")
            rep["verdicts"] = verdicts
            rep["accepted"] = bool(ok or force)
            rep["forced"] = bool(force and not ok)
            if rep["accepted"]:
                vid = f"v{len(self.versions):03d}"
                d = os.path.join(self.vdir, vid)
                os.makedirs(d, exist_ok=True)
                torch.save(net.state_dict(), os.path.join(d, "model.pt"))
                onnx_file = None
                try:
                    cal = CalibratedModel(copy.deepcopy(net).eval(), T)
                    kw = dict(input_names=["cutouts"], output_names=["prob"], opset_version=13,
                              dynamic_axes={"cutouts": {0: "N"}, "prob": {0: "N"}})
                    onnx_file = os.path.join(d, "terranova_classifier.onnx")
                    try:
                        torch.onnx.export(cal, torch.zeros(1, 3, CUT, CUT), onnx_file, dynamo=False, **kw)
                    except TypeError:
                        torch.onnx.export(cal, torch.zeros(1, 3, CUT, CUT), onnx_file, **kw)
                except Exception as e:
                    rep["onnx_error"] = str(e)
                    onnx_file = None
                rep["onnx"] = onnx_file
                with open(os.path.join(d, "model_card.json"), "w") as fh:
                    json.dump(dict(model="TinyCNN (Terranova Studio fine-tune)", temperature=T, report=rep,
                                   candidate_detector=getattr(rc, "DETECTOR_VERSION", "?")), fh, indent=1, default=float)
                self.versions.append(dict(id=vid, weights=os.path.abspath(os.path.join(d, "model.pt")), T=T,
                                          time=now(), parent=parent, report=rep,
                                          note=f"fine-tuned on {len(ytr)} labels" + (" (forced)" if rep["forced"] else "")))
                self.use(vid)
                rep["version"] = vid
            st["last"] = rep
            st["message"] = ("KEPT as " + rep["version"]) if rep["accepted"] else "NOT kept: the old model stays active"
            return rep
        except Exception as e:
            st["message"] = f"fine-tune failed: {e}"
            st["last"] = dict(kind="finetune", accepted=False, verdicts=[f"error: {e}"])
            raise
        finally:
            st.update(running=False, phase="idle", runs=st.get("runs", 0) + 1)


def augment(x, rng):
    x = np.asarray(x, np.float32)
    out = np.empty_like(x)
    for i in range(len(x)):
        a = x[i][:, :, ::-1] if rng.random() < 0.5 else x[i]
        out[i] = np.rot90(a, rng.integers(4), axes=(1, 2))
    return (out * rng.uniform(0.8, 1.2, (len(x), 1, 1, 1))).astype(np.float32)


# ====================================================================== labels
class Labels:
    def __init__(self, store):
        self.dir = os.path.join(store, "cutouts")
        os.makedirs(self.dir, exist_ok=True)
        self.file = os.path.join(store, "labels.json")
        self.rec = {}
        if os.path.exists(self.file):
            with open(self.file) as fh:
                self.rec = json.load(fh)
        self.cache = {}
        self.lock = threading.Lock()
        self.since_learn = 0

    def save(self):
        tmp = self.file + ".tmp"
        with open(tmp, "w") as fh:
            json.dump(self.rec, fh, indent=0)
        os.replace(tmp, self.file)

    def put(self, rec, cut):
        with self.lock:
            np.save(os.path.join(self.dir, rec["id"] + ".npy"), cut.astype(np.float16))
            new = rec["id"] not in self.rec or self.rec[rec["id"]]["label"] != rec["label"]
            self.rec[rec["id"]] = rec
            self.cache[rec["id"]] = cut.astype(np.float16)
            if new and rec["role"] == "train":
                self.since_learn += 1
            self.save()

    def drop(self, lid):
        with self.lock:
            self.rec.pop(lid, None)
            self.cache.pop(lid, None)
            try:
                os.remove(os.path.join(self.dir, lid + ".npy"))
            except OSError:
                pass
            self.save()

    def arrays(self, role=None):
        ids = [k for k, r in self.rec.items() if role is None or r["role"] == role]
        xs = []
        for k in ids:
            if k not in self.cache:
                self.cache[k] = np.load(os.path.join(self.dir, k + ".npy"))
            xs.append(self.cache[k])
        y = np.array([self.rec[k]["label"] for k in ids], np.int64)
        x = np.stack(xs).astype(np.float32) if xs else np.zeros((0, 3, CUT, CUT), np.float32)
        return ids, x, y

    def for_pair(self, group):
        return [r for r in self.rec.values() if r["group"] == group]

    def counts(self):
        c = {f"{role}_{lab}": 0 for role in ("train", "check") for lab in ("real", "artifact")}
        for r in self.rec.values():
            c[f"{r['role']}_{'real' if r['label'] else 'artifact'}"] += 1
        c["missed"] = sum(r.get("stage") == "missed" for r in self.rec.values())
        return c


# ====================================================================== sessions + analysis
SESSIONS = {}


def analyse(sess, k, opts):
    """Run frames k-1, k through the front end, keeping every stage for the animation."""
    fr = sess["frames"]
    a, b = fr[k - 1], fr[k]
    fe = opts.get("front_end", "v3")
    tm = {}
    with ANALYSIS_LOCK:
        if frontend_v4 is not None:
            frontend_v4.install(fe)
        elif fe != "v3":
            raise ValueError("frontend_v4.py not found next to this file: only v3 is available")
        t0 = time.perf_counter()
        cal_prev = rc.calibrate_frame(a["img"], a["dark"], BLOCK)
        cal_cur = rc.calibrate_frame(b["img"], b["dark"], BLOCK)
        tm["calibrate"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        prev_s = rc.register_shift(cal_prev, float(opts.get("drift", 0.0)))
        diff = (cal_cur - prev_s).astype(np.float32)
        sigma = float(rc.noise_sigma(diff))
        tm["difference"] = time.perf_counter() - t0
        k_line, k_grow = float(opts.get("k_line", 4.75)), 3.5
        max_cands = int(opts.get("max_cands", 64))
        t0 = time.perf_counter()
        cands = rc.line_candidates(diff, sigma, 2.5, 6, 6.0, k_line, k_grow, max_cands)
        tm["candidates"] = time.perf_counter() - t0
        S = None
        if opts.get("heat", True):
            t0 = time.perf_counter()
            S = line_map(diff, sigma, fe)
            tm["line map (display only)"] = time.perf_counter() - t0
    ny, nx = diff.shape
    border = int(opts.get("border", 8))
    bad = a["bad"] | b["bad"]
    keep = []
    for cd in cands:
        xi, yi = int(np.clip(round(cd["x"]), 0, nx - 1)), int(np.clip(round(cd["y"]), 0, ny - 1))
        if bad[yi, xi] or xi < border or yi < border or xi >= nx - border or yi >= ny - border:
            continue
        keep.append(cd)
    cands = keep
    t0 = time.perf_counter()
    cuts = rc.make_cutouts(cal_cur, prev_s, diff, sigma, cands, CUT, 3) if cands else np.zeros((0, 3, CUT, CUT), np.float32)
    p = MODELS.predict(cuts)
    tm["classifier"] = time.perf_counter() - t0
    group = f"{sess['fp']}:{k}"
    pair = dict(k=k, cal_cur=cal_cur, prev_s=prev_s, diff=diff, sigma=sigma, S=S, cands=cands, cuts=cuts, p=p,
                group=group, opts=dict(opts), times=tm)
    sess["pairs"][k] = pair
    return pair


def line_map(diff, sigma, fe):
    """The line-filter significance image the front end thresholds (2 x 2-binned), for display and
    for diagnosing misses.  Same maths as rc.line_candidates (v3) / frontend_v4 (v4)."""
    if fe == "v4" and frontend_v4 is not None:
        return frontend_v4._v4_line_S(diff, sigma)[2]
    ny, nx = diff.shape
    b = diff[:2 * (ny // 2), :2 * (nx // 2)].reshape(ny // 2, 2, nx // 2, 2).sum(axis=(1, 3))
    v = b[::3, ::3]
    med = np.median(v)
    mad = max(1.4826 * np.median(np.abs(v - med)), 1e-9)
    z = np.clip((b - med) / mad, -3.0, 3.0).astype(np.float32)
    return rc.line_filter_max(z)[0]


def pair_json(sess, pair, with_images=True):
    k = pair["k"]
    b = sess["frames"][k]
    thr = STATE["threshold"]
    labels = LABELS.for_pair(pair["group"])
    out = dict(k=k, sigma=pair["sigma"], times=pair["times"], opts=pair["opts"], threshold=thr,
               names=[sess["frames"][k - 1]["name"], b["name"]], model=MODELS.label())
    ny, nx = pair["diff"].shape
    out["w"], out["h"] = nx, ny
    if with_images:
        out["img"] = dict(raw=png_b64(stretch_asinh(b["img"])), cal=png_b64(stretch_asinh(pair["cal_cur"])),
                          diff=png_b64(stretch_diff(pair["diff"], pair["sigma"])))
        if pair["S"] is not None:
            kl = float(pair["opts"].get("k_line", 4.75))
            out["img"]["heat"] = png_b64(heat_rgba(pair["S"], 3.5, kl + 3.0))
    cl = []
    for i, cd in enumerate(pair["cands"]):
        pv = pair["p"][i] if len(pair["p"]) else np.nan
        lab = next((r for r in labels if r.get("stage") != "missed" and abs(r["x"] - cd["x"]) <= 3 and abs(r["y"] - cd["y"]) <= 3), None)
        cl.append(dict(i=i, x=cd["x"], y=cd["y"], length=cd["length"], angle=cd["angle"], snr=cd["snr"],
                       stage=cd.get("stage", "box"), npix=cd.get("npix", 0),
                       p=None if not np.isfinite(pv) else float(pv),
                       label=None if lab is None else lab["label"], lid=None if lab is None else lab["id"],
                       thumb=thumb(pair["cuts"][i]) if with_images else None))
    out["cands"] = cl
    out["misses"] = [dict(lid=r["id"], seg=r["seg"], diag=r.get("diag", "")) for r in labels if r.get("stage") == "missed"]
    return out


def role_for(sess, group):
    r = sess.get("role", "auto")
    if r in ("train", "check"):
        return r
    return "check" if int(hashlib.sha1(group.encode()).hexdigest(), 16) % 5 == 0 else "train"


def label_summary():
    ids, x, y = LABELS.arrays()
    out = dict(counts=LABELS.counts(), threshold=STATE["threshold"], suggestion=None, strip=None)
    if len(y) and MODELS.label() != "none":
        p = MODELS.predict(x)
        roles = [LABELS.rec[i]["role"] for i in ids]
        out["strip"] = [dict(p=float(pp), y=int(yy), role=r) for pp, yy, r in zip(p, y, roles)]
        out["suggestion"] = suggest_threshold(p, y)
        ba, tpr, tnr = balanced_acc(p, y, STATE["threshold"])
        out["at_threshold"] = dict(balanced_acc=ba, real_kept=tpr, artifacts_rejected=tnr)
    return out


# ====================================================================== web app
STATE = dict(threshold=0.3, auto_threshold=False, auto_learn=True, learn_every=10)
MODELS = LABELS = None


def make_app(args):
    from flask import Flask, Response, jsonify, request
    from flask.json.provider import DefaultJSONProvider

    def clean(o):
        """NaN / inf are not valid JSON for browsers: send null instead."""
        if isinstance(o, dict):
            return {k: clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [clean(v) for v in o]
        if isinstance(o, (float, np.floating)):
            return float(o) if np.isfinite(o) else None
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.bool_):
            return bool(o)
        return o

    class SafeJSON(DefaultJSONProvider):
        def dumps(self, obj, **kw):
            return super().dumps(clean(obj), **kw)

    app = Flask(__name__)
    app.json = SafeJSON(app)
    app.config["MAX_CONTENT_LENGTH"] = 2 * 1024 ** 3
    ui = os.path.join(HERE, "studio_ui.html")

    def err(msg, code=400):
        return jsonify(error=msg), code

    @app.get("/")
    def index():
        with open(ui, encoding="utf-8") as fh:
            return Response(fh.read(), mimetype="text/html")

    @app.post("/api/upload")
    def upload():
        files = request.files.getlist("files")
        if len(files) < 2:
            return err("drop at least 2 consecutive frames: each pair of frames makes one difference image")
        opts = json.loads(request.form.get("opts", "{}"))
        sid = uuid.uuid4().hex[:10]
        d = os.path.join(args.store, "uploads", sid)
        os.makedirs(d, exist_ok=True)
        frames, fp_parts = [], []
        for f in files:
            name = os.path.basename(f.filename)
            path = os.path.join(d, name)
            f.save(path)
            fp_parts.append(f"{name}:{os.path.getsize(path)}")
            try:
                frames.append(load_any(path))
            except Exception as e:
                return err(f"could not read {name}: {e}")
        if all(fr["t"] is not None for fr in frames):
            frames.sort(key=lambda fr: fr["t"])
        else:
            frames.sort(key=lambda fr: fr["name"])
        shapes = {fr["img"].shape for fr in frames}
        if len(shapes) > 1:
            return err(f"frames have different sizes: {sorted(shapes)}")
        dark = set_darks(frames, opts.get("dark", "auto"))
        sess = dict(sid=sid, frames=frames, pairs={}, role=opts.get("role", "auto"),
                    fp=sha("|".join(sorted(fp_parts))), dark=dark)
        SESSIONS[sid] = sess
        notes = sorted({fr.get("note", "") for fr in frames} - {""})
        modes = sorted({fr["mode"] for fr in frames} - {"?"})
        if any("ACQUIRE" in m for m in modes):
            notes.append("some frames are ST_ACQUIRE (slewing): stars are streaks there, expect false candidates")
        return jsonify(sid=sid, n=len(frames), names=[fr["name"] for fr in frames],
                       times=[fr["t"].isoformat() if fr["t"] else None for fr in frames],
                       shape=list(frames[0]["img"].shape), dark=dark, notes=notes,
                       source=frames[0]["source"], role=sess["role"])

    @app.post("/api/analyse")
    def api_analyse():
        q = request.get_json()
        sess = SESSIONS.get(q["sid"])
        if not sess:
            return err("session expired: upload the frames again", 404)
        k = int(q["k"])
        if not 1 <= k < len(sess["frames"]):
            return err("no such pair")
        opts = dict(front_end=args.front_end, k_line=4.75, max_cands=64, border=8, drift=0.0, heat=True)
        opts.update(q.get("opts", {}))
        try:
            pair = analyse(sess, k, opts)
        except Exception as e:
            return err(f"analysis failed: {e}", 500)
        return jsonify(pair_json(sess, pair))

    @app.post("/api/rescore")
    def rescore():
        q = request.get_json()
        sess = SESSIONS.get(q["sid"])
        pair = sess and sess["pairs"].get(int(q["k"]))
        if not pair:
            return err("analyse the pair first", 404)
        pair["p"] = MODELS.predict(pair["cuts"])
        return jsonify(p=[None if not np.isfinite(v) else float(v) for v in pair["p"]], model=MODELS.label(),
                       threshold=STATE["threshold"])

    @app.post("/api/label")
    def api_label():
        q = request.get_json()
        sess = SESSIONS.get(q["sid"])
        pair = sess and sess["pairs"].get(int(q["k"]))
        if not pair:
            return err("analyse the pair first", 404)
        i = int(q["i"])
        cd = pair["cands"][i]
        lid = sha(f"{pair['group']}:{round(cd['x'])}:{round(cd['y'])}")
        if q.get("label") is None:
            LABELS.drop(lid)
            return jsonify(lid=None, summary=label_summary())
        rec = dict(id=lid, group=pair["group"], role=role_for(sess, pair["group"]), k=pair["k"],
                   frames=[sess["frames"][pair["k"] - 1]["name"], sess["frames"][pair["k"]]["name"]],
                   x=cd["x"], y=cd["y"], length=cd["length"], angle=cd["angle"], snr=cd["snr"],
                   stage=cd.get("stage", "box"), label=int(q["label"]),
                   p_at_label=None if not len(pair["p"]) or not np.isfinite(pair["p"][i]) else float(pair["p"][i]),
                   model=MODELS.label(), front_end=pair["opts"].get("front_end"), time=now())
        LABELS.put(rec, pair["cuts"][i])
        after_label()
        return jsonify(lid=lid, role=rec["role"], summary=label_summary(), status=MODELS.status)

    @app.post("/api/miss")
    def api_miss():
        q = request.get_json()
        sess = SESSIONS.get(q["sid"])
        pair = sess and sess["pairs"].get(int(q["k"]))
        if not pair:
            return err("analyse the pair first", 404)
        x1, y1, x2, y2 = map(float, q["seg"])
        L = float(np.hypot(x2 - x1, y2 - y1))
        cd = dict(x=(x1 + x2) / 2, y=(y1 + y2) / 2, length=max(L, 1.0), angle=float(np.arctan2(y2 - y1, x2 - x1)),
                  snr=float("nan"))
        cut = rc.make_cutouts(pair["cal_cur"], pair["prev_s"], pair["diff"], pair["sigma"], [cd], CUT, 3)[0]
        seg = (x1, y1, x2, y2)
        on = [i for i, c in enumerate(pair["cands"]) if near_segment(c["x"], c["y"], seg)]
        kl = float(pair["opts"].get("k_line", 4.75))
        thr = STATE["threshold"]
        if on:
            ps = [pair["p"][i] for i in on if len(pair["p"]) and np.isfinite(pair["p"][i])]
            best = max(ps) if ps else float("nan")
            if np.isfinite(best) and best < thr:
                diag = (f"CLASSIFIER miss: the front end found it ({len(on)} candidate(s) on the line) but the best "
                        f"score was p = {best:.2f}, below your threshold {thr:.2f}.  Label those candidates Real: "
                        f"fine-tuning fixes this kind of miss.")
            else:
                diag = (f"Not a miss at the current threshold: {len(on)} candidate(s) lie on this line"
                        + (f" (best p = {best:.2f})." if np.isfinite(best) else "."))
            kind = "classifier"
        else:
            if pair["S"] is None:
                with ANALYSIS_LOCK:
                    if frontend_v4 is not None:
                        frontend_v4.install(pair["opts"].get("front_end", "v3"))
                    pair["S"] = line_map(pair["diff"], pair["sigma"], pair["opts"].get("front_end", "v3"))
            pk = peak_near(pair["S"], seg)
            if np.isfinite(pk) and pk >= kl:
                diag = (f"FRONT-END miss, but the line filters DO respond here (peak {pk:.2f} >= k_line {kl:.2f}).  "
                        f"The blob was dropped by the candidate cap or because it touched a box candidate: raise "
                        f"'max candidates' or try front end v4 (own budget for line candidates, masks cosmic rays).")
            elif np.isfinite(pk):
                diag = (f"FRONT-END miss: line-filter peak {pk:.2f} is below k_line {kl:.2f}, so no candidate was "
                        f"made and the classifier never saw it.  k_line {max(pk - 0.05, 3.5):.2f} would catch it: "
                        f"use the k_line preview to see how many extra false candidates that costs.  Training "
                        f"cannot fix this one.")
            else:
                diag = "FRONT-END miss: nothing in the line-filter map along this line (inside the masked border?)."
            kind = "front end"
        lid = sha(f"{pair['group']}:miss:{round(x1)}:{round(y1)}:{round(x2)}:{round(y2)}")
        rec = dict(id=lid, group=pair["group"], role=role_for(sess, pair["group"]), k=pair["k"],
                   frames=[sess["frames"][pair["k"] - 1]["name"], sess["frames"][pair["k"]]["name"]],
                   x=cd["x"], y=cd["y"], length=cd["length"], angle=cd["angle"], snr=None, stage="missed",
                   seg=[x1, y1, x2, y2], label=1, diag=diag, miss_kind=kind, model=MODELS.label(),
                   front_end=pair["opts"].get("front_end"), time=now())
        LABELS.put(rec, cut)
        after_label()
        return jsonify(lid=lid, diag=diag, kind=kind, on=on, summary=label_summary())

    @app.post("/api/unmiss")
    def unmiss():
        LABELS.drop(request.get_json()["lid"])
        return jsonify(summary=label_summary())

    @app.post("/api/kline")
    def kline_preview():
        """How many candidates a different k_line would give on this pair, and which marked misses it would catch."""
        q = request.get_json()
        sess = SESSIONS.get(q["sid"])
        pair = sess and sess["pairs"].get(int(q["k"]))
        if not pair:
            return err("analyse the pair first", 404)
        kl = float(q["k_line"])
        fe = pair["opts"].get("front_end", "v3")
        with ANALYSIS_LOCK:
            if frontend_v4 is not None:
                frontend_v4.install(fe)
            cs = rc.line_candidates(pair["diff"], pair["sigma"], 2.5, 6, 6.0, kl, 3.5, int(pair["opts"].get("max_cands", 64)))
        misses = [r for r in LABELS.for_pair(pair["group"]) if r.get("stage") == "missed"]
        caught = sum(any(near_segment(c["x"], c["y"], r["seg"]) for c in cs) for r in misses)
        return jsonify(k_line=kl, box=sum(c.get("stage") == "box" for c in cs), line=sum(c.get("stage") == "line" for c in cs),
                       now_line=sum(c.get("stage") == "line" for c in pair["cands"]), misses=len(misses), caught=caught)

    @app.get("/api/state")
    def state():
        return jsonify(model=MODELS.label(), can_learn=MODELS.torch_ok, reason=MODELS.reason,
                       versions=[dict(id=v["id"], note=v["note"], time=v["time"], T=v["T"],
                                      report=v.get("report")) for v in MODELS.versions],
                       active=MODELS.active, status=MODELS.status, settings=STATE,
                       guard=MODELS.guard["path"] if MODELS.guard else None,
                       front_end=args.front_end, has_v4=frontend_v4 is not None,
                       summary=label_summary(), since_learn=LABELS.since_learn)

    @app.post("/api/settings")
    def settings():
        q = request.get_json()
        for k in ("threshold", "auto_threshold", "auto_learn", "learn_every"):
            if k in q:
                STATE[k] = type(STATE[k])(q[k])
        return jsonify(settings=STATE)

    @app.post("/api/learn")
    def learn():
        q = request.get_json() or {}
        msg = start_learning(force=bool(q.get("force")), steps=int(q.get("steps", args.steps)))
        if msg:
            return err(msg)
        return jsonify(status=MODELS.status)

    @app.post("/api/recalibrate")
    def recalibrate():
        if not MODELS.torch_ok:
            return err(MODELS.reason)
        _, x, y = LABELS.arrays()
        if len(y) < 20 or min((y == 1).sum(), (y == 0).sum()) < 5:
            return err("need at least 20 labels with 5 or more of each kind")
        v = MODELS.recalibrate(x, y)
        return jsonify(version=v, summary=label_summary())

    @app.post("/api/use")
    def use():
        if MODELS.status["running"]:
            return err("wait for the fine-tune to finish")
        MODELS.use(request.get_json()["id"])
        return jsonify(active=MODELS.active)

    return app


def after_label():
    """Per-label learning: the threshold now, the weights every N labels (in the background)."""
    if STATE["auto_threshold"]:
        s = label_summary()["suggestion"]
        if s is not None:
            STATE["threshold"] = round(s, 2)
    if STATE["auto_learn"] and MODELS.torch_ok and not MODELS.status["running"] \
            and LABELS.since_learn >= max(1, STATE["learn_every"]):
        start_learning()


def start_learning(force=False, steps=200):
    if not MODELS.torch_ok:
        return MODELS.reason or "learning needs PyTorch and --run with model.pt"
    if MODELS.status["running"]:
        return "already learning"
    _, xt, yt = LABELS.arrays("train")
    _, xc, yc = LABELS.arrays("check")
    n_real, n_art = int((yt == 1).sum()), int((yt == 0).sum())
    if len(yt) < 8 or n_real < 3 or n_art < 3:
        return (f"need at least 8 training labels with 3 or more of each kind "
                f"(have {n_real} real, {n_art} artifact; marked misses count as real)")
    LABELS.since_learn = 0
    thr = STATE["threshold"]

    def run():
        try:
            MODELS.finetune((xt, yt), (xc, yc), thr, steps=steps, lr=ARGS.lr, force=force)
        except Exception as e:
            print("fine-tune error:", e)
    threading.Thread(target=run, daemon=True).start()
    return None


ARGS = None


def main():
    global MODELS, LABELS, ARGS
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", help="training run folder with model.pt and model_card.json, e.g. runs/run1")
    ap.add_argument("--onnx", help="ONNX classifier, if you have no model.pt (scoring only, no learning)")
    ap.add_argument("--front-end", default="v3", choices=("v3", "v4"), help="default front end (switchable in the UI)")
    ap.add_argument("--camera", default="B 50mm f/1.4, 5.86um", help="camera for the simulated replay set")
    ap.add_argument("--store", default="studio_data", help="where labels, cut-outs and model versions are kept")
    ap.add_argument("--guard", help="validation .npz that must not get worse (default: data_cache/val_*seed1001*.npz)")
    ap.add_argument("--anchor", help="replay .npz mixed into fine-tuning (default: made once with data.make_fixed_set)")
    ap.add_argument("--no-anchor", action="store_true", help="no simulated replay, weight anchoring only")
    ap.add_argument("--steps", type=int, default=200, help="fine-tuning steps per 'Learn'")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--threshold", type=float, default=0.3, help="starting classifier threshold")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()
    ARGS = args
    if args.front_end == "v4" and frontend_v4 is None:
        raise SystemExit("--front-end v4 needs frontend_v4.py next to this file")
    os.makedirs(args.store, exist_ok=True)
    STATE["threshold"] = args.threshold
    MODELS = Models(args.run, args.onnx, args.store, args.guard, args.anchor, not args.no_anchor, args.camera)
    LABELS = Labels(args.store)
    print(f"model: {MODELS.label()}  {MODELS.reason}")
    print(f"guard set: {MODELS.guard['path'] if MODELS.guard else 'none found'}")
    print(f"labels so far: {LABELS.counts()}")
    print(f"open http://{args.host}:{args.port}")
    make_app(args).run(host=args.host, port=args.port, threaded=True, debug=False)


if __name__ == "__main__":
    main()
