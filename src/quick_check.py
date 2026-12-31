"""
Does this copy of Terranova work on this computer?  Needs no images.

    python src/quick_check.py

Imports the main scripts, loads model/ and scores two made-up cut-outs.  It checks the installation, not the accuracy.
"""
import importlib
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.join(HERE, "..", "model")
MODULES = ("terranova_reality_checks", "terranova_tracking", "terranova_real", "frontend_v4", "frontend_v5", "data", "model",
           "train", "ensemble", "real_bank", "real_eval", "addon")


def main():
    for m in MODULES:
        importlib.import_module(m)
    print(f"imported {len(MODULES)} scripts")

    import numpy as np
    import onnxruntime as ort
    import addon
    rng = np.random.default_rng(0)
    prev = rng.normal(0, 0.7, (2, 64, 64))
    cur = rng.normal(0, 0.7, (2, 64, 64))
    cur[0, 31:33, 17:47] += 6                                   # a 30 px streak in the first cut-out only
    x = np.stack([prev, cur, cur - prev], 1).astype(np.float32)
    s = ort.InferenceSession(os.path.join(MODEL, "terranova_classifier.onnx"), providers=["CPUExecutionProvider"])
    p = s.run(None, {s.get_inputs()[0].name: x})[0]
    assert p.shape == (2, 2) and np.isfinite(p).all(), "the network gave no valid scores"
    print(f"network score: {p[0, 1]:.2f} with a bright streak, {p[1, 1]:.2f} with noise only")

    with open(os.path.join(MODEL, "addon.json")) as fh:
        a = json.load(fh)
    z = (addon.logit(p[:, 1]) - a["q88"]) / (a["q88"] - a["q50"])
    assert np.isfinite(addon.combine(a, z, np.array([30.0, 30.0]), np.array([20.0, 20.0]))).all(), "the add-on gave no valid scores"
    print("add-on loaded")

    r = subprocess.run([sys.executable, os.path.join(HERE, "real_eval.py"), "--help"], capture_output=True, text=True)
    assert r.returncode == 0, "real_eval.py does not start:\n" + r.stderr[-800:]
    print("OK")


if __name__ == "__main__":
    main()
