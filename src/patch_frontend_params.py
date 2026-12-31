import shutil
import sys

SRC = "frontend_v4.py"

MACHINERY = '''
# ---------------------------------------------------------------------- run-time settings
# TERRANOVA_V4_<NAME>=value changes a setting for one run without editing this file.  K_LINE and K_GROW
# win over the values the pipeline passes in; child processes inherit the variables.
_DEFAULTS = dict(K_LINE=4.75, K_GROW=3.5, POINT_LEN=POINT_LEN, MASK_GROW=MASK_GROW, MIN_COVER=MIN_COVER)
ENV_PREFIX = "TERRANOVA_V4_"


def _env(name):
    raw = os.environ.get(ENV_PREFIX + name)
    return None if raw in (None, "") else type(_DEFAULTS[name])(raw)


def param(name):
    v = _env(name)
    return _DEFAULTS[name] if v is None else v


def param_or(name, passed):
    v = _env(name)
    return passed if v is None else v


def version_tag():
    # "line4" with the default settings; otherwise the tag lists the overrides (names cached sets)
    o = {k: _env(k) for k in _DEFAULTS if _env(k) is not None and _env(k) != _DEFAULTS[k]}
    return VERSION + "".join(f"-{k.lower()}{v:g}" for k, v in sorted(o.items()))
'''

EDITS = [
    ("_V3 = rc.line_candidates\n",
     "_V3 = rc.line_candidates\n" + MACHINERY),
    ("    lab, n = nd.label(used)\n    point = np.zeros(n + 1, bool)\n",
     '    point_len, grow = param("POINT_LEN"), param("MASK_GROW")\n'
     "    lab, n = nd.label(used)\n    point = np.zeros(n + 1, bool)\n"),
    ('        if cd["length"] < POINT_LEN:\n',
     '        if cd["length"] < point_len:\n'),
    ("    if MASK_GROW and pm.any():\n        pm = nd.binary_dilation(pm, iterations=MASK_GROW)\n",
     "    if grow and pm.any():\n        pm = nd.binary_dilation(pm, iterations=grow)\n"),
    ("n_ang=rc.LINE_ANGLES, min_cover=MIN_COVER):\n",
     "n_ang=rc.LINE_ANGLES, min_cover=None):\n"),
    ("    S = np.full(z.shape, -np.inf, np.float32)\n",
     '    if min_cover is None:\n        min_cover = param("MIN_COVER")\n'
     "    S = np.full(z.shape, -np.inf, np.float32)\n"),
    ("    cands, used = rc.box_candidates(diff, sigma, k_sigma, min_pix, snr_min, want_mask=True)\n"
     "    pmask, used_long = point_mask(",
     '    k_line, k_grow = param_or("K_LINE", k_line), param_or("K_GROW", k_grow)\n'
     "    cands, used = rc.box_candidates(diff, sigma, k_sigma, min_pix, snr_min, want_mask=True)\n"
     "    pmask, used_long = point_mask("),
    ("        rc.DETECTOR_VERSION = VERSION\n",
     "        rc.DETECTOR_VERSION = version_tag()\n"),
]


def main():
    try:
        text = open(SRC).read()
    except FileNotFoundError:
        sys.exit(f"{SRC} not found: run this from the terranova_model folder")
    if "_DEFAULTS" in text:
        sys.exit("frontend_v4.py already has the run-time settings; nothing changed")
    bad = [i + 1 for i, (old, _) in enumerate(EDITS) if text.count(old) != 1]
    if bad:
        sys.exit(f"edit(s) {bad} of {len(EDITS)} do not match your frontend_v4.py exactly once; nothing changed.")
    shutil.copy(SRC, SRC + ".before_params")
    for old, new in EDITS:
        text = text.replace(old, new)
    open(SRC, "w").write(text)
    print(f"patched {SRC} ({len(EDITS)} edits); original saved as {SRC}.before_params")


main()
