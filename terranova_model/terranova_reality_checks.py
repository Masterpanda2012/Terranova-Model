"""
Terranova reality checks: radiometry, detection range, streak geometry,
encounter rate, warning time, and the onboard edge-AI budget.
Rerun with your own parameters.

    python terranova_reality_checks.py                 # all tables (about 2 minutes)
    python terranova_reality_checks.py --n1 3e-7       # different debris density
    python terranova_reality_checks.py --edge-only     # sections 8-10 only: detector, processor, downlink
    python terranova_reality_checks.py --bench         # time the reference onboard pipeline on THIS computer
    python terranova_reality_checks.py --bench --detector box                  # v2 box-only front end
    python terranova_reality_checks.py --make-tiny-cnn tiny_cnn.onnx           # needs: pip install onnx
    python terranova_reality_checks.py --bench --onnx tiny_cnn.onnx            # needs: pip install onnxruntime
    python terranova_reality_checks.py --bench --onnx yolo26n.onnx             # YOLO exported with Ultralytics

Run --bench on the edge board itself (Jetson, Raspberry Pi CM5, ...) and copy
the measured numbers into PROCESSORS below.  Every number marked ASSUMPTION is
a guess to be replaced by a measured or vendor value.
Units: km, s, m (optics), electrons (e-), W, bytes.

The front-end stages (calibrate, register, box candidates, line candidates) are module-level
functions shared by OnboardPipeline here and by FrontEnd in terranova_tracking.py, so the
pipeline that is timed, the pipeline that is measured for recall and false alarms, and the
pipeline that makes training cut-outs are the same code.
"""
import argparse
import os
import platform
import struct
import time

import numpy as np

# ---------------------------------------------------------------- constants
M_SUN = -26.74              # apparent V magnitude of the Sun at 1 AU
ZP_E = 1.5e10               # ASSUMPTION: e-/s per m^2 of aperture for a V=0
                            # sun-like source, unfiltered silicon, QE folded in
SKY_MAG_ARCSEC2 = 22.0      # ASSUMPTION: dark-sky background in LEO, V mag/arcsec^2
V_ORB = 7.6                 # km/s, circular speed at ~525 km
ORBIT_S = 5700.0            # s, orbital period at ~525 km
SECONDS_PER_DAY = 86400.0


# ---------------------------------------------------------------- cameras
CAMERAS = {
    # name: focal length m, f-number, pixel m, nx, ny, read noise e-, dark e-/s
    "A 25mm f/1.4, 5.86um": dict(f=0.025, N=1.4, pix=5.86e-6, nx=1920, ny=1200, rn=6.0, dark=5.0),
    "B 50mm f/1.4, 5.86um": dict(f=0.050, N=1.4, pix=5.86e-6, nx=1920, ny=1200, rn=6.0, dark=5.0),
    "C 50mm f/1.4, low-noise": dict(f=0.050, N=1.4, pix=5.86e-6, nx=1920, ny=1200, rn=2.0, dark=5.0),
    "D 100mm f/2, 5.86um": dict(f=0.100, N=2.0, pix=5.86e-6, nx=1920, ny=1200, rn=6.0, dark=5.0),
}
THROUGHPUT = 0.8            # ASSUMPTION: optics transmission
T_EXP = 0.10                # s, exposure per frame (10 fps, continuous)
SNR_THRESHOLD = 7.0         # single-frame detection threshold
ALGO_LOSS = 1.5             # ASSUMPTION: practical detector vs ideal matched filter


def camera_derived(c):
    D = c["f"] / c["N"]                         # aperture diameter, m
    area = np.pi * (D / 2) ** 2                 # m^2
    ifov = c["pix"] / c["f"]                    # rad per pixel
    fov_x = c["nx"] * ifov                      # rad
    fov_y = c["ny"] * ifov
    pix_arcsec2 = (ifov * 206264.8) ** 2
    sky_e_per_s = ZP_E * 10 ** (-0.4 * (SKY_MAG_ARCSEC2 - 2.5 * np.log10(pix_arcsec2))) * area * THROUGHPUT
    return dict(D=D, area=area, ifov=ifov, fov_x=fov_x, fov_y=fov_y, sky=sky_e_per_s)


# ---------------------------------------------------------------- radiometry
def lambert_phase(alpha):
    """Diffuse (Lambertian) sphere phase function, alpha in rad."""
    return ((np.pi - alpha) * np.cos(alpha) + np.sin(alpha)) / np.pi


def apparent_mag(d_cm, r_km, alpha_deg, albedo=0.15):
    """V magnitude of a Lambertian sphere of diameter d at range r, Sun at 1 AU."""
    radius_m = d_cm / 200.0
    r_m = np.asarray(r_km) * 1e3
    a = np.radians(alpha_deg)
    flux_ratio = (2.0 / 3.0) * albedo * (radius_m / r_m) ** 2 * lambert_phase(a)
    return M_SUN - 2.5 * np.log10(flux_ratio)


def electrons_per_s(mag, cam):
    return ZP_E * 10 ** (-0.4 * mag) * cam["area"] * THROUGHPUT


def frame_snr(signal_rate, omega, t_in, c, cam):
    """SNR of one frame for a source giving signal_rate e-/s, moving at omega rad/s,
    present in the field for t_in s of the exposure.  Streak-matched sum over a
    3-pixel-wide band; noise from source, sky, dark current and read noise."""
    S = signal_rate * t_in
    L = omega * t_in / cam["ifov"]               # streak length, pixels
    npix = 3.0 * (L + 2.0)
    var = S + npix * (c["rn"] ** 2 + (cam["sky"] + c["dark"]) * T_EXP)
    return S / np.sqrt(var), L


def max_range(d_cm, v_perp, c, cam, alpha_deg=60.0, albedo=0.15):
    """Largest range (km) at which a crossing object is detected in one frame."""
    lo, hi = 0.01, 5000.0
    for _ in range(80):
        r = np.sqrt(lo * hi)
        omega = v_perp / r
        t_cross = min(cam["fov_x"], cam["fov_y"]) / omega    # time to cross the short axis
        t_in = min(T_EXP, t_cross)
        snr, _ = frame_snr(electrons_per_s(apparent_mag(d_cm, r, alpha_deg, albedo), cam), omega, t_in, c, cam)
        if snr / ALGO_LOSS >= SNR_THRESHOLD:
            lo = r
        else:
            hi = r
    return lo


def max_range_point(d_cm, c, cam, n_stack=1, alpha_deg=60.0, albedo=0.15):
    """Range (km) at which a near-stationary (head-on, constant-bearing) object
    reaches threshold, stacking n_stack frames."""
    lo, hi = 0.01, 1e5
    for _ in range(80):
        r = np.sqrt(lo * hi)
        S = electrons_per_s(apparent_mag(d_cm, r, alpha_deg, albedo), cam) * T_EXP * n_stack
        var = S + 9.0 * n_stack * (c["rn"] ** 2 + (cam["sky"] + c["dark"]) * T_EXP)
        if S / np.sqrt(var) / ALGO_LOSS >= SNR_THRESHOLD:
            lo = r
        else:
            hi = r
    return lo


# ---------------------------------------------------------------- encounter Monte Carlo
SIZE_BINS = [(1.0, 2.0, 15.0), (2.0, 5.0, 60.0), (5.0, 10.0, 200.0)]  # cm lo, cm hi, sampling radius km
SIZE_SLOPE = 1.36           # N(>d) ~ d^-1.36 from ESA's space environment statistics, MASTER model baseline
                            # of Feb 2026: 68,450 objects >10 cm and 1.5 M of 1-10 cm (1.57 M >1 cm).
                            # The older MASTER-8 baseline (Aug 2024: 54,000 and 1.2 M) gives 1.35.

POINTINGS = {
    # boresight and Sun unit vectors in the local frame (x along-track, y cross-track, z up)
    "dawn-dusk, anti-Sun, 25 deg up": dict(bore=(0.0, np.cos(np.radians(25)), np.sin(np.radians(25))),
                                           sun=(0.0, -1.0, 0.0), duty=0.85),
    "mid-morning SSO, zenith": dict(bore=(0.0, 0.0, 1.0),
                                    sun=(-0.5, -0.3, 0.81), duty=0.40),
}


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def sample_crossing_angle(rng, n):
    """Crossing angle psi, flux-weighted: p ~ sin(psi) * sin(psi/2).  ASSUMPTION."""
    out = np.empty(0)
    while out.size < n:
        psi = rng.uniform(0, np.pi, 4 * n)
        keep = rng.uniform(0, 1, psi.size) < np.sin(psi) * np.sin(psi / 2) / 0.7699
        out = np.concatenate([out, psi[keep]])
    return out[:n]


def encounter_mc(c, pointing, n1, n_samples=40000, seed=1, algo_loss=ALGO_LOSS, min_streak=0.0, min_dwell=0.0):
    """Expected detections per day.  algo_loss and min_streak describe the onboard
    detector: its SNR loss against an ideal streak filter, and the shortest streak
    (pixels) it can find.  min_dwell (s) is how long the object must be detectable
    before it counts: a tracker that confirms after n frames needs n x T_EXP."""
    cam = camera_derived(c)
    rng = np.random.default_rng(seed)
    bore = unit(pointing["bore"])
    sun = unit(pointing["sun"])
    # camera frame: e1 along the long axis, e2 along the short axis
    tmp = np.array([1.0, 0.0, 0.0]) if abs(bore[0]) < 0.9 else np.array([0.0, 0.0, 1.0])
    e1 = unit(np.cross(bore, tmp))
    e2 = np.cross(bore, e1)
    mean_v_spatial = 4.0 / 3.0 * V_ORB      # spatially averaged |v_rel|, km/s
    results = []
    for d_lo, d_hi, R in SIZE_BINS:
        n_bin = n1 * (d_lo ** -SIZE_SLOPE - d_hi ** -SIZE_SLOPE)          # /km^3
        flyby_rate = n_bin * np.pi * R ** 2 * mean_v_spatial * SECONDS_PER_DAY  # per day, b < R
        u = rng.uniform(0, 1, n_samples)
        d = (d_lo ** -SIZE_SLOPE - u * (d_lo ** -SIZE_SLOPE - d_hi ** -SIZE_SLOPE)) ** (-1 / SIZE_SLOPE)
        psi = sample_crossing_angle(rng, n_samples)
        side = rng.choice([-1.0, 1.0], n_samples)
        v = np.stack([V_ORB * (np.cos(psi) - 1), side * V_ORB * np.sin(psi), rng.normal(0, 0.1, n_samples)], 1)
        vmag = np.linalg.norm(v, axis=1)
        vhat = v / vmag[:, None]
        # impact parameter vector, uniform over the disk of radius R perpendicular to v
        a1 = np.cross(vhat, np.array([0.0, 0.0, 1.0]))
        a1 /= np.linalg.norm(a1, axis=1)[:, None]
        a2 = np.cross(vhat, a1)
        phi = rng.uniform(0, 2 * np.pi, n_samples)
        b = R * np.sqrt(rng.uniform(0, 1, n_samples))
        bvec = b[:, None] * (np.cos(phi)[:, None] * a1 + np.sin(phi)[:, None] * a2)
        detected = np.zeros(n_samples, bool)
        warn = np.full(n_samples, np.nan)
        t_half = 3.0 * R / vmag
        n_steps = 400
        dt = 2 * t_half / (n_steps - 1)              # s per step, per object
        tsum = np.zeros(n_samples)                   # time spent detectable so far
        for k in range(n_steps):
            t = -t_half + (2 * t_half) * k / (n_steps - 1)
            p = bvec + v * t[:, None]
            r = np.linalg.norm(p, axis=1)
            uhat = p / r[:, None]
            cb = uhat @ bore
            in_fov = (cb > 0) & (np.abs(np.arctan2(uhat @ e1, cb)) < cam["fov_x"] / 2) & \
                     (np.abs(np.arctan2(uhat @ e2, cb)) < cam["fov_y"] / 2)
            if not in_fov.any():
                continue
            omega = np.linalg.norm(np.cross(v, p), axis=1) / r ** 2
            t_cross = min(cam["fov_x"], cam["fov_y"]) / np.maximum(omega, 1e-9)
            t_in = np.minimum(T_EXP, t_cross)
            # phase angle at the object: between the Sun direction and the direction back to the camera
            alpha = np.degrees(np.arccos(np.clip(-(uhat @ sun), -1, 1)))
            mag = apparent_mag(d, r, alpha)
            snr, L = frame_snr(electrons_per_s(mag, cam), omega, t_in, c, cam)
            ok = in_fov & (snr / algo_loss >= SNR_THRESHOLD) & (L >= min_streak)
            tsum[ok] += dt[ok]
            hit = ok & (tsum >= min_dwell) & ~detected
            warn[hit] = -t[hit]                      # seconds before closest approach (negative = after)
            detected |= hit
        p_det = detected.mean()
        results.append(dict(bin=f"{d_lo:g}-{d_hi:g} cm", n_bin=n_bin, flyby_rate=flyby_rate,
                            p_det=p_det, per_day=flyby_rate * p_det * pointing["duty"],
                            warn_median=np.nanmedian(warn[detected]) if detected.any() else np.nan,
                            b_median=np.median(b[detected]) if detected.any() else np.nan))
    return results


# ---------------------------------------------------------------- edge AI: workload
FPS_TARGET = 1.0 / T_EXP    # frames/s the camera produces
CANDIDATES_PER_FRAME = 64   # classical candidates sent to the classifier each frame: terranova_tracking.py
                            # --false-alarm 150000 measured a mean of 64.1 with the v3 front end (its
                            # max_cands=64 cap; box candidates are always kept) on synthetic camera-B frames.
                            # 150 per frame at 100 cosmic rays/frame (SAA).  Real frames will differ.
YOLO26N_GOP = 5.5           # GFLOPs of Ultralytics YOLO26n at 640 px (Ultralytics YOLO26 model card)


def tiny_cnn_gop(size=64, chans=(3, 16, 32, 64)):
    """Operations (2 per multiply-accumulate) of the reference cut-out classifier built by
    --make-tiny-cnn: three 3x3 stride-2 convolutions, global average pool, 2-class output."""
    ops, s = 0, size
    for cin, cout in zip(chans[:-1], chans[1:]):
        s //= 2
        ops += 2 * s * s * cout * cin * 9
    return (ops + 2 * chans[-1] * 2) / 1e9


def n_tiles(tile, nx=1920, ny=1200, overlap=64):
    step = tile - overlap
    return int(np.ceil((nx - overlap) / step)) * int(np.ceil((ny - overlap) / step))


DETECTORS = {
    # cl_ops_px: classical operations per pixel per frame (calibration, background, star
    #            removal, line search) -- ASSUMPTION, about 150 for the reference pipeline
    # nn_gop:    neural-network GOP per frame
    # loss:      SNR loss against an ideal streak filter at <= ~1 false alert per orbit.  Classical and
    #            hybrid are MEASURED with terranova_tracking.py --detector line (--recall 600,
    #            --false-alarm 150000, --false-alarm 10000 --cosmic 100, run1 classifier, synthetic
    #            camera-B frames): loss = SNR at 50% track recall / 7.
    #            YOLO26n is still an ASSUMPTION.
    # front_end: candidate stage the measurement used: v3 = box + line filters, the front end the run1
    #            classifier was trained on and that would fly (recall_v3.json, fa_v3.json, fa_saa.json).
    # min_streak: shortest streak found, pixels
    # min_frames: frames the object must be detectable before an alert (track confirmation)
    "Classical only": dict(cl_ops_px=150, nn_gop=0.0, loss=1.12, min_streak=0.0, min_frames=4,
                           front_end="line (v3)",
                           why="measured: 4-frame track confirmation, 14 false tracks in 150,000 frames "
                               "(4.5 per orbit, <= 7.1 at 95%); 669 per orbit at 100 cosmic rays/frame (SAA)"),
    "Hybrid: classical + tiny CNN": dict(cl_ops_px=150, nn_gop=CANDIDATES_PER_FRAME * tiny_cnn_gop(),
                                         loss=1.22, min_streak=0.0, min_frames=3, front_end="line (v3)",
                                         why="measured: CNN p >= 0.3 + 3-frame track confirmation, "
                                             "0 false tracks in 150,000 frames (<= 0.97 per orbit, 95%) "
                                             "and 0 in 10,000 frames at 100 cosmic rays/frame (SAA)"),
    "YOLO26n on full-frame tiles": dict(cl_ops_px=10, nn_gop=n_tiles(640) * YOLO26N_GOP,
                                        loss=2.5, min_streak=5.0, min_frames=1, front_end="none (ASSUMPTION)",
                                        why="8x-32x downsampling blurs thin streaks; >= 5 px streaks "
                                            "(Booz Allen on Apex Aries)"),
}

# ---------------------------------------------------------------- edge AI: processors
# nn_tops: effective INT8 TOPS on small models (peak x utilisation) -- ASSUMPTION
# cl_gops: effective throughput for the classical stages, GOPS -- ASSUMPTION
# p_min / p_max: payload power with the camera running, idle / fully loaded, W (camera 1 W) -- ASSUMPTION
# Replace all of these with --bench results measured on the board.
PROCESSORS = {
    "Jetson Orin Nano, 7 W mode": dict(nn_tops=2.0, cl_gops=40, p_min=4.5, p_max=8.0,
                                       src="33 dense TOPS at 25 W; ~10 at 7 W x 20% utilisation"),
    "Jetson Orin Nano, 15 W mode": dict(nn_tops=4.0, cl_gops=80, p_min=4.5, p_max=16.0,
                                        src="~20 dense TOPS at 15 W x 20% utilisation"),
    "Raspberry Pi CM5 + Hailo-8L": dict(nn_tops=0.9, cl_gops=8, p_min=3.0, p_max=6.0,
                                        src="13 TOPS, 1.5 W; ~30 fps on a YOLOv8 model reported on CM4"),
    "Ubotica CogniSAT-XE2 (Myriad X)": dict(nn_tops=0.3, cl_gops=20, p_min=2.0, p_max=3.5,
                                            src=">1 TOPS DNN (Intel); power UNVERIFIED"),
    "Zynq UltraScale+ ZU3 + DPU": dict(nn_tops=0.3, cl_gops=30, p_min=3.0, p_max=5.0,
                                       src="DPU B2304 at 300 MHz ~0.69 TOPS peak x 40%"),
}

HOSTS = {"3U, 2 W": 2.0, "6U, 5 W": 5.0}    # ASSUMPTION: orbit-average power the host gives the payload
GEOM_DUTY = 0.85                             # dawn-dusk orbit, fraction of time the sky is observable

# ---------------------------------------------------------------- edge AI: downlink
BITS_PER_PIXEL = 12
PACKET_BYTES = 48           # one alert packet (see Alert.pack below)
THUMB_BYTES = 4096          # ASSUMPTION: 64 x 64 x 16-bit cut-out, compressed about 2:1
FALSE_ALERTS_PER_ORBIT = 0.97   # MEASURED upper bound (95%): 0 false tracks in 150,000 debris-free frames
                                # (3.1 orbits), hybrid at p >= 0.3, 3-frame confirmation, v3 front end
                                # (fa_v3.json; the v2 box front end gave the same, fa_150k.json).  Also 0 in
                                # 10,000 frames at 100 cosmic rays/frame (fa_saa.json, bound 14.5/orbit).
                                # Synthetic sky only: no other satellites, glints or stray light, so this
                                # is a floor.
HOUSEKEEPING_BYTES = 20e3   # ASSUMPTION: payload health telemetry per day
LINKS = {                   # ASSUMPTION: 4 ground-station passes of 8 min per day
    "UHF 9.6 kbit/s": 9600 / 8 * 4 * 480,
    "S-band 1 Mbit/s": 1e6 / 8 * 4 * 480,
}
CONTACTS_PER_DAY = 4        # ASSUMPTION: one ground station


def edge_budget(det, proc, nx=1920, ny=1200):
    cl_gop = det["cl_ops_px"] * nx * ny / 1e9                       # per frame
    u_cl = cl_gop * FPS_TARGET / proc["cl_gops"]
    u_nn = det["nn_gop"] * FPS_TARGET / (proc["nn_tops"] * 1e3)
    u = max(u_cl, u_nn)
    fps = FPS_TARGET * min(1.0, 1.0 / u) if u > 0 else FPS_TARGET
    power = proc["p_min"] + (proc["p_max"] - proc["p_min"]) * min(1.0, u)
    latency_ms = 1e3 * (cl_gop / proc["cl_gops"] + det["nn_gop"] / (proc["nn_tops"] * 1e3))
    return dict(u_cl=u_cl, u_nn=u_nn, fps=fps, power=power, latency_ms=latency_ms)


# ---------------------------------------------------------------- report: physics
def report_physics(args):
    print("=== 1. Apparent V magnitude (albedo 0.15) ===")
    ranges = [1, 2, 5, 10, 20, 50, 100]
    for alpha in (30, 60, 90, 120):
        print(f"phase {alpha:>3} deg  " + "  ".join(f"{r:>5} km" for r in ranges))
        for dcm in (1, 2, 5, 10):
            print(f"  {dcm:>2} cm          " + "  ".join(f"{apparent_mag(dcm, r, alpha):8.1f}" for r in ranges))
    print("albedo 0.10 / 0.20 shifts every value by +0.44 / -0.31 mag")

    print("\n=== 2. Cameras ===")
    for name, c in CAMERAS.items():
        cam = camera_derived(c)
        print(f"{name}: aperture {cam['D']*1000:.1f} mm, IFOV {cam['ifov']*1e6:.0f} urad "
              f"({cam['ifov']*206264.8:.1f} arcsec), FOV {np.degrees(cam['fov_x']):.1f} x "
              f"{np.degrees(cam['fov_y']):.1f} deg, sky {cam['sky']:.1f} e-/s/pixel")

    print("\n=== 3. Max single-frame detection range, crossing object (km), phase 60 deg ===")
    for name, c in CAMERAS.items():
        cam = camera_derived(c)
        print(name)
        for dcm in (1, 2, 5, 10):
            vals = [max_range(dcm, vp, c, cam) for vp in (0.5, 2.0, 7.0)]
            print(f"  {dcm:>2} cm  v_perp 0.5/2/7 km/s: " + " / ".join(f"{x:6.1f}" for x in vals))

    print("\n=== 4. Streak geometry, camera B ===")
    c = CAMERAS["B 50mm f/1.4, 5.86um"]
    cam = camera_derived(c)
    for r in (1, 5, 20, 100):
        for vp in (0.5, 2.0, 7.0):
            om = vp / r
            print(f"  r {r:>4} km v_perp {vp:>3} km/s: {np.degrees(om):8.2f} deg/s, "
                  f"streak {om*T_EXP/cam['ifov']:8.0f} px per 0.1 s, "
                  f"crosses short axis in {cam['fov_y']/om:7.2f} s")

    print("\n=== 5. Head-on (constant bearing) detection range and warning time, closing 10 km/s ===")
    for name in ("B 50mm f/1.4, 5.86um", "C 50mm f/1.4, low-noise"):
        c = CAMERAS[name]
        cam = camera_derived(c)
        print(name)
        for dcm in (1, 2, 5, 10):
            r1 = max_range_point(dcm, c, cam, 1)
            r10 = max_range_point(dcm, c, cam, 10)
            print(f"  {dcm:>2} cm: {r1:7.1f} km ({r1/10:5.1f} s) single frame; "
                  f"{r10:7.1f} km ({r10/10:5.1f} s) 10-frame stack")

    print("\n=== 6. Expected detections per camera per day ===")
    for dens in (args.n1 / 3, args.n1, args.n1 * 3):
        print(f"density of >1 cm objects: {dens:.1e} /km^3")
        for pname, pt in POINTINGS.items():
            for name in ("A 25mm f/1.4, 5.86um", "B 50mm f/1.4, 5.86um", "C 50mm f/1.4, low-noise"):
                res = encounter_mc(CAMERAS[name], pt, dens, n_samples=args.samples)
                row = "  ".join(f"{x['bin']}: {x['per_day']:6.2f}/day" for x in res)
                tot = sum(x["per_day"] for x in res)
                print(f"  [{pname}] {name}: {row}  | total {tot:6.2f}/day")
    res = encounter_mc(CAMERAS["B 50mm f/1.4, 5.86um"], POINTINGS["dawn-dusk, anti-Sun, 25 deg up"], args.n1,
                       n_samples=args.samples)
    print("\nDetail, camera B, dawn-dusk pointing, central density:")
    for x in res:
        print(f"  {x['bin']}: flybys within sampling radius {x['flyby_rate']:8.1f}/day, P(detect) {x['p_det']:.4f}, "
              f"median miss distance of detected {x['b_median']:.1f} km, "
              f"median time from detection to closest approach {x['warn_median']:.2f} s "
              f"(negative = detected after closest approach)")

    print("\n=== 6b. Pointing comparison, camera B, central density, 100% duty cycle ===")
    up = lambda deg: (0.0, np.cos(np.radians(deg)), np.sin(np.radians(deg)))
    cases = {
        "dawn-dusk, across-track away from Sun, 25 deg up": dict(bore=up(25), sun=(0, -1, 0), duty=1.0),
        "dawn-dusk, across-track away from Sun, 10 deg up": dict(bore=up(10), sun=(0, -1, 0), duty=1.0),
        "dawn-dusk, across-track away from Sun, 40 deg up": dict(bore=up(40), sun=(0, -1, 0), duty=1.0),
        "facing forward 25 deg up, Sun behind": dict(bore=(np.cos(np.radians(25)), 0, np.sin(np.radians(25))),
                                                    sun=(-1, 0, 0), duty=1.0),
        "zenith, Sun near the horizon": dict(bore=(0, 0, 1), sun=(-1, 0, 0.05), duty=1.0),
        "zenith, Sun 45 deg up": dict(bore=(0, 0, 1), sun=(-0.7, 0, 0.7), duty=1.0),
    }
    for label, pt in cases.items():
        res = encounter_mc(CAMERAS["B 50mm f/1.4, 5.86um"], pt, args.n1, n_samples=args.samples)
        print(f"  {label:<52} {sum(x['per_day'] for x in res):5.2f}/day")

    host_area_km2 = 0.1e-6       # 0.1 m^2 CubeSat cross-section
    yearly_hits = args.n1 * host_area_km2 * (4 / 3 * V_ORB) * SECONDS_PER_DAY * 365
    print(f"\n=== 7. Chance the host is hit by a >1 cm object: {yearly_hits:.1e} per year "
          f"(0.1 m^2, density {args.n1:.0e}/km^3)")
    print(f"Objects >1 cm passing within 1 km: {args.n1*np.pi*1*(4/3*V_ORB)*SECONDS_PER_DAY:.2f}/day; "
          f"within 100 m: {args.n1*np.pi*0.01*(4/3*V_ORB)*SECONDS_PER_DAY*365:.1f}/year")


# ---------------------------------------------------------------- report: edge AI
def report_edge(args):
    cname = args.camera
    c = CAMERAS[cname]
    nx, ny = c["nx"], c["ny"]
    pt = dict(POINTINGS["dawn-dusk, anti-Sun, 25 deg up"], duty=1.0)

    print(f"\n=== 8. Onboard detector choice: detections per day at 100% duty cycle ===")
    print(f"camera {cname}, dawn-dusk, across-track away from the Sun, 25 deg up, density {args.n1:.0e}/km^3")
    rate100, results = {}, {}
    for dname, det in DETECTORS.items():
        res = encounter_mc(c, pt, args.n1, n_samples=args.samples, algo_loss=det["loss"],
                           min_streak=det["min_streak"], min_dwell=det.get("min_frames", 1) * T_EXP)
        rate100[dname], results[dname] = sum(x["per_day"] for x in res), res
        bins = "  ".join(f"{x['bin']}: {x['per_day']:5.2f}" for x in res)
        print(f"  {dname:<30} loss {det['loss']:.2f}, min streak {det['min_streak']:>3.0f} px, "
              f"{det.get('min_frames', 1)} frame(s): "
              f"{rate100[dname]:5.2f}/day   ({bins})")
        print(f"  {'':<30} why: {det['why']}; front end: {det.get('front_end', '?')}")
    print(f"  NN work per frame: hybrid {DETECTORS['Hybrid: classical + tiny CNN']['nn_gop']:.3f} GOP "
          f"({CANDIDATES_PER_FRAME} cut-outs x {tiny_cnn_gop()*1e3:.1f} MOP); "
          f"YOLO26n {n_tiles(640, nx, ny)} tiles x {YOLO26N_GOP} = "
          f"{DETECTORS['YOLO26n on full-frame tiles']['nn_gop']:.0f} GOP")
    cl, hy = rate100["Classical only"], rate100["Hybrid: classical + tiny CNN"]
    print(f"  Reading this: the CNN changes detections by {100*(hy/cl-1):+.0f}% and confirms one frame sooner.  What it")
    print(f"  buys is false-alarm rejection on the v3 front end: classical-only gives 4.5 false alerts per orbit")
    print(f"  (669 in an SAA-level proton storm); the hybrid gave 0 in both tests (<= 0.97 per orbit, 95%).")

    print(f"\n=== 9. Edge processor budget at {FPS_TARGET:.0f} frames/s, {nx} x {ny} ===")
    print("  fps = frames/s the board sustains; P = payload power while observing;")
    print("  duty = observing fraction allowed by the host's orbit-average power (capped at "
          f"{GEOM_DUTY:.2f} by geometry); det/day scales by duty x fps/{FPS_TARGET:.0f}")
    hdr = "  ".join(f"{h:>18}" for h in HOSTS)
    print(f"  {'detector':<30} {'processor':<32} {'fps':>5} {'lat ms':>7} {'P (W)':>6}  {hdr}")
    best = {}
    for dname, det in DETECTORS.items():
        for pname, proc in PROCESSORS.items():
            e = edge_budget(det, proc, nx, ny)
            cells = []
            for hname, alloc in HOSTS.items():
                duty = min(GEOM_DUTY, alloc / e["power"])
                dets = rate100[dname] * duty * e["fps"] / FPS_TARGET
                kj = e["power"] * duty * SECONDS_PER_DAY / max(dets, 1e-9) / 1e3
                cells.append(f"{duty:4.2f} {dets:5.2f}/d {kj:5.0f}kJ")
                best.setdefault((hname, dname), []).append((dets, pname))
            print(f"  {dname:<30} {pname:<32} {e['fps']:5.1f} {e['latency_ms']:7.0f} {e['power']:6.1f}  "
                  + "  ".join(f"{x:>18}" for x in cells))
    print("  (each host cell: duty, detections per day, kJ of energy per detection)")
    print("  Most detections per host and detector, and every processor within 2% of it:")
    for (hname, dname), rows in best.items():
        top = max(d for d, _ in rows)
        names = ", ".join(p for d, p in rows if d >= 0.98 * top)
        print(f"    {hname:<8} {dname:<30} {top:5.2f}/day: {names}")

    print("\n=== 10. Why the AI has to be on board: downlink ===")
    frame_bytes = nx * ny * BITS_PER_PIXEL / 8
    raw_day = frame_bytes * FPS_TARGET * SECONDS_PER_DAY * GEOM_DUTY
    dets = rate100["Hybrid: classical + tiny CNN"] * GEOM_DUTY
    false_day = FALSE_ALERTS_PER_ORBIT * SECONDS_PER_DAY / ORBIT_S
    alerts = dets + false_day
    onboard_day = alerts * (PACKET_BYTES + THUMB_BYTES) + HOUSEKEEPING_BYTES
    print(f"  raw frames: {frame_bytes/1e6:.2f} MB each, {raw_day/1e12:.2f} TB per day of observing")
    print(f"  onboard alerts: {alerts:.1f} per day ({dets:.1f} real + up to {false_day:.1f} false, "
          f"95% bound on synthetic frames) -> {onboard_day/1e3:.0f} kB per day")
    for lname, cap in LINKS.items():
        print(f"  {lname:<16} {cap/1e6:7.1f} MB/day: raw needs {raw_day/cap:12,.0f}x the link; "
              f"alerts use {100*onboard_day/cap:5.1f}% of it")
    print(f"  reduction from onboard processing: {raw_day/onboard_day:.1e}x")
    gap_h = 24.0 / CONTACTS_PER_DAY
    print(f"  alert age at the ground with {CONTACTS_PER_DAY} contacts a day: about {gap_h/2:.0f} h on average, "
          f"up to {gap_h:.0f} h if passes are evenly spaced (longer if they cluster)")
    hres = results["Hybrid: classical + tiny CNN"]
    w = [x["warn_median"] for x in hres if np.isfinite(x["warn_median"])]
    if w:
        print(f"  time from detection to closest approach (median per size bin): "
              + ", ".join(f"{x['bin']} {x['warn_median']:+.1f} s" for x in hres if np.isfinite(x["warn_median"])))
        print(f"  -> the detected object has passed long before any alert reaches the ground, and onboard there")
        print(f"     are only seconds.  The value is a catalogue of the untracked small population (where, how")
        print(f"     many, how fast), fed to operators and trackers, not avoidance of the object just seen.")


# ---------------------------------------------------------------- bench: synthetic frames
def render_points(img, x, y, flux, sigma=0.8, r=2):
    """Add point sources with a Gaussian PSF."""
    ny, nx = img.shape
    xi, yi = np.round(x).astype(int), np.round(y).astype(int)
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            X, Y = xi + dx, yi + dy
            w = np.exp(-((X - x) ** 2 + (Y - y) ** 2) / (2 * sigma ** 2)) / (2 * np.pi * sigma ** 2)
            ok = (X >= 0) & (X < nx) & (Y >= 0) & (Y < ny)
            np.add.at(img, (Y[ok], X[ok]), flux[ok] * w[ok])


def synth_frames(c, rng, n_frames, obj, phase=60.0, full_well=30000.0):
    """Frames with drifting stars, sky, dark current, hot pixels, read noise, cosmic rays,
    and one debris streak in every frame after the first.  obj = (size cm, range km, crossing km/s)."""
    cam = camera_derived(c)
    nx, ny = c["nx"], c["ny"]
    drift = (2 * np.pi / ORBIT_S) * T_EXP / cam["ifov"]          # px/frame for a host holding a local-vertical attitude
    area_deg2 = np.degrees(cam["fov_x"]) * np.degrees(cam["fov_y"])
    pad = int(drift * n_frames) + 10
    n_st = rng.poisson(25.0 * area_deg2 * (nx + pad) / nx)       # ASSUMPTION: ~25 stars/deg^2 brighter than V=11
    sx, sy = rng.uniform(-pad, nx, n_st), rng.uniform(0, ny, n_st)
    smag = 11.0 + np.log10(rng.uniform(1e-4, 1, n_st)) / 0.45
    sflux = electrons_per_s(smag, cam) * T_EXP
    dark = np.full((ny, nx), c["dark"] * T_EXP, np.float32)
    dark[rng.random((ny, nx)) < 1e-4] *= 100.0                    # hot pixels
    d_cm, r_km, v_kms = obj
    omega = v_kms / r_km
    t_in = min(T_EXP, min(cam["fov_x"], cam["fov_y"]) / omega)
    rate = electrons_per_s(apparent_mag(d_cm, r_km, phase), cam)
    snr_exp, L = frame_snr(rate, omega, t_in, c, cam)
    S = rate * t_in
    frames, truth = [], []
    for k in range(n_frames):
        img = np.full((ny, nx), cam["sky"] * T_EXP, np.float64) + dark
        render_points(img, sx + drift * k, sy, sflux)
        tr = None
        if k > 0:
            ang, xc, yc = rng.uniform(0, np.pi), rng.uniform(300, nx - 300), rng.uniform(300, ny - 300)
            n = max(int(2 * L), 2)
            tt = np.linspace(-0.5, 0.5, n)
            px, py = xc + tt * L * np.cos(ang), yc + tt * L * np.sin(ang)
            render_points(img, px, py, np.full(n, S / n))
            tr = (xc, yc, ang, L)
        truth.append(tr)
        img = rng.poisson(img).astype(np.float32) + rng.normal(0, c["rn"], (ny, nx)).astype(np.float32)
        for _ in range(rng.poisson(2)):                            # cosmic-ray hits, quiet orbit
            x0, y0, a, ln = rng.uniform(0, nx), rng.uniform(0, ny), rng.uniform(0, np.pi), rng.uniform(1, 6)
            m = int(ln * 2) + 1
            xs = np.clip((x0 + np.linspace(0, ln, m) * np.cos(a)).astype(int), 0, nx - 1)
            ys = np.clip((y0 + np.linspace(0, ln, m) * np.sin(a)).astype(int), 0, ny - 1)
            img[ys, xs] += rng.uniform(500, 3000)
        frames.append(np.clip(img, 0, full_well))
    return frames, truth, dict(drift=drift, dark=dark, S=S, L=L, snr=snr_exp, mag=apparent_mag(d_cm, r_km, phase))


# ---------------------------------------------------------------- bench: reference onboard pipeline
class Alert:
    """One alert packet, 48 bytes little-endian."""
    # time s (f64); x, y px; length px; angle rad; rate px/s; magnitude; SNR (7 x f32);
    # size band (u8); quality flags (u16); confidence 0-255 (u8); sequence (u16); 6 spare bytes
    FMT = "<d7fBHBH6x"

    @staticmethod
    def pack(t, x, y, length, angle, rate, mag, snr, size_band, flags, conf, seq):
        return struct.pack(Alert.FMT, t, x, y, length, angle, rate, mag, snr, size_band,
                           flags, int(255 * conf), seq)


assert struct.calcsize(Alert.FMT) == PACKET_BYTES


# ---------------------------------------------------------------- front-end stages (shared)
DETECTOR_VERSION = "line3"      # candidate generator version; change it whenever the detector OUTPUT changes
                                # (the Nov 2026 refactor gives identical candidates, so it stays line3)
LINE_LENGTHS = (4, 8, 16, 32)    # matched-filter lengths in 2 x 2-binned pixels (8-64 native), each double the last
LINE_ANGLES = 40                 # directions over 180 deg (4.5 deg steps)


def calibrate_frame(raw, dark, block=40, inv_flat=None):
    """Dark subtraction, optional flat field, and a block-median background removed."""
    cur = raw - dark
    if inv_flat is not None:
        cur = cur * inv_flat
    B, (ny, nx) = block, cur.shape
    nyb, nxb = ny // B, nx // B
    sub = cur[:nyb * B:2, :nxb * B:2].reshape(nyb, B // 2, nxb, B // 2)
    bg = np.median(sub.transpose(0, 2, 1, 3).reshape(nyb, nxb, -1), axis=2)
    bg = np.pad(np.repeat(np.repeat(bg, B, 0), B, 1), ((0, ny - nyb * B), (0, nx - nxb * B)), mode="edge")
    return (cur - bg).astype(np.float32)


def register_shift(img, drift):
    """img shifted by +drift px in x, linear interpolation, edge pixels repeated: the same result as
    scipy.ndimage.shift(img, (0, drift), order=1, mode='nearest', prefilter=False), about 3x faster."""
    i = int(np.floor(drift))
    f = np.float32(drift - i)
    nx = img.shape[1]
    cols = np.arange(nx)
    a = np.clip(cols - i, 0, nx - 1)
    b = np.clip(cols - i - 1, 0, nx - 1)
    return (1 - f) * img[:, a] + f * img[:, b]


def noise_sigma(diff, step=7):
    s = diff[::step, ::step]
    return 1.4826 * np.median(np.abs(s - np.median(s)))


def _moments(xs, ys, w):
    w = w / w.sum()
    mx, my = (w * xs).sum(), (w * ys).sum()
    vxx, vyy = (w * (xs - mx) ** 2).sum(), (w * (ys - my) ** 2).sum()
    vxy = (w * (xs - mx) * (ys - my)).sum()
    lam = 0.5 * (vxx + vyy) + np.sqrt(0.25 * (vxx - vyy) ** 2 + vxy ** 2)
    return mx, my, lam, 0.5 * np.arctan2(2 * vxy, vxx - vyy)


def box_candidates(diff, sigma, k_sigma=2.5, min_pix=6, snr_min=6.0, max_cands=None, want_mask=False):
    """v1/v2 candidate generator: 3 x 3 box filter, threshold, connected blobs; flux, SNR, centroid,
    length and angle (second moments) for every blob in one pass with np.bincount.
    max_cands=None keeps every blob (as v3 and training do); a number keeps the brightest."""
    from scipy import ndimage as nd
    mask = nd.uniform_filter(diff, size=3) > k_sigma * sigma / 3.0
    lab, n = nd.label(mask)
    empty = ([], np.zeros(lab.shape, bool)) if want_mask else []
    if n == 0:
        return empty
    ys, xs = np.nonzero(lab)
    lb = lab[ys, xs]
    cnt = np.bincount(lb, minlength=n + 1).astype(np.float64)
    flux = np.bincount(lb, weights=diff[ys, xs].astype(np.float64), minlength=n + 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        snr = flux / (sigma * np.sqrt(cnt))
    good = (cnt >= min_pix) & (snr >= snr_min)
    good[0] = False
    ids = np.nonzero(good)[0]
    if ids.size == 0:
        return empty
    if max_cands is not None and ids.size > max_cands:
        ids = np.sort(ids[np.argsort(-snr[ids])[:max_cands]])
    xs, ys = xs.astype(np.float64), ys.astype(np.float64)
    m = cnt[ids]
    mx = np.bincount(lb, xs, n + 1)[ids] / m
    my = np.bincount(lb, ys, n + 1)[ids] / m
    vxx = np.bincount(lb, xs * xs, n + 1)[ids] / m - mx ** 2
    vyy = np.bincount(lb, ys * ys, n + 1)[ids] / m - my ** 2
    vxy = np.bincount(lb, xs * ys, n + 1)[ids] / m - mx * my
    lam = 0.5 * (vxx + vyy) + np.sqrt(0.25 * (vxx - vyy) ** 2 + vxy ** 2)
    length = np.sqrt(12 * np.maximum(lam, 0))
    angle = 0.5 * np.arctan2(2 * vxy, vxx - vyy)
    cands = [dict(x=float(mx[j]), y=float(my[j]), snr=float(snr[ids[j]]), flux=float(flux[ids[j]]),
                  length=float(length[j]), angle=float(angle[j]), npix=int(m[j]), stage="box")
             for j in range(ids.size)]
    if want_mask:
        keep = np.zeros(n + 1, bool)
        keep[ids] = True
        return cands, keep[lab]
    return cands


def _shift_add(dst, src, dy, dx):
    """dst[y, x] += src[y + dy, x + dx], zero outside the frame."""
    ny, nx = src.shape
    if abs(dy) >= ny or abs(dx) >= nx:
        return
    dst[max(-dy, 0):ny - max(dy, 0), max(-dx, 0):nx - max(dx, 0)] += \
        src[max(dy, 0):ny - max(-dy, 0), max(dx, 0):nx - max(-dx, 0)]


def line_filter_max(img, lengths=LINE_LENGTHS, n_ang=LINE_ANGLES):
    """Matched filters for straight streaks: the sum of img along a line of each length and
    direction, divided by that filter's own robust noise. Returns (S, K): the best significance
    at every pixel and the filter that gave it (K = direction * len(lengths) + length index).
    A streak of L pixels scores best on the filter closest to L, so a faint long streak that is
    invisible pixel by pixel adds up along its length. Lengths double, so each response is two
    shifted copies of the previous one: lengths[0] + 2 * (len(lengths) - 1) image additions
    per direction.  About 0.5 s per frame in single-threaded numpy; on flight hardware this
    stage belongs on the GPU or FPGA (it is only shifts, adds and comparisons)."""
    S = np.full(img.shape, -np.inf, np.float32)
    K = np.zeros(img.shape, np.int16)
    L0 = lengths[0]
    for ia in range(n_ang):
        th = np.pi * ia / n_ang
        ux, uy = np.cos(th), np.sin(th)
        r = np.zeros_like(img)
        for i in range(L0):
            t = i - (L0 - 1) / 2.0
            _shift_add(r, img, int(round(t * uy)), int(round(t * ux)))
        for il, L in enumerate(lengths):
            if il:
                h = L / 4.0                       # two copies of the previous length, L/2 apart
                nxt = np.zeros_like(r)
                _shift_add(nxt, r, int(round(-h * uy)), int(round(-h * ux)))
                _shift_add(nxt, r, int(round(h * uy)), int(round(h * ux)))
                r = nxt
            v = r[::3, ::3]
            mad = 1.4826 * np.median(np.abs(v - np.median(v)))
            z = r / max(mad, 1e-9)
            better = z > S
            S[better] = z[better]
            K[better] = ia * len(lengths) + il
    return S, K


def line_candidates(diff, sigma, k_sigma=2.5, min_pix=6, snr_min=6.0, k_line=4.75, k_grow=3.5, max_cands=64):
    """v3 candidate generator = the v2 box filter (short and bright objects) PLUS oriented line
    filters for faint long streaks that are invisible pixel by pixel.
    Line stage: bin the difference image 2 x 2, convert to significance and clip it to +-3 so a
    bright star residual or cosmic ray cannot dominate a line sum, then run LINE_LENGTHS x
    LINE_ANGLES matched filters. Pixels above k_grow form blobs; a blob becomes a candidate if
    its peak reaches k_line and it does not overlap a box candidate. Candidate snr is the peak
    line significance; length and angle come from the blob shape with the filter length removed.
    All box candidates are kept; line candidates fill up to max_cands in total."""
    from scipy import ndimage as nd
    cands, used = box_candidates(diff, sigma, k_sigma, min_pix, snr_min, want_mask=True)
    ny, nx = diff.shape
    ny2, nx2 = ny // 2, nx // 2
    b = diff[:2 * ny2, :2 * nx2].reshape(ny2, 2, nx2, 2).sum(axis=(1, 3))
    v = b[::3, ::3]
    z = np.clip((b - np.median(v)) / max(1.4826 * np.median(np.abs(v - np.median(v))), 1e-9), -3.0, 3.0)
    S, K = line_filter_max(z.astype(np.float32))
    lab, n = nd.label(S > k_grow)
    if n == 0:
        return cands
    idx = np.arange(1, n + 1)
    peak = np.asarray(nd.maximum(S, lab, idx))
    sizes = np.bincount(lab.ravel(), minlength=n + 1)[1:]
    used2 = used[:2 * ny2, :2 * nx2].reshape(ny2, 2, nx2, 2).any(axis=(1, 3))
    clash = np.bincount(lab[used2], minlength=n + 1)[1:] > 0
    keep = np.nonzero((peak >= k_line) & (sizes >= 3) & ~clash)[0]
    keep = keep[np.argsort(-peak[keep])][:max(max_cands - len(cands), 0)]
    boxes = nd.find_objects(lab)
    nl = len(LINE_LENGTHS)
    for k in keep:
        sl = boxes[k]
        ys, xs = np.nonzero(lab[sl] == k + 1)
        ys, xs = ys + sl[0].start, xs + sl[1].start
        mx, my, lam, ang = _moments(xs.astype(float), ys.astype(float), S[ys, xs] - k_grow + 1e-3)
        j = int(np.argmax(S[ys, xs]))
        lk = 2.0 * LINE_LENGTHS[K[ys[j], xs[j]] % nl]          # filter length, native pixels
        cands.append(dict(x=float(2 * mx + 0.5), y=float(2 * my + 0.5), snr=float(peak[k]),
                          flux=float(b[ys, xs].sum()),
                          length=float(np.sqrt(max(48 * lam - lk ** 2, 1.0))), angle=float(ang),
                          npix=int(4 * len(xs)), stage="line"))
    return cands


class OnboardPipeline:
    """calibrate -> background -> register and subtract previous frame (removes stars)
    -> streak candidates -> cut-outs -> classifier (ONNX, optional) -> alert packets.
    Thin wrapper around the shared front-end stages above."""

    def __init__(self, c, dark, drift, session=None, k_sigma=2.5, min_pix=6, snr_min=6.0, block=40, cut=64,
                 detector="line", k_line=4.75, k_grow=3.5, max_cands=64):
        from scipy import ndimage
        self.nd = ndimage                       # kept for code that used pipe.nd
        self.c, self.dark, self.drift = c, dark, drift
        self.inv_flat = None                    # set to 1 / measured flat field
        self.session, self.k, self.min_pix, self.snr_min = session, k_sigma, min_pix, snr_min
        self.B, self.cut = block, cut
        # detector: "line" = box filter + oriented line filters (v3 and later); "box" = box filter only (v1, v2)
        self.detector, self.k_line, self.k_grow, self.max_cands = detector, k_line, k_grow, max_cands
        self.prev, self.seq = None, 0

    def calibrate(self, raw):
        return calibrate_frame(raw, self.dark, self.B, self.inv_flat)

    def box_candidates(self, diff, sigma, want_mask=False):
        return box_candidates(diff, sigma, self.k, self.min_pix, self.snr_min, want_mask=want_mask)

    def line_candidates(self, diff, sigma):
        return line_candidates(diff, sigma, self.k, self.min_pix, self.snr_min, self.k_line, self.k_grow,
                               self.max_cands)

    _moments = staticmethod(_moments)

    def step(self, raw, t_frame=0.0):
        tm = {}
        t0 = time.perf_counter()
        cur = self.calibrate(raw)
        tm["calibrate + background"] = time.perf_counter() - t0
        if self.prev is None:
            self.prev = cur
            return [], tm, b""
        t0 = time.perf_counter()
        prev_s = register_shift(self.prev, self.drift)
        diff = cur - prev_s
        sigma = noise_sigma(diff)
        tm["register + subtract stars"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        cands = self.line_candidates(diff, sigma) if self.detector == "line" else self.box_candidates(diff, sigma)
        tm["streak candidates"] = time.perf_counter() - t0

        self.last = (cur, prev_s, diff, sigma)      # kept for training-data generation
        t0 = time.perf_counter()
        conf = np.full(len(cands), np.nan)
        if self.session is not None:
            conf = self.session.score(cur, prev_s, diff, sigma, cands, self.cut)
        tm["classifier (ONNX)" if self.session is not None else "classifier (none)"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        packets = b""
        for cd, p in zip(cands, conf):
            flags = 0
            packets += Alert.pack(t_frame, cd["x"], cd["y"], cd["length"], cd["angle"],
                                  cd["length"] / T_EXP, float("nan"), cd["snr"], 0, flags,
                                  0.0 if np.isnan(p) else float(p), self.seq & 0xFFFF)
            self.seq += 1
        tm["alert packets"] = time.perf_counter() - t0
        self.prev = cur
        return cands, tm, packets


def make_cutouts(cur, prev_s, diff, sigma, cands, size=64, ch=3, clip=50.0):
    """Classifier input: one size x size cut-out per candidate, channels = previous registered
    frame, current frame, difference, each in units of the frame noise sigma, clipped to +-clip.
    Training (terranova_model/data.py) and flight inference both use this function."""
    ny, nx = cur.shape
    half = size // 2
    stack = np.stack([prev_s, cur, diff])[:ch] / max(sigma, 1e-6)
    x = np.zeros((len(cands), ch, size, size), np.float32)
    for i, cd in enumerate(cands):
        xc = int(np.clip(round(cd["x"]), half, nx - half))
        yc = int(np.clip(round(cd["y"]), half, ny - half))
        x[i] = stack[:, yc - half:yc + half, xc - half:xc + half]
    return np.clip(x, -clip, clip)


class OnnxModel:
    """Times any ONNX model: a cut-out classifier (input <= 128 px) gets one cut-out per
    candidate; a detector (input >= 256 px, e.g. YOLO26n) gets the frame as tiles."""

    def __init__(self, path, n_min=0):
        import onnxruntime as ort
        avail = ort.get_available_providers()
        prov = [p for p in ("TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider")
                if p in avail]
        self.s = ort.InferenceSession(path, providers=prov)
        self.provider = self.s.get_providers()[0]
        inp = self.s.get_inputs()[0]
        self.name, shp = inp.name, inp.shape
        self.ch = shp[1] if isinstance(shp[1], int) else 3
        self.h = shp[2] if isinstance(shp[2], int) else 64
        self.w = shp[3] if isinstance(shp[3], int) else 64
        self.batch1 = isinstance(shp[0], int) and shp[0] == 1
        self.dtype = np.float16 if "float16" in inp.type else np.float32
        self.mode = "tiles" if self.h >= 256 else "cut-outs"
        self.n_min = n_min
        self.items = 0

    def _run(self, x):
        x = x.astype(self.dtype)
        if self.batch1:
            return np.concatenate([self.s.run(None, {self.name: x[i:i + 1]})[0] for i in range(len(x))])
        return self.s.run(None, {self.name: x})[0]

    def score(self, cur, prev_s, diff, sigma, cands, cut):
        if self.mode == "tiles":
            img = np.arcsinh(np.clip(cur, 0, None) / (3 * sigma)) / 6.0
            ny, nx = img.shape
            step = self.h - 64
            tiles = []
            for y0 in range(0, max(ny - 64, 1), step):
                for x0 in range(0, max(nx - 64, 1), step):
                    t = np.zeros((self.h, self.w), np.float32)
                    patch = img[y0:y0 + self.h, x0:x0 + self.w]
                    t[:patch.shape[0], :patch.shape[1]] = patch
                    tiles.append(t)
            x = np.repeat(np.stack(tiles)[:, None], self.ch, axis=1)
            self._run(x)
            self.items = len(tiles)
            return np.full(len(cands), np.nan)          # detector output not decoded in the benchmark
        n = max(len(cands), self.n_min)
        if n == 0:
            self.items = 0
            return np.zeros(0)
        ny, nx = cur.shape
        padded = [cands[i % len(cands)] if cands else dict(x=nx / 2, y=ny / 2) for i in range(n)]
        x = make_cutouts(cur, prev_s, diff, sigma, padded, self.h, self.ch)
        out = self._run(x)
        self.items = n
        return out[: len(cands), -1] if out.ndim == 2 else np.full(len(cands), np.nan)


def make_tiny_cnn(path, size=64, chans=(3, 16, 32, 64)):
    """Write the reference cut-out classifier (random weights, for timing) as ONNX."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    rng = np.random.default_rng(0)
    nodes, inits, x = [], [], "cutouts"
    for i, (cin, cout) in enumerate(zip(chans[:-1], chans[1:])):
        w = (rng.standard_normal((cout, cin, 3, 3)) * np.sqrt(2 / (cin * 9))).astype(np.float32)
        inits += [numpy_helper.from_array(w, f"w{i}"), numpy_helper.from_array(np.zeros(cout, np.float32), f"b{i}")]
        nodes += [helper.make_node("Conv", [x, f"w{i}", f"b{i}"], [f"c{i}"], kernel_shape=[3, 3],
                                   strides=[2, 2], pads=[1, 1, 1, 1]),
                  helper.make_node("Relu", [f"c{i}"], [f"r{i}"])]
        x = f"r{i}"
    wf = (rng.standard_normal((2, chans[-1])) * 0.1).astype(np.float32)
    inits += [numpy_helper.from_array(wf, "wf"), numpy_helper.from_array(np.zeros(2, np.float32), "bf")]
    nodes += [helper.make_node("GlobalAveragePool", [x], ["gap"]),
              helper.make_node("Flatten", ["gap"], ["flat"]),
              helper.make_node("Gemm", ["flat", "wf", "bf"], ["logits"], transB=1),
              helper.make_node("Softmax", ["logits"], ["prob"], axis=1)]
    graph = helper.make_graph(
        nodes, "terranova_tiny_cnn",
        [helper.make_tensor_value_info("cutouts", TensorProto.FLOAT, ["N", chans[0], size, size])],
        [helper.make_tensor_value_info("prob", TensorProto.FLOAT, ["N", 2])], inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    onnx.save(model, path)
    print(f"wrote {path}: {sum(np.prod(i.dims) for i in inits):,} parameters, "
          f"{tiny_cnn_gop(size, chans)*1e3:.1f} MOP per {size}x{size} cut-out")


def on_segment(cd, tr, tol=4.0):
    xc, yc, ang, L = tr
    dx, dy = cd["x"] - xc, cd["y"] - yc
    along = dx * np.cos(ang) + dy * np.sin(ang)
    perp = -dx * np.sin(ang) + dy * np.cos(ang)
    return abs(perp) <= tol and abs(along) <= L / 2 + tol


def run_bench(args):
    c = CAMERAS[args.camera]
    rng = np.random.default_rng(7)
    obj = tuple(float(v) for v in args.bench_object.split(","))
    n = args.bench_frames
    print(f"=== Bench: reference onboard pipeline on this computer "
          f"({platform.machine()}, {os.cpu_count()} CPUs, Python numpy/scipy) ===")
    print(f"camera {args.camera}, {c['nx']} x {c['ny']}, {n} frames, front end "
          f"{'v3 box + line filters' if args.detector == 'line' else 'v2 box only'}; generating synthetic frames ...")
    frames, truth, info = synth_frames(c, rng, n + 1, obj)
    print(f"injected object: {obj[0]:g} cm at {obj[1]:g} km crossing at {obj[2]:g} km/s -> V {info['mag']:.1f}, "
          f"streak {info['L']:.0f} px, {info['S']:.0f} e-, expected matched-filter SNR {info['snr']:.1f}")
    model = OnnxModel(args.onnx, n_min=args.bench_candidates) if args.onnx else None
    if model:
        print(f"ONNX model {args.onnx}: {model.mode}, input {model.ch}x{model.h}x{model.w}, provider {model.provider}")
    pipe = OnboardPipeline(c, info["dark"], info["drift"], session=model, detector=args.detector)
    pipe.step(frames[0])
    times, ncand, found, pkt_bytes, items = {}, [], 0, 0, []
    for k in range(1, n + 1):
        cands, tm, pk = pipe.step(frames[k], t_frame=k * T_EXP)
        for key, v in tm.items():
            times.setdefault(key, []).append(v * 1e3)
        ncand.append(len(cands))
        found += any(on_segment(cd, truth[k]) for cd in cands)
        pkt_bytes += len(pk)
        if model:
            items.append(model.items)
    total = sum(np.median(v) for v in times.values())
    for key, v in times.items():
        print(f"  {key:<28} {np.median(v):8.1f} ms (median)")
    print(f"  {'total per frame':<28} {total:8.1f} ms -> {1e3/total:5.1f} frames/s "
          f"(camera makes {FPS_TARGET:.0f}; budget {1e3/FPS_TARGET:.0f} ms)")
    if model:
        per_item = np.median(times[next(k for k in times if k.startswith("classifier"))]) / max(np.median(items), 1)
        print(f"  model ran on {np.median(items):.0f} {model.mode} per frame, {per_item:.2f} ms each")
    print(f"  candidates per frame: median {np.median(ncand):.0f}, max {max(ncand)} "
          f"(CANDIDATES_PER_FRAME assumes {CANDIDATES_PER_FRAME})")
    print(f"  injected streak found in {found}/{n} frames; alert packets {pkt_bytes/n:.0f} bytes per frame "
          f"({PACKET_BYTES} bytes each, before the classifier removes false candidates)")
    if args.detector == "line":
        print("The line stage (40 directions x 4 lengths of matched filter on the 2 x 2-binned frame) is most of")
        print("the candidate time.  On flight hardware it belongs on the GPU / FPGA (it is shifts and adds); this")
        print("single-threaded numpy version shows the work, not the flight speed.")
    else:
        print("Box-only (v2) front end: fast, but less sensitive to long faint streaks than the v3 line stage.")
    print("Copy the per-stage times measured on the flight-candidate board into PROCESSORS, and the")
    print("candidate count into CANDIDATES_PER_FRAME.  This numpy reference is for timing and checking, not flight.")


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n1", type=float, default=1e-7,
                    help="spatial density of objects >1 cm at the host altitude, per km^3 "
                         "(ASSUMPTION; read MASTER for your orbit)")
    ap.add_argument("--samples", type=int, default=40000)
    ap.add_argument("--camera", default="B 50mm f/1.4, 5.86um", choices=list(CAMERAS))
    ap.add_argument("--edge-only", action="store_true", help="only sections 8-10 (edge AI)")
    ap.add_argument("--bench", action="store_true", help="time the reference onboard pipeline here")
    ap.add_argument("--detector", default="line", choices=("line", "box"),
                    help="front end for --bench: line = v3 box + line filters (default), box = v2")
    ap.add_argument("--bench-frames", type=int, default=5)
    ap.add_argument("--bench-object", default="2,10,2", help="size cm, range km, crossing speed km/s")
    ap.add_argument("--bench-candidates", type=int, default=0,
                    help="run the classifier on at least this many cut-outs per frame")
    ap.add_argument("--onnx", help="ONNX model to time inside the pipeline")
    ap.add_argument("--make-tiny-cnn", metavar="PATH", help="write the reference tiny CNN as ONNX and exit")
    args = ap.parse_args()

    if args.make_tiny_cnn:
        make_tiny_cnn(args.make_tiny_cnn)
        return
    if args.bench:
        run_bench(args)
        return
    if not args.edge_only:
        report_physics(args)
    report_edge(args)


if __name__ == "__main__":
    main()
