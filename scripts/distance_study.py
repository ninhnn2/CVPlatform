"""How accurate can "distance to a detected person" be from one fixed camera? A numeric study
behind docs/nghien-cuu-calib-khoang-cach.md. No real camera is involved: it checks the formulas by
projecting known 3-D points and recovering them, then propagates realistic errors.

Two ways to get distance from a detection box, both for a calibrated camera (focal length f in
pixels, principal point, lens distortion removed):

  ground plane   the bottom-centre of a person box is where the feet touch the ground. With the
                 camera height H and its downward tilt known, the ray through that pixel meets the
                 ground at one point:  D = H / tan(tilt + atan((v - cy) / f))  on the centre column.
  known size     an object of real height S that is s pixels tall is at  Z = f * S / s.

    python scripts/distance_study.py                      # formula check + error tables
    python scripts/distance_study.py --box-errors storage/artifacts/safety-analysis/person-box-errors.json
"""
from __future__ import annotations

import argparse
import json
import math

import numpy as np


def ground_point(u, v, f, cx, cy, height, tilt_deg, roll_deg=0.0):
    """Pixel -> (X right, Y forward) on the ground, metres, origin under the camera. NaN above the horizon."""
    x, y = (np.asarray(u, float) - cx) / f, (np.asarray(v, float) - cy) / f
    r = math.radians(roll_deg)
    x, y = x * math.cos(r) - y * math.sin(r), x * math.sin(r) + y * math.cos(r)
    t = math.radians(tilt_deg)
    down = y * math.cos(t) + math.sin(t)                 # how fast the ray drops
    with np.errstate(divide="ignore", invalid="ignore"):
        s = np.where(down > 1e-9, height / down, np.nan)
    return s * x, s * (math.cos(t) - y * math.sin(t))


def project(X, Y, Z, f, cx, cy, height, tilt_deg):
    """World point (Z up, ground at 0) -> pixel, for the same camera model (no roll)."""
    t = math.radians(tilt_deg)
    zc = Y * math.cos(t) - (Z - height) * math.sin(t)            # along the optical axis
    yc = -Y * math.sin(t) - (Z - height) * math.cos(t)           # image down
    return cx + f * X / zc, cy + f * yc / zc


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--box-errors", default=None, help="JSON from the detector: bottom-edge and height errors of person boxes")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    W, Hpx, hfov = 1920, 1080, 90.0
    f = W / 2 / math.tan(math.radians(hfov / 2))
    cx, cy = W / 2, Hpx / 2
    out = {"camera": {"width": W, "height": Hpx, "hfov_deg": hfov, "f_px": round(f, 1)}}

    # 1. formula check: project ground points, recover them
    worst = 0.0
    for cam_h, tilt in ((4.0, 20.0), (8.0, 30.0), (3.0, 10.0)):
        X = rng.uniform(-15, 15, 2000); Y = rng.uniform(3, 60, 2000)
        u, v = project(X, Y, 0.0, f, cx, cy, cam_h, tilt)
        X2, Y2 = ground_point(u, v, f, cx, cy, cam_h, tilt)
        worst = max(worst, float(np.nanmax(np.hypot(X2 - X, Y2 - Y))))
    print(f"formula check: project 6000 ground points and recover them, worst error {worst:.2e} m")
    out["formula_check_worst_m"] = worst

    # detector box errors, as a fraction of the box height (defaults; replaced by --box-errors)
    bottom_sigma, height_sigma = 0.03, 0.05
    if args.box_errors:
        be = json.loads(open(args.box_errors).read())
        bottom_sigma, height_sigma = be["bottom_error_over_height"]["std"], be["height_ratio"]["std"]
        print(f"box errors from the detector: bottom edge sigma {bottom_sigma:.3f} of box height, height sigma {height_sigma:.3f}")
    out["box_error_sigma"] = {"bottom_over_height": bottom_sigma, "height_ratio": height_sigma}

    # 2. one error at a time, ground-plane method, person on the centre column
    print("\nground plane: error in metres caused by ONE mistake (person on the image centre line)")
    print("| camera | distance | person px | tilt off 1° | height off 5 % | focal off 3 % | box bottom (detector) |")
    print("|---|---|---|---|---|---|---|")
    rows = []
    for cam_h, tilt in ((4.0, 15.0), (8.0, 25.0)):
        for D in (5, 10, 20, 30, 50):
            u, v = project(0.0, float(D), 0.0, f, cx, cy, cam_h, tilt)
            _, vh = project(0.0, float(D), 1.7, f, cx, cy, cam_h, tilt)
            if not (0 <= v < Hpx):
                continue
            px = v - vh
            base = ground_point(u, v, f, cx, cy, cam_h, tilt)[1]
            e_tilt = abs(ground_point(u, v, f, cx, cy, cam_h, tilt + 1)[1] - base)
            e_h = abs(ground_point(u, v, f, cx, cy, cam_h * 1.05, tilt)[1] - base)
            e_f = abs(ground_point(u, v, f * 1.03, cx, cy, cam_h, tilt)[1] - base)
            e_box = abs(ground_point(u, v + bottom_sigma * px, f, cx, cy, cam_h, tilt)[1] - base)
            rows.append(dict(camera_h=cam_h, tilt=tilt, distance=D, person_px=round(float(px)), tilt_1deg=round(float(e_tilt), 2),
                             height_5pct=round(float(e_h), 2), focal_3pct=round(float(e_f), 2), box_bottom=round(float(e_box), 2)))
            print(f"| {cam_h:g} m, tilt {tilt:g}° | {D} m | {px:.0f} | {e_tilt:.2f} | {e_h:.2f} | {e_f:.2f} | {e_box:.2f} |")
    out["ground_plane_single_errors"] = rows

    # 3. all errors together, both methods (Monte Carlo)
    print("\nall errors together, 20 000 draws: tilt ±0.5°, camera height ±2 %, focal ±2 %, detector box errors;")
    print("known-size also has real people 1.55-1.85 m tall (sigma 0.07 m) assumed 1.70 m")
    print("| camera | distance | ground plane: median error, 90 % within | known size (standing): median error, 90 % within |")
    print("|---|---|---|---|")
    rows = []
    n = 20000
    for cam_h, tilt in ((4.0, 15.0), (8.0, 25.0)):
        for D in (5, 10, 20, 30, 50):
            u, v = project(0.0, float(D), 0.0, f, cx, cy, cam_h, tilt)
            if not (0 <= v < Hpx):
                continue
            S = rng.normal(1.70, 0.07, n)
            _, vh = project(0.0, float(D), S, f, cx, cy, cam_h, tilt)
            px = v - vh
            v_obs = v + rng.normal(0, bottom_sigma, n) * px
            gp = np.array([ground_point(u, vo, f * (1 + df), cx, cy, cam_h * (1 + dh), tilt + dt)[1]
                           for vo, df, dh, dt in zip(v_obs, rng.normal(0, 0.02, n), rng.normal(0, 0.02, n), rng.normal(0, 0.5, n))])
            e_gp = np.abs(gp - D)
            # known size: range along the ray from the box height; compare with the true range to mid-body
            true_range = math.hypot(D, cam_h - 0.85)
            px_obs = px * (1 + rng.normal(0, height_sigma, n))
            ks = f * (1 + rng.normal(0, 0.02, n)) * 1.70 / px_obs
            # a tilted camera sees a standing person foreshortened: correct with the known tilt
            ang = math.atan2(cam_h - 0.85, D)
            ks = ks * math.cos(ang)
            e_ks = np.abs(ks - true_range)
            rows.append(dict(camera_h=cam_h, tilt=tilt, distance=D, gp_median=round(float(np.nanmedian(e_gp)), 2),
                             gp_p90=round(float(np.nanpercentile(e_gp, 90)), 2), ks_median=round(float(np.median(e_ks)), 2),
                             ks_p90=round(float(np.percentile(e_ks, 90)), 2)))
            r = rows[-1]
            print(f"| {cam_h:g} m, tilt {tilt:g}° | {D} m | {r['gp_median']:.2f} m, {r['gp_p90']:.2f} m | {r['ks_median']:.2f} m, {r['ks_p90']:.2f} m |")
    out["monte_carlo"] = rows
    if args.out:
        open(args.out, "w").write(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
