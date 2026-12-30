"""Compare with OpenCV, then find out what makes a calibration good: python3 run_study.py [--repeats 60]"""
import argparse
import json
import pathlib

import cv2
import numpy as np

from calib.target import SIZE, find_corners, grid, random_view, render, true_camera
from calib.zhang import calibrate

HERE = pathlib.Path(__file__).parent
CORNER_NOISE = 0.1                     # pixels


def against_opencv(views=15, seed=0):
    """Both calibrations get the same corners, found in rendered images."""
    cam, rng = true_camera(), np.random.default_rng(seed)
    found = []
    for _ in range(views):
        img = render(cam, *random_view(rng, cam), rng)
        corners = find_corners(img)
        if corners is not None:
            found.append(corners)
    g = grid()
    ours = calibrate([g] * len(found), found)
    rms, K, d, _, _ = cv2.calibrateCamera([g.astype(np.float32)] * len(found), [f.astype(np.float32) for f in found],
                                          SIZE, None, None, flags=cv2.CALIB_FIX_K3)
    a = [ours.camera.fx, ours.camera.fy, ours.camera.cx, ours.camera.cy, *ours.camera.dist, ours.rms]
    b = [K[0, 0], K[1, 1], K[0, 2], K[1, 2], *d.ravel()[:4], rms]
    t = [cam.fx, cam.fy, cam.cx, cam.cy, *cam.dist, None]
    return len(found), t, a, b, ours


def trial_set(repeats, views, tilt, seed):
    cam, g, rng = true_camera(), grid(), np.random.default_rng(seed)
    fx, cx, rms, inside, failed = [], [], [], [], 0
    for _ in range(repeats):
        poses = [random_view(rng, cam, tilt) for _ in range(views)]
        images = [cam.project(g, *p) + rng.normal(0, CORNER_NOISE, (len(g), 2)) for p in poses]
        try:
            c = calibrate([g] * views, images)
        except ValueError:
            failed += 1
            continue
        fx.append(abs(c.camera.fx - cam.fx))
        cx.append(np.hypot(c.camera.cx - cam.cx, c.camera.cy - cam.cy))
        rms.append(c.rms)
        inside.append(abs(c.camera.fx - cam.fx) < 2 * c.std[0])
    return {"views": views, "tilt": tilt, "repeats": repeats, "failed": failed, "rms": float(np.median(rms)),
            "fx": float(np.median(fx)), "fx95": float(np.percentile(fx, 95)), "centre": float(np.median(cx)),
            "covered": float(np.mean(inside))}


def distortion_cost(distance=500.0):
    """How far a point in the image corner is from where a lens without distortion would put it."""
    cam = true_camera()
    corner = np.array([[0.0, 0.0], [SIZE[0] - 1, 0], [0, SIZE[1] - 1], [SIZE[0] - 1, SIZE[1] - 1]])
    naive = (corner - [cam.cx, cam.cy]) / [cam.fx, cam.fy]
    return float((np.linalg.norm(naive - cam.undistort(corner, 60), axis=1) * distance).max())


def figure(path, ours, by_views, by_tilt):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cam, rng = true_camera(), np.random.default_rng(4)
    img = render(cam, *random_view(rng, cam), rng)
    corners = find_corners(img)
    fig, ax = plt.subplots(1, 3, figsize=(15.5, 4.3), gridspec_kw={"width_ratios": [1.35, 1, 1]})
    ax[0].imshow(img, cmap="gray")
    ax[0].plot(*corners.T, "o", mfc="none", color="#ff7a00", ms=7)
    ax[0].set_title("One of the rendered views, with found corners")
    ax[0].set_axis_off()
    for a, rows, key, label in ((ax[1], by_views, "views", "number of views (tilt up to 40 degrees)"),
                                (ax[2], by_tilt, "tilt", "largest board tilt, degrees (10 views)")):
        x = [r[key] for r in rows]
        a.plot(x, [r["fx"] for r in rows], "o-", color="#1f77b4", label="focal length error (px)")
        a.plot(x, [r["rms"] for r in rows], "o-", color="#bbbbbb", label="reprojection error (px)")
        a.set_yscale("log")
        a.set_xscale("log")
        a.set_xticks(x, [f"{v:g}" for v in x])
        a.set_yticks([0.1, 0.3, 1, 3, 10, 30], ['0.1', '0.3', '1', '3', '10', '30'])
        a.set_ylim(0.08, 60)
        a.minorticks_off()
        a.set_xlabel(label)
        a.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=110, metadata={"Software": None})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=60)
    n = ap.parse_args().repeats
    used, truth, ours, theirs, full = against_opencv()
    out = [f"{used} of 15 rendered views used.", "", "| | True | This repo | OpenCV |", "|---|---|---|---|"]
    for name, t, a, b in zip(["fx", "fy", "cx", "cy", "k1", "k2", "p1", "p2", "reprojection RMS (px)"], truth, ours, theirs):
        f = "{:.3f}" if abs(a) > 1 else "{:.5f}"
        out.append(f"| {name} | {'' if t is None else f.format(t)} | {f.format(a)} | {f.format(b)} |")
    by_views = [trial_set(n, v, 40, 10 + v) for v in (3, 5, 10, 20, 40)]
    by_tilt = [trial_set(n, 10, t, 200 + t) for t in (3, 5, 10, 20, 40)]
    head = ["| Failed | Reprojection error (px) | Focal length error, median (px) | 95th percentile | Image centre error, median (px) | Truth within 2 std |", "|---|---|---|---|---|"]
    for key, label, rows in (("views", "Views", by_views), ("tilt", "Largest tilt (deg)", by_tilt)):
        out += ["", f"| {label} {head[0]}", head[1] + "---|---|"]
        out += [f"| {r[key]} | {r['failed']}/{r['repeats']} | {r['rms']:.3f} | {r['fx']:.2f} | {r['fx95']:.1f} | {r['centre']:.2f} | {r['covered']:.0%} |" for r in rows]
    mm = distortion_cost()
    out += ["", f"Ignoring this lens's distortion moves a point in the image corner by up to {mm:.1f} mm at 500 mm distance."]
    text = "\n".join(out)
    print(text)
    for d in ("results", "docs"):
        (HERE / d).mkdir(exist_ok=True)
    (HERE / "results" / "study.md").write_text(text + "\n")
    (HERE / "results" / "study.json").write_text(json.dumps({"ours": ours, "opencv": [float(b) for b in theirs], "views": by_views, "tilt": by_tilt, "corner_mm": mm}, indent=1, default=float) + "\n")
    figure(HERE / "docs" / "calibration.png", full, by_views, by_tilt)


if __name__ == "__main__":
    main()
