# camera-calibration-from-scratch

Camera calibration from photos of a chessboard, written in NumPy: Zhang's closed-form solution, lens distortion, and a Levenberg-Marquardt refinement that also reports how uncertain each number is. It gives the same answer as OpenCV, and then goes on to ask what makes a calibration good.

![A rendered view, and focal length error against reprojection error](docs/calibration.png)

## The main finding: a low reprojection error does not mean a good calibration

Reprojection error is the number most people check. Here it stays at 0.137 px in every row, while the real error in the focal length changes by 40 times.

| Largest tilt (deg) | Failed | Reprojection error (px) | Focal length error, median (px) | 95th percentile | Image centre error, median (px) | Truth within 2 std |
|---|---|---|---|---|---|---|
| 3 | 40/60 | 0.137 | 32.44 | 140.8 | 2.51 | 90% |
| 5 | 3/60 | 0.136 | 19.28 | 51.7 | 1.91 | 93% |
| 10 | 0/60 | 0.136 | 4.83 | 13.9 | 1.34 | 97% |
| 20 | 0/60 | 0.137 | 1.08 | 3.3 | 1.14 | 98% |
| 40 | 0/60 | 0.137 | 0.81 | 2.6 | 1.44 | 92% |

10 views per calibration, 60 calibrations per row, true focal length 1400 px. With a nearly flat board, a longer lens and a board further away look the same, so the fit is perfect and the answer is wrong. "Failed" means the closed-form step refused the views; the errors in that row are for the ones that got through.

| Views | Failed | Reprojection error (px) | Focal length error, median (px) | 95th percentile | Image centre error, median (px) | Truth within 2 std |
|---|---|---|---|---|---|---|
| 3 | 1/60 | 0.136 | 2.13 | 10.8 | 3.13 | 100% |
| 5 | 0/60 | 0.137 | 1.01 | 3.6 | 1.97 | 95% |
| 10 | 0/60 | 0.137 | 0.71 | 1.8 | 1.37 | 98% |
| 20 | 0/60 | 0.137 | 0.46 | 1.2 | 1.11 | 98% |
| 40 | 0/60 | 0.137 | 0.28 | 1.0 | 0.72 | 97% |

**In practice:** take 10 to 20 views, tilt the board at least 20 degrees in different directions, and look at the standard errors, not only the reprojection error. The last column shows those standard errors can be believed: the true focal length is within two of them about 95% of the time.

## Agreement with OpenCV

15 rendered images with lens distortion, blur and noise. Both get the same corners, found with OpenCV's detector.

| | True | This repo | OpenCV |
|---|---|---|---|
| fx | 1400.000 | 1399.847 | 1399.847 |
| fy | 1395.000 | 1394.890 | 1394.890 |
| cx | 655.000 | 655.164 | 655.164 |
| cy | 470.000 | 470.041 | 470.041 |
| k1 | -0.22000 | -0.22028 | -0.22028 |
| k2 | 0.09000 | 0.09327 | 0.09327 |
| p1 | 0.00080 | 0.00079 | 0.00079 |
| p2 | -0.00050 | -0.00044 | -0.00044 |
| reprojection RMS (px) |  | 0.03203 | 0.03203 |

Why bother with distortion? Ignoring it for this lens moves a point in the image corner by up to 22.5 mm at a distance of 500 mm.

## How it works

1. **Homography per view.** Each photo of a flat board gives a 3x3 mapping from board to image (`homography`).
2. **Closed-form camera.** The first two columns of a rotation are perpendicular and equally long. Each view turns that into two linear equations in the camera's parameters (`intrinsics_from_homographies`).
3. **Pose per view** from the homography and the camera (`pose_from_homography`).
4. **Refine everything together**, including distortion, by Levenberg-Marquardt on the pixel errors (`calibrate`).
5. **Uncertainty** from the curvature at the solution: `inv(J^T J)` times the noise variance.

If the views cannot determine the camera, step 2 raises an error that says to tilt the target.

| File | Contents |
|---|---|
| `calib/model.py` | projection, distortion and its inverse, rotations |
| `calib/zhang.py` | the calibration |
| `calib/target.py` | the board, random views, and a renderer with lens distortion |
| `run_study.py` | every table above and the figure |

## Quick start

Python 3.9+, NumPy and OpenCV. The calibration itself uses only NumPy; OpenCV finds the corners and is the reference to compare with.

```bash
pip install -r requirements.txt
python3 -m unittest discover -s tests -t .    # 12 tests, a few seconds
python3 run_study.py                          # about a minute
```

```python
from calib.zhang import calibrate

result = calibrate(grids, corners)            # lists of (n, 3) board points and (n, 2) pixels, one per view
print(result.camera, result.rms, result.std)
```

## Limits

- **Simulated images.** The board is perfectly flat and the model matches the lens exactly. With a real lens the model is only close, and a bent board adds errors that no amount of views removes.
- Corner noise in the studies is independent and equal everywhere. Real corners are worse near the image edge and under blur.
- Four distortion terms. Fisheye lenses need another model.
- This finds the camera. Relating it to a robot (hand-eye calibration) is a separate step.

## How it was built

Built with [Claude Code](https://claude.com/claude-code), an AI coding agent, as a pair programmer. Every number in this README comes from running the code in this repository.

## License

MIT. See [LICENSE](LICENSE).
