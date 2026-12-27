"""A chessboard target, the views of it, and a renderer that includes lens distortion."""
import os

# OpenCV's corner finder can hand part of its work to the GPU through OpenCL, and that path crashes on some Macs.
# The images here are small, so it is switched off before OpenCV first uses it. Set the variable yourself to override.
os.environ.setdefault("OPENCV_OPENCL_DEVICE", "disabled")

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from .model import Camera, rodrigues, rotation_vector  # noqa: E402

COLS, ROWS, SQUARE = 9, 6, 25.0        # inner corners and square size in mm
SIZE = (1280, 960)


def true_camera():
    return Camera(1400.0, 1395.0, 655.0, 470.0, np.array([-0.22, 0.09, 0.0008, -0.0005]))


def grid():
    y, x = np.mgrid[0:ROWS, 0:COLS]
    return np.column_stack([x.ravel(), y.ravel(), np.zeros(ROWS * COLS)]) * SQUARE


def random_view(rng, camera, max_tilt=40.0, tries=500):
    """A pose with the whole board in the image, turned by up to max_tilt degrees."""
    centre = np.array([(COLS - 1) / 2, (ROWS - 1) / 2, 0]) * SQUARE
    edge = np.array([[-1, -1, 0], [COLS, -1, 0], [COLS, ROWS, 0], [-1, ROWS, 0]]) * SQUARE
    for _ in range(tries):
        tilt, way, spin = np.radians(rng.uniform(0.4, 1) * max_tilt), rng.uniform(0, 2 * np.pi), rng.uniform(-0.3, 0.3)
        R = rodrigues([tilt * np.cos(way), tilt * np.sin(way), 0]) @ rodrigues([0, 0, spin])
        t = np.array([rng.uniform(-130, 130), rng.uniform(-90, 90), rng.uniform(350, 700)]) - R @ centre
        r = rotation_vector(R)
        px = camera.project(np.vstack([edge, grid()]), r, t)
        if (px > 15).all() and (px < np.array(SIZE) - 15).all():
            return r, t
    raise RuntimeError("could not place the board in view")


def render(camera, rvec, tvec, rng=None, noise=2.0, scale=2):
    """Trace every (sub)pixel back through the lens to the board."""
    w, h = SIZE[0] * scale, SIZE[1] * scale
    yy, xx = np.mgrid[0:h, 0:w]
    px = (np.column_stack([xx.ravel(), yy.ravel()]) - (scale - 1) / 2) / scale
    rays = np.column_stack([camera.undistort(px, 12), np.ones(w * h)])
    R = rodrigues(rvec)
    n = R[:, 2]
    depth = (n @ np.asarray(tvec)) / (rays @ n)
    board = (rays * depth[:, None] - tvec) @ R[:, :2] / SQUARE
    col, row = np.floor(board[:, 0]), np.floor(board[:, 1])
    inside = (col >= -1) & (col < COLS) & (row >= -1) & (row < ROWS)
    img = np.where(inside & ((col + row) % 2 == 0), 40.0, 215.0).reshape(h, w).astype(np.float32)
    img = cv2.GaussianBlur(cv2.resize(img, SIZE, interpolation=cv2.INTER_AREA), (0, 0), 0.8)
    if rng is not None:
        img = img + rng.normal(0, noise, img.shape)
    return np.clip(np.rint(img), 0, 255).astype(np.uint8)


def find_corners(img):
    """Corner pixels from OpenCV's sector-based detector, or None if the board is not found.

    The order may start from either end of the board. That is harmless here: turned by 180 degrees the grid
    lands on itself, so only the reported board pose changes, not the camera.
    """
    ok, c = cv2.findChessboardCornersSB(img, (COLS, ROWS), flags=cv2.CALIB_CB_ACCURACY)
    if not ok:
        return None
    return c.reshape(-1, 2).astype(float)
