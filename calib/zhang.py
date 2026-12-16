"""Camera calibration from several views of a flat grid (Zhang, 2000), in plain NumPy."""
from dataclasses import dataclass

import numpy as np

from .model import Camera, rotation_vector


@dataclass
class Calibration:
    camera: Camera
    rvecs: np.ndarray
    tvecs: np.ndarray
    rms: float                      # pixels, root mean square of the point distances, like cv2.calibrateCamera
    std: np.ndarray                 # standard error of fx, fy, cx, cy, k1, k2, p1, p2


def homography(src, dst):
    """Plane-to-image homography by the normalised direct linear transform."""
    def normaliser(p):
        c, s = p.mean(0), np.sqrt(2) / np.linalg.norm(p - p.mean(0), axis=1).mean()
        return np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1]])

    A, B = normaliser(src), normaliser(dst)
    a = np.column_stack([src, np.ones(len(src))]) @ A.T
    b = (np.column_stack([dst, np.ones(len(dst))]) @ B.T)[:, :2]
    M = np.zeros((2 * len(src), 9))
    M[0::2, 0:3], M[0::2, 6:9] = a, -b[:, :1] * a
    M[1::2, 3:6], M[1::2, 6:9] = a, -b[:, 1:] * a
    H = np.linalg.inv(B) @ np.linalg.svd(M)[2][-1].reshape(3, 3) @ A
    return H / H[2, 2]


def intrinsics_from_homographies(Hs):
    """Closed-form first guess of fx, fy, cx, cy (no skew).

    Each view gives two equations, because the first two columns of a rotation are perpendicular and equally
    long. Views that are all parallel to the image give the same equations again, so they cannot be solved.
    """
    # Work in units where the image is about 1 across; otherwise the equations span ten orders of magnitude.
    scale = max(abs(H[:2, 2]).max() for H in Hs)
    N = np.diag([1 / scale, 1 / scale, 1])
    rows = []
    for H in Hs:
        h = N @ H
        h = h / np.linalg.norm(h[:, 0])

        def v(i, j):                # unknowns: B11, B22, B13, B23, B33
            a, b = h[:, i], h[:, j]
            return np.array([a[0] * b[0], a[1] * b[1], a[0] * b[2] + a[2] * b[0], a[1] * b[2] + a[2] * b[1], a[2] * b[2]])

        rows += [v(0, 1), v(0, 0) - v(1, 1)]
    _, s, vt = np.linalg.svd(np.array(rows))
    if len(s) < 5 or s[3] < 1e-4 * s[0]:
        raise ValueError("the views do not determine the camera: tilt the target, in different directions")
    b11, b22, b13, b23, b33 = vt[-1]
    cx, cy = -b13 / b11, -b23 / b22
    lam = b33 - b13 ** 2 / b11 - b23 ** 2 / b22
    if lam / b11 <= 0 or lam / b22 <= 0:
        raise ValueError("the views do not determine the camera: tilt the target, in different directions")
    return scale * np.array([np.sqrt(lam / b11), np.sqrt(lam / b22), cx, cy])


def pose_from_homography(H, K):
    """Rotation vector and translation of the target, from its homography."""
    M = np.linalg.inv(K) @ H
    M = M / np.linalg.norm(M[:, :2], axis=0).mean()
    if M[2, 2] < 0:                 # the target must be in front of the camera
        M = -M
    U, _, Vt = np.linalg.svd(np.column_stack([M[:, 0], M[:, 1], np.cross(M[:, 0], M[:, 1])]))
    return rotation_vector(U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt), M[:, 2]


def _unpack(p):
    return Camera(*p[:4], p[4:8]), p[8:].reshape(-1, 6)


def _residuals(p, grids, images):
    camera, poses = _unpack(p)
    return np.concatenate([(camera.project(g, q[:3], q[3:]) - m).ravel() for g, m, q in zip(grids, images, poses)])


def _jacobian(p, grids, images):
    """Central differences. A pose changes only its own view, so all poses are stepped at once."""
    rows = sum(m.size for m in images)
    J = np.zeros((rows, len(p)))
    steps = np.concatenate([np.full(4, 1e-3), np.full(4, 1e-6), np.tile([1e-6] * 3 + [1e-4] * 3, len(images))])
    for j in range(8):
        d = np.zeros(len(p))
        d[j] = steps[j]
        J[:, j] = (_residuals(p + d, grids, images) - _residuals(p - d, grids, images)) / (2 * steps[j])
    ends = np.cumsum([0] + [m.size for m in images])
    for j in range(6):
        d = np.zeros(len(p))
        d[8 + j::6] = steps[8 + j::6]
        column = (_residuals(p + d, grids, images) - _residuals(p - d, grids, images)) / (2 * steps[8 + j])
        for v in range(len(images)):
            J[ends[v]:ends[v + 1], 8 + 6 * v + j] = column[ends[v]:ends[v + 1]]
    return J


def calibrate(grids, images, iterations=100):
    """grids: list of (n, 3) target points with z = 0. images: list of matching (n, 2) pixels."""
    grids, images = [np.asarray(g, float) for g in grids], [np.asarray(m, float) for m in images]
    if len(grids) != len(images) or any(len(g) != len(m) or len(g) < 4 for g, m in zip(grids, images)):
        raise ValueError("every view needs matching grid and image points, at least 4")
    if any(np.abs(g[:, 2]).max() > 0 for g in grids):
        raise ValueError("the target must be flat, with z = 0")
    Hs = [homography(g[:, :2], m) for g, m in zip(grids, images)]
    first = Camera(*intrinsics_from_homographies(Hs))
    p = np.concatenate([[first.fx, first.fy, first.cx, first.cy], np.zeros(4),
                        *(np.concatenate(pose_from_homography(H, first.K)) for H in Hs)])

    # Levenberg-Marquardt: Gauss-Newton when steps help, gradient descent when they do not.
    r, damping = _residuals(p, grids, images), 1e-3
    cost = r @ r
    for _ in range(iterations):
        J = _jacobian(p, grids, images)
        A, g = J.T @ J, J.T @ r
        scale = np.diag(A)
        for _ in range(12):
            step = -np.linalg.solve(A + damping * np.diag(scale), g)
            new = _residuals(p + step, grids, images)
            if new @ new < cost:
                break
            damping *= 10
        else:
            break                   # no step helps any more
        gain = cost - new @ new
        p, r, cost, damping = p + step, new, new @ new, max(damping / 10, 1e-12)
        if gain < 1e-12 * cost + 1e-18:
            break
    J = _jacobian(p, grids, images)
    variance = cost / max(len(r) - len(p), 1)
    std = np.sqrt(np.maximum(np.diag(np.linalg.pinv(J.T @ J)), 0) * variance)[:8]
    camera, poses = _unpack(p)
    return Calibration(camera, poses[:, :3], poses[:, 3:], float(np.sqrt(cost / (len(r) / 2))), std)
