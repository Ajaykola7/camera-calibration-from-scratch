"""The camera model: pinhole plus two radial and two tangential distortion terms, as in OpenCV."""
from dataclasses import dataclass, field

import numpy as np


def rodrigues(r):
    """Rotation vector (axis times angle) to rotation matrix."""
    r = np.asarray(r, float)
    a = np.linalg.norm(r)
    K = np.array([[0, -r[2], r[1]], [r[2], 0, -r[0]], [-r[1], r[0], 0]])
    if a < 1e-8:
        return np.eye(3) + K + K @ K / 2
    return np.eye(3) + np.sin(a) / a * K + (1 - np.cos(a)) / a ** 2 * K @ K


def rotation_vector(R):
    """Rotation matrix to rotation vector, for angles below 180 degrees."""
    axis = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / 2
    s, c = np.linalg.norm(axis), (np.trace(R) - 1) / 2
    return axis if s < 1e-12 else axis / s * np.arctan2(s, c)


@dataclass
class Camera:
    fx: float
    fy: float
    cx: float
    cy: float
    dist: np.ndarray = field(default_factory=lambda: np.zeros(4))      # k1, k2, p1, p2

    @property
    def K(self):
        return np.array([[self.fx, 0, self.cx], [0, self.fy, self.cy], [0, 0, 1.0]])

    def project(self, points, rvec, tvec):
        """3D points (n, 3) in the target's frame to pixels (n, 2)."""
        p = np.asarray(points, float) @ rodrigues(rvec).T + np.asarray(tvec, float)
        return self.distort(p[:, :2] / p[:, 2:]) * [self.fx, self.fy] + [self.cx, self.cy]

    def distort(self, xy):
        k1, k2, p1, p2 = self.dist
        x, y = xy[:, 0], xy[:, 1]
        r2 = x * x + y * y
        radial = 1 + k1 * r2 + k2 * r2 * r2
        return np.column_stack([x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x),
                                y * radial + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y])

    def undistort(self, pixels, iterations=20):
        """Pixels to ideal pinhole coordinates (x/z, y/z). The model has no inverse formula, so iterate."""
        seen = (np.asarray(pixels, float) - [self.cx, self.cy]) / [self.fx, self.fy]
        xy = seen.copy()
        for _ in range(iterations):
            xy = xy + seen - self.distort(xy)
        return xy
