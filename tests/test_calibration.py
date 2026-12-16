import unittest

import cv2
import numpy as np

from calib.model import Camera, rodrigues, rotation_vector
from calib.target import COLS, ROWS, SIZE, SQUARE, find_corners, grid, random_view, render, true_camera
from calib.zhang import calibrate, homography, intrinsics_from_homographies, pose_from_homography


def data(views, noise, seed=0, tilt=40):
    cam, rng, g = true_camera(), np.random.default_rng(seed), grid()
    poses = [random_view(rng, cam, tilt) for _ in range(views)]
    return cam, poses, [g] * views, [cam.project(g, *p) + rng.normal(0, noise, (len(g), 2)) for p in poses]


class Model(unittest.TestCase):
    def test_rotation_round_trip_and_matches_opencv(self):
        rng = np.random.default_rng(0)
        for _ in range(50):
            r = rng.normal(size=3)
            np.testing.assert_allclose(rodrigues(r), cv2.Rodrigues(r)[0], atol=1e-12)
            np.testing.assert_allclose(rotation_vector(rodrigues(r)), r, atol=1e-9)
        np.testing.assert_allclose(rodrigues([0, 0, 0]), np.eye(3))

    def test_projection_matches_opencv(self):
        cam = true_camera()
        r, t = np.array([0.3, -0.2, 0.1]), np.array([-80.0, -40, 500])
        theirs = cv2.projectPoints(grid(), r, t, cam.K, cam.dist)[0].reshape(-1, 2)
        np.testing.assert_allclose(cam.project(grid(), r, t), theirs, atol=1e-9)

    def test_undistort_undoes_distort(self):
        cam = true_camera()
        xy = np.random.default_rng(1).uniform([-.42, -.32], [.42, .32], (200, 2))
        px = cam.distort(xy) * [cam.fx, cam.fy] + [cam.cx, cam.cy]
        np.testing.assert_allclose(cam.undistort(px, 50), xy, atol=1e-9)


class ClosedForm(unittest.TestCase):
    def test_exact_without_distortion_or_noise(self):
        cam = Camera(1200.0, 1180.0, 640.0, 500.0)
        rng, g = np.random.default_rng(2), grid()
        poses = [random_view(rng, true_camera()) for _ in range(5)]
        Hs = [homography(g[:, :2], cam.project(g, *p)) for p in poses]
        np.testing.assert_allclose(intrinsics_from_homographies(Hs), [1200, 1180, 640, 500], rtol=1e-6)
        for H, (r, t) in zip(Hs, poses):
            r2, t2 = pose_from_homography(H, cam.K)
            np.testing.assert_allclose(r2, r, atol=1e-6)
            np.testing.assert_allclose(t2, t, atol=1e-3)

    def test_parallel_views_are_refused(self):
        cam, g = Camera(1200.0, 1200.0, 640.0, 480.0), grid()
        Hs = [homography(g[:, :2], cam.project(g, [0, 0, 0.1 * i], [-90, -60, 450 + 40 * i])) for i in range(5)]
        with self.assertRaises(ValueError):
            intrinsics_from_homographies(Hs)


class Calibrate(unittest.TestCase):
    def test_perfect_corners_give_the_exact_camera(self):
        cam, _, g, im = data(6, 0.0)
        c = calibrate(g, im)
        np.testing.assert_allclose([c.camera.fx, c.camera.fy, c.camera.cx, c.camera.cy], [cam.fx, cam.fy, cam.cx, cam.cy], atol=1e-4)
        np.testing.assert_allclose(c.camera.dist, cam.dist, atol=1e-5)
        self.assertLess(c.rms, 1e-6)

    def test_matches_opencv_on_noisy_corners(self):
        _, _, g, im = data(12, 0.2, seed=3)
        c = calibrate(g, im)
        rms, K, d, _, _ = cv2.calibrateCamera([x.astype(np.float32) for x in g], [x.astype(np.float32) for x in im], SIZE, None, None,
                                              flags=cv2.CALIB_FIX_K3)
        self.assertAlmostEqual(c.rms, rms, places=4)
        np.testing.assert_allclose(c.camera.K, K, atol=0.05)
        np.testing.assert_allclose(c.camera.dist, d.ravel()[:4], atol=1e-3)

    def test_poses_are_recovered(self):
        _, poses, g, im = data(8, 0.05, seed=4)
        c = calibrate(g, im)
        for r, t, (r0, t0) in zip(c.rvecs, c.tvecs, poses):
            self.assertLess(np.degrees(np.linalg.norm(rotation_vector(rodrigues(r) @ rodrigues(r0).T))), 0.2)
            self.assertLess(np.linalg.norm(t - t0), 2.0)

    def test_bad_input_is_refused(self):
        _, _, g, im = data(3, 0.1)
        with self.assertRaises(ValueError):
            calibrate(g, im[:2])
        with self.assertRaises(ValueError):
            calibrate([x + [0, 0, 1] for x in g], im)


class Images(unittest.TestCase):
    def test_corners_found_in_a_rendered_image_are_subpixel(self):
        cam, rng = true_camera(), np.random.default_rng(5)
        pose = random_view(rng, cam)
        found, truth = find_corners(render(cam, *pose, rng)), cam.project(grid(), *pose)
        self.assertEqual(found.shape, (ROWS * COLS, 2))
        self.assertLess(min(np.abs(found - truth).mean(), np.abs(found[::-1] - truth).mean()), 0.1)

    def test_no_board_no_corners(self):
        self.assertIsNone(find_corners(np.full(SIZE[::-1], 200, np.uint8)))

    def test_grid_is_in_millimetres(self):
        self.assertEqual(np.linalg.norm(grid()[1] - grid()[0]), SQUARE)


if __name__ == "__main__":
    unittest.main()
