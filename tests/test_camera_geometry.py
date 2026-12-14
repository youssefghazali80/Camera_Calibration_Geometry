import unittest
import numpy as np
from camera_geometry import (build_intrinsic_matrix, project_points, get_camera2world_transform,
                             transform_3d_points_world_to_3d_points_cam,
                             estimate_intrinsic_matrix_noiseless, estimate_intrinsic_matrix_noisy)


class CameraGeometryChecks(unittest.TestCase):
    def test_pinhole_projection(self):
        K = build_intrinsic_matrix(800, 320, 240, 0)
        result = project_points([[0, 0, 5], [1, 1, 5]], K)
        np.testing.assert_allclose(result, [[320, 240], [480, 400]])
        with self.assertRaises(ValueError):
            project_points([[1, 2, 0]], K)

    def test_camera_origin_and_rotation(self):
        T = get_camera2world_transform()
        np.testing.assert_allclose(T[:3, 3], [2, 3, 2])
        np.testing.assert_allclose(T[:3, :3].T @ T[:3, :3], np.eye(3))
        np.testing.assert_allclose(transform_3d_points_world_to_3d_points_cam([[2, 3, 2]]),
                                   [[0, 0, 0]])

    def test_two_calibration_estimators(self):
        noiseless = estimate_intrinsic_matrix_noiseless()
        noisy = estimate_intrinsic_matrix_noisy()
        self.assertEqual(noiseless.shape, (3, 3))
        self.assertEqual(noisy.shape, (3, 3))
        np.testing.assert_allclose(noiseless[2], [0, 0, 1], atol=1e-8)
        np.testing.assert_allclose(noisy[2], [0, 0, 1], atol=1e-8)
        self.assertTrue(np.isfinite(noiseless).all() and np.isfinite(noisy).all())


if __name__ == "__main__":
    unittest.main()
