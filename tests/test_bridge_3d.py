"""Unit tests for the 30-Line VLA Bridge (2D mask + depth -> metric 3D waypoint)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ovg.bridge_3d import (
    camera_to_robot_base,
    compute_mask_target_pixel,
    estimate_robust_mask_depth,
    mask_to_3d_waypoint,
    project_3d_to_pixel,
)
from ovg.types import CameraIntrinsics


class TestBridge3D(unittest.TestCase):
    def test_pinhole_projection_roundtrip(self) -> None:
        h, w = 240, 320
        cam = CameraIntrinsics.from_fov(w, h, hfov_deg=60.0)
        mask = np.zeros((h, w), dtype=bool)
        mask[100:141, 200:241] = True  # square centered at (u=220, v=120)
        depth = np.full((h, w), 3.5, dtype=np.float32)

        wp = mask_to_3d_waypoint(mask, depth, intrinsics=cam, point_strategy="centroid")
        self.assertAlmostEqual(wp.z, 3.5, places=4)
        self.assertAlmostEqual(wp.pixel_u, 220.0, places=3)
        self.assertAlmostEqual(wp.pixel_v, 120.0, places=3)
        # Target is to the right of optical center (220 > 160) -> X > 0
        self.assertGreater(wp.x, 0.0)
        self.assertAlmostEqual(wp.y, 0.0, places=4)

        u_proj, v_proj = project_3d_to_pixel(wp.as_array(), cam)
        self.assertAlmostEqual(u_proj, wp.pixel_u, places=3)
        self.assertAlmostEqual(v_proj, wp.pixel_v, places=3)

    def test_interior_pole_stays_inside_concave_mask(self) -> None:
        """On a C-shaped mask, mean centroid falls in the empty hole, but interior pole is inside."""
        mask = np.zeros((100, 100), dtype=bool)
        # Build a wide C-shape whose geometric centroid is in the open cavity
        mask[20:80, 20:35] = True  # left spine
        mask[20:32, 20:75] = True  # top arm
        mask[68:80, 20:75] = True  # bottom arm

        cu, cv = compute_mask_target_pixel(mask, strategy="centroid")
        self.assertFalse(mask[int(round(cv)), int(round(cu))])

        iu, iv = compute_mask_target_pixel(mask, strategy="interior")
        self.assertTrue(mask[int(round(iv)), int(round(iu))])

    def test_robust_depth_ignores_boundary_bleed(self) -> None:
        mask = np.zeros((80, 80), dtype=bool)
        mask[20:60, 20:60] = True
        depth = np.full((80, 80), 2.5, dtype=np.float32)
        # Corrupt the 2-pixel rim of the mask with distant background bleed (25.0m)
        depth[20:22, 20:60] = 25.0
        depth[58:60, 20:60] = 25.0
        depth[20:60, 20:22] = 25.0
        depth[20:60, 58:60] = 25.0

        z_med, z_std = estimate_robust_mask_depth(mask, depth, erosion_px=2)
        self.assertAlmostEqual(z_med, 2.5, places=4)
        self.assertAlmostEqual(z_std, 0.0, places=4)

    def test_camera_to_robot_base_transform(self) -> None:
        cam = CameraIntrinsics.from_fov(200, 200, hfov_deg=60.0)
        mask = np.zeros((200, 200), dtype=bool)
        mask[90:111, 90:111] = True
        depth = np.full((200, 200), 2.0, dtype=np.float32)
        wp = mask_to_3d_waypoint(mask, depth, intrinsics=cam, point_strategy="centroid")

        # Pure translation of +1.0m in X, +0.5m in Z
        T = np.eye(4, dtype=np.float64)
        T[0, 3] = 1.0
        T[2, 3] = 0.5
        p_base = camera_to_robot_base(wp, T)
        np.testing.assert_allclose(p_base, np.array([1.0, 0.0, 2.5]), atol=1e-3)


if __name__ == "__main__":
    unittest.main()
