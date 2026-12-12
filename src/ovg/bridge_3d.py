"""The 30-Line VLA Bridge: Mask + Depth -> Metric 3D Target Waypoint (X, Y, Z).

Why this module matters for robotics & VLAs:
  1. Naive bounding-box centers often land on background pixels (e.g., curved buckets,
     irregular rock piles, L-shaped handles). Using the distance-transform peak
     ("interior pole") guarantees the 2D target point lies strictly INSIDE the mask.
  2. Boundary pixels of segmentation masks suffer from depth discontinuities (foreground
     jumping to background). Eroding the mask and taking a trimmed median depth gives a
     rock-solid metric Z estimate for downstream motion planners or VLA action heads.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage

from ovg.types import CameraIntrinsics, TargetWaypoint3D


def compute_mask_target_pixel(
    mask: np.ndarray,
    strategy: str = "interior",
) -> tuple[float, float]:
    """Compute a 2D target pixel (u, v) from a binary mask (H, W).

    Args:
        mask: Boolean mask of shape (H, W).
        strategy:
            - "interior": Distance-transform peak (maximum distance from mask boundary).
              Guaranteed to lie strictly inside concave/L-shaped objects!
            - "centroid": Standard arithmetic mean (mean_x, mean_y) of mask pixels.
    """
    mask_bool = np.asarray(mask, dtype=bool)
    if not mask_bool.any():
        raise ValueError("Cannot compute target pixel from an empty mask.")

    if strategy == "centroid":
        ys, xs = np.nonzero(mask_bool)
        return (float(xs.mean()), float(ys.mean()))

    if strategy == "interior":
        # Pad with 1px of False so pixels touching the image border are treated as edges.
        padded = np.pad(mask_bool, pad_width=1, mode="constant", constant_values=False)
        dist = ndimage.distance_transform_edt(padded)[1:-1, 1:-1]
        v_idx, u_idx = np.unravel_index(int(np.argmax(dist)), dist.shape)
        return (float(u_idx), float(v_idx))

    raise ValueError(f"Unknown point strategy '{strategy}'. Expected 'interior' or 'centroid'.")


def estimate_robust_mask_depth(
    mask: np.ndarray,
    depth_map: np.ndarray,
    erosion_px: int = 2,
    trim_fraction: float = 0.15,
    min_valid_depth: float = 1e-3,
) -> tuple[float, float]:
    """Estimate robust object depth (median, std) in meters from masked depth pixels.

    Erodes the mask boundary (when large enough) to discard depth bleeding at object edges,
    filters invalid/zero depths, and trims extreme percentiles before computing median.
    """
    mask_bool = np.asarray(mask, dtype=bool)
    depth = np.asarray(depth_map, dtype=np.float64)
    if mask_bool.shape != depth.shape:
        raise ValueError(
            f"Mask shape {mask_bool.shape} does not match depth map shape {depth.shape}."
        )

    sample_mask = mask_bool
    if erosion_px > 0:
        eroded = ndimage.binary_erosion(mask_bool, iterations=erosion_px)
        if eroded.sum() >= 9:
            sample_mask = eroded

    vals = depth[sample_mask]
    vals = vals[np.isfinite(vals) & (vals > min_valid_depth)]
    if vals.size == 0:
        raise ValueError("No valid positive depth values found inside the target mask.")

    if vals.size >= 10 and 0.0 < trim_fraction < 0.45:
        lo, hi = np.quantile(vals, [trim_fraction, 1.0 - trim_fraction])
        trimmed = vals[(vals >= lo) & (vals <= hi)]
        if trimmed.size > 0:
            vals = trimmed

    return (float(np.median(vals)), float(np.std(vals)))


# ---------------------------------------------------------------------------
# The 30-Line VLA Bridge (clean, self-contained entry point)
# ---------------------------------------------------------------------------
def mask_to_3d_waypoint(
    mask: np.ndarray,
    depth_map: np.ndarray,
    intrinsics: CameraIntrinsics | None = None,
    point_strategy: str = "interior",
    erosion_px: int = 2,
) -> TargetWaypoint3D:
    """Project a grounded binary mask + metric depth map into a 3D target waypoint (X, Y, Z).

    Uses the standard pinhole camera back-projection model:
        X = (u - cx) * Z / fx
        Y = (v - cy) * Z / fy
        Z = robust_median(depth[eroded(mask)])

    Returns a TargetWaypoint3D in camera optical coordinates (Right-Down-Forward, meters).
    """
    h, w = mask.shape
    cam = intrinsics if intrinsics is not None else CameraIntrinsics.from_fov(w, h, hfov_deg=60.0)
    u, v = compute_mask_target_pixel(mask, strategy=point_strategy)
    z_m, z_std = estimate_robust_mask_depth(mask, depth_map, erosion_px=erosion_px)

    x_m = (u - cam.cx) * z_m / cam.fx
    y_m = (v - cam.cy) * z_m / cam.fy
    return TargetWaypoint3D(
        x=float(x_m),
        y=float(y_m),
        z=float(z_m),
        pixel_u=float(u),
        pixel_v=float(v),
        depth_std=float(z_std),
        point_strategy=point_strategy,
    )


def project_3d_to_pixel(
    xyz: tuple[float, float, float] | np.ndarray,
    intrinsics: CameraIntrinsics,
) -> tuple[float, float]:
    """Inverse of pinhole back-projection: project camera-frame (X, Y, Z) to pixel (u, v)."""
    x, y, z = float(xyz[0]), float(xyz[1]), float(xyz[2])
    if z <= 1e-6:
        raise ValueError(f"Depth Z must be positive for projection, got {z}.")
    u = (x * intrinsics.fx / z) + intrinsics.cx
    v = (y * intrinsics.fy / z) + intrinsics.cy
    return (float(u), float(v))


def camera_to_robot_base(
    waypoint: TargetWaypoint3D,
    extrinsics_4x4: np.ndarray,
) -> np.ndarray:
    """Transform a camera-frame 3D waypoint into the robot base frame via 4x4 SE(3) matrix."""
    T = np.asarray(extrinsics_4x4, dtype=np.float64)
    if T.shape != (4, 4):
        raise ValueError(f"Expected 4x4 extrinsics matrix, got shape {T.shape}.")
    p_cam_h = np.array([waypoint.x, waypoint.y, waypoint.z, 1.0], dtype=np.float64)
    p_base_h = T @ p_cam_h
    return p_base_h[:3]
