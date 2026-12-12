"""Core data structures for open-vocabulary grounding, segmentation, and 3D projection."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass(frozen=True)
class BoundingBox:
    """Axis-aligned 2D bounding box in pixel coordinates [x1, y1, x2, y2]."""

    x1: float
    y1: float
    x2: float
    y2: float

    def __post_init__(self) -> None:
        if self.x2 < self.x1 or self.y2 < self.y1:
            raise ValueError(
                f"Invalid bounding box coordinates: ({self.x1}, {self.y1}, {self.x2}, {self.y2})"
            )

    @property
    def width(self) -> float:
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        return self.y2 - self.y1

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) / 2.0, (self.y1 + self.y2) / 2.0)

    def as_list(self) -> list[float]:
        return [self.x1, self.y1, self.x2, self.y2]

    def clip(self, width: int, height: int) -> BoundingBox:
        x1 = float(np.clip(self.x1, 0, width))
        y1 = float(np.clip(self.y1, 0, height))
        x2 = float(np.clip(self.x2, x1, width))
        y2 = float(np.clip(self.y2, y1, height))
        return BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2)

    def to_dict(self) -> dict[str, float]:
        return {"x1": self.x1, "y1": self.y1, "x2": self.x2, "y2": self.y2}


@dataclass(frozen=True)
class Detection:
    """Single object detection returned by an open-vocabulary or closed-set detector."""

    box: BoundingBox
    score: float
    label: str
    raw_score: float | None = None
    spatial_bonus: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "box": self.box.to_dict(),
            "score": float(self.score),
            "label": self.label,
            "raw_score": None if self.raw_score is None else float(self.raw_score),
            "spatial_bonus": float(self.spatial_bonus),
        }


@dataclass
class SegmentationResult:
    """Binary pixel mask predicted for a given bounding box."""

    mask: np.ndarray  # shape (H, W), dtype=bool
    iou_score: float
    box: BoundingBox

    def __post_init__(self) -> None:
        self.mask = np.asarray(self.mask, dtype=bool)
        if self.mask.ndim != 2:
            raise ValueError(f"Expected 2D mask (H, W), got shape {self.mask.shape}")

    @property
    def area_px(self) -> int:
        return int(self.mask.sum())


@dataclass(frozen=True)
class CameraIntrinsics:
    """Pinhole camera intrinsic matrix parameters in pixels.

    Back-projection from pixel (u, v) and metric depth Z (meters):
        X = (u - cx) * Z / fx
        Y = (v - cy) * Z / fy
    """

    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int

    @classmethod
    def from_fov(cls, width: int, height: int, hfov_deg: float = 60.0) -> CameraIntrinsics:
        """Create a symmetric pinhole camera model from horizontal FoV (degrees)."""
        hfov_rad = np.deg2rad(hfov_deg)
        fx = float(width / (2.0 * np.tan(hfov_rad / 2.0)))
        return cls(
            fx=fx,
            fy=fx,
            cx=width / 2.0,
            cy=height / 2.0,
            width=width,
            height=height,
        )


@dataclass(frozen=True)
class TargetWaypoint3D:
    """Metric 3D target waypoint in the camera optical frame (Right-Down-Forward).

    Conventions (OpenCV / robotics optical frame):
      +X: right of camera center (meters)
      +Y: down from camera center (meters)
      +Z: forward depth from camera optical center (meters)
    """

    x: float
    y: float
    z: float
    pixel_u: float
    pixel_v: float
    depth_std: float
    point_strategy: str

    def as_array(self) -> np.ndarray:
        return np.array([self.x, self.y, self.z], dtype=np.float64)

    def to_dict(self) -> dict[str, Any]:
        return {
            "x": round(float(self.x), 4),
            "y": round(float(self.y), 4),
            "z": round(float(self.z), 4),
            "pixel_u": round(float(self.pixel_u), 2),
            "pixel_v": round(float(self.pixel_v), 2),
            "depth_std": round(float(self.depth_std), 4),
            "point_strategy": self.point_strategy,
        }


@dataclass
class StageTimings:
    """Per-stage latency telemetry in milliseconds."""

    detect_ms: float = 0.0
    segment_ms: float = 0.0
    depth_ms: float = 0.0
    project_ms: float = 0.0

    @property
    def total_ms(self) -> float:
        return self.detect_ms + self.segment_ms + self.depth_ms + self.project_ms

    def to_dict(self) -> dict[str, float]:
        return {
            "detect_ms": round(self.detect_ms, 2),
            "segment_ms": round(self.segment_ms, 2),
            "depth_ms": round(self.depth_ms, 2),
            "project_ms": round(self.project_ms, 2),
            "total_ms": round(self.total_ms, 2),
        }


@dataclass
class GroundingResult:
    """Full output of Text Prompt -> Detection -> Segmentation -> 3D Waypoint."""

    prompt: str
    detections: list[Detection]
    selected_detection: Detection | None
    segmentation: SegmentationResult | None
    waypoint_3d: TargetWaypoint3D | None
    depth_map: np.ndarray | None
    timings: StageTimings = field(default_factory=StageTimings)
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def found(self) -> bool:
        return self.selected_detection is not None

    @property
    def target_xy(self) -> tuple[float, float] | None:
        if self.waypoint_3d is not None:
            return (self.waypoint_3d.pixel_u, self.waypoint_3d.pixel_v)
        if self.selected_detection is not None:
            return self.selected_detection.box.center
        return None


@dataclass
class GroundTruthTarget:
    """Ground-truth annotation for a single promptable target in an image."""

    prompt: str
    box: BoundingBox
    mask: np.ndarray | None = None
    waypoint_3d: tuple[float, float, float] | None = None
    category: str = ""
    spatial_tag: str = ""

    @property
    def center(self) -> tuple[float, float]:
        if self.mask is not None and self.mask.any():
            ys, xs = np.nonzero(self.mask)
            return (float(xs.mean()), float(ys.mean()))
        return self.box.center


@dataclass
class CounterfactualSample:
    """One image paired with two opposing prompts (A vs B) for counterfactual evaluation."""

    sample_id: str
    image: Any  # PIL.Image.Image
    target_a: GroundTruthTarget
    target_b: GroundTruthTarget
    depth_map: np.ndarray | None = None
    intrinsics: CameraIntrinsics | None = None
    domain: str = "synthetic_quarry"
    notes: str = ""
