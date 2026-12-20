"""Open-Vocabulary Grounding, Segmentation & Language-to-Coords (Project 3)."""

from ovg.bridge_3d import (
    camera_to_robot_base,
    compute_mask_target_pixel,
    estimate_robust_mask_depth,
    mask_to_3d_waypoint,
    project_3d_to_pixel,
)
from ovg.depth import (
    DEPTH_PRO_2_VARIANTS,
    BaseDepthEstimator,
    DepthAnythingV2Estimator,
    DepthPro2Estimator,
    GroundTruthDepthEstimator,
    SyntheticPlanarDepthEstimator,
    sanitize_depth_map,
)
from ovg.detectors import (
    BaseDetector,
    GroundingDINODetector,
    RFDETRDetector,
    SpatialColorMockDetector,
    apply_spatial_reranking,
    has_explicit_spatial_cue,
    parse_spatial_cues,
)
from ovg.pipeline import OpenVocabGroundingPipeline
from ovg.segmenters import BaseSegmenter, LocalContrastSegmenter, SAM2Segmenter
from ovg.tracking import (
    ExperimentTracker,
    flatten_ablation_metrics,
    flatten_report_metrics,
    get_git_sha,
)
from ovg.types import (
    BoundingBox,
    CameraIntrinsics,
    CounterfactualSample,
    Detection,
    GroundingResult,
    GroundTruthTarget,
    SegmentationResult,
    StageTimings,
    TargetWaypoint3D,
)

__all__ = [
    "BaseDepthEstimator",
    "BaseDetector",
    "BaseSegmenter",
    "BoundingBox",
    "CameraIntrinsics",
    "CounterfactualSample",
    "DEPTH_PRO_2_VARIANTS",
    "DepthAnythingV2Estimator",
    "DepthPro2Estimator",
    "Detection",
    "ExperimentTracker",
    "GroundingDINODetector",
    "GroundingResult",
    "GroundTruthDepthEstimator",
    "GroundTruthTarget",
    "LocalContrastSegmenter",
    "OpenVocabGroundingPipeline",
    "RFDETRDetector",
    "SAM2Segmenter",
    "SegmentationResult",
    "SpatialColorMockDetector",
    "StageTimings",
    "SyntheticPlanarDepthEstimator",
    "TargetWaypoint3D",
    "apply_spatial_reranking",
    "camera_to_robot_base",
    "compute_mask_target_pixel",
    "estimate_robust_mask_depth",
    "flatten_ablation_metrics",
    "flatten_report_metrics",
    "get_git_sha",
    "has_explicit_spatial_cue",
    "mask_to_3d_waypoint",
    "parse_spatial_cues",
    "project_3d_to_pixel",
    "sanitize_depth_map",
]
