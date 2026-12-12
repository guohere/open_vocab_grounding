"""End-to-end Open-Vocabulary Grounding -> Segmentation -> 3D Waypoint Pipeline."""

from __future__ import annotations

import time

import numpy as np
from PIL import Image

from ovg.bridge_3d import mask_to_3d_waypoint
from ovg.depth import BaseDepthEstimator
from ovg.detectors import BaseDetector, apply_spatial_reranking
from ovg.segmenters import BaseSegmenter
from ovg.types import CameraIntrinsics, GroundingResult, StageTimings


class OpenVocabGroundingPipeline:
    """Modular pipeline connecting language grounding, pixel segmentation, and 3D projection.

    Pipeline stages:
      1. Open-Vocabulary Detection (`Grounding DINO` / `RF-DETR` / mock)
      2. Optional Spatial-Relational Reranking (ablation flag `use_spatial_rerank`)
      3. Box-Prompted Pixel Segmentation (`SAM 2.1` / `SAM` / local segmenter)
      4. Metric Depth Estimation (`Depth Anything V2` / simulator RGB-D / planar)
      5. 30-Line VLA Bridge (`mask_to_3d_waypoint` -> metric (X, Y, Z) in camera frame)
    """

    def __init__(
        self,
        detector: BaseDetector,
        segmenter: BaseSegmenter,
        depth_estimator: BaseDepthEstimator | None = None,
        use_spatial_rerank: bool = False,
        spatial_weight: float = 0.35,
        point_strategy: str = "interior",
        box_threshold: float = 0.25,
        text_threshold: float = 0.20,
    ) -> None:
        self.detector = detector
        self.segmenter = segmenter
        self.depth_estimator = depth_estimator
        self.use_spatial_rerank = use_spatial_rerank
        self.spatial_weight = spatial_weight
        self.point_strategy = point_strategy
        self.box_threshold = box_threshold
        self.text_threshold = text_threshold

    def run(
        self,
        image: Image.Image,
        prompt: str,
        depth_map: np.ndarray | None = None,
        intrinsics: CameraIntrinsics | None = None,
        box_threshold: float | None = None,
        text_threshold: float | None = None,
    ) -> GroundingResult:
        """Execute full grounding pipeline for a single (image, prompt) query."""
        rgb = image.convert("RGB")
        timings = StageTimings()
        b_thresh = self.box_threshold if box_threshold is None else box_threshold
        t_thresh = self.text_threshold if text_threshold is None else text_threshold

        # Stage 1: Open-Vocabulary Detection
        t0 = time.perf_counter()
        detections = self.detector.detect(
            rgb,
            prompt,
            box_threshold=b_thresh,
            text_threshold=t_thresh,
        )
        if self.use_spatial_rerank and len(detections) > 1:
            detections = apply_spatial_reranking(
                detections,
                prompt=prompt,
                image_width=rgb.width,
                image_height=rgb.height,
                spatial_weight=self.spatial_weight,
            )
        timings.detect_ms = (time.perf_counter() - t0) * 1000.0

        if not detections:
            return GroundingResult(
                prompt=prompt,
                detections=[],
                selected_detection=None,
                segmentation=None,
                waypoint_3d=None,
                depth_map=depth_map,
                timings=timings,
                metadata={
                    "detector": self.detector.name,
                    "segmenter": self.segmenter.name,
                    "spatial_rerank": self.use_spatial_rerank,
                },
            )

        selected = detections[0]

        # Stage 2: Box-Prompted Pixel Segmentation (SAM 2.1 / SAM)
        t1 = time.perf_counter()
        seg_results = self.segmenter.segment(rgb, [selected.box])
        segmentation = seg_results[0] if seg_results else None
        timings.segment_ms = (time.perf_counter() - t1) * 1000.0

        # Stage 3: Metric Depth Estimation (use supplied simulator depth if provided)
        resolved_depth = depth_map
        if resolved_depth is None and self.depth_estimator is not None:
            t2 = time.perf_counter()
            resolved_depth = self.depth_estimator.estimate(rgb)
            timings.depth_ms = (time.perf_counter() - t2) * 1000.0

        # Stage 4: 30-Line VLA Bridge (Mask + Depth -> Metric 3D Waypoint)
        waypoint_3d = None
        if (
            segmentation is not None
            and segmentation.area_px > 0
            and resolved_depth is not None
        ):
            t3 = time.perf_counter()
            waypoint_3d = mask_to_3d_waypoint(
                mask=segmentation.mask,
                depth_map=resolved_depth,
                intrinsics=intrinsics,
                point_strategy=self.point_strategy,
            )
            timings.project_ms = (time.perf_counter() - t3) * 1000.0

        return GroundingResult(
            prompt=prompt,
            detections=detections,
            selected_detection=selected,
            segmentation=segmentation,
            waypoint_3d=waypoint_3d,
            depth_map=resolved_depth,
            timings=timings,
            metadata={
                "detector": self.detector.name,
                "segmenter": self.segmenter.name,
                "depth_estimator": None if self.depth_estimator is None else self.depth_estimator.name,
                "spatial_rerank": self.use_spatial_rerank,
            },
        )
