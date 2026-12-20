"""End-to-end Open-Vocabulary Grounding -> Segmentation -> 3D Waypoint Pipeline."""

from __future__ import annotations

import time
from typing import Literal

import numpy as np
from PIL import Image

from ovg.bridge_3d import mask_to_3d_waypoint
from ovg.depth import BaseDepthEstimator
from ovg.detectors import BaseDetector, apply_spatial_reranking
from ovg.segmenters import BaseSegmenter
from ovg.types import CameraIntrinsics, Detection, GroundingResult, StageTimings

DepthMode = Literal["monocular_rgb", "oracle_rgbd", "auto"]


def _sync_cuda_if_available() -> None:
    """Synchronize CUDA stream so per-stage timings reflect true GPU kernel latency."""
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except ImportError:
        pass


class OpenVocabGroundingPipeline:
    """Modular pipeline connecting language grounding, pixel segmentation, and 3D projection.

    Explicitly separates two 3D depth modes so oracle RGB-D depth is never confused with
    monocular depth estimation:
      - `depth_mode="monocular_rgb"`: Always runs `self.depth_estimator` (e.g. Depth Anything V2)
        on the RGB frame and ignores any ground-truth `depth_map` passed in.
      - `depth_mode="oracle_rgbd"`: Uses the provided ground-truth/sensor `depth_map` directly
        (isolates 2D grounding + SAM mask + interior-pole bridge error).
      - `depth_mode="auto"`: Uses `depth_map` if supplied, otherwise `self.depth_estimator`.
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
        candidate_threshold: float | None = None,
        depth_mode: DepthMode = "auto",
    ) -> None:
        self.detector = detector
        self.segmenter = segmenter
        self.depth_estimator = depth_estimator
        self.use_spatial_rerank = use_spatial_rerank
        self.spatial_weight = spatial_weight
        self.point_strategy = point_strategy
        self.box_threshold = box_threshold
        self.text_threshold = text_threshold
        # Optional lower threshold used when collecting multi-box candidates for spatial reranking
        self.candidate_threshold = candidate_threshold
        self.depth_mode = depth_mode

    def warmup(
        self,
        image: Image.Image | None = None,
        prompt: str = "object",
        num_iters: int = 2,
    ) -> None:
        """Run warmup forward passes so CUDA kernels & cuDNN autotuners settle before timing."""
        rgb = (
            image.convert("RGB")
            if image is not None
            else Image.fromarray(np.full((320, 480, 3), 128, dtype=np.uint8))
        )
        for _ in range(max(1, num_iters)):
            _ = self.run(rgb, prompt, depth_mode="monocular_rgb")
        _sync_cuda_if_available()

    def _resolve_depth(
        self,
        rgb: Image.Image,
        oracle_depth_map: np.ndarray | None,
        mode: DepthMode,
        intrinsics: CameraIntrinsics | None = None,
    ) -> tuple[np.ndarray | None, float, str]:
        if mode == "oracle_rgbd":
            return oracle_depth_map, 0.0, "oracle_rgbd"
        if mode == "monocular_rgb":
            if self.depth_estimator is None:
                return None, 0.0, "none"
            _sync_cuda_if_available()
            t0 = time.perf_counter()
            pred = self.depth_estimator.predict(rgb, intrinsics=intrinsics)
            _sync_cuda_if_available()
            return pred, (time.perf_counter() - t0) * 1000.0, "monocular_rgb"
        # auto mode
        if oracle_depth_map is not None:
            return oracle_depth_map, 0.0, "oracle_rgbd"
        if self.depth_estimator is not None:
            _sync_cuda_if_available()
            t0 = time.perf_counter()
            pred = self.depth_estimator.predict(rgb, intrinsics=intrinsics)
            _sync_cuda_if_available()
            return pred, (time.perf_counter() - t0) * 1000.0, "monocular_rgb"
        return None, 0.0, "none"

    def run_from_detections(
        self,
        image: Image.Image,
        prompt: str,
        detections: list[Detection],
        detect_ms: float = 0.0,
        depth_map: np.ndarray | None = None,
        precomputed_mono_depth: np.ndarray | None = None,
        precomputed_depth_ms: float = 0.0,
        intrinsics: CameraIntrinsics | None = None,
        depth_mode: DepthMode | None = None,
        use_spatial_rerank: bool | None = None,
        box_threshold: float | None = None,
    ) -> GroundingResult:
        """Complete segmentation + 3D projection from precomputed candidate detections.

        Used by the single-pass cached spatial ablation so Raw vs. + Spatial Rerank share
        the exact same GPU detector forward pass with zero duplicate inference cost.
        """
        rgb = image.convert("RGB")
        timings = StageTimings(detect_ms=detect_ms)
        rerank_flag = self.use_spatial_rerank if use_spatial_rerank is None else use_spatial_rerank
        b_thresh = self.box_threshold if box_threshold is None else box_threshold
        active_depth_mode = self.depth_mode if depth_mode is None else depth_mode

        raw_sorted = sorted(
            detections,
            key=lambda d: d.raw_score if d.raw_score is not None else d.score,
            reverse=True,
        )
        raw_above = [
            d for d in raw_sorted if (d.raw_score if d.raw_score is not None else d.score) >= b_thresh
        ]

        if rerank_flag:
            candidates = list(raw_sorted)
            if len(candidates) > 1:
                final_dets = apply_spatial_reranking(
                    candidates,
                    prompt=prompt,
                    image_width=rgb.width,
                    image_height=rgb.height,
                    spatial_weight=self.spatial_weight,
                )
            else:
                final_dets = raw_above
            # Require at least one detection above box_threshold in raw scores so lowering
            # candidate_threshold never fabricates detections from pure background noise.
            if not raw_above:
                final_dets = []
        else:
            final_dets = raw_above

        raw_top1 = raw_above[0] if raw_above else None
        final_top1 = final_dets[0] if final_dets else None
        rerank_changed_top1 = (
            rerank_flag
            and raw_top1 is not None
            and final_top1 is not None
            and raw_top1.box != final_top1.box
        )

        if not final_dets:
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
                    "spatial_rerank": rerank_flag,
                    "depth_mode": active_depth_mode,
                    "num_raw_candidates": len(raw_sorted),
                    "rerank_changed_top1": False,
                },
            )

        selected = final_dets[0]

        # Stage 2: Box-Prompted Pixel Segmentation
        _sync_cuda_if_available()
        t1 = time.perf_counter()
        seg_results = self.segmenter.segment(rgb, [selected.box])
        _sync_cuda_if_available()
        segmentation = seg_results[0] if seg_results else None
        timings.segment_ms = (time.perf_counter() - t1) * 1000.0

        # Stage 3: Metric Depth Resolution
        if active_depth_mode == "monocular_rgb" and precomputed_mono_depth is not None:
            resolved_depth = precomputed_mono_depth
            timings.depth_ms = precomputed_depth_ms
            depth_source = "monocular_rgb"
        else:
            resolved_depth, d_ms, depth_source = self._resolve_depth(
                rgb,
                oracle_depth_map=depth_map,
                mode=active_depth_mode,
                intrinsics=intrinsics,
            )
            timings.depth_ms = d_ms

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
            detections=final_dets,
            selected_detection=selected,
            segmentation=segmentation,
            waypoint_3d=waypoint_3d,
            depth_map=resolved_depth,
            timings=timings,
            metadata={
                "detector": self.detector.name,
                "segmenter": self.segmenter.name,
                "depth_estimator": None if self.depth_estimator is None else self.depth_estimator.name,
                "depth_source": depth_source,
                "spatial_rerank": rerank_flag,
                "num_raw_candidates": len(raw_sorted),
                "rerank_changed_top1": rerank_changed_top1,
            },
        )

    def run(
        self,
        image: Image.Image,
        prompt: str,
        depth_map: np.ndarray | None = None,
        intrinsics: CameraIntrinsics | None = None,
        box_threshold: float | None = None,
        text_threshold: float | None = None,
        depth_mode: DepthMode | None = None,
    ) -> GroundingResult:
        """Execute full grounding pipeline for a single (image, prompt) query."""
        rgb = image.convert("RGB")
        b_thresh = self.box_threshold if box_threshold is None else box_threshold
        t_thresh = self.text_threshold if text_threshold is None else text_threshold
        detect_thresh = (
            min(b_thresh, self.candidate_threshold)
            if (self.use_spatial_rerank and self.candidate_threshold is not None)
            else b_thresh
        )

        _sync_cuda_if_available()
        t0 = time.perf_counter()
        detections = self.detector.detect(
            rgb,
            prompt,
            box_threshold=detect_thresh,
            text_threshold=t_thresh,
        )
        _sync_cuda_if_available()
        detect_ms = (time.perf_counter() - t0) * 1000.0

        return self.run_from_detections(
            image=rgb,
            prompt=prompt,
            detections=detections,
            detect_ms=detect_ms,
            depth_map=depth_map,
            intrinsics=intrinsics,
            depth_mode=depth_mode,
            box_threshold=b_thresh,
        )
