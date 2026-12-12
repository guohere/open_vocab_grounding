"""Quantitative grounding metrics, dual-mode 3D error, and counterfactual failure taxonomy."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from ovg.bridge_3d import mask_to_3d_waypoint
from ovg.types import BoundingBox, CounterfactualSample, GroundingResult


def box_iou(box_a: BoundingBox | None, box_b: BoundingBox | None) -> float:
    """Compute Intersection-over-Union (IoU) between two 2D bounding boxes."""
    if box_a is None or box_b is None:
        return 0.0
    ix1 = max(box_a.x1, box_b.x1)
    iy1 = max(box_a.y1, box_b.y1)
    ix2 = min(box_a.x2, box_b.x2)
    iy2 = min(box_a.y2, box_b.y2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = box_a.area + box_b.area - inter
    if union <= 1e-9:
        return 0.0
    return float(inter / union)


def mask_iou(mask_a: np.ndarray | None, mask_b: np.ndarray | None) -> float:
    """Compute binary Mask IoU between two (H, W) boolean masks."""
    if mask_a is None or mask_b is None:
        return 0.0
    a = np.asarray(mask_a, dtype=bool)
    b = np.asarray(mask_b, dtype=bool)
    if a.shape != b.shape:
        raise ValueError(f"Mask shape mismatch: {a.shape} vs {b.shape}")
    inter = int(np.logical_and(a, b).sum())
    union = int(np.logical_or(a, b).sum())
    if union == 0:
        return 0.0
    return float(inter / union)


def center_point_error_px(
    pred_xy: tuple[float, float] | None,
    gt_xy: tuple[float, float],
) -> float | None:
    """Euclidean distance in pixels between predicted target point and GT center."""
    if pred_xy is None:
        return None
    dx = float(pred_xy[0] - gt_xy[0])
    dy = float(pred_xy[1] - gt_xy[1])
    return float(np.hypot(dx, dy))


def waypoint_3d_error_m(
    pred_xyz: tuple[float, float, float] | np.ndarray | None,
    gt_xyz: tuple[float, float, float] | np.ndarray | None,
) -> float | None:
    """Euclidean 3D waypoint error in meters."""
    if pred_xyz is None or gt_xyz is None:
        return None
    p = np.asarray(pred_xyz, dtype=np.float64)
    g = np.asarray(gt_xyz, dtype=np.float64)
    return float(np.linalg.norm(p - g))


def depth_abs_rel(
    pred_depth: np.ndarray | None,
    gt_depth: np.ndarray | None,
    mask: np.ndarray | None = None,
) -> float | None:
    """Compute standard AbsRel = mean(|d_pred - d_gt| / d_gt) on valid pixels (optionally masked)."""
    if pred_depth is None or gt_depth is None:
        return None
    p = np.asarray(pred_depth, dtype=np.float64)
    g = np.asarray(gt_depth, dtype=np.float64)
    if p.shape != g.shape:
        return None
    valid = np.isfinite(p) & np.isfinite(g) & (g > 1e-3) & (p > 1e-3)
    if mask is not None:
        valid = valid & np.asarray(mask, dtype=bool)
    if not valid.any():
        return None
    return float(np.mean(np.abs(p[valid] - g[valid]) / g[valid]))


def scale_align_depth_map(
    pred_depth: np.ndarray,
    gt_depth: np.ndarray,
) -> np.ndarray:
    """Median-scale-align a monocular depth map to the GT depth frame (standard monocular eval)."""
    p = np.asarray(pred_depth, dtype=np.float64)
    g = np.asarray(gt_depth, dtype=np.float64)
    valid = np.isfinite(p) & np.isfinite(g) & (p > 1e-3) & (g > 1e-3)
    if not valid.any():
        return p.astype(np.float32)
    scale = float(np.median(g[valid]) / np.median(p[valid]))
    return (p * scale).astype(np.float32)


@dataclass
class CounterfactualPairMetrics:
    """Detailed evaluation metrics for a single counterfactual pair (Prompt A vs Prompt B).

    Explicitly separates 3D waypoint error into:
      - `waypoint_err_oracle_*_m`: Oracle RGB-D Mode (predicted SAM mask + GT depth map)
      - `waypoint_err_mono_*_m`: Monocular RGB-Only Mode (predicted SAM mask + DepthAnythingV2)
      - `waypoint_err_mono_aligned_*_m`: Median-scale-aligned monocular depth (isolates relative geometry)
    """

    sample_id: str
    domain: str
    subset: str
    corruption: str
    severity: int
    prompt_a: str
    prompt_b: str
    box_iou_a: float
    box_iou_b: float
    mask_iou_a: float | None
    mask_iou_b: float | None
    center_err_a_px: float | None
    center_err_b_px: float | None
    # Dual-mode 3D errors (meters)
    waypoint_err_oracle_a_m: float | None
    waypoint_err_oracle_b_m: float | None
    waypoint_err_mono_a_m: float | None
    waypoint_err_mono_b_m: float | None
    waypoint_err_mono_aligned_a_m: float | None
    waypoint_err_mono_aligned_b_m: float | None
    depth_abs_rel_a: float | None
    depth_abs_rel_b: float | None
    # Backward-compatible alias (set to mono if available, else oracle)
    waypoint_err_a_m: float | None
    waypoint_err_b_m: float | None
    target_shift_px: float | None
    target_shift_3d_m: float | None
    switched: bool
    failure_mode: str
    total_ms_a: float
    total_ms_b: float
    # Reranker trigger telemetry
    num_candidates_a: int = 0
    num_candidates_b: int = 0
    rerank_changed_a: bool = False
    rerank_changed_b: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def classify_counterfactual_outcome(
    iou_aa: float,
    iou_ab: float,
    iou_ba: float,
    iou_bb: float,
    found_a: bool,
    found_b: bool,
    iou_threshold: float = 0.5,
) -> tuple[bool, str]:
    """Classify counterfactual switching into an interpretable 6-way failure taxonomy."""
    if not found_a or not found_b:
        return (False, "missed_detection")

    a_hits_a = iou_aa >= iou_threshold and iou_aa > iou_ab
    b_hits_b = iou_bb >= iou_threshold and iou_bb > iou_ba
    if a_hits_a and b_hits_b:
        return (True, "correct_switch")

    a_closer_to_a = iou_aa > iou_ab and iou_aa >= 0.25
    b_closer_to_a = iou_ba > iou_bb and iou_ba >= 0.25
    if a_closer_to_a and b_closer_to_a:
        return (False, "collapse_to_a")

    a_closer_to_b = iou_ab > iou_aa and iou_ab >= 0.25
    b_closer_to_b = iou_bb > iou_ba and iou_bb >= 0.25
    if a_closer_to_b and b_closer_to_b:
        return (False, "collapse_to_b")

    if a_closer_to_b and b_closer_to_a:
        return (False, "swapped_targets")

    return (False, "low_iou")


def _compute_dual_3d_errors(
    res: GroundingResult,
    gt_waypoint_3d: tuple[float, float, float] | None,
    gt_depth_map: np.ndarray | None,
    mono_depth_map: np.ndarray | None,
    intrinsics: Any,
    point_strategy: str = "interior",
) -> tuple[float | None, float | None, float | None, float | None]:
    """Compute (oracle_rgbd_err_m, mono_rgb_err_m, mono_aligned_err_m, depth_abs_rel)."""
    if res.segmentation is None or res.segmentation.area_px == 0:
        return (None, None, None, None)

    mask = res.segmentation.mask
    oracle_err = None
    if gt_waypoint_3d is not None and gt_depth_map is not None:
        try:
            wp_oracle = mask_to_3d_waypoint(
                mask, gt_depth_map, intrinsics=intrinsics, point_strategy=point_strategy
            )
            oracle_err = waypoint_3d_error_m(wp_oracle.as_array(), gt_waypoint_3d)
        except ValueError:
            oracle_err = None

    mono_err = None
    mono_aligned_err = None
    abs_rel = None
    if mono_depth_map is not None:
        if gt_waypoint_3d is not None:
            try:
                wp_mono = mask_to_3d_waypoint(
                    mask, mono_depth_map, intrinsics=intrinsics, point_strategy=point_strategy
                )
                mono_err = waypoint_3d_error_m(wp_mono.as_array(), gt_waypoint_3d)
            except ValueError:
                mono_err = None
        if gt_depth_map is not None:
            abs_rel = depth_abs_rel(mono_depth_map, gt_depth_map, mask=mask)
            if gt_waypoint_3d is not None:
                try:
                    aligned_d = scale_align_depth_map(mono_depth_map, gt_depth_map)
                    wp_aligned = mask_to_3d_waypoint(
                        mask, aligned_d, intrinsics=intrinsics, point_strategy=point_strategy
                    )
                    mono_aligned_err = waypoint_3d_error_m(wp_aligned.as_array(), gt_waypoint_3d)
                except ValueError:
                    mono_aligned_err = None

    return (oracle_err, mono_err, mono_aligned_err, abs_rel)


def evaluate_counterfactual_pair(
    sample: CounterfactualSample,
    res_a: GroundingResult,
    res_b: GroundingResult,
    corruption: str = "clean",
    severity: int = 0,
    iou_threshold: float = 0.5,
    mono_depth_map: np.ndarray | None = None,
    subset: str = "all",
    point_strategy: str = "interior",
) -> CounterfactualPairMetrics:
    """Evaluate a pair of GroundingResults (A, B) against a CounterfactualSample."""
    pred_box_a = res_a.selected_detection.box if res_a.selected_detection else None
    pred_box_b = res_b.selected_detection.box if res_b.selected_detection else None

    iou_aa = box_iou(pred_box_a, sample.target_a.box)
    iou_ab = box_iou(pred_box_a, sample.target_b.box)
    iou_ba = box_iou(pred_box_b, sample.target_a.box)
    iou_bb = box_iou(pred_box_b, sample.target_b.box)

    pred_mask_a = res_a.segmentation.mask if res_a.segmentation else None
    pred_mask_b = res_b.segmentation.mask if res_b.segmentation else None
    m_iou_a = (
        mask_iou(pred_mask_a, sample.target_a.mask)
        if sample.target_a.mask is not None
        else None
    )
    m_iou_b = (
        mask_iou(pred_mask_b, sample.target_b.mask)
        if sample.target_b.mask is not None
        else None
    )

    c_err_a = center_point_error_px(res_a.target_xy, sample.target_a.center)
    c_err_b = center_point_error_px(res_b.target_xy, sample.target_b.center)

    # Resolve monocular depth map if pipeline ran in monocular_rgb mode
    resolved_mono_a = (
        mono_depth_map
        if mono_depth_map is not None
        else (res_a.depth_map if res_a.metadata.get("depth_source") == "monocular_rgb" else None)
    )
    resolved_mono_b = (
        mono_depth_map
        if mono_depth_map is not None
        else (res_b.depth_map if res_b.metadata.get("depth_source") == "monocular_rgb" else None)
    )

    o_err_a, m_err_a, ma_err_a, ar_a = _compute_dual_3d_errors(
        res_a,
        sample.target_a.waypoint_3d,
        sample.depth_map,
        resolved_mono_a,
        sample.intrinsics,
        point_strategy=point_strategy,
    )
    o_err_b, m_err_b, ma_err_b, ar_b = _compute_dual_3d_errors(
        res_b,
        sample.target_b.waypoint_3d,
        sample.depth_map,
        resolved_mono_b,
        sample.intrinsics,
        point_strategy=point_strategy,
    )

    # Primary waypoint error follows the pipeline's actual output waypoint
    wp_a = res_a.waypoint_3d.as_array() if res_a.waypoint_3d is not None else None
    wp_b = res_b.waypoint_3d.as_array() if res_b.waypoint_3d is not None else None
    w_err_a = waypoint_3d_error_m(wp_a, sample.target_a.waypoint_3d)
    w_err_b = waypoint_3d_error_m(wp_b, sample.target_b.waypoint_3d)

    shift_px = (
        float(np.hypot(res_a.target_xy[0] - res_b.target_xy[0], res_a.target_xy[1] - res_b.target_xy[1]))
        if (res_a.target_xy is not None and res_b.target_xy is not None)
        else None
    )
    shift_3d = (
        float(np.linalg.norm(wp_a - wp_b))
        if (wp_a is not None and wp_b is not None)
        else None
    )

    switched, failure_mode = classify_counterfactual_outcome(
        iou_aa=iou_aa,
        iou_ab=iou_ab,
        iou_ba=iou_ba,
        iou_bb=iou_bb,
        found_a=res_a.found,
        found_b=res_b.found,
        iou_threshold=iou_threshold,
    )

    def _r4(val: float | None) -> float | None:
        return None if val is None else round(float(val), 4)

    return CounterfactualPairMetrics(
        sample_id=sample.sample_id,
        domain=sample.domain,
        subset=subset,
        corruption=corruption,
        severity=severity,
        prompt_a=sample.target_a.prompt,
        prompt_b=sample.target_b.prompt,
        box_iou_a=round(iou_aa, 4),
        box_iou_b=round(iou_bb, 4),
        mask_iou_a=_r4(m_iou_a),
        mask_iou_b=_r4(m_iou_b),
        center_err_a_px=None if c_err_a is None else round(c_err_a, 2),
        center_err_b_px=None if c_err_b is None else round(c_err_b, 2),
        waypoint_err_oracle_a_m=_r4(o_err_a),
        waypoint_err_oracle_b_m=_r4(o_err_b),
        waypoint_err_mono_a_m=_r4(m_err_a),
        waypoint_err_mono_b_m=_r4(m_err_b),
        waypoint_err_mono_aligned_a_m=_r4(ma_err_a),
        waypoint_err_mono_aligned_b_m=_r4(ma_err_b),
        depth_abs_rel_a=_r4(ar_a),
        depth_abs_rel_b=_r4(ar_b),
        waypoint_err_a_m=_r4(w_err_a),
        waypoint_err_b_m=_r4(w_err_b),
        target_shift_px=None if shift_px is None else round(shift_px, 2),
        target_shift_3d_m=_r4(shift_3d),
        switched=switched,
        failure_mode=failure_mode,
        total_ms_a=round(res_a.timings.total_ms, 2),
        total_ms_b=round(res_b.timings.total_ms, 2),
        num_candidates_a=int(res_a.metadata.get("num_raw_candidates", len(res_a.detections))),
        num_candidates_b=int(res_b.metadata.get("num_raw_candidates", len(res_b.detections))),
        rerank_changed_a=bool(res_a.metadata.get("rerank_changed_top1", False)),
        rerank_changed_b=bool(res_b.metadata.get("rerank_changed_top1", False)),
    )


def _safe_mean(values: list[float | None]) -> float | None:
    valid = [v for v in values if v is not None]
    if not valid:
        return None
    return round(float(np.mean(valid)), 4)


def aggregate_pair_metrics(records: list[CounterfactualPairMetrics]) -> dict[str, Any]:
    """Aggregate per-pair metrics including dual-mode 3D errors and reranker trigger rates."""
    n = len(records)
    if n == 0:
        return {"num_pairs": 0}

    box_ious = [r.box_iou_a for r in records] + [r.box_iou_b for r in records]
    mask_ious = [r.mask_iou_a for r in records] + [r.mask_iou_b for r in records]
    center_errs = [r.center_err_a_px for r in records] + [r.center_err_b_px for r in records]
    wp_errs = [r.waypoint_err_a_m for r in records] + [r.waypoint_err_b_m for r in records]
    oracle_errs = [r.waypoint_err_oracle_a_m for r in records] + [
        r.waypoint_err_oracle_b_m for r in records
    ]
    mono_errs = [r.waypoint_err_mono_a_m for r in records] + [
        r.waypoint_err_mono_b_m for r in records
    ]
    mono_aligned_errs = [r.waypoint_err_mono_aligned_a_m for r in records] + [
        r.waypoint_err_mono_aligned_b_m for r in records
    ]
    abs_rels = [r.depth_abs_rel_a for r in records] + [r.depth_abs_rel_b for r in records]
    latencies = [r.total_ms_a for r in records] + [r.total_ms_b for r in records]

    # Prompt-level rerank & candidate telemetry (2 prompts per pair)
    cand_counts = [r.num_candidates_a for r in records] + [r.num_candidates_b for r in records]
    rerank_flips = [r.rerank_changed_a for r in records] + [r.rerank_changed_b for r in records]
    pair_rerank_flips = [r.rerank_changed_a or r.rerank_changed_b for r in records]

    modes = Counter(r.failure_mode for r in records)
    csa = float(np.mean([1.0 if r.switched else 0.0 for r in records]))

    return {
        "num_pairs": n,
        "counterfactual_switch_acc": round(csa, 4),
        "mean_box_iou": _safe_mean(box_ious),
        "mean_mask_iou": _safe_mean(mask_ious),
        "mean_center_err_px": _safe_mean(center_errs),
        "mean_waypoint_err_m": _safe_mean(wp_errs),
        "mean_waypoint_err_oracle_rgbd_m": _safe_mean(oracle_errs),
        "mean_waypoint_err_mono_rgb_m": _safe_mean(mono_errs),
        "mean_waypoint_err_mono_aligned_m": _safe_mean(mono_aligned_errs),
        "mean_depth_abs_rel": _safe_mean(abs_rels),
        "mean_latency_ms": _safe_mean(latencies),
        "multi_candidate_prompt_rate": round(float(np.mean([c >= 2 for c in cand_counts])), 4),
        "rerank_prompt_trigger_rate": round(float(np.mean(rerank_flips)), 4),
        "rerank_pair_trigger_rate": round(float(np.mean(pair_rerank_flips)), 4),
        "failure_modes": dict(modes),
    }
