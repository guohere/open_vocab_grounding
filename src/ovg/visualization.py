"""Visual diagnostics: mask/box/3D overlays, counterfactual panels, and robustness charts."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from ovg.metrics import CounterfactualPairMetrics
from ovg.types import BoundingBox, GroundingResult


def render_grounding_overlay(
    image: Image.Image,
    result: GroundingResult,
    gt_box: BoundingBox | None = None,
    mask_color: tuple[int, int, int] = (30, 210, 145),
    title: str | None = None,
) -> Image.Image:
    """Render bounding box, translucent mask, interior target crosshair, and 3D waypoint HUD."""
    rgb = np.asarray(image.convert("RGB")).copy()
    h, w, _ = rgb.shape

    # 1. Translucent segmentation mask + crisp contour
    if result.segmentation is not None and result.segmentation.area_px > 0:
        mask = result.segmentation.mask
        color_arr = np.array(mask_color, dtype=np.float32)
        rgb[mask] = np.clip(0.55 * rgb[mask] + 0.45 * color_arr, 0, 255).astype(np.uint8)
        contours, _ = cv2.findContours(
            mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(rgb, contours, -1, mask_color, thickness=2)

    # 2. Optional dashed-style GT reference box (white)
    if gt_box is not None:
        cv2.rectangle(
            rgb,
            (int(gt_box.x1), int(gt_box.y1)),
            (int(gt_box.x2), int(gt_box.y2)),
            (255, 255, 255),
            thickness=1,
            lineType=cv2.LINE_AA,
        )

    # 3. Predicted bounding box + score badge
    if result.selected_detection is not None:
        det = result.selected_detection
        p1 = (int(det.box.x1), int(det.box.y1))
        p2 = (int(det.box.x2), int(det.box.y2))
        cv2.rectangle(rgb, p1, p2, mask_color, thickness=2, lineType=cv2.LINE_AA)
        badge = f"{det.score:.2f}"
        if result.segmentation is not None:
            badge += f" | seg:{result.segmentation.iou_score:.2f}"
        cv2.putText(
            rgb,
            badge,
            (p1[0], max(18, p1[1] - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            mask_color,
            2,
            cv2.LINE_AA,
        )

    # 4. Target 2D crosshair & 3D waypoint label
    if result.target_xy is not None:
        u, v = int(round(result.target_xy[0])), int(round(result.target_xy[1]))
        cv2.drawMarker(
            rgb, (u, v), (255, 65, 65), markerType=cv2.MARKER_CROSS, markerSize=16, thickness=2
        )
        cv2.circle(rgb, (u, v), 5, (255, 255, 255), thickness=2, lineType=cv2.LINE_AA)

    # 5. Top HUD banner
    banner_h = 46
    hud = np.zeros((banner_h, w, 3), dtype=np.uint8)
    hud[:] = (22, 26, 34)
    header = title or f'Prompt: "{result.prompt}"'
    cv2.putText(
        hud, header[:72], (10, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (240, 244, 248), 1, cv2.LINE_AA
    )

    if result.waypoint_3d is not None:
        wp = result.waypoint_3d
        sub = (
            f"3D Waypoint: ({wp.x:+.2f}, {wp.y:+.2f}, {wp.z:.2f})m | "
            f"2D: ({wp.pixel_u:.0f}, {wp.pixel_v:.0f}) | {result.timings.total_ms:.1f}ms"
        )
        sub_color = (120, 235, 180)
    elif result.found:
        sub = f"2D Center: ({result.target_xy[0]:.0f}, {result.target_xy[1]:.0f}) | {result.timings.total_ms:.1f}ms"
        sub_color = (240, 210, 110)
    else:
        sub = f"NO DETECTION | {result.timings.total_ms:.1f}ms"
        sub_color = (255, 105, 105)

    cv2.putText(
        hud, sub[:82], (10, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.44, sub_color, 1, cv2.LINE_AA
    )
    return Image.fromarray(np.vstack([hud, rgb]))


def render_depth_heatmap(depth_map: np.ndarray) -> Image.Image:
    """Convert a float depth map (meters) into a perceptually uniform Turbo RGB heatmap."""
    d = np.asarray(depth_map, dtype=np.float32)
    valid = d[np.isfinite(d) & (d > 0)]
    if valid.size == 0:
        return Image.fromarray(np.zeros((*d.shape, 3), dtype=np.uint8))
    lo, hi = float(np.percentile(valid, 2)), float(np.percentile(valid, 98))
    norm = np.clip((d - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
    # Closer = warmer, farther = cooler (invert norm)
    u8 = ((1.0 - norm) * 255.0).astype(np.uint8)
    bgr = cv2.applyColorMap(u8, cv2.COLORMAP_TURBO)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)


def render_counterfactual_comparison(
    image: Image.Image,
    res_a: GroundingResult,
    res_b: GroundingResult,
    gt_box_a: BoundingBox | None = None,
    gt_box_b: BoundingBox | None = None,
    pair_metrics: CounterfactualPairMetrics | None = None,
) -> Image.Image:
    """Create a side-by-side Prompt A vs Prompt B diagnostic panel with switch verdict."""
    panel_a = np.asarray(
        render_grounding_overlay(
            image, res_a, gt_box=gt_box_a, mask_color=(45, 210, 145), title=f'A: "{res_a.prompt}"'
        )
    )
    panel_b = np.asarray(
        render_grounding_overlay(
            image, res_b, gt_box=gt_box_b, mask_color=(75, 165, 255), title=f'B: "{res_b.prompt}"'
        )
    )
    divider = np.full((panel_a.shape[0], 6, 3), 40, dtype=np.uint8)
    combined = np.hstack([panel_a, divider, panel_b])

    footer_h = 38
    footer = np.full((footer_h, combined.shape[1], 3), (22, 26, 34), dtype=np.uint8)
    if pair_metrics is not None:
        status = "SWITCHED OK" if pair_metrics.switched else f"FAILED ({pair_metrics.failure_mode})"
        color = (110, 235, 160) if pair_metrics.switched else (255, 110, 110)
        shift_txt = (
            f"Shift: {pair_metrics.target_shift_px:.0f}px"
            if pair_metrics.target_shift_px is not None
            else "Shift: N/A"
        )
        if pair_metrics.target_shift_3d_m is not None:
            shift_txt += f" / {pair_metrics.target_shift_3d_m:.2f}m"
        msg = (
            f"{status}  |  Box IoU A={pair_metrics.box_iou_a:.2f}, B={pair_metrics.box_iou_b:.2f}  |  "
            f"{shift_txt}  |  Corruption: {pair_metrics.corruption} (sev {pair_metrics.severity})"
        )
    else:
        shift_px = (
            float(np.hypot(res_a.target_xy[0] - res_b.target_xy[0], res_a.target_xy[1] - res_b.target_xy[1]))
            if (res_a.target_xy and res_b.target_xy)
            else 0.0
        )
        msg = f"Target Shift between Prompt A and Prompt B: {shift_px:.1f} px"
        color = (220, 230, 240)

    cv2.putText(footer, msg[:130], (12, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.50, color, 1, cv2.LINE_AA)
    return Image.fromarray(np.vstack([combined, footer]))


def plot_corruption_robustness(
    summary_by_condition: dict[str, dict[str, Any]],
    output_path: str | Path,
) -> Path:
    """Save a 2-panel publication chart: accuracy metrics + failure-mode stacked bars."""
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    labels = list(summary_by_condition.keys())
    csa_vals = [summary_by_condition[k].get("counterfactual_switch_acc", 0.0) for k in labels]
    box_vals = [summary_by_condition[k].get("mean_box_iou") or 0.0 for k in labels]
    mask_vals = [summary_by_condition[k].get("mean_mask_iou") or 0.0 for k in labels]

    x = np.arange(len(labels))
    width = 0.25

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.8), dpi=140)
    fig.patch.set_facecolor("white")

    # Left: grouped bars for Box IoU, Mask IoU, Counterfactual Switch Accuracy
    ax1.bar(x - width, box_vals, width, label="Mean Box IoU", color="#3B82F6")
    ax1.bar(x, mask_vals, width, label="Mean Mask IoU", color="#10B981")
    ax1.bar(x + width, csa_vals, width, label="Counterfactual Switch Acc", color="#F59E0B")
    ax1.set_ylim(0.0, 1.08)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=22, ha="right", fontsize=9)
    ax1.set_ylabel("Score (0 - 1)")
    ax1.set_title("Grounding & Counterfactual Switch Robustness")
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    ax1.legend(frameon=True, fontsize=8.5)

    # Right: stacked failure-mode taxonomy
    mode_order = [
        ("correct_switch", "#10B981", "Correct Switch"),
        ("collapse_to_a", "#F59E0B", "Collapse -> A"),
        ("collapse_to_b", "#FB923C", "Collapse -> B"),
        ("swapped_targets", "#A855F7", "Swapped (L/R Flip)"),
        ("low_iou", "#64748B", "Low IoU"),
        ("missed_detection", "#EF4444", "Missed Detection"),
    ]
    bottoms = np.zeros(len(labels), dtype=np.float64)
    for mode_key, color, mode_label in mode_order:
        fracs = []
        for k in labels:
            n = max(summary_by_condition[k].get("num_pairs", 1), 1)
            cnt = summary_by_condition[k].get("failure_modes", {}).get(mode_key, 0)
            fracs.append(cnt / n)
        fracs_arr = np.array(fracs, dtype=np.float64)
        if fracs_arr.sum() > 0:
            ax2.bar(x, fracs_arr, width=0.52, bottom=bottoms, label=mode_label, color=color)
            bottoms += fracs_arr

    ax2.set_ylim(0.0, 1.05)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=22, ha="right", fontsize=9)
    ax2.set_ylabel("Fraction of Pairs")
    ax2.set_title("Counterfactual Failure-Mode Breakdown")
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    ax2.legend(frameon=True, fontsize=8, loc="upper right")

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path
