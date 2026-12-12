"""Counterfactual Spatial Grounding datasets & adapters.

Supports three seamless data sources:
  1. Synthetic Quarry & Tabletop Generator (`generate_synthetic_quarry_benchmark`):
     Zero-download, pixel-accurate masks + metric depth maps + exact 3D GT waypoints.
     Includes both semantic-contrast pairs ("grey rocks on the left" vs "red ore on the right")
     AND hard purely-spatial pairs ("red ore on the left" vs "red ore on the right")!
  2. Custom JSONL / Quarry Simulator Loader (`load_jsonl_counterfactual_dataset`):
     Drop in real RGB frames + `.npy`/16-bit depth maps from your quarry simulator.
  3. Natural Image RefCOCO / COCO Adapter (`load_refcoco_counterfactual_pairs`):
     Builds counterfactual pairs from HuggingFace datasets on Colab.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from ovg.bridge_3d import mask_to_3d_waypoint
from ovg.depth import GroundTruthDepthEstimator
from ovg.types import BoundingBox, CameraIntrinsics, CounterfactualSample, GroundTruthTarget


def _draw_textured_polygon(
    canvas: np.ndarray,
    depth_map: np.ndarray,
    center_xy: tuple[int, int],
    radius_xy: tuple[int, int],
    base_rgb: tuple[int, int, int],
    depth_m: float,
    shape: str,
    rng: np.random.Generator,
) -> tuple[BoundingBox, np.ndarray]:
    """Render an irregular mound, cone, cube, or bucket shape onto canvas + depth_map."""
    h, w, _ = canvas.shape
    cx, cy = center_xy
    rx, ry = radius_xy
    mask = np.zeros((h, w), dtype=np.uint8)

    if shape == "rock_mound":
        angles = np.linspace(0, 2 * np.pi, 14, endpoint=False)
        radii = rng.uniform(0.78, 1.15, size=len(angles))
        pts = np.stack(
            [cx + rx * radii * np.cos(angles), cy + ry * radii * np.sin(angles)], axis=1
        ).astype(np.int32)
        cv2.fillPoly(mask, [pts], 255)
    elif shape == "cone":
        pts = np.array(
            [[cx, cy - ry], [cx - rx, cy + ry], [cx + rx, cy + ry]], dtype=np.int32
        )
        cv2.fillPoly(mask, [pts], 255)
    elif shape == "bucket":
        # Concave U/trapezoid excavator-bucket silhouette to test interior target point!
        outer = np.array(
            [
                [cx - rx, cy - ry],
                [cx + rx, cy - ry],
                [cx + int(0.75 * rx), cy + ry],
                [cx - int(0.75 * rx), cy + ry],
            ],
            dtype=np.int32,
        )
        cv2.fillPoly(mask, [outer], 255)
    else:  # cube / block
        cv2.rectangle(mask, (cx - rx, cy - ry), (cx + rx, cy + ry), 255, thickness=-1)

    mask_bool = mask > 0
    # Add subtle 3D shading + surface texture so objects look realistic to real VFMs too
    yy, xx = np.mgrid[0:h, 0:w]
    grad = 1.0 - 0.18 * ((xx - cx) / max(rx, 1)) - 0.15 * ((yy - cy) / max(ry, 1))
    noise = rng.normal(0.0, 9.0, size=(h, w, 3))
    textured = np.clip(np.array(base_rgb, dtype=np.float32) * grad[:, :, None] + noise, 0, 255)
    canvas[mask_bool] = textured[mask_bool].astype(np.uint8)

    # Subtle dome depth profile (slightly closer at center than rim)
    radial = np.sqrt(((xx - cx) / max(rx, 1)) ** 2 + ((yy - cy) / max(ry, 1)) ** 2)
    obj_depth = depth_m - 0.18 * np.clip(1.0 - radial, 0.0, 1.0)
    depth_map[mask_bool] = obj_depth[mask_bool].astype(np.float32)

    ys, xs = np.nonzero(mask_bool)
    box = BoundingBox(
        x1=float(xs.min()),
        y1=float(ys.min()),
        x2=float(xs.max() + 1),
        y2=float(ys.max() + 1),
    )
    return box, mask_bool


def generate_synthetic_quarry_benchmark(
    num_samples: int = 12,
    width: int = 640,
    height: int = 420,
    seed: int = 42,
) -> list[CounterfactualSample]:
    """Generate a reproducible suite of counterfactual quarry & tabletop RGB-D scenes.

    Half the pairs are *semantic + spatial* (e.g., grey rocks on the left vs red ore on the right).
    Half the pairs are *purely spatial* (two identical red ore piles or blue cubes on left vs right)
    — the exact hard stress test that exposes spatial grounding collapse in Grounding DINO & VLAs!
    """
    rng = np.random.default_rng(seed)
    intrinsics = CameraIntrinsics.from_fov(width=width, height=height, hfov_deg=60.0)

    templates = [
        # (domain, obj_a_spec, obj_b_spec, notes)
        (
            "quarry_semantic",
            ("the grey rocks on the left", (132, 136, 140), "rock_mound", "rocks", "left"),
            ("the red ore on the right", (205, 58, 48), "rock_mound", "ore", "right"),
            "Classic quarry semantic + spatial counterfactual",
        ),
        (
            "quarry_semantic",
            ("the yellow bucket on the left", (228, 192, 42), "bucket", "bucket", "left"),
            ("the orange cone on the right", (236, 122, 34), "cone", "cone", "right"),
            "Worksite equipment vs safety hazard",
        ),
        (
            "quarry_spatial_hard",
            ("the red ore on the left", (205, 58, 48), "rock_mound", "ore", "left"),
            ("the red ore on the right", (205, 58, 48), "rock_mound", "ore", "right"),
            "Hard purely-spatial switch: identical color/class on opposite sides",
        ),
        (
            "tabletop_spatial_hard",
            ("the blue cube on the left", (52, 118, 218), "cube", "cube", "left"),
            ("the blue cube on the right", (52, 118, 218), "cube", "cube", "right"),
            "Hard tabletop spatial switch: identical blue cubes",
        ),
        (
            "tabletop_semantic",
            ("the green cube on the left", (52, 172, 78), "cube", "cube", "left"),
            ("the red cube on the right", (208, 56, 54), "cube", "cube", "right"),
            "Tabletop semantic color switch",
        ),
        (
            "quarry_spatial_hard",
            ("the grey rocks on the left", (132, 136, 140), "rock_mound", "rocks", "left"),
            ("the grey rocks on the right", (132, 136, 140), "rock_mound", "rocks", "right"),
            "Hard quarry spatial switch: two identical grey rock piles",
        ),
    ]

    samples: list[CounterfactualSample] = []
    for i in range(num_samples):
        domain, spec_a, spec_b, notes = templates[i % len(templates)]

        # Textured sandy-soil quarry or clean tabletop background
        bg_base = (
            np.array([188, 174, 152], dtype=np.float32)
            if "quarry" in domain
            else np.array([218, 216, 210], dtype=np.float32)
        )
        bg_noise = rng.normal(0.0, 5.5, size=(height, width, 3))
        canvas = np.clip(bg_base[None, None, :] + bg_noise, 0, 255).astype(np.uint8)

        # Planar background depth: farther at top (6.5m), closer at bottom (2.2m)
        ys = np.linspace(6.5, 2.2, height, dtype=np.float32)[:, None]
        depth_map = np.repeat(ys, width, axis=1)

        # Jitter positions cleanly in left third vs right third so targets never overlap
        lx = int(rng.integers(int(0.18 * width), int(0.32 * width)))
        rx = int(rng.integers(int(0.68 * width), int(0.82 * width)))
        ly = int(rng.integers(int(0.42 * height), int(0.66 * height)))
        ry = int(rng.integers(int(0.42 * height), int(0.66 * height)))

        size_a = (int(rng.integers(46, 62)), int(rng.integers(38, 54)))
        size_b = (int(rng.integers(46, 62)), int(rng.integers(38, 54)))
        depth_a = float(rng.uniform(2.6, 4.4))
        depth_b = float(rng.uniform(2.6, 4.4))

        box_a, mask_a = _draw_textured_polygon(
            canvas, depth_map, (lx, ly), size_a, spec_a[1], depth_a, spec_a[2], rng
        )
        box_b, mask_b = _draw_textured_polygon(
            canvas, depth_map, (rx, ry), size_b, spec_b[1], depth_b, spec_b[2], rng
        )

        # Optional distractor object in upper center for realism on odd indices
        if i % 2 == 1:
            dx = int(rng.integers(int(0.46 * width), int(0.54 * width)))
            dy = int(rng.integers(int(0.22 * height), int(0.32 * height)))
            _draw_textured_polygon(
                canvas, depth_map, (dx, dy), (24, 20), (145, 70, 180), 5.2, "cube", rng
            )

        wp_a = mask_to_3d_waypoint(mask_a, depth_map, intrinsics=intrinsics, point_strategy="interior")
        wp_b = mask_to_3d_waypoint(mask_b, depth_map, intrinsics=intrinsics, point_strategy="interior")

        samples.append(
            CounterfactualSample(
                sample_id=f"syn_{i:03d}_{domain}",
                image=Image.fromarray(canvas),
                target_a=GroundTruthTarget(
                    prompt=spec_a[0],
                    box=box_a,
                    mask=mask_a,
                    waypoint_3d=(wp_a.x, wp_a.y, wp_a.z),
                    category=spec_a[3],
                    spatial_tag=spec_a[4],
                ),
                target_b=GroundTruthTarget(
                    prompt=spec_b[0],
                    box=box_b,
                    mask=mask_b,
                    waypoint_3d=(wp_b.x, wp_b.y, wp_b.z),
                    category=spec_b[3],
                    spatial_tag=spec_b[4],
                ),
                depth_map=depth_map,
                intrinsics=intrinsics,
                domain=domain,
                notes=notes,
            )
        )
    return samples


def load_jsonl_counterfactual_dataset(manifest_path: str | Path) -> list[CounterfactualSample]:
    """Load custom counterfactual pairs (e.g., from your own quarry simulator) via JSONL.

    Expected JSONL record schema (paths resolved relative to manifest directory):
    {
      "sample_id": "quarry_frame_001",
      "image_path": "frames/001_rgb.png",
      "depth_path": "frames/001_depth.npy",        # optional (.npy meters or 16-bit PNG mm)
      "hfov_deg": 60.0,                            # optional
      "domain": "quarry_sim",                      # optional
      "prompt_a": "the grey rocks on the left",
      "box_a": [x1, y1, x2, y2],
      "mask_a_path": "masks/001_a.png",            # optional
      "prompt_b": "the red ore on the right",
      "box_b": [x1, y1, x2, y2],
      "mask_b_path": "masks/001_b.png"             # optional
    }
    """
    manifest = Path(manifest_path)
    base_dir = manifest.parent
    samples: list[CounterfactualSample] = []

    with manifest.open("r", encoding="utf-8") as f:
        for line_no, raw_line in enumerate(f, start=1):
            line = raw_line.strip()
            if not line:
                continue
            row: dict[str, Any] = json.loads(line)
            img = Image.open(base_dir / row["image_path"]).convert("RGB")

            depth_map = None
            if row.get("depth_path"):
                depth_scale = float(row.get("depth_scale", 1000.0))
                depth_map = GroundTruthDepthEstimator.from_file(
                    base_dir / row["depth_path"], depth_scale=depth_scale
                ).estimate(img)

            intrinsics = CameraIntrinsics.from_fov(
                img.width, img.height, hfov_deg=float(row.get("hfov_deg", 60.0))
            )

            def _load_mask(key: str) -> np.ndarray | None:
                if not row.get(key):
                    return None
                m = np.asarray(Image.open(base_dir / row[key]).convert("L")) > 127
                return m.astype(bool)

            mask_a = _load_mask("mask_a_path")
            mask_b = _load_mask("mask_b_path")
            box_a = BoundingBox(*[float(v) for v in row["box_a"]])
            box_b = BoundingBox(*[float(v) for v in row["box_b"]])

            wp_a = (
                tuple(row["waypoint_a_3d"])
                if row.get("waypoint_a_3d")
                else (
                    (
                        lambda w: (w.x, w.y, w.z)
                    )(mask_to_3d_waypoint(mask_a, depth_map, intrinsics))
                    if (mask_a is not None and depth_map is not None)
                    else None
                )
            )
            wp_b = (
                tuple(row["waypoint_b_3d"])
                if row.get("waypoint_b_3d")
                else (
                    (
                        lambda w: (w.x, w.y, w.z)
                    )(mask_to_3d_waypoint(mask_b, depth_map, intrinsics))
                    if (mask_b is not None and depth_map is not None)
                    else None
                )
            )

            samples.append(
                CounterfactualSample(
                    sample_id=str(row.get("sample_id", f"custom_{line_no:03d}")),
                    image=img,
                    target_a=GroundTruthTarget(
                        prompt=row["prompt_a"],
                        box=box_a,
                        mask=mask_a,
                        waypoint_3d=wp_a,
                    ),
                    target_b=GroundTruthTarget(
                        prompt=row["prompt_b"],
                        box=box_b,
                        mask=mask_b,
                        waypoint_3d=wp_b,
                    ),
                    depth_map=depth_map,
                    intrinsics=intrinsics,
                    domain=str(row.get("domain", "custom_jsonl")),
                    notes=str(row.get("notes", "")),
                )
            )
    return samples


def classify_prompt_pair_subset(prompt_a: str, prompt_b: str) -> str:
    """Tag a counterfactual pair as 'explicit_spatial' vs 'general_relational'."""
    from ovg.detectors import has_explicit_spatial_cue

    if has_explicit_spatial_cue(prompt_a) or has_explicit_spatial_cue(prompt_b):
        return "explicit_spatial"
    return "general_relational"


def _extract_refcoco_image_id(row: dict[str, Any]) -> str:
    """Normalize image grouping key across RefCOCO Hub schemas.

    Note: `lmms-lab/RefCOCO` stores `file_name` with an annotation suffix like
    `COCO_train2014_000000580957_4.jpg` (where `_4` is the instance/ref index),
    so stripping trailing `_\\d+\\.ext` groups all referring expressions on the same image.
    """
    import re

    raw = row.get("image_id") or row.get("coco_url") or row.get("file_name") or ""
    if not raw:
        return ""
    s = str(raw).strip()
    # Strip trailing `_<ann_idx>.<ext>` (e.g. COCO_train2014_000000580957_4.jpg -> COCO_train2014_000000580957)
    s = re.sub(r"_\d+\.[a-zA-Z0-9]+$", "", s)
    # Also strip bare image extension if present
    s = re.sub(r"\.[a-zA-Z0-9]+$", "", s)
    return s


def load_refcoco_counterfactual_pairs(
    dataset_name: str = "lmms-lab/RefCOCO",
    split: str = "val",
    max_samples: int = 100,
    min_explicit_spatial: int = 0,
    max_scan_rows: int = 8000,
) -> list[CounterfactualSample]:
    """Build real-world counterfactual pairs from a HuggingFace Parquet RefCOCO dataset.

    Groups annotations sharing the same image and picks two distinct non-overlapping
    referring expressions (A vs B) on the exact same natural photograph.
    Each sample's `notes` field is tagged with `explicit_spatial` or
    `general_relational` for stratified evaluation.
    """
    try:
        from datasets import load_dataset  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "Loading RefCOCO requires HuggingFace `datasets`. Install via: `pip install datasets`"
        ) from exc

    ds = load_dataset(dataset_name, split=split, streaming=True)
    grouped: dict[str, list[dict[str, Any]]] = {}
    spatial_samples: list[CounterfactualSample] = []
    general_samples: list[CounterfactualSample] = []

    def _to_box(raw_box: list[float], img_w: int, img_h: int) -> BoundingBox:
        b = [float(v) for v in raw_box]
        if max(b) <= 1.05:
            x1, y1, x2, y2 = b[0] * img_w, b[1] * img_h, b[2] * img_w, b[3] * img_h
            return BoundingBox(min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)).clip(img_w, img_h)
        return BoundingBox(b[0], b[1], b[0] + b[2], b[1] + b[3]).clip(img_w, img_h)

    def _extract_caption(rec: dict[str, Any]) -> str:
        for key in ("answer", "raw_sentences", "sentences", "caption", "expression"):
            val = rec.get(key)
            if isinstance(val, list) and val:
                first = val[0]
                if isinstance(first, dict):
                    return str(first.get("raw") or first.get("sent") or first)
                return str(first)
            if isinstance(val, str) and val.strip():
                return val.strip()
        return ""

    seen_images: set[str] = set()
    for row_idx, row in enumerate(ds):
        if row_idx >= max_scan_rows:
            break
        img = row.get("image")
        img_id = _extract_refcoco_image_id(row)
        if not img_id or img is None or img_id in seen_images:
            continue
        grouped.setdefault(img_id, []).append(row)
        if len(grouped[img_id]) < 2:
            continue

        # Find first non-overlapping pair among annotations accumulated for this image
        rows_for_img = grouped[img_id]
        found_pair = None
        rgb = img.convert("RGB")
        for i in range(len(rows_for_img)):
            for j in range(i + 1, len(rows_for_img)):
                r1, r2 = rows_for_img[i], rows_for_img[j]
                b1_raw, b2_raw = r1.get("bbox"), r2.get("bbox")
                if not b1_raw or not b2_raw:
                    continue
                box_a = _to_box(b1_raw, rgb.width, rgb.height)
                box_b = _to_box(b2_raw, rgb.width, rgb.height)
                if box_a.area < 100 or box_b.area < 100:
                    continue
                ix = max(0.0, min(box_a.x2, box_b.x2) - max(box_a.x1, box_b.x1))
                iy = max(0.0, min(box_a.y2, box_b.y2) - max(box_a.y1, box_b.y1))
                inter = ix * iy
                union = box_a.area + box_b.area - inter
                if union > 0 and (inter / union) > 0.30:
                    continue
                pa, pb = _extract_caption(r1), _extract_caption(r2)
                if not pa or not pb or pa.lower() == pb.lower():
                    continue
                found_pair = (pa, box_a, pb, box_b)
                break
            if found_pair is not None:
                break

        if found_pair is None:
            continue

        pa, box_a, pb, box_b = found_pair
        subset = classify_prompt_pair_subset(pa, pb)
        sample = CounterfactualSample(
            sample_id=f"refcoco_{img_id}",
            image=rgb,
            target_a=GroundTruthTarget(prompt=pa, box=box_a),
            target_b=GroundTruthTarget(prompt=pb, box=box_b),
            intrinsics=CameraIntrinsics.from_fov(rgb.width, rgb.height),
            domain="refcoco_natural",
            notes=subset,
        )
        seen_images.add(img_id)
        grouped.pop(img_id, None)

        if subset == "explicit_spatial":
            spatial_samples.append(sample)
        else:
            general_samples.append(sample)

        total = len(spatial_samples) + len(general_samples)
        if total >= max_samples and len(spatial_samples) >= min_explicit_spatial:
            break

    # Prioritize explicit_spatial up to min_explicit_spatial, then fill to max_samples
    if min_explicit_spatial > 0:
        selected = spatial_samples[:max_samples]
        remaining = max(0, max_samples - len(selected))
        selected.extend(general_samples[:remaining])
        return selected
    return (spatial_samples + general_samples)[:max_samples]
