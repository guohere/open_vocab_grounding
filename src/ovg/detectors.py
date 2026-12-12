"""Open-vocabulary and DETR-family object detectors.

Includes:
  - GroundingDINODetector: Language-conditioned DETR (Hugging Face transformers)
  - RFDETRDetector: Real-time DETR baseline (optional `rfdetr` package)
  - SpatialColorMockDetector: Deterministic zero-download detector for local tests
    and synthetic quarry/tabletop scenes (with toggleable spatial blindness to
    reproduce the counterfactual switching failure mode locally).
  - apply_spatial_reranking: Optional interpretable relational reranker ("left",
    "right", "top", "bottom", "largest", "smallest") for controlled ablations.
"""

from __future__ import annotations

import inspect
import re
from abc import ABC, abstractmethod
from typing import Any

import cv2
import numpy as np
from PIL import Image

from ovg.types import BoundingBox, Detection


def format_grounding_dino_prompt(prompt: str) -> str:
    """Format a free-form prompt for Grounding DINO (lowercase, period-terminated)."""
    cleaned = re.sub(r"\s+", " ", prompt.strip().lower())
    if not cleaned:
        raise ValueError("Prompt must be non-empty.")
    if not cleaned.endswith("."):
        cleaned = f"{cleaned}."
    return cleaned


def parse_spatial_cues(prompt: str) -> dict[str, str | None]:
    """Extract directional/size cues from an English referring expression using word boundaries."""
    text = prompt.lower()
    horizontal: str | None = None
    vertical: str | None = None
    size_pref: str | None = None

    has_left = bool(re.search(r"\b(left|leftmost)\b", text))
    has_right = bool(re.search(r"\b(right|rightmost)\b", text))
    has_center = bool(re.search(r"\b(middle|center|centered|centre)\b", text))
    if has_left and not has_right:
        horizontal = "left"
    elif has_right and not has_left:
        horizontal = "right"
    elif has_center and not has_left and not has_right:
        horizontal = "center"

    has_top = bool(re.search(r"\b(top|topmost|upper|above)\b", text))
    has_bottom = bool(re.search(r"\b(bottom|bottommost|lower|below|under)\b", text))
    if has_top and not has_bottom:
        vertical = "top"
    elif has_bottom and not has_top:
        vertical = "bottom"

    has_large = bool(re.search(r"\b(largest|biggest|large|big)\b", text))
    has_small = bool(re.search(r"\b(smallest|tiniest|small|tiny|little)\b", text))
    if has_large and not has_small:
        size_pref = "largest"
    elif has_small and not has_large:
        size_pref = "smallest"

    return {"horizontal": horizontal, "vertical": vertical, "size": size_pref}


def has_explicit_spatial_cue(prompt: str) -> bool:
    """Return True if the prompt contains a parseable 2D spatial/size cue."""
    cues = parse_spatial_cues(prompt)
    return any(v is not None for v in cues.values())


def apply_spatial_reranking(
    detections: list[Detection],
    prompt: str,
    image_width: int,
    image_height: int,
    spatial_weight: float = 0.35,
) -> list[Detection]:
    """Rerank candidate detections using explicit spatial cues parsed from the prompt.

    Why this ablation is revealing:
      Grounding DINO cross-attends image queries with text tokens, so it is strong on
      *semantic nouns & colors* ("red ore", "cup") but frequently collapses on *relational
      spatial modifiers* ("on the left" vs "on the right"). Comparing raw Grounding DINO
      vs. spatially reranked detections isolates semantic detection vs spatial grounding!
    """
    if len(detections) <= 1 or spatial_weight <= 0.0:
        return list(detections)

    cues = parse_spatial_cues(prompt)
    if not any(cues.values()):
        return list(detections)

    areas = np.array([max(d.box.area, 1.0) for d in detections], dtype=np.float64)
    min_a, max_a = float(areas.min()), float(areas.max())
    area_span = max(max_a - min_a, 1.0)

    reranked: list[Detection] = []
    for det, area in zip(detections, areas):
        cx, cy = det.box.center
        nx = float(np.clip(cx / max(image_width, 1), 0.0, 1.0))
        ny = float(np.clip(cy / max(image_height, 1), 0.0, 1.0))

        bonuses: list[float] = []
        if cues["horizontal"] == "left":
            bonuses.append(1.0 - nx)
        elif cues["horizontal"] == "right":
            bonuses.append(nx)
        elif cues["horizontal"] == "center":
            bonuses.append(1.0 - 2.0 * abs(nx - 0.5))

        if cues["vertical"] == "top":
            bonuses.append(1.0 - ny)
        elif cues["vertical"] == "bottom":
            bonuses.append(ny)

        if cues["size"] == "largest":
            bonuses.append((float(area) - min_a) / area_span)
        elif cues["size"] == "smallest":
            bonuses.append(1.0 - (float(area) - min_a) / area_span)

        spatial_score = float(np.mean(bonuses)) if bonuses else 0.0
        base_score = det.raw_score if det.raw_score is not None else det.score
        combined = float((1.0 - spatial_weight) * base_score + spatial_weight * spatial_score)
        reranked.append(
            Detection(
                box=det.box,
                score=combined,
                label=det.label,
                raw_score=base_score,
                spatial_bonus=spatial_score,
            )
        )

    reranked.sort(key=lambda d: d.score, reverse=True)
    return reranked


class BaseDetector(ABC):
    """Common interface for open-vocabulary and DETR-based object detectors."""

    name: str = "base"

    @abstractmethod
    def detect(
        self,
        image: Image.Image,
        prompt: str,
        box_threshold: float = 0.25,
        text_threshold: float = 0.20,
    ) -> list[Detection]:
        """Return detections sorted by descending confidence score."""


class GroundingDINODetector(BaseDetector):
    """Open-vocabulary detector backed by Hugging Face Grounding DINO.

    Recommended checkpoints:
      - "IDEA-Research/grounding-dino-base" (higher spatial & fine-grained accuracy)
      - "IDEA-Research/grounding-dino-tiny" (faster latency on T4/CPU)
    """

    def __init__(
        self,
        model_id: str = "IDEA-Research/grounding-dino-base",
        device: str | None = None,
    ) -> None:
        import torch
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        self.name = f"grounding_dino:{model_id.split('/')[-1]}"
        self.model_id = model_id
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id).to(self.device)
        self.model.eval()

    def detect(
        self,
        image: Image.Image,
        prompt: str,
        box_threshold: float = 0.25,
        text_threshold: float = 0.20,
    ) -> list[Detection]:
        import torch

        rgb = image.convert("RGB")
        formatted_prompt = format_grounding_dino_prompt(prompt)
        inputs = self.processor(images=rgb, text=formatted_prompt, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.inference_mode():
            outputs = self.model(**inputs)

        # Handle transformers API transition cleanly (4.46 uses box_threshold, 4.50+ uses threshold).
        post_fn = self.processor.post_process_grounded_object_detection
        sig = inspect.signature(post_fn)
        kwargs: dict[str, Any] = {
            "target_sizes": [(rgb.height, rgb.width)],
            "text_threshold": text_threshold,
        }
        if "threshold" in sig.parameters:
            kwargs["threshold"] = box_threshold
        else:
            kwargs["box_threshold"] = box_threshold

        results = post_fn(outputs, inputs["input_ids"], **kwargs)[0]
        boxes = results["boxes"].detach().cpu().numpy()
        scores = results["scores"].detach().cpu().numpy()
        labels = results.get("text_labels") or results.get("labels") or [prompt] * len(scores)

        detections: list[Detection] = []
        for box_arr, score, label in zip(boxes, scores, labels):
            bbox = BoundingBox(
                x1=float(box_arr[0]),
                y1=float(box_arr[1]),
                x2=float(box_arr[2]),
                y2=float(box_arr[3]),
            ).clip(rgb.width, rgb.height)
            if bbox.area <= 1.0:
                continue
            detections.append(
                Detection(
                    box=bbox,
                    score=float(score),
                    label=str(label),
                    raw_score=float(score),
                )
            )
        detections.sort(key=lambda d: d.score, reverse=True)
        return detections


class RFDETRDetector(BaseDetector):
    """RF-DETR baseline wrapper for speed/accuracy comparison against Grounding DINO.

    Note: Standard RF-DETR predicts COCO 80 categories using learned DETR object queries
    (without text cross-attention). Comparing RF-DETR vs Grounding DINO highlights what
    open-vocabulary language cross-attention adds — and its latency cost.
    """

    def __init__(self, variant: str = "base", device: str | None = None) -> None:
        try:
            import rfdetr  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "RF-DETR requires the optional `rfdetr` package. "
                "Install it on Colab/GPU with: `pip install rfdetr`"
            ) from exc

        cls_map = {
            "base": getattr(rfdetr, "RFDETRBase", None),
            "large": getattr(rfdetr, "RFDETRLarge", None),
            "nano": getattr(rfdetr, "RFDETRNano", None),
            "small": getattr(rfdetr, "RFDETRSmall", None),
            "medium": getattr(rfdetr, "RFDETRMedium", None),
        }
        model_cls = cls_map.get(variant.lower())
        if model_cls is None:
            raise ValueError(f"Unsupported RF-DETR variant '{variant}'.")

        self.name = f"rf_detr:{variant.lower()}"
        self.model = model_cls(device=device) if device else model_cls()
        self.coco_names: dict[int, str] = getattr(rfdetr, "COCO_CLASSES", {})

    def detect(
        self,
        image: Image.Image,
        prompt: str,
        box_threshold: float = 0.25,
        text_threshold: float = 0.20,
    ) -> list[Detection]:
        rgb = image.convert("RGB")
        sv_dets = self.model.predict(rgb, threshold=box_threshold)
        prompt_lower = prompt.lower()

        detections: list[Detection] = []
        xyxy = getattr(sv_dets, "xyxy", [])
        confs = getattr(sv_dets, "confidence", [])
        class_ids = getattr(sv_dets, "class_id", [])

        for box_arr, score, cid in zip(xyxy, confs, class_ids):
            label = str(self.coco_names.get(int(cid), f"class_{int(cid)}"))
            # Lightweight lexical match so RF-DETR can be queried by class keyword.
            label_match = (label.lower() in prompt_lower) or (prompt_lower in label.lower())
            adjusted_score = float(score) if label_match else float(score) * 0.35
            bbox = BoundingBox(
                x1=float(box_arr[0]),
                y1=float(box_arr[1]),
                x2=float(box_arr[2]),
                y2=float(box_arr[3]),
            ).clip(rgb.width, rgb.height)
            detections.append(
                Detection(
                    box=bbox,
                    score=adjusted_score,
                    label=label,
                    raw_score=float(score),
                )
            )

        detections.sort(key=lambda d: d.score, reverse=True)
        return detections


class SpatialColorMockDetector(BaseDetector):
    """Deterministic zero-download detector for synthetic quarry/tabletop scenes & CI tests.

    Extracts salient foreground blobs via color + luminance contrast against the scene
    background, scores each candidate blob against prompt color keywords (red, orange,
    yellow, green, blue, grey/gray, purple), and optionally applies spatial cue scoring.

    Setting `ignore_spatial=True` intentionally reproduces the classic VLA / Grounding-DINO
    failure mode where identical-color objects on the left vs. right fail counterfactual
    switching unless spatial reranking is enabled!
    """

    # Reference RGB prototypes for common synthetic quarry & tabletop prompts
    COLOR_PROTOTYPES: dict[str, np.ndarray] = {
        "red": np.array([205.0, 55.0, 50.0]),
        "ore": np.array([195.0, 60.0, 48.0]),
        "rust": np.array([185.0, 75.0, 45.0]),
        "orange": np.array([230.0, 125.0, 35.0]),
        "cone": np.array([235.0, 120.0, 35.0]),
        "yellow": np.array([225.0, 195.0, 45.0]),
        "bucket": np.array([225.0, 190.0, 45.0]),
        "green": np.array([55.0, 170.0, 75.0]),
        "blue": np.array([55.0, 115.0, 215.0]),
        "grey": np.array([135.0, 138.0, 142.0]),
        "gray": np.array([135.0, 138.0, 142.0]),
        "rock": np.array([130.0, 132.0, 136.0]),
        "rocks": np.array([130.0, 132.0, 136.0]),
        "stone": np.array([130.0, 132.0, 136.0]),
        "purple": np.array([145.0, 65.0, 185.0]),
    }

    def __init__(
        self,
        ignore_spatial: bool = False,
        min_area_px: int = 350,
    ) -> None:
        self.ignore_spatial = ignore_spatial
        self.min_area_px = min_area_px
        self.name = "mock_detector_no_spatial" if ignore_spatial else "mock_detector_spatial"

    def _extract_blobs(self, rgb_np: np.ndarray) -> list[tuple[BoundingBox, np.ndarray]]:
        """Find salient foreground blobs by contrasting against border background statistics."""
        h, w, _ = rgb_np.shape
        border = np.concatenate(
            [
                rgb_np[:8, :, :].reshape(-1, 3),
                rgb_np[-8:, :, :].reshape(-1, 3),
                rgb_np[:, :8, :].reshape(-1, 3),
                rgb_np[:, -8:, :].reshape(-1, 3),
            ],
            axis=0,
        )
        bg_med = np.median(border, axis=0)
        dist = np.linalg.norm(rgb_np.astype(np.float32) - bg_med.astype(np.float32), axis=2)

        # Adaptive threshold robust to lighting/contrast changes
        thresh = max(24.0, float(np.percentile(dist, 72)))
        fg = (dist > thresh).astype(np.uint8) * 255
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, kernel)
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, kernel)

        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
        blobs: list[tuple[BoundingBox, np.ndarray]] = []
        for idx in range(1, num_labels):
            area = int(stats[idx, cv2.CC_STAT_AREA])
            if area < self.min_area_px or area > int(0.65 * h * w):
                continue
            x = int(stats[idx, cv2.CC_STAT_LEFT])
            y = int(stats[idx, cv2.CC_STAT_TOP])
            bw = int(stats[idx, cv2.CC_STAT_WIDTH])
            bh = int(stats[idx, cv2.CC_STAT_HEIGHT])
            mask = labels == idx
            mean_rgb = rgb_np[mask].mean(axis=0).astype(np.float64)
            box = BoundingBox(float(x), float(y), float(x + bw), float(y + bh)).clip(w, h)
            blobs.append((box, mean_rgb))
        return blobs

    def _prompt_color_target(self, prompt: str) -> np.ndarray | None:
        tokens = re.findall(r"[a-z]+", prompt.lower())
        matched = [self.COLOR_PROTOTYPES[t] for t in tokens if t in self.COLOR_PROTOTYPES]
        if not matched:
            return None
        return np.mean(matched, axis=0)

    def detect(
        self,
        image: Image.Image,
        prompt: str,
        box_threshold: float = 0.25,
        text_threshold: float = 0.20,
    ) -> list[Detection]:
        rgb_np = np.asarray(image.convert("RGB"))
        h, w, _ = rgb_np.shape
        blobs = self._extract_blobs(rgb_np)
        if not blobs:
            return []

        target_rgb = self._prompt_color_target(prompt)
        cues = parse_spatial_cues(prompt)

        detections: list[Detection] = []
        for box, mean_rgb in blobs:
            if target_rgb is not None:
                # Color similarity via normalized Euclidean distance in RGB space
                rgb_dist = float(np.linalg.norm(mean_rgb - target_rgb))
                # Also compare chromatic direction (invariant to low-light scaling)
                n1 = np.linalg.norm(mean_rgb) + 1e-6
                n2 = np.linalg.norm(target_rgb) + 1e-6
                cos_sim = float(np.dot(mean_rgb / n1, target_rgb / n2))
                color_score = float(0.55 * max(0.0, 1.0 - rgb_dist / 220.0) + 0.45 * cos_sim)
            else:
                color_score = 0.65

            spatial_score = 0.0
            if not self.ignore_spatial and cues["horizontal"] is not None:
                nx = box.center[0] / max(w, 1)
                if cues["horizontal"] == "left":
                    spatial_score = 1.0 - nx
                elif cues["horizontal"] == "right":
                    spatial_score = nx
                elif cues["horizontal"] == "center":
                    spatial_score = 1.0 - 2.0 * abs(nx - 0.5)
                score = float(0.68 * color_score + 0.32 * spatial_score)
            else:
                score = float(color_score)

            if score >= box_threshold:
                detections.append(
                    Detection(
                        box=box,
                        score=min(1.0, max(0.0, score)),
                        label=prompt.strip(),
                        raw_score=min(1.0, max(0.0, color_score)),
                        spatial_bonus=spatial_score,
                    )
                )

        detections.sort(key=lambda d: d.score, reverse=True)
        return detections
