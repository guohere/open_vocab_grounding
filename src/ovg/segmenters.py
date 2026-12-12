"""Box-prompted pixel segmentation backends (SAM 2.1, SAM 1 fallback, and local mock)."""

from __future__ import annotations

from abc import ABC, abstractmethod

import cv2
import numpy as np
from PIL import Image

from ovg.types import BoundingBox, SegmentationResult


class BaseSegmenter(ABC):
    """Common interface for box-prompted pixel segmentation."""

    name: str = "base"

    @abstractmethod
    def segment(
        self,
        image: Image.Image,
        boxes: list[BoundingBox],
    ) -> list[SegmentationResult]:
        """Segment each bounding box into a binary mask (H, W)."""


class SAM2Segmenter(BaseSegmenter):
    """SAM 2.1 / SAM box-prompted segmenter via Hugging Face transformers.

    Supports:
      - SAM 2.1 checkpoints (`facebook/sam2.1-hiera-large`, `facebook/sam2.1-hiera-small`,
        `facebook/sam2.1-hiera-tiny`) on `transformers >= 4.51`
      - Automatic fallback to `SamModel` (`facebook/sam-vit-base`) if using an older
        `transformers` version without `Sam2Model`.
    """

    def __init__(
        self,
        model_id: str = "facebook/sam2.1-hiera-small",
        device: str | None = None,
    ) -> None:
        import torch
        import transformers

        self.model_id = model_id
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.name = f"sam:{model_id.split('/')[-1]}"

        is_sam2 = "sam2" in model_id.lower()
        if is_sam2 and hasattr(transformers, "Sam2Model") and hasattr(transformers, "Sam2Processor"):
            self._backend = "hf_sam2"
            self.processor = transformers.Sam2Processor.from_pretrained(model_id)
            self.model = transformers.Sam2Model.from_pretrained(model_id).to(self.device)
        elif not is_sam2 and hasattr(transformers, "SamModel"):
            self._backend = "hf_sam1"
            self.processor = transformers.SamProcessor.from_pretrained(model_id)
            self.model = transformers.SamModel.from_pretrained(model_id).to(self.device)
        elif hasattr(transformers, "SamModel"):
            # Graceful fallback when user requests sam2.1 on an older transformers install
            fallback_id = "facebook/sam-vit-base"
            self._backend = "hf_sam1"
            self.model_id = fallback_id
            self.name = f"sam_fallback:{fallback_id.split('/')[-1]}"
            self.processor = transformers.SamProcessor.from_pretrained(fallback_id)
            self.model = transformers.SamModel.from_pretrained(fallback_id).to(self.device)
        else:
            raise ImportError(
                "Neither Sam2Model nor SamModel is available in your installed `transformers`. "
                "Upgrade via: `pip install -U transformers>=4.51`"
            )
        self.model.eval()

    def segment(
        self,
        image: Image.Image,
        boxes: list[BoundingBox],
    ) -> list[SegmentationResult]:
        import torch

        if not boxes:
            return []

        rgb = image.convert("RGB")
        # Both SamProcessor and Sam2Processor expect nested box list: [batch][num_boxes][4]
        input_boxes = [[[b.x1, b.y1, b.x2, b.y2] for b in boxes]]
        inputs = self.processor(images=rgb, input_boxes=input_boxes, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.inference_mode():
            outputs = self.model(**inputs, multimask_output=True)

        if self._backend == "hf_sam2":
            masks_list = self.processor.post_process_masks(
                outputs.pred_masks.cpu(),
                inputs["original_sizes"].cpu(),
            )
        else:
            masks_list = self.processor.image_processor.post_process_masks(
                outputs.pred_masks.cpu(),
                inputs["original_sizes"].cpu(),
                inputs["reshaped_input_sizes"].cpu(),
            )

        # masks_tensor shape: (num_boxes, num_multimasks, H, W)
        masks_tensor = masks_list[0].numpy()
        iou_scores = outputs.iou_scores[0].detach().cpu().numpy()  # (num_boxes, num_multimasks)

        results: list[SegmentationResult] = []
        for idx, box in enumerate(boxes):
            best_k = int(np.argmax(iou_scores[idx]))
            mask = np.asarray(masks_tensor[idx, best_k] > 0.5, dtype=bool)
            score = float(iou_scores[idx, best_k])
            results.append(SegmentationResult(mask=mask, iou_score=score, box=box))
        return results


class LocalContrastSegmenter(BaseSegmenter):
    """Fast CPU-only box-prompted foreground segmenter for local tests & demos.

    Inside each bounding box, separates foreground from the box's outer rim background
    statistics using color distance + Otsu/adaptive thresholding and morphological cleanup.
    """

    def __init__(self) -> None:
        self.name = "local_contrast_segmenter"

    def segment(
        self,
        image: Image.Image,
        boxes: list[BoundingBox],
    ) -> list[SegmentationResult]:
        if not boxes:
            return []

        rgb_np = np.asarray(image.convert("RGB"))
        h, w, _ = rgb_np.shape
        results: list[SegmentationResult] = []

        for box in boxes:
            clipped = box.clip(w, h)
            x1, y1 = int(np.floor(clipped.x1)), int(np.floor(clipped.y1))
            x2, y2 = int(np.ceil(clipped.x2)), int(np.ceil(clipped.y2))
            if x2 <= x1 + 2 or y2 <= y1 + 2:
                empty = np.zeros((h, w), dtype=bool)
                results.append(SegmentationResult(mask=empty, iou_score=0.0, box=clipped))
                continue

            # Sample a thin halo just outside/on the border of the box to estimate background color
            pad = 6
            rx1, ry1 = max(0, x1 - pad), max(0, y1 - pad)
            rx2, ry2 = min(w, x2 + pad), min(h, y2 + pad)
            halo_region = rgb_np[ry1:ry2, rx1:rx2]
            halo_mask = np.ones(halo_region.shape[:2], dtype=bool)
            halo_mask[y1 - ry1 : y2 - ry1, x1 - rx1 : x2 - rx1] = False
            bg_pixels = halo_region[halo_mask] if halo_mask.any() else halo_region.reshape(-1, 3)
            bg_med = np.median(bg_pixels, axis=0).astype(np.float32)

            crop = rgb_np[y1:y2, x1:x2].astype(np.float32)
            dist = np.linalg.norm(crop - bg_med, axis=2)
            dist_u8 = np.clip((dist / max(float(dist.max()), 1.0)) * 255.0, 0, 255).astype(np.uint8)
            _, local_fg = cv2.threshold(dist_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            local_fg = cv2.morphologyEx(local_fg, cv2.MORPH_CLOSE, kernel)
            local_fg = cv2.morphologyEx(local_fg, cv2.MORPH_OPEN, kernel)

            full_mask = np.zeros((h, w), dtype=bool)
            if (local_fg > 0).sum() < 16:
                # Fallback: fill inner ellipse inside box
                cy, cx = (y2 - y1) / 2.0, (x2 - x1) / 2.0
                yy, xx = np.ogrid[: y2 - y1, : x2 - x1]
                ell = ((xx - cx) / max(cx, 1.0)) ** 2 + ((yy - cy) / max(cy, 1.0)) ** 2 <= 0.85
                full_mask[y1:y2, x1:x2] = ell
                iou_est = 0.70
            else:
                full_mask[y1:y2, x1:x2] = local_fg > 0
                fill_ratio = float(full_mask[y1:y2, x1:x2].mean())
                iou_est = float(np.clip(0.65 + 0.30 * min(fill_ratio / 0.65, 1.0), 0.5, 0.96))

            results.append(SegmentationResult(mask=full_mask, iou_score=iou_est, box=clipped))
        return results
