"""Metric depth estimation backends for the 2D-mask -> 3D-waypoint VLA bridge."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np
from PIL import Image


class BaseDepthEstimator(ABC):
    """Common interface returning a float32 depth map (H, W) in meters."""

    name: str = "base"

    @abstractmethod
    def estimate(self, image: Image.Image) -> np.ndarray:
        """Predict metric depth map of shape (image.height, image.width) in meters."""


class DepthAnythingV2Estimator(BaseDepthEstimator):
    """Metric or relative monocular depth via Hugging Face Depth Anything V2.

    Recommended metric checkpoints:
      - "depth-anything/Depth-Anything-V2-Metric-Indoor-Base-hf" (tabletop / indoor scenes)
      - "depth-anything/Depth-Anything-V2-Metric-Outdoor-Base-hf" (quarry / outdoor scenes)
      - "depth-anything/Depth-Anything-V2-Small-hf" (relative depth; scaled via max_depth_m)
    """

    def __init__(
        self,
        model_id: str = "depth-anything/Depth-Anything-V2-Metric-Outdoor-Base-hf",
        device: str | None = None,
        is_metric: bool | None = None,
        min_depth_m: float = 0.5,
        max_depth_m: float = 15.0,
    ) -> None:
        import torch
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        self.model_id = model_id
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.is_metric = is_metric if is_metric is not None else ("metric" in model_id.lower())
        self.min_depth_m = min_depth_m
        self.max_depth_m = max_depth_m
        self.name = f"depth_anything_v2:{model_id.split('/')[-1]}"

        self.processor = AutoImageProcessor.from_pretrained(model_id)
        self.model = AutoModelForDepthEstimation.from_pretrained(model_id).to(self.device)
        self.model.eval()

    def estimate(self, image: Image.Image) -> np.ndarray:
        import torch
        import torch.nn.functional as F

        rgb = image.convert("RGB")
        inputs = self.processor(images=rgb, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.inference_mode():
            outputs = self.model(**inputs)
            predicted_depth = outputs.predicted_depth

        resized = F.interpolate(
            predicted_depth.unsqueeze(1),
            size=(rgb.height, rgb.width),
            mode="bicubic",
            align_corners=False,
        ).squeeze()
        depth = resized.detach().cpu().numpy().astype(np.float32)

        if not self.is_metric:
            # Convert relative inverse-depth (larger = closer) to bounded metric pseudo-depth.
            d_min, d_max = float(depth.min()), float(depth.max())
            norm = (depth - d_min) / max(d_max - d_min, 1e-6)
            depth = self.max_depth_m - norm * (self.max_depth_m - self.min_depth_m)

        return np.clip(depth, 0.05, 200.0).astype(np.float32)


class GroundTruthDepthEstimator(BaseDepthEstimator):
    """Wraps a known metric depth map (e.g., from a quarry simulator or RGB-D camera)."""

    def __init__(self, depth_map: np.ndarray) -> None:
        self.name = "ground_truth_depth"
        self._depth = np.asarray(depth_map, dtype=np.float32)
        if self._depth.ndim != 2:
            raise ValueError(f"Expected 2D depth map, got shape {self._depth.shape}")

    @classmethod
    def from_file(cls, path: str | Path, depth_scale: float = 1000.0) -> GroundTruthDepthEstimator:
        """Load depth from `.npy` (already meters) or 16-bit PNG (millimeters / depth_scale)."""
        p = Path(path)
        if p.suffix.lower() == ".npy":
            arr = np.load(p).astype(np.float32)
        else:
            arr = np.asarray(Image.open(p), dtype=np.float32) / depth_scale
        return cls(arr)

    def estimate(self, image: Image.Image) -> np.ndarray:
        if self._depth.shape == (image.height, image.width):
            return self._depth.copy()
        pil_depth = Image.fromarray(self._depth, mode="F").resize(
            (image.width, image.height), resample=Image.Resampling.BILINEAR
        )
        return np.asarray(pil_depth, dtype=np.float32)


class SyntheticPlanarDepthEstimator(BaseDepthEstimator):
    """Deterministic tilted ground-plane depth estimator for CPU demos without RGB-D data.

    Models a forward-looking camera (like an excavator cab or robot wrist) where the
    bottom of the frame is closer (`near_m`) and the top of the frame is farther (`far_m`).
    """

    def __init__(self, near_m: float = 1.5, far_m: float = 8.0) -> None:
        self.name = "synthetic_planar_depth"
        self.near_m = near_m
        self.far_m = far_m

    def estimate(self, image: Image.Image) -> np.ndarray:
        h, w = image.height, image.width
        ys = np.linspace(self.far_m, self.near_m, h, dtype=np.float32)[:, None]
        return np.repeat(ys, w, axis=1)
