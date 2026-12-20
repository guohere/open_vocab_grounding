"""Metric depth estimation backends for the 2D-mask -> 3D-waypoint VLA bridge.

Supported backends:
  - DepthAnythingV2Estimator: Hugging Face Depth Anything V2 (metric or relative)
  - DepthPro2Estimator: Optional Apple `ml-depth-pro-2` metric z-depth backend
    supporting variants `depthpro2-s` (24M), `depthpro2-b` (97M), `depthpro2-l` (334M),
    and `depthpro2-h` (872M) with estimated or known camera focal length (`fx`).
  - GroundTruthDepthEstimator: Wraps simulator / RGB-D sensor depth maps
  - SyntheticPlanarDepthEstimator: Lightweight CPU fallback for local tests
"""

from __future__ import annotations

import inspect
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from ovg.types import CameraIntrinsics

DEPTH_PRO_2_VARIANTS: dict[str, str] = {
    "depthpro2-s": "apple/DepthPro2-S",
    "depthpro2-b": "apple/DepthPro2-B",
    "depthpro2-l": "apple/DepthPro2-L",
    "depthpro2-h": "apple/DepthPro2-H",
}


class BaseDepthEstimator(ABC):
    """Common interface returning a float32 depth map (H, W) in meters."""

    name: str = "base"

    @abstractmethod
    def estimate(self, image: Image.Image) -> np.ndarray:
        """Predict metric depth map of shape (image.height, image.width) in meters."""

    def predict(
        self,
        image: Image.Image,
        intrinsics: CameraIntrinsics | None = None,
    ) -> np.ndarray:
        """Predict metric depth map with optional camera intrinsics (backwards-compatible)."""
        return self.estimate(image)


def sanitize_depth_map(
    depth: np.ndarray,
    min_depth_m: float = 0.1,
    max_depth_m: float = 100.0,
) -> np.ndarray:
    """Replace NaN/Inf (e.g., sky pixels) and clip metric depth cleanly to [min, max] meters."""
    arr = np.asarray(depth, dtype=np.float32)
    arr = np.nan_to_num(
        arr,
        nan=max_depth_m,
        posinf=max_depth_m,
        neginf=min_depth_m,
    )
    return np.clip(arr, min_depth_m, max_depth_m).astype(np.float32)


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

        return sanitize_depth_map(depth, min_depth_m=0.05, max_depth_m=200.0)


class DepthPro2Estimator(BaseDepthEstimator):
    """Optional Apple `ml-depth-pro-2` metric z-depth estimator.

    Supports model variants:
      - `depthpro2-s` (24M params, `apple/DepthPro2-S`)
      - `depthpro2-b` (97M params, `apple/DepthPro2-B`)
      - `depthpro2-l` (334M params, `apple/DepthPro2-L`)
      - `depthpro2-h` (872M params, `apple/DepthPro2-H`)

    When `use_known_focal=True` and `intrinsics` is provided, forwards `intrinsics.fx`
    as the pixel focal length (`f_px` / `focal_length_px`); otherwise lets Depth Pro 2's
    FOV estimator (`apple/DepthPro2-focal`) predict it from the RGB frame.
    """

    def __init__(
        self,
        model_variant: str = "depthpro2-b",
        use_known_focal: bool = False,
        device: str | None = None,
        precision: Any = None,
        min_depth_m: float = 0.1,
        max_depth_m: float = 100.0,
        checkpoint_path: str | Path | None = None,
        scale_factor: float = 1.0,
        model: Any = None,
        transform: Any = None,
    ) -> None:
        variant_key = model_variant.strip().lower()
        if variant_key not in DEPTH_PRO_2_VARIANTS:
            valid = ", ".join(DEPTH_PRO_2_VARIANTS.keys())
            raise ValueError(
                f"Unsupported Depth Pro 2 variant '{model_variant}'. Expected one of: {valid}"
            )

        self.model_variant = variant_key
        self.repo_id = DEPTH_PRO_2_VARIANTS[variant_key]
        self.use_known_focal = bool(use_known_focal)
        self.min_depth_m = float(min_depth_m)
        self.max_depth_m = float(max_depth_m)
        self.checkpoint_path = None if checkpoint_path is None else Path(checkpoint_path)
        self.scale_factor = float(scale_factor)
        self.last_focal_length_px: float | None = None

        focal_tag = "known_fx" if self.use_known_focal else "est_fx"
        ckpt_tag = f":ft({self.checkpoint_path.stem})" if self.checkpoint_path else ""
        self.name = f"depth_pro_2:{self.model_variant}:{focal_tag}{ckpt_tag}"

        if model is not None:
            # Dependency-injected model/transform path (used in unit tests & custom wrappers)
            self.device = device or "cpu"
            self.model = model
            self.transform = transform
            if self.checkpoint_path is not None:
                self._load_finetuned_weights(self.checkpoint_path)
            return

        try:
            import depth_pro_2  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "Depth Pro 2 requires the optional `ml-depth-pro-2` package. "
                "Install it on Colab/GPU with: "
                "`pip install git+https://github.com/apple-aiml-research/ml-depth-pro-2.git`"
            ) from exc

        import torch

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        torch_device = torch.device(self.device)
        if precision is None:
            precision = torch.bfloat16 if torch_device.type == "cuda" else torch.float32

        self.model, self.transform = self._load_upstream_model(
            depth_pro_2=depth_pro_2,
            torch_device=torch_device,
            precision=precision,
        )
        if self.checkpoint_path is not None:
            self._load_finetuned_weights(self.checkpoint_path)

    def _load_finetuned_weights(self, ckpt_path: Path) -> None:
        import torch

        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        state = ckpt["decoder_state_dict"] if "decoder_state_dict" in ckpt else ckpt
        self.model.load_state_dict(state, strict=False)
        if hasattr(self.model, "to"):
            self.model = self.model.to(self.device)
        if hasattr(self.model, "eval"):
            self.model.eval()

    def _load_upstream_model(
        self,
        depth_pro_2: Any,
        torch_device: Any,
        precision: Any,
    ) -> tuple[Any, Any]:
        """Support both `create_model_and_transforms` and `DepthPro2.from_pretrained` APIs."""
        if hasattr(depth_pro_2, "create_model_and_transforms"):
            fn = depth_pro_2.create_model_and_transforms
            sig = inspect.signature(fn)
            kwargs: dict[str, Any] = {}
            if "device" in sig.parameters:
                kwargs["device"] = torch_device
            if "precision" in sig.parameters:
                kwargs["precision"] = precision
            if "load_focal_estimator" in sig.parameters:
                kwargs["load_focal_estimator"] = True

            if "model_name" in sig.parameters:
                kwargs["model_name"] = self.model_variant
                model, transform = fn(**kwargs)
            else:
                model, transform = fn(self.model_variant, **kwargs)
            model = model.to(torch_device).eval()
            return model, transform

        # Explicit DepthPro2.from_pretrained + FOVEstimator path
        from functools import partial

        from depth_pro_2 import DepthPro2  # type: ignore[import-not-found]
        from depth_pro_2.model import to_normalized_tensor  # type: ignore[import-not-found]
        from depth_pro_2.network.fov import FOVEstimator  # type: ignore[import-not-found]
        from huggingface_hub import hf_hub_download
        from safetensors.torch import load_file

        model = DepthPro2.from_pretrained(self.repo_id, precision=precision)
        focal_weights = hf_hub_download("apple/DepthPro2-focal", "model.safetensors")
        model.fov = FOVEstimator(precision)
        model.fov.load_state_dict(load_file(focal_weights))
        model = model.to(torch_device).eval()
        transform = partial(to_normalized_tensor, device=torch_device)
        return model, transform

    def _prepare_tensor(self, rgb: Image.Image) -> Any:
        rgb_np = np.asarray(rgb, dtype=np.uint8)
        if self.transform is not None:
            try:
                tensor = self.transform(rgb_np)
            except (TypeError, AttributeError):
                tensor = self.transform(rgb)
        else:
            tensor = rgb_np.astype(np.float32)

        if hasattr(tensor, "to"):
            tensor = tensor.to(self.device)
        return tensor

    def estimate(
        self,
        image: Image.Image,
        intrinsics: CameraIntrinsics | None = None,
    ) -> np.ndarray:
        import torch

        rgb = image.convert("RGB")
        tensor_image = self._prepare_tensor(rgb)
        focal_px: float | None = (
            float(intrinsics.fx) if (self.use_known_focal and intrinsics is not None) else None
        )

        infer_fn = self.model.infer
        infer_kwargs: dict[str, Any] = {}
        try:
            params = inspect.signature(infer_fn).parameters
        except (TypeError, ValueError):
            params = {}

        if "f_px" in params:
            infer_kwargs["f_px"] = focal_px
        elif "focal_length_px" in params:
            infer_kwargs["focal_length_px"] = focal_px
        else:
            infer_kwargs["f_px"] = focal_px

        with torch.inference_mode():
            prediction = infer_fn(tensor_image, **infer_kwargs)

        raw_depth = prediction["depth"] if isinstance(prediction, dict) else prediction
        if hasattr(raw_depth, "detach"):
            raw_depth = raw_depth.detach().cpu().float().numpy()
        depth = np.asarray(raw_depth, dtype=np.float32)
        if depth.ndim > 2:
            depth = np.squeeze(depth)
        if depth.ndim != 2:
            raise ValueError(f"Expected 2D depth prediction from Depth Pro 2, got shape {depth.shape}")

        if isinstance(prediction, dict):
            est_f = prediction.get("focallength_px", prediction.get("focal_length_px"))
            if est_f is not None:
                if hasattr(est_f, "item"):
                    est_f = est_f.item()
                self.last_focal_length_px = float(est_f)
            else:
                self.last_focal_length_px = focal_px
        else:
            self.last_focal_length_px = focal_px

        # Sanitize sky/inf/nan values BEFORE optional resize so interpolation never spreads NaN
        depth = sanitize_depth_map(
            depth * self.scale_factor,
            min_depth_m=self.min_depth_m,
            max_depth_m=self.max_depth_m,
        )

        if depth.shape != (rgb.height, rgb.width):
            pil_depth = Image.fromarray(depth, mode="F").resize(
                (rgb.width, rgb.height), resample=Image.Resampling.BILINEAR
            )
            depth = sanitize_depth_map(
                np.asarray(pil_depth, dtype=np.float32),
                min_depth_m=self.min_depth_m,
                max_depth_m=self.max_depth_m,
            )

        return depth

    def predict(
        self,
        image: Image.Image,
        intrinsics: CameraIntrinsics | None = None,
    ) -> np.ndarray:
        return self.estimate(image, intrinsics=intrinsics)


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
