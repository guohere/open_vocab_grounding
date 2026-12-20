"""Metric depth fine-tuning utilities for Apple Depth Pro 2 (decoder-only & scalar calibration).

Implements:
  - MetricDepthCompositeLoss: Canonical inverse-depth trimmed L1 + SILog (gamma=0.5)
    + multi-scale finite-difference inverse-depth gradient loss (sky/NaN-safe).
  - ScalarCalibratedDepthEstimator + fit_scalar_calibration: 1-parameter Tier 2 baseline
    (alpha * d_hat) fitted on a training split via median depth ratio.
  - freeze_backbone_for_decoder_finetune: Freezes ViT `encoder` and `fov`, keeping only
    `decoder` + `head` trainable so general features remain intact on small datasets.
  - QuarryDepthDataset: Geometry-safe augmentations (horizontal flip, mild photometric
    jitter, optional severity-1 corruptions — never uncalibrated scale/zoom crops).
  - save_decoder_checkpoint / load_decoder_checkpoint: Lightweight decoder-only state dicts.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageEnhance

from ovg.bridge_3d import mask_to_3d_waypoint
from ovg.corruptions import apply_corruption
from ovg.depth import BaseDepthEstimator, sanitize_depth_map
from ovg.metrics import depth_abs_rel, scale_align_depth_map, waypoint_3d_error_m
from ovg.types import CameraIntrinsics, CounterfactualSample


class MetricDepthCompositeLoss(nn.Module):
    """Three-term metric depth loss operating cleanly on Depth Pro 2's canonical inverse depth.

    L = L_canonical_inv_L1 (trimmed) + lambda_silog * L_SILog (gamma=0.5) + lambda_grad * L_grad

    Depth Pro 2 predicts focal-normalized canonical inverse depth:
        C_pred = f_px / (W * d_pred)  <=>  d_pred = f_px / (W * C_pred)
    """

    def __init__(
        self,
        lambda_silog: float = 0.5,
        lambda_grad: float = 0.5,
        silog_gamma: float = 0.5,
        trim_fraction: float = 0.15,
        grad_scales: int = 3,
        min_depth_m: float = 0.5,
        max_depth_m: float = 25.0,
    ) -> None:
        super().__init__()
        self.lambda_silog = float(lambda_silog)
        self.lambda_grad = float(lambda_grad)
        self.silog_gamma = float(silog_gamma)
        self.trim_fraction = float(trim_fraction)
        self.grad_scales = int(grad_scales)
        self.min_depth_m = float(min_depth_m)
        self.max_depth_m = float(max_depth_m)

    def _multiscale_gradient_loss(
        self,
        pred_c: torch.Tensor,
        gt_c: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Compute L1 finite-difference gradient loss across spatial scales."""
        p = pred_c.unsqueeze(0).unsqueeze(0)  # (1, 1, H, W)
        g = gt_c.unsqueeze(0).unsqueeze(0)
        m = valid_mask.float().unsqueeze(0).unsqueeze(0)

        total = pred_c.new_tensor(0.0)
        used_scales = 0
        for scale in range(self.grad_scales):
            if scale > 0:
                if p.shape[-2] < 8 or p.shape[-1] < 8:
                    break
                p = F.avg_pool2d(p, kernel_size=2, stride=2)
                g = F.avg_pool2d(g, kernel_size=2, stride=2)
                m = (F.avg_pool2d(m, kernel_size=2, stride=2) > 0.99).float()

            diff = p - g
            mx = m[:, :, :, 1:] * m[:, :, :, :-1]
            my = m[:, :, 1:, :] * m[:, :, :-1, :]
            gx = torch.abs(diff[:, :, :, 1:] - diff[:, :, :, :-1]) * mx
            gy = torch.abs(diff[:, :, 1:, :] - diff[:, :, :-1, :]) * my

            denom_x = mx.sum().clamp_min(1.0)
            denom_y = my.sum().clamp_min(1.0)
            total = total + (gx.sum() / denom_x) + (gy.sum() / denom_y)
            used_scales += 1

        return total / max(used_scales, 1)

    def forward(
        self,
        pred_canonical_inv: torch.Tensor,
        gt_depth_m: torch.Tensor,
        fx: float,
        width: int,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Compute total composite loss and scalar component dictionary for one frame (H, W)."""
        pred_c = pred_canonical_inv.float().squeeze()
        gt_d = gt_depth_m.float().squeeze()
        if pred_c.shape != gt_d.shape:
            pred_c = F.interpolate(
                pred_c.unsqueeze(0).unsqueeze(0),
                size=gt_d.shape,
                mode="bilinear",
                align_corners=False,
            ).squeeze(0).squeeze(0)

        valid = (
            torch.isfinite(gt_d)
            & (gt_d >= self.min_depth_m)
            & (gt_d <= self.max_depth_m)
            & torch.isfinite(pred_c)
        )
        if not bool(valid.any()):
            zero = pred_c.sum() * 0.0
            return zero, {"total": 0.0, "inv_l1": 0.0, "silog": 0.0, "grad": 0.0}

        scale = float(fx) / max(float(width), 1.0)
        safe_gt_d = torch.where(valid, gt_d, gt_d.new_tensor(1.0))
        gt_c = scale / safe_gt_d

        # 1. Trimmed canonical inverse-depth L1 (drops largest residuals to ignore noisy edges)
        residuals = torch.abs(pred_c[valid] - gt_c[valid])
        n_valid = residuals.numel()
        if n_valid >= 20 and 0.0 < self.trim_fraction < 0.5:
            k_keep = max(1, int(n_valid * (1.0 - self.trim_fraction)))
            kept, _ = torch.topk(residuals, k=k_keep, largest=False)
            loss_inv_l1 = kept.mean()
        else:
            loss_inv_l1 = residuals.mean()

        # 2. Scale-Invariant Log Loss (gamma=0.5 balances relative shape + metric scale)
        pred_d = (scale / pred_c.clamp_min(1e-5)).clamp(min=0.05, max=200.0)
        log_diff = torch.log(pred_d[valid]) - torch.log(safe_gt_d[valid])
        silog_var = torch.mean(log_diff ** 2) - self.silog_gamma * (torch.mean(log_diff) ** 2)
        loss_silog = torch.sqrt(silog_var.clamp_min(1e-8))

        # 3. Multi-scale gradient loss on canonical inverse depth
        loss_grad = self._multiscale_gradient_loss(pred_c, gt_c, valid)

        total = loss_inv_l1 + self.lambda_silog * loss_silog + self.lambda_grad * loss_grad
        stats = {
            "total": float(total.detach().item()),
            "inv_l1": float(loss_inv_l1.detach().item()),
            "silog": float(loss_silog.detach().item()),
            "grad": float(loss_grad.detach().item()),
        }
        return total, stats


class ScalarCalibratedDepthEstimator(BaseDepthEstimator):
    """Tier 2 baseline: 1-parameter scalar scale calibration (alpha * base_depth)."""

    def __init__(
        self,
        base_estimator: BaseDepthEstimator,
        alpha: float = 1.0,
        min_depth_m: float = 0.1,
        max_depth_m: float = 100.0,
    ) -> None:
        self.base_estimator = base_estimator
        self.alpha = float(alpha)
        self.min_depth_m = float(min_depth_m)
        self.max_depth_m = float(max_depth_m)
        self.name = f"calibrated({base_estimator.name},alpha={self.alpha:.4f})"

    def estimate(self, image: Image.Image) -> np.ndarray:
        raw = self.base_estimator.estimate(image)
        return sanitize_depth_map(raw * self.alpha, self.min_depth_m, self.max_depth_m)

    def predict(
        self,
        image: Image.Image,
        intrinsics: CameraIntrinsics | None = None,
    ) -> np.ndarray:
        raw = self.base_estimator.predict(image, intrinsics=intrinsics)
        return sanitize_depth_map(raw * self.alpha, self.min_depth_m, self.max_depth_m)


def fit_scalar_calibration(
    estimator: BaseDepthEstimator,
    samples: list[CounterfactualSample],
    min_depth_m: float = 0.5,
    max_depth_m: float = 25.0,
    use_object_masks: bool = False,
) -> float:
    """Fit a single global scale multiplier alpha = median(d_gt / d_pred) on training samples."""
    ratios: list[np.ndarray] = []
    for s in samples:
        if s.depth_map is None:
            continue
        pred = estimator.predict(s.image, intrinsics=s.intrinsics)
        gt = np.asarray(s.depth_map, dtype=np.float32)
        valid = np.isfinite(gt) & np.isfinite(pred) & (gt >= min_depth_m) & (gt <= max_depth_m) & (pred > 1e-3)
        if use_object_masks and (s.target_a.mask is not None or s.target_b.mask is not None):
            obj_mask = np.zeros_like(valid, dtype=bool)
            if s.target_a.mask is not None:
                obj_mask |= s.target_a.mask
            if s.target_b.mask is not None:
                obj_mask |= s.target_b.mask
            if (valid & obj_mask).any():
                valid = valid & obj_mask
        if valid.any():
            # Subsample evenly so each frame contributes equal weight
            frame_ratios = (gt[valid] / pred[valid]).astype(np.float64)
            ratios.append(np.array([float(np.median(frame_ratios))], dtype=np.float64))

    if not ratios:
        raise ValueError("No valid depth pixels found to fit scalar calibration.")
    return float(np.median(np.concatenate(ratios)))


def freeze_backbone_for_decoder_finetune(model: nn.Module) -> tuple[int, int]:
    """Freeze ViT `encoder` and `fov`, keeping only `decoder` and `head` trainable.

    Returns (trainable_param_count, total_param_count).
    """
    for param in model.parameters():
        param.requires_grad = False

    trainable_modules = ("decoder", "head")
    found_any = False
    for name, mod in model.named_children():
        if name in trainable_modules:
            found_any = True
            for param in mod.parameters():
                param.requires_grad = True
            mod.train()
        else:
            mod.eval()

    if not found_any:
        raise ValueError(
            "Model has neither `decoder` nor `head` child modules; cannot apply decoder-only freezing."
        )

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return int(trainable), int(total)


def save_decoder_checkpoint(
    model: nn.Module,
    path: str | Path,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Save only the fine-tuned `decoder` + `head` state dict (~4-44 MB) plus metadata."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    decoder_state: dict[str, torch.Tensor] = {}
    for k, v in model.state_dict().items():
        if k.startswith(("decoder.", "head.")):
            decoder_state[k] = v.detach().cpu()
    payload = {
        "decoder_state_dict": decoder_state,
        "metadata": dict(metadata or {}),
    }
    torch.save(payload, out)
    return out


def load_decoder_checkpoint(model: nn.Module, path: str | Path) -> dict[str, Any]:
    """Load fine-tuned `decoder` + `head` weights into a DepthPro2 model in place."""
    ckpt = torch.load(Path(path), map_location="cpu", weights_only=False)
    state = ckpt["decoder_state_dict"] if "decoder_state_dict" in ckpt else ckpt
    incompatible = model.load_state_dict(state, strict=False)
    if incompatible.unexpected_keys:
        raise RuntimeError(
            f"Unexpected keys while loading decoder checkpoint: {incompatible.unexpected_keys[:5]}"
        )
    return dict(ckpt.get("metadata", {}))


class QuarryDepthDataset:
    """Lightweight manifest-backed RGB-D dataset with geometry-safe augmentations.

    Safe augmentations:
      - Horizontal flip (p=0.5): flips both RGB and depth identically (preserves metric depth & fx)
      - Mild brightness/contrast jitter (0.88 - 1.12)
      - Optional severity-1 adverse quarry corruptions (`gaussian_blur`, `low_light`, `glare_dust`)
    Explicitly avoids random zoom/crop without focal-length rescaling.
    """

    def __init__(
        self,
        manifest_path: str | Path,
        augment: bool = False,
        corruption_prob: float = 0.0,
        seed: int = 42,
    ) -> None:
        self.manifest_path = Path(manifest_path)
        self.base_dir = self.manifest_path.parent
        self.augment = bool(augment)
        self.corruption_prob = float(corruption_prob)
        self.rng = np.random.default_rng(seed)

        self.records: list[dict[str, Any]] = []
        with self.manifest_path.open("r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if s:
                    self.records.append(json.loads(s))

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.records[idx]
        rgb = Image.open(self.base_dir / row["image_path"]).convert("RGB")
        depth = np.load(self.base_dir / row["depth_path"]).astype(np.float32)
        intrinsics = CameraIntrinsics.from_fov(
            rgb.width, rgb.height, hfov_deg=float(row.get("hfov_deg", 60.0))
        )

        if self.augment:
            # 1. Geometry-safe horizontal flip
            if float(self.rng.random()) < 0.5:
                rgb = rgb.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                depth = np.ascontiguousarray(depth[:, ::-1])

            # 2. Mild photometric jitter
            b_factor = float(self.rng.uniform(0.88, 1.12))
            c_factor = float(self.rng.uniform(0.88, 1.12))
            rgb = ImageEnhance.Brightness(rgb).enhance(b_factor)
            rgb = ImageEnhance.Contrast(rgb).enhance(c_factor)

            # 3. Optional mild (severity=1) adverse quarry corruptions
            if self.corruption_prob > 0.0 and float(self.rng.random()) < self.corruption_prob:
                corr = str(self.rng.choice(["gaussian_blur", "low_light", "glare_dust"]))
                corr_seed = int(self.rng.integers(0, 100_000))
                rgb = apply_corruption(rgb, corruption=corr, severity=1, seed=corr_seed)

        return {
            "sample_id": row["sample_id"],
            "image": rgb,
            "depth": depth,
            "intrinsics": intrinsics,
            "mask_a_path": row.get("mask_a_path"),
            "mask_b_path": row.get("mask_b_path"),
        }


def evaluate_depth_on_samples(
    estimator: BaseDepthEstimator,
    samples: list[CounterfactualSample],
    corruption: str = "clean",
    severity: int = 0,
    seed: int = 42,
) -> dict[str, float]:
    """Fast depth-only evaluation using GT target masks (isolates depth quality during validation)."""
    raw_errs: list[float] = []
    aln_errs: list[float] = []
    abs_rels: list[float] = []

    for idx, s in enumerate(samples):
        if s.depth_map is None:
            continue
        img = apply_corruption(s.image, corruption=corruption, severity=severity, seed=seed + idx)
        pred_d = estimator.predict(img, intrinsics=s.intrinsics)
        aln_d = scale_align_depth_map(pred_d, s.depth_map)

        for target in (s.target_a, s.target_b):
            if target.mask is None or target.waypoint_3d is None:
                continue
            ar = depth_abs_rel(pred_d, s.depth_map, mask=target.mask)
            if ar is not None:
                abs_rels.append(ar)
            try:
                wp_raw = mask_to_3d_waypoint(target.mask, pred_d, intrinsics=s.intrinsics)
                wp_aln = mask_to_3d_waypoint(target.mask, aln_d, intrinsics=s.intrinsics)
                e_raw = waypoint_3d_error_m(wp_raw.as_array(), target.waypoint_3d)
                e_aln = waypoint_3d_error_m(wp_aln.as_array(), target.waypoint_3d)
                if e_raw is not None:
                    raw_errs.append(e_raw)
                if e_aln is not None:
                    aln_errs.append(e_aln)
            except ValueError:
                continue

    return {
        "num_targets": len(raw_errs),
        "raw_mono3d_m": round(float(np.mean(raw_errs)), 4) if raw_errs else float("nan"),
        "aligned_mono3d_m": round(float(np.mean(aln_errs)), 4) if aln_errs else float("nan"),
        "abs_rel": round(float(np.mean(abs_rels)), 4) if abs_rels else float("nan"),
    }
