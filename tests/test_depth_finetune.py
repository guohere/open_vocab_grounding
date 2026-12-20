"""CPU unit tests for Depth Pro 2 metric loss, scalar calibration, freezing, and checkpoints."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ovg.datasets import generate_synthetic_quarry_benchmark
from ovg.depth import DepthPro2Estimator, SyntheticPlanarDepthEstimator
from ovg.depth_finetune import (
    MetricDepthCompositeLoss,
    QuarryDepthDataset,
    ScalarCalibratedDepthEstimator,
    fit_scalar_calibration,
    freeze_backbone_for_decoder_finetune,
    load_decoder_checkpoint,
    save_decoder_checkpoint,
)
from ovg.types import CameraIntrinsics


class _DummyDepthPro2Module(nn.Module):
    """Minimal torch module mirroring DepthPro2's encoder/decoder/head/fov layout."""

    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.Linear(4, 4)
        self.decoder = nn.Linear(4, 4)
        self.head = nn.Linear(4, 1)
        self.fov = nn.Linear(4, 1)

    def infer(self, tensor_image, f_px: float | None = None):
        h, w = 40, 60
        bias_val = float(self.head.bias.detach().item())
        depth = np.full((h, w), max(0.5, 4.0 + bias_val), dtype=np.float32)
        return {"depth": depth, "focallength_px": f_px or 500.0}


class TestDepthFinetune(unittest.TestCase):
    def test_composite_loss_zero_on_perfect_and_safe_on_sky_inf_nan(self) -> None:
        loss_fn = MetricDepthCompositeLoss(lambda_silog=0.5, lambda_grad=0.5, trim_fraction=0.15)
        h, w, fx = 48, 64, 500.0
        scale = fx / float(w)

        yy = torch.linspace(2.5, 8.0, h).unsqueeze(1).repeat(1, w)
        gt_d = yy.clone()
        # Add inf sky and nan pixels to GT
        gt_d[0:6, :] = float("inf")
        gt_d[6:8, :] = float("nan")

        # Exact canonical inverse depth prediction
        pred_c_exact = (scale / yy).requires_grad_(True)
        loss_zero, stats_zero = loss_fn(pred_c_exact, gt_d, fx=fx, width=w)
        self.assertLess(stats_zero["total"], 1e-4)
        loss_zero.backward()
        self.assertTrue(torch.isfinite(pred_c_exact.grad).all())

        # Perturbed prediction -> positive finite loss & finite gradients
        pred_c_bad = (scale / (yy * 1.8)).detach().requires_grad_(True)
        loss_bad, stats_bad = loss_fn(pred_c_bad, gt_d, fx=fx, width=w)
        self.assertGreater(stats_bad["total"], 0.1)
        self.assertGreater(stats_bad["inv_l1"], 0.0)
        self.assertGreater(stats_bad["silog"], 0.0)
        loss_bad.backward()
        self.assertTrue(torch.isfinite(pred_c_bad.grad).all())

    def test_scalar_calibration_recovers_exact_multiplier(self) -> None:
        samples = generate_synthetic_quarry_benchmark(num_samples=4, seed=9)

        class _DoubleGTDepth(SyntheticPlanarDepthEstimator):
            def predict(self, image, intrinsics=None):
                # Find matching sample depth and double it (simulating 2x scale bias)
                for s in samples:
                    if np.array_equal(np.asarray(s.image), np.asarray(image)):
                        return (s.depth_map * 2.0).astype(np.float32)
                return super().estimate(image)

        base = _DoubleGTDepth()
        alpha = fit_scalar_calibration(base, samples)
        self.assertAlmostEqual(alpha, 0.5, places=3)

        calibrated = ScalarCalibratedDepthEstimator(base, alpha=alpha)
        pred = calibrated.predict(samples[0].image, intrinsics=samples[0].intrinsics)
        np.testing.assert_allclose(pred, samples[0].depth_map, atol=1e-2)

    def test_freeze_backbone_and_decoder_checkpoint_roundtrip(self) -> None:
        mod_a = _DummyDepthPro2Module()
        trainable, total = freeze_backbone_for_decoder_finetune(mod_a)

        self.assertFalse(any(p.requires_grad for p in mod_a.encoder.parameters()))
        self.assertFalse(any(p.requires_grad for p in mod_a.fov.parameters()))
        self.assertTrue(all(p.requires_grad for p in mod_a.decoder.parameters()))
        self.assertTrue(all(p.requires_grad for p in mod_a.head.parameters()))
        expected_trainable = sum(p.numel() for p in mod_a.decoder.parameters()) + sum(
            p.numel() for p in mod_a.head.parameters()
        )
        self.assertEqual(trainable, expected_trainable)
        self.assertGreater(total, trainable)

        with torch.no_grad():
            mod_a.head.bias.fill_(2.5)
            mod_a.encoder.bias.fill_(9.0)

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt = Path(tmpdir) / "best_decoder.pt"
            save_decoder_checkpoint(mod_a, ckpt, metadata={"epoch": 7})

            mod_b = _DummyDepthPro2Module()
            with torch.no_grad():
                mod_b.head.bias.fill_(0.0)
                mod_b.encoder.bias.fill_(1.0)

            meta = load_decoder_checkpoint(mod_b, ckpt)
            self.assertEqual(meta["epoch"], 7)
            self.assertAlmostEqual(float(mod_b.head.bias.item()), 2.5, places=5)
            # Encoder must NOT be overwritten by decoder-only checkpoint
            self.assertAlmostEqual(float(mod_b.encoder.bias.mean().item()), 1.0, places=5)

            # Also verify DepthPro2Estimator(checkpoint_path=..., scale_factor=...) loads cleanly
            mod_c = _DummyDepthPro2Module()
            with torch.no_grad():
                mod_c.head.bias.fill_(0.0)
            est = DepthPro2Estimator(
                model_variant="depthpro2-s",
                use_known_focal=True,
                checkpoint_path=ckpt,
                scale_factor=0.5,
                model=mod_c,
            )
            rgb = Image.fromarray(np.full((40, 60, 3), 100, dtype=np.uint8))
            out = est.predict(rgb, intrinsics=CameraIntrinsics.from_fov(60, 40, 60.0))
            # (4.0 + 2.5) * 0.5 = 3.25
            self.assertAlmostEqual(float(out[20, 30]), 3.25, places=3)

    def test_quarry_depth_dataset_flip_keeps_rgb_and_depth_aligned(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            # Left half bright (220) + close (2.0m); right half dark (40) + far (8.0m)
            rgb = np.zeros((40, 60, 3), dtype=np.uint8)
            rgb[:, :30, :] = 220
            rgb[:, 30:, :] = 40
            depth = np.zeros((40, 60), dtype=np.float32)
            depth[:, :30] = 2.0
            depth[:, 30:] = 8.0

            Image.fromarray(rgb).save(root / "0.png")
            np.save(root / "0.npy", depth)
            manifest = root / "manifest.jsonl"
            manifest.write_text(
                json.dumps(
                    {
                        "sample_id": "s0",
                        "image_path": "0.png",
                        "depth_path": "0.npy",
                        "hfov_deg": 66.0,
                    }
                )
                + "\n",
                encoding="utf-8",
            )

            ds = QuarryDepthDataset(manifest, augment=True, corruption_prob=0.0, seed=123)
            for _ in range(10):
                item = ds[0]
                arr = np.asarray(item["image"])
                d = item["depth"]
                bright_on_left = arr[:, :30].mean() > arr[:, 30:].mean()
                close_on_left = d[:, :30].mean() < d[:, 30:].mean()
                # Whether flipped or unflipped, bright half must ALWAYS stay aligned with close depth!
                self.assertEqual(bright_on_left, close_on_left)


if __name__ == "__main__":
    unittest.main()
