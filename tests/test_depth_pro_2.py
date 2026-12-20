"""Unit tests for optional Apple Depth Pro 2 backend, focal forwarding, and CLI wiring."""

from __future__ import annotations

import builtins
import importlib.util
import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ovg.benchmark import BenchmarkCondition, CounterfactualBenchmarkRunner
from ovg.datasets import generate_synthetic_quarry_benchmark
from ovg.depth import DepthPro2Estimator, sanitize_depth_map
from ovg.detectors import SpatialColorMockDetector
from ovg.pipeline import OpenVocabGroundingPipeline
from ovg.segmenters import LocalContrastSegmenter
from ovg.types import CameraIntrinsics


class _FakeDepthPro2ModelFPx:
    """Mock upstream Depth Pro 2 model accepting `f_px` and emitting NaN/Inf sky pixels."""

    def __init__(self, height: int = 120, width: int = 160) -> None:
        self.height = height
        self.width = width
        self.received_f_px: list[float | None] = []

    def infer(self, tensor_image, f_px: float | None = None):
        self.received_f_px.append(f_px)
        depth = np.full((self.height, self.width), 4.2, dtype=np.float32)
        depth[0:10, :] = np.inf        # sky pixels
        depth[10:15, :] = np.nan       # invalid pixels
        depth[15:20, :] = -5.0         # negative artifact
        depth[20:25, :] = 0.01         # below min clip
        return {
            "depth": depth,
            "focallength_px": 512.0 if f_px is None else f_px,
        }


class _FakeDepthPro2ModelFocalLengthPx:
    """Mock upstream variant accepting `focal_length_px` instead of `f_px`."""

    def __init__(self) -> None:
        self.received_focal_length_px: list[float | None] = []

    def infer(self, tensor_image, focal_length_px: float | None = None):
        self.received_focal_length_px.append(focal_length_px)
        depth = np.full((60, 80), 3.5, dtype=np.float32)
        return {"depth": depth, "focal_length_px": focal_length_px or 480.0}


class TestDepthPro2(unittest.TestCase):
    def test_missing_dependency_raises_clear_import_error(self) -> None:
        real_import = builtins.__import__

        def _block_depth_pro(name, *args, **kwargs):
            if name == "depth_pro_2":
                raise ImportError("No module named 'depth_pro_2'")
            return real_import(name, *args, **kwargs)

        with patch("builtins.__import__", side_effect=_block_depth_pro):
            with self.assertRaises(ImportError) as ctx:
                DepthPro2Estimator(model_variant="depthpro2-b")
            msg = str(ctx.exception)
            self.assertIn("ml-depth-pro-2", msg)
            self.assertIn("pip install", msg)

    def test_invalid_variant_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            DepthPro2Estimator(model_variant="depthpro2-xxl", model=_FakeDepthPro2ModelFPx())

    def test_sky_inf_nan_sanitization_and_clipping(self) -> None:
        raw = np.array([[np.nan, np.inf], [-np.inf, 0.02], [4.5, 250.0]], dtype=np.float32)
        clean = sanitize_depth_map(raw, min_depth_m=0.1, max_depth_m=100.0)
        self.assertTrue(np.all(np.isfinite(clean)))
        self.assertAlmostEqual(float(clean[0, 0]), 100.0, places=4)
        self.assertAlmostEqual(float(clean[0, 1]), 100.0, places=4)
        self.assertAlmostEqual(float(clean[1, 0]), 0.1, places=4)
        self.assertAlmostEqual(float(clean[1, 1]), 0.1, places=4)
        self.assertAlmostEqual(float(clean[2, 0]), 4.5, places=4)
        self.assertAlmostEqual(float(clean[2, 1]), 100.0, places=4)

        def _strict_uint8_transform(img_arr):
            if img_arr.dtype != np.uint8 or img_arr.ndim != 3 or img_arr.shape[-1] != 3:
                raise ValueError("Expected RGB uint8 ndarray")
            return img_arr.astype(np.float32)

        fake_model = _FakeDepthPro2ModelFPx(height=120, width=160)
        est = DepthPro2Estimator(
            model_variant="depthpro2-s",
            use_known_focal=False,
            model=fake_model,
            transform=_strict_uint8_transform,
        )
        rgb = Image.fromarray(np.full((120, 160, 3), 120, dtype=np.uint8))
        out = est.predict(rgb)
        self.assertEqual(out.shape, (120, 160))
        self.assertEqual(out.dtype, np.float32)
        self.assertTrue(np.all(np.isfinite(out)))
        self.assertGreaterEqual(float(out.min()), 0.1)
        self.assertLessEqual(float(out.max()), 100.0)
        self.assertAlmostEqual(float(out[0, 0]), 100.0, places=4)
        self.assertAlmostEqual(float(out[60, 80]), 4.2, places=4)

    def test_known_focal_vs_estimated_focal_dispatch(self) -> None:
        rgb = Image.fromarray(np.full((120, 160, 3), 120, dtype=np.uint8))
        cam = CameraIntrinsics.from_fov(width=160, height=120, hfov_deg=66.0)

        # 1. Estimated focal mode -> passes None even when intrinsics are supplied
        model_est = _FakeDepthPro2ModelFPx(height=120, width=160)
        est_fov = DepthPro2Estimator(
            model_variant="depthpro2-b",
            use_known_focal=False,
            model=model_est,
        )
        _ = est_fov.predict(rgb, intrinsics=cam)
        self.assertEqual(model_est.received_f_px, [None])
        self.assertAlmostEqual(est_fov.last_focal_length_px, 512.0, places=3)
        self.assertEqual(est_fov.name, "depth_pro_2:depthpro2-b:est_fx")

        # 2. Known focal mode -> forwards intrinsics.fx as f_px
        model_known = _FakeDepthPro2ModelFPx(height=120, width=160)
        est_known = DepthPro2Estimator(
            model_variant="depthpro2-b",
            use_known_focal=True,
            model=model_known,
        )
        _ = est_known.predict(rgb, intrinsics=cam)
        self.assertEqual(len(model_known.received_f_px), 1)
        self.assertAlmostEqual(model_known.received_f_px[0], cam.fx, places=4)
        self.assertAlmostEqual(est_known.last_focal_length_px, cam.fx, places=4)
        self.assertEqual(est_known.name, "depth_pro_2:depthpro2-b:known_fx")

        # 3. Also supports upstream `focal_length_px` kwarg signature + resizing
        model_alt = _FakeDepthPro2ModelFocalLengthPx()
        est_alt = DepthPro2Estimator(
            model_variant="depthpro2-l",
            use_known_focal=True,
            model=model_alt,
        )
        out_resized = est_alt.predict(rgb, intrinsics=cam)
        self.assertEqual(out_resized.shape, (120, 160))
        self.assertAlmostEqual(model_alt.received_focal_length_px[0], cam.fx, places=4)

    def test_pipeline_and_benchmark_forward_intrinsics_to_depth_pro_2(self) -> None:
        samples = generate_synthetic_quarry_benchmark(num_samples=2, seed=42)
        h, w = samples[0].image.height, samples[0].image.width
        fake_model = _FakeDepthPro2ModelFPx(height=h, width=w)
        est = DepthPro2Estimator(
            model_variant="depthpro2-b",
            use_known_focal=True,
            model=fake_model,
        )
        pipe = OpenVocabGroundingPipeline(
            detector=SpatialColorMockDetector(ignore_spatial=False),
            segmenter=LocalContrastSegmenter(),
            depth_estimator=est,
            depth_mode="monocular_rgb",
        )

        res = pipe.run(
            samples[0].image,
            samples[0].target_a.prompt,
            intrinsics=samples[0].intrinsics,
            depth_mode="monocular_rgb",
        )
        self.assertIsNotNone(res.waypoint_3d)
        self.assertTrue(np.isfinite(res.waypoint_3d.z))
        self.assertAlmostEqual(fake_model.received_f_px[-1], samples[0].intrinsics.fx, places=4)

        fake_model.received_f_px.clear()
        ablation = CounterfactualBenchmarkRunner(pipe).run_cached_spatial_ablation(
            samples=samples,
            conditions=[BenchmarkCondition("clean", 0)],
            depth_mode="monocular_rgb",
            run_depth=True,
            warmup_iters=0,
        )
        # 2 samples -> 2 depth calls, both receiving exact sample intrinsics.fx
        self.assertEqual(len(fake_model.received_f_px), 2)
        for received, sample in zip(fake_model.received_f_px, samples):
            self.assertAlmostEqual(received, sample.intrinsics.fx, places=4)
        self.assertIsNotNone(ablation["spatial"]["overall"]["mean_waypoint_err_mono_rgb_m"])

    def test_cli_flags_and_depth_backend_dispatch(self) -> None:
        script_path = ROOT / "scripts" / "run_benchmark.py"
        spec = importlib.util.spec_from_file_location("run_benchmark_mod", script_path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        args = mod.build_arg_parser().parse_args(
            [
                "--backend",
                "mock",
                "--depth-backend",
                "depth_pro_2",
                "--depth-pro-variant",
                "depthpro2-s",
                "--use-known-focal",
            ]
        )
        self.assertEqual(args.depth_backend, "depth_pro_2")
        self.assertEqual(args.depth_pro_variant, "depthpro2-s")
        self.assertTrue(args.use_known_focal)

        sentinel = MagicMock()
        with patch.object(mod, "DepthPro2Estimator", return_value=sentinel) as mock_cls:
            built = mod.build_depth_estimator(
                depth_backend=args.depth_backend,
                depth_model=args.depth_model,
                depth_pro_variant=args.depth_pro_variant,
                use_known_focal=args.use_known_focal,
                backend=args.backend,
            )
        self.assertIs(built, sentinel)
        mock_cls.assert_called_once_with(
            model_variant="depthpro2-s",
            use_known_focal=True,
            checkpoint_path=None,
            scale_factor=1.0,
        )


if __name__ == "__main__":
    unittest.main()
