"""End-to-end integration tests for Pipeline, Datasets, Spatial Ablation & Benchmark Exports."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ovg.benchmark import BenchmarkCondition, CounterfactualBenchmarkRunner
from ovg.datasets import generate_synthetic_quarry_benchmark, load_jsonl_counterfactual_dataset
from ovg.depth import SyntheticPlanarDepthEstimator
from ovg.detectors import SpatialColorMockDetector
from ovg.pipeline import OpenVocabGroundingPipeline
from ovg.segmenters import LocalContrastSegmenter


class TestPipelineAndBenchmark(unittest.TestCase):
    def test_spatial_rerank_recovers_counterfactual_switch_accuracy(self) -> None:
        """Verify raw spatially-blind detector collapses on identical-color L/R pairs,
        and enabling spatial reranking recovers clean Counterfactual Switch Accuracy."""
        samples = generate_synthetic_quarry_benchmark(num_samples=6, seed=42)

        pipe_raw = OpenVocabGroundingPipeline(
            detector=SpatialColorMockDetector(ignore_spatial=True),
            segmenter=LocalContrastSegmenter(),
            depth_estimator=SyntheticPlanarDepthEstimator(),
            use_spatial_rerank=False,
        )
        pipe_spatial = OpenVocabGroundingPipeline(
            detector=SpatialColorMockDetector(ignore_spatial=True),
            segmenter=LocalContrastSegmenter(),
            depth_estimator=SyntheticPlanarDepthEstimator(),
            use_spatial_rerank=True,
            spatial_weight=0.35,
        )

        conds = [BenchmarkCondition("clean", 0)]
        raw_rep = CounterfactualBenchmarkRunner(pipe_raw).run(samples, conditions=conds)
        spa_rep = CounterfactualBenchmarkRunner(pipe_spatial).run(samples, conditions=conds)

        csa_raw = raw_rep["overall"]["counterfactual_switch_acc"]
        csa_spa = spa_rep["overall"]["counterfactual_switch_acc"]

        # Half of the 6 synthetic scenes are hard identical-color L/R pairs -> raw must fail them
        self.assertLessEqual(csa_raw, 0.67)
        # With spatial reranking enabled, clean CSA should jump substantially (>= 0.90)
        self.assertGreaterEqual(csa_spa, 0.90)
        self.assertGreater(csa_spa, csa_raw)
        # Oracle RGB-D mode isolates 2D mask/bridge error (< 0.25m); Monocular mode is also tracked
        self.assertLess(spa_rep["overall"]["mean_waypoint_err_oracle_rgbd_m"], 0.25)
        self.assertIsNotNone(spa_rep["overall"]["mean_waypoint_err_mono_rgb_m"])

    def test_benchmark_exports_all_artifacts(self) -> None:
        samples = generate_synthetic_quarry_benchmark(num_samples=4, seed=7)
        pipe = OpenVocabGroundingPipeline(
            detector=SpatialColorMockDetector(ignore_spatial=False),
            segmenter=LocalContrastSegmenter(),
            depth_estimator=SyntheticPlanarDepthEstimator(),
            use_spatial_rerank=True,
        )
        conds = [
            BenchmarkCondition("clean", 0),
            BenchmarkCondition("gaussian_blur", 1),
            BenchmarkCondition("glare_dust", 1),
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir) / "run_01"
            report = CounterfactualBenchmarkRunner(pipe).run(
                samples, conditions=conds, output_dir=out_dir, max_visuals_per_condition=1
            )
            self.assertEqual(report["config"]["num_samples"], 4)
            self.assertTrue((out_dir / "results.json").exists())
            self.assertTrue((out_dir / "summary.csv").exists())
            self.assertTrue((out_dir / "robustness_chart.png").exists())
            visuals = list((out_dir / "visuals").glob("*.png"))
            self.assertEqual(len(visuals), len(conds))

    def test_cached_single_pass_ablation_and_dual_3d_metrics(self) -> None:
        """Verify cached ablation runs detector ONCE per prompt, separates Oracle vs Mono 3D,
        and logs accurate rerank_trigger_rate & rerank_helped_pairs."""
        samples = generate_synthetic_quarry_benchmark(num_samples=6, seed=42)

        class CountingDetector(SpatialColorMockDetector):
            def __init__(self) -> None:
                super().__init__(ignore_spatial=True)
                self.calls = 0

            def detect(self, image, prompt, box_threshold=0.25, text_threshold=0.20):
                self.calls += 1
                return super().detect(image, prompt, box_threshold, text_threshold)

        # Synthetic monocular depth estimator with deliberate +1.5m bias vs GT depth
        class BiasedMonoDepth(SyntheticPlanarDepthEstimator):
            def estimate(self, image):
                return super().estimate(image) + 1.5

        det = CountingDetector()
        pipe = OpenVocabGroundingPipeline(
            detector=det,
            segmenter=LocalContrastSegmenter(),
            depth_estimator=BiasedMonoDepth(),
            use_spatial_rerank=True,
            spatial_weight=0.35,
            box_threshold=0.25,
            candidate_threshold=0.12,
            depth_mode="monocular_rgb",
        )
        pipe.warmup(samples[0].image, samples[0].target_a.prompt, num_iters=1)
        det.calls = 0

        res = CounterfactualBenchmarkRunner(pipe).run_cached_spatial_ablation(
            samples=samples,
            conditions=[BenchmarkCondition("clean", 0)],
            candidate_threshold=0.12,
            box_threshold=0.25,
            depth_mode="monocular_rgb",
            run_depth=True,
            warmup_iters=0,
        )

        # Exactly 1 detector call per prompt (6 samples * 2 prompts = 12 calls, NOT 24!)
        self.assertEqual(det.calls, 12)

        raw_ov = res["raw"]["overall"]
        spa_ov = res["spatial"]["overall"]
        delta = res["ablation_comparison"]

        # Spatial reranking must fire and help on identical-color L/R pairs
        self.assertGreater(delta["rerank_changed_pairs"], 0)
        self.assertGreater(delta["rerank_helped_pairs"], 0)
        self.assertGreater(spa_ov["counterfactual_switch_acc"], raw_ov["counterfactual_switch_acc"])

        # Dual-mode 3D error must clearly separate Oracle RGB-D (< 0.15m) vs biased Monocular (> 1.0m)
        self.assertLess(spa_ov["mean_waypoint_err_oracle_rgbd_m"], 0.15)
        self.assertGreater(spa_ov["mean_waypoint_err_mono_rgb_m"], 1.0)
        self.assertLess(
            spa_ov["mean_waypoint_err_mono_aligned_m"],
            spa_ov["mean_waypoint_err_mono_rgb_m"],
        )
        self.assertGreater(spa_ov["mean_depth_abs_rel"], 0.25)

    def test_jsonl_custom_dataset_loader(self) -> None:
        samples = generate_synthetic_quarry_benchmark(num_samples=1, seed=11)
        s = samples[0]

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            s.image.save(root / "frame_001.png")
            np.save(root / "depth_001.npy", s.depth_map)
            Image.fromarray((s.target_a.mask.astype(np.uint8)) * 255).save(root / "mask_a.png")
            Image.fromarray((s.target_b.mask.astype(np.uint8)) * 255).save(root / "mask_b.png")

            manifest = root / "manifest.jsonl"
            row = {
                "sample_id": "quarry_sim_001",
                "image_path": "frame_001.png",
                "depth_path": "depth_001.npy",
                "hfov_deg": 60.0,
                "prompt_a": s.target_a.prompt,
                "box_a": s.target_a.box.as_list(),
                "mask_a_path": "mask_a.png",
                "prompt_b": s.target_b.prompt,
                "box_b": s.target_b.box.as_list(),
                "mask_b_path": "mask_b.png",
            }
            manifest.write_text(json.dumps(row) + "\n", encoding="utf-8")

            loaded = load_jsonl_counterfactual_dataset(manifest)
            self.assertEqual(len(loaded), 1)
            self.assertEqual(loaded[0].sample_id, "quarry_sim_001")
            self.assertIsNotNone(loaded[0].depth_map)
            self.assertIsNotNone(loaded[0].target_a.waypoint_3d)
            self.assertAlmostEqual(
                loaded[0].target_a.waypoint_3d[2], s.target_a.waypoint_3d[2], places=3
            )


if __name__ == "__main__":
    unittest.main()
