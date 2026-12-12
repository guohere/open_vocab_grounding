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
        self.assertLess(spa_rep["overall"]["mean_waypoint_err_m"], 0.25)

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
