"""Unit tests for optional MLflow and Weights & Biases experiment tracking."""

from __future__ import annotations

import builtins
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ovg.tracking import (
    ExperimentTracker,
    collect_artifact_files,
    flatten_ablation_metrics,
    flatten_report_metrics,
    get_git_sha,
)


def _sample_ablation_payload() -> dict:
    return {
        "raw": {
            "overall": {
                "num_pairs": 10,
                "counterfactual_switch_acc": 0.6,
                "mean_box_iou": 0.75,
                "mean_waypoint_err_oracle_rgbd_m": 0.08,
                "mean_waypoint_err_mono_rgb_m": None,
                "failure_modes": {"correct_switch": 6},
            },
            "summary_by_condition": {
                "clean": {"counterfactual_switch_acc": 0.8, "mean_box_iou": 0.82},
            },
            "summary_by_subset": {
                "explicit_spatial": {"counterfactual_switch_acc": 0.7},
            },
        },
        "spatial": {
            "overall": {
                "num_pairs": 10,
                "counterfactual_switch_acc": 0.9,
                "mean_box_iou": 0.88,
            },
            "summary_by_condition": {
                "clean": {"counterfactual_switch_acc": 1.0},
            },
            "summary_by_subset": {},
        },
        "ablation_comparison": {
            "rerank_pair_trigger_rate": 0.3,
            "rerank_helped_pairs": 3,
            "rerank_hurt_pairs": 0,
            "net_pair_gain": 3,
            "collapse_example_path": None,
        },
    }


class TestExperimentTracking(unittest.TestCase):
    def test_flatten_metrics_skips_none_and_non_numeric(self) -> None:
        payload = _sample_ablation_payload()
        flat_single = flatten_report_metrics(payload["raw"], prefix="raw")
        self.assertAlmostEqual(flat_single["raw/overall/counterfactual_switch_acc"], 0.6)
        self.assertAlmostEqual(flat_single["raw/cond/clean/mean_box_iou"], 0.82)
        self.assertAlmostEqual(flat_single["raw/subset/explicit_spatial/counterfactual_switch_acc"], 0.7)
        self.assertNotIn("raw/overall/mean_waypoint_err_mono_rgb_m", flat_single)
        self.assertNotIn("raw/overall/failure_modes", flat_single)

        flat_ablation = flatten_ablation_metrics(payload)
        self.assertAlmostEqual(flat_ablation["spatial/overall/counterfactual_switch_acc"], 0.9)
        self.assertAlmostEqual(flat_ablation["ablation/net_pair_gain"], 3.0)
        self.assertNotIn("ablation/collapse_example_path", flat_ablation)

    def test_noop_tracker_and_git_sha(self) -> None:
        sha = get_git_sha()
        self.assertIsInstance(sha, str)
        self.assertTrue(len(sha) >= 4)

        with ExperimentTracker(tracker="none") as tracker:
            logged = tracker.log_benchmark_run(
                _sample_ablation_payload(),
                params={"backend": "mock"},
                is_ablation=True,
            )
            self.assertIn("ablation/net_pair_gain", logged)

    def test_missing_optional_dependencies_raise_clear_import_error(self) -> None:
        real_import = builtins.__import__

        def _block_trackers(name, *args, **kwargs):
            if name in ("mlflow", "wandb"):
                raise ImportError(f"No module named '{name}'")
            return real_import(name, *args, **kwargs)

        with patch("builtins.__import__", side_effect=_block_trackers):
            with self.assertRaises(ImportError) as ctx_mlflow:
                ExperimentTracker(tracker="mlflow").start()
            self.assertIn("mlflow", str(ctx_mlflow.exception).lower())
            self.assertIn("pip install", str(ctx_mlflow.exception))

            with self.assertRaises(ImportError) as ctx_wandb:
                ExperimentTracker(tracker="wandb").start()
            self.assertIn("wandb", str(ctx_wandb.exception).lower())
            self.assertIn("pip install", str(ctx_wandb.exception))

    def test_mlflow_tracker_logs_params_metrics_and_artifacts(self) -> None:
        fake_mlflow = types.ModuleType("mlflow")
        fake_mlflow.set_tracking_uri = MagicMock()
        fake_mlflow.set_experiment = MagicMock()
        fake_mlflow.start_run = MagicMock()
        fake_mlflow.log_params = MagicMock()
        fake_mlflow.log_metrics = MagicMock()
        fake_mlflow.log_artifact = MagicMock()
        fake_mlflow.end_run = MagicMock()

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            (root / "ablation_comparison.json").write_text("{}", encoding="utf-8")
            (root / "spatial_reranked").mkdir()
            (root / "spatial_reranked" / "summary.csv").write_text("a,b\n1,2\n", encoding="utf-8")
            (root / "spatial_reranked" / "robustness_chart.png").write_bytes(b"png")
            (root / "ignored_temp.txt").write_text("ignore", encoding="utf-8")

            collected = collect_artifact_files(root)
            self.assertEqual(len(collected), 3)

            with patch.dict(sys.modules, {"mlflow": fake_mlflow}):
                with ExperimentTracker(
                    tracker="mlflow",
                    experiment_name="test-exp",
                    run_name="unit-run",
                    tracking_uri="file:///tmp/mlruns",
                ) as tracker:
                    tracker.log_benchmark_run(
                        _sample_ablation_payload(),
                        params={"backend": "mock", "box_threshold": 0.15},
                        output_dir=root,
                        is_ablation=True,
                    )

        fake_mlflow.set_tracking_uri.assert_called_once_with("file:///tmp/mlruns")
        fake_mlflow.set_experiment.assert_called_once_with("test-exp")
        fake_mlflow.start_run.assert_called_once()
        fake_mlflow.log_params.assert_called_once()
        fake_mlflow.log_metrics.assert_called_once()
        self.assertEqual(fake_mlflow.log_artifact.call_count, 3)
        fake_mlflow.end_run.assert_called_once()

    def test_wandb_tracker_logs_config_metrics_and_artifact(self) -> None:
        fake_wandb = types.ModuleType("wandb")
        fake_run = MagicMock()
        fake_artifact = MagicMock()
        fake_wandb.init = MagicMock(return_value=fake_run)
        fake_wandb.log = MagicMock()
        fake_wandb.Artifact = MagicMock(return_value=fake_artifact)
        fake_wandb.Image = MagicMock(side_effect=lambda p: f"img:{p}")
        fake_wandb.finish = MagicMock()

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            (root / "ablation_comparison.json").write_text("{}", encoding="utf-8")
            (root / "counterfactual_collapse_example.png").write_bytes(b"png")

            with patch.dict(sys.modules, {"wandb": fake_wandb}):
                with ExperimentTracker(
                    tracker="wandb",
                    wandb_project="ovg-test",
                    run_name="unit-wandb",
                    tags={"backend": "mock"},
                ) as tracker:
                    tracker.log_benchmark_run(
                        _sample_ablation_payload(),
                        params={"backend": "mock"},
                        output_dir=root,
                        is_ablation=True,
                    )

        fake_wandb.init.assert_called_once_with(
            project="ovg-test",
            name="unit-wandb",
            tags=["backend:mock"],
        )
        fake_run.config.update.assert_called_once()
        self.assertGreaterEqual(fake_wandb.log.call_count, 2)  # metrics + image
        self.assertEqual(fake_artifact.add_file.call_count, 2)
        fake_run.log_artifact.assert_called_once_with(fake_artifact)
        fake_wandb.finish.assert_called_once()


if __name__ == "__main__":
    unittest.main()
