"""Counterfactual Spatial Grounding Benchmark Runner with CSV/JSON & Visual Exports."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ovg.corruptions import apply_corruption
from ovg.metrics import (
    CounterfactualPairMetrics,
    aggregate_pair_metrics,
    evaluate_counterfactual_pair,
)
from ovg.pipeline import OpenVocabGroundingPipeline
from ovg.types import CounterfactualSample
from ovg.visualization import plot_corruption_robustness, render_counterfactual_comparison


@dataclass
class BenchmarkCondition:
    """Single visual corruption condition (name + severity)."""

    corruption: str
    severity: int = 2

    @property
    def tag(self) -> str:
        return "clean" if self.corruption == "clean" else f"{self.corruption}_s{self.severity}"


class CounterfactualBenchmarkRunner:
    """Runs controlled counterfactual grounding evaluations across corruptions & datasets."""

    def __init__(
        self,
        pipeline: OpenVocabGroundingPipeline,
        iou_threshold: float = 0.5,
        seed: int = 42,
    ) -> None:
        self.pipeline = pipeline
        self.iou_threshold = iou_threshold
        self.seed = seed

    def run(
        self,
        samples: list[CounterfactualSample],
        conditions: list[BenchmarkCondition] | None = None,
        output_dir: str | Path | None = None,
        max_visuals_per_condition: int = 3,
    ) -> dict[str, Any]:
        """Run all samples across all corruption conditions and optionally export artifacts."""
        conds = conditions or [
            BenchmarkCondition("clean", 0),
            BenchmarkCondition("gaussian_blur", 2),
            BenchmarkCondition("low_light", 2),
            BenchmarkCondition("glare_dust", 2),
            BenchmarkCondition("occlusion", 2),
        ]

        out_path = Path(output_dir) if output_dir is not None else None
        if out_path is not None:
            out_path.mkdir(parents=True, exist_ok=True)
            (out_path / "visuals").mkdir(parents=True, exist_ok=True)

        summary_by_condition: dict[str, dict[str, Any]] = {}
        all_records: list[CounterfactualPairMetrics] = []

        for c_idx, cond in enumerate(conds):
            cond_records: list[CounterfactualPairMetrics] = []
            saved_vis = 0

            for s_idx, sample in enumerate(samples):
                corrupted_img = apply_corruption(
                    sample.image,
                    corruption=cond.corruption,
                    severity=cond.severity,
                    seed=self.seed + c_idx * 1000 + s_idx,
                )
                res_a = self.pipeline.run(
                    corrupted_img,
                    sample.target_a.prompt,
                    depth_map=sample.depth_map,
                    intrinsics=sample.intrinsics,
                )
                res_b = self.pipeline.run(
                    corrupted_img,
                    sample.target_b.prompt,
                    depth_map=sample.depth_map,
                    intrinsics=sample.intrinsics,
                )

                pair_m = evaluate_counterfactual_pair(
                    sample=sample,
                    res_a=res_a,
                    res_b=res_b,
                    corruption=cond.corruption,
                    severity=cond.severity,
                    iou_threshold=self.iou_threshold,
                )
                cond_records.append(pair_m)
                all_records.append(pair_m)

                if out_path is not None and saved_vis < max_visuals_per_condition:
                    panel = render_counterfactual_comparison(
                        corrupted_img,
                        res_a,
                        res_b,
                        gt_box_a=sample.target_a.box,
                        gt_box_b=sample.target_b.box,
                        pair_metrics=pair_m,
                    )
                    panel.save(out_path / "visuals" / f"{cond.tag}_{sample.sample_id}.png")
                    saved_vis += 1

            summary_by_condition[cond.tag] = aggregate_pair_metrics(cond_records)

        report: dict[str, Any] = {
            "config": {
                "detector": self.pipeline.detector.name,
                "segmenter": self.pipeline.segmenter.name,
                "spatial_rerank": self.pipeline.use_spatial_rerank,
                "point_strategy": self.pipeline.point_strategy,
                "iou_threshold": self.iou_threshold,
                "num_samples": len(samples),
            },
            "summary_by_condition": summary_by_condition,
            "overall": aggregate_pair_metrics(all_records),
            "records": [r.to_dict() for r in all_records],
        }

        if out_path is not None:
            self._export_artifacts(report, out_path)

        return report

    def _export_artifacts(self, report: dict[str, Any], out_path: Path) -> None:
        # 1. Full JSON report
        with (out_path / "results.json").open("w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

        # 2. Concise CSV summary table (one row per condition)
        csv_path = out_path / "summary.csv"
        fieldnames = [
            "condition",
            "num_pairs",
            "counterfactual_switch_acc",
            "mean_box_iou",
            "mean_mask_iou",
            "mean_center_err_px",
            "mean_waypoint_err_m",
            "mean_latency_ms",
            "failure_modes",
        ]
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for cond_tag, stats in report["summary_by_condition"].items():
                writer.writerow(
                    {
                        "condition": cond_tag,
                        "num_pairs": stats.get("num_pairs", 0),
                        "counterfactual_switch_acc": stats.get("counterfactual_switch_acc"),
                        "mean_box_iou": stats.get("mean_box_iou"),
                        "mean_mask_iou": stats.get("mean_mask_iou"),
                        "mean_center_err_px": stats.get("mean_center_err_px"),
                        "mean_waypoint_err_m": stats.get("mean_waypoint_err_m"),
                        "mean_latency_ms": stats.get("mean_latency_ms"),
                        "failure_modes": json.dumps(stats.get("failure_modes", {})),
                    }
                )

        # 3. Robustness + failure taxonomy chart
        plot_corruption_robustness(
            report["summary_by_condition"],
            output_path=out_path / "robustness_chart.png",
        )
