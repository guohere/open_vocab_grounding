"""Counterfactual Spatial Grounding Benchmark Runner with Cached Single-Pass Ablation."""

from __future__ import annotations

import csv
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ovg.corruptions import apply_corruption
from ovg.datasets import classify_prompt_pair_subset
from ovg.metrics import (
    CounterfactualPairMetrics,
    aggregate_pair_metrics,
    evaluate_counterfactual_pair,
)
from ovg.pipeline import DepthMode, OpenVocabGroundingPipeline, _sync_cuda_if_available
from ovg.types import CounterfactualSample, GroundingResult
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
    """Runs controlled counterfactual grounding evaluations across corruptions & datasets.

    Supports both:
      - `run(...)`: Single pipeline configuration evaluation.
      - `run_cached_spatial_ablation(...)`: Single GPU forward pass per (image, prompt) that
        evaluates BOTH Raw and + Spatial Rerank from the exact same cached candidates,
        computes dual-mode 3D errors (Oracle RGB-D + Monocular RGB-Only + Scale-Aligned),
        and reports stratified `explicit_spatial` vs. `general_relational` breakdowns plus
        `rerank_trigger_rate` / `rerank_helped` / `rerank_hurt`.
    """

    def __init__(
        self,
        pipeline: OpenVocabGroundingPipeline,
        iou_threshold: float = 0.5,
        seed: int = 42,
    ) -> None:
        self.pipeline = pipeline
        self.iou_threshold = iou_threshold
        self.seed = seed

    def _estimate_mono_depth_once(
        self,
        image: Any,
        intrinsics: Any = None,
    ) -> tuple[Any, float]:
        if self.pipeline.depth_estimator is None:
            return None, 0.0
        _sync_cuda_if_available()
        t0 = time.perf_counter()
        depth_pred = self.pipeline.depth_estimator.predict(image, intrinsics=intrinsics)
        _sync_cuda_if_available()
        return depth_pred, (time.perf_counter() - t0) * 1000.0

    def _subset_tag(self, sample: CounterfactualSample) -> str:
        if sample.notes in ("explicit_spatial", "general_relational"):
            return sample.notes
        return classify_prompt_pair_subset(sample.target_a.prompt, sample.target_b.prompt)

    def _stratified_summary(
        self, records: list[CounterfactualPairMetrics]
    ) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for subset_name in ("explicit_spatial", "general_relational"):
            sub = [r for r in records if r.subset == subset_name]
            if sub:
                out[subset_name] = aggregate_pair_metrics(sub)
        return out

    def run(
        self,
        samples: list[CounterfactualSample],
        conditions: list[BenchmarkCondition] | None = None,
        output_dir: str | Path | None = None,
        max_visuals_per_condition: int = 3,
        depth_mode: DepthMode = "monocular_rgb",
        warmup_iters: int = 0,
    ) -> dict[str, Any]:
        """Run all samples across all corruption conditions for the configured pipeline."""
        conds = conditions or [
            BenchmarkCondition("clean", 0),
            BenchmarkCondition("gaussian_blur", 2),
            BenchmarkCondition("low_light", 2),
            BenchmarkCondition("glare_dust", 2),
            BenchmarkCondition("occlusion", 2),
        ]

        if warmup_iters > 0 and samples:
            self.pipeline.warmup(samples[0].image, samples[0].target_a.prompt, num_iters=warmup_iters)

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
                mono_depth, _ = (
                    self._estimate_mono_depth_once(corrupted_img, intrinsics=sample.intrinsics)
                    if (self.pipeline.depth_estimator is not None and depth_mode != "oracle_rgbd")
                    else (None, 0.0)
                )

                res_a = self.pipeline.run(
                    corrupted_img,
                    sample.target_a.prompt,
                    depth_map=sample.depth_map,
                    intrinsics=sample.intrinsics,
                    depth_mode=depth_mode,
                )
                res_b = self.pipeline.run(
                    corrupted_img,
                    sample.target_b.prompt,
                    depth_map=sample.depth_map,
                    intrinsics=sample.intrinsics,
                    depth_mode=depth_mode,
                )

                pair_m = evaluate_counterfactual_pair(
                    sample=sample,
                    res_a=res_a,
                    res_b=res_b,
                    corruption=cond.corruption,
                    severity=cond.severity,
                    iou_threshold=self.iou_threshold,
                    mono_depth_map=mono_depth,
                    subset=self._subset_tag(sample),
                    point_strategy=self.pipeline.point_strategy,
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
                "depth_estimator": (
                    None if self.pipeline.depth_estimator is None else self.pipeline.depth_estimator.name
                ),
                "depth_mode": depth_mode,
                "spatial_rerank": self.pipeline.use_spatial_rerank,
                "point_strategy": self.pipeline.point_strategy,
                "iou_threshold": self.iou_threshold,
                "num_samples": len(samples),
            },
            "summary_by_condition": summary_by_condition,
            "summary_by_subset": self._stratified_summary(all_records),
            "overall": aggregate_pair_metrics(all_records),
            "records": [r.to_dict() for r in all_records],
        }

        if out_path is not None:
            self._export_artifacts(report, out_path)

        return report

    def run_cached_spatial_ablation(
        self,
        samples: list[CounterfactualSample],
        conditions: list[BenchmarkCondition] | None = None,
        output_dir: str | Path | None = None,
        candidate_threshold: float = 0.12,
        box_threshold: float | None = None,
        depth_mode: DepthMode = "monocular_rgb",
        run_depth: bool = True,
        max_visuals_per_condition: int = 3,
        warmup_iters: int = 2,
    ) -> dict[str, Any]:
        """Single-pass GPU ablation comparing Raw vs. + Spatial Rerank on identical candidates.

        Caches:
          1. Detector candidate boxes above `candidate_threshold` (1 forward pass per prompt).
          2. Monocular depth map per image (1 forward pass per image, when `run_depth=True`).
          3. SAM segmentation mask whenever Spatial Rerank selects the same top-1 box as Raw.

        Returns a dictionary containing `raw`, `spatial`, and `ablation_comparison` reports.
        """
        conds = conditions or [
            BenchmarkCondition("clean", 0),
            BenchmarkCondition("gaussian_blur", 2),
            BenchmarkCondition("low_light", 2),
            BenchmarkCondition("glare_dust", 2),
            BenchmarkCondition("occlusion", 2),
        ]
        b_thresh = self.pipeline.box_threshold if box_threshold is None else box_threshold
        detect_thresh = min(b_thresh, candidate_threshold)

        if warmup_iters > 0 and samples:
            self.pipeline.warmup(samples[0].image, samples[0].target_a.prompt, num_iters=warmup_iters)

        out_root = Path(output_dir) if output_dir is not None else None
        raw_dir = out_root / "raw_detector" if out_root is not None else None
        spa_dir = out_root / "spatial_reranked" if out_root is not None else None
        for d in (raw_dir, spa_dir):
            if d is not None:
                d.mkdir(parents=True, exist_ok=True)
                (d / "visuals").mkdir(parents=True, exist_ok=True)

        raw_by_cond: dict[str, dict[str, Any]] = {}
        spa_by_cond: dict[str, dict[str, Any]] = {}
        raw_all: list[CounterfactualPairMetrics] = []
        spa_all: list[CounterfactualPairMetrics] = []
        saved_collapse_path: str | None = None

        for c_idx, cond in enumerate(conds):
            raw_cond_recs: list[CounterfactualPairMetrics] = []
            spa_cond_recs: list[CounterfactualPairMetrics] = []
            saved_vis = 0

            for s_idx, sample in enumerate(samples):
                corrupted_img = apply_corruption(
                    sample.image,
                    corruption=cond.corruption,
                    severity=cond.severity,
                    seed=self.seed + c_idx * 1000 + s_idx,
                )
                subset = self._subset_tag(sample)

                # 1. Single monocular depth forward pass per image (if requested)
                mono_depth, mono_ms = (
                    self._estimate_mono_depth_once(corrupted_img, intrinsics=sample.intrinsics)
                    if (run_depth and self.pipeline.depth_estimator is not None)
                    else (None, 0.0)
                )

                # 2. Single detector forward pass per prompt (retain multi-box candidates)
                _sync_cuda_if_available()
                t_a = time.perf_counter()
                dets_a = self.pipeline.detector.detect(
                    corrupted_img,
                    sample.target_a.prompt,
                    box_threshold=detect_thresh,
                    text_threshold=self.pipeline.text_threshold,
                )
                _sync_cuda_if_available()
                ms_a = (time.perf_counter() - t_a) * 1000.0

                _sync_cuda_if_available()
                t_b = time.perf_counter()
                dets_b = self.pipeline.detector.detect(
                    corrupted_img,
                    sample.target_b.prompt,
                    box_threshold=detect_thresh,
                    text_threshold=self.pipeline.text_threshold,
                )
                _sync_cuda_if_available()
                ms_b = (time.perf_counter() - t_b) * 1000.0

                # 3. Evaluate Raw (use_spatial_rerank=False)
                raw_res_a = self.pipeline.run_from_detections(
                    corrupted_img,
                    sample.target_a.prompt,
                    detections=dets_a,
                    detect_ms=ms_a,
                    depth_map=sample.depth_map,
                    precomputed_mono_depth=mono_depth,
                    precomputed_depth_ms=mono_ms,
                    intrinsics=sample.intrinsics,
                    depth_mode=depth_mode,
                    use_spatial_rerank=False,
                    box_threshold=b_thresh,
                )
                raw_res_b = self.pipeline.run_from_detections(
                    corrupted_img,
                    sample.target_b.prompt,
                    detections=dets_b,
                    detect_ms=ms_b,
                    depth_map=sample.depth_map,
                    precomputed_mono_depth=mono_depth,
                    precomputed_depth_ms=mono_ms,
                    intrinsics=sample.intrinsics,
                    depth_mode=depth_mode,
                    use_spatial_rerank=False,
                    box_threshold=b_thresh,
                )

                # 4. Evaluate + Spatial Rerank (reuse SAM mask if top-1 box is unchanged!)
                def _eval_spatial(
                    prompt: str,
                    dets: list,
                    detect_ms: float,
                    raw_res: GroundingResult,
                ) -> GroundingResult:
                    from ovg.detectors import apply_spatial_reranking

                    raw_sorted = sorted(
                        dets,
                        key=lambda d: d.raw_score if d.raw_score is not None else d.score,
                        reverse=True,
                    )
                    raw_above = [
                        d
                        for d in raw_sorted
                        if (d.raw_score if d.raw_score is not None else d.score) >= b_thresh
                    ]
                    if not raw_above:
                        return raw_res
                    reranked = (
                        apply_spatial_reranking(
                            raw_sorted,
                            prompt=prompt,
                            image_width=corrupted_img.width,
                            image_height=corrupted_img.height,
                            spatial_weight=self.pipeline.spatial_weight,
                        )
                        if len(raw_sorted) > 1
                        else raw_above
                    )
                    if (
                        raw_res.selected_detection is not None
                        and reranked[0].box == raw_res.selected_detection.box
                    ):
                        # Top-1 unchanged -> zero extra SAM/depth cost!
                        meta = dict(raw_res.metadata)
                        meta["spatial_rerank"] = True
                        meta["rerank_changed_top1"] = False
                        return GroundingResult(
                            prompt=raw_res.prompt,
                            detections=reranked,
                            selected_detection=reranked[0],
                            segmentation=raw_res.segmentation,
                            waypoint_3d=raw_res.waypoint_3d,
                            depth_map=raw_res.depth_map,
                            timings=raw_res.timings,
                            metadata=meta,
                        )
                    return self.pipeline.run_from_detections(
                        corrupted_img,
                        prompt,
                        detections=dets,
                        detect_ms=detect_ms,
                        depth_map=sample.depth_map,
                        precomputed_mono_depth=mono_depth,
                        precomputed_depth_ms=mono_ms,
                        intrinsics=sample.intrinsics,
                        depth_mode=depth_mode,
                        use_spatial_rerank=True,
                        box_threshold=b_thresh,
                    )

                spa_res_a = _eval_spatial(sample.target_a.prompt, dets_a, ms_a, raw_res_a)
                spa_res_b = _eval_spatial(sample.target_b.prompt, dets_b, ms_b, raw_res_b)

                raw_m = evaluate_counterfactual_pair(
                    sample=sample,
                    res_a=raw_res_a,
                    res_b=raw_res_b,
                    corruption=cond.corruption,
                    severity=cond.severity,
                    iou_threshold=self.iou_threshold,
                    mono_depth_map=mono_depth,
                    subset=subset,
                    point_strategy=self.pipeline.point_strategy,
                )
                spa_m = evaluate_counterfactual_pair(
                    sample=sample,
                    res_a=spa_res_a,
                    res_b=spa_res_b,
                    corruption=cond.corruption,
                    severity=cond.severity,
                    iou_threshold=self.iou_threshold,
                    mono_depth_map=mono_depth,
                    subset=subset,
                    point_strategy=self.pipeline.point_strategy,
                )
                raw_cond_recs.append(raw_m)
                spa_cond_recs.append(spa_m)
                raw_all.append(raw_m)
                spa_all.append(spa_m)

                if out_root is not None and saved_vis < max_visuals_per_condition:
                    assert raw_dir is not None and spa_dir is not None
                    render_counterfactual_comparison(
                        corrupted_img,
                        raw_res_a,
                        raw_res_b,
                        gt_box_a=sample.target_a.box,
                        gt_box_b=sample.target_b.box,
                        pair_metrics=raw_m,
                    ).save(raw_dir / "visuals" / f"{cond.tag}_{sample.sample_id}.png")
                    render_counterfactual_comparison(
                        corrupted_img,
                        spa_res_a,
                        spa_res_b,
                        gt_box_a=sample.target_a.box,
                        gt_box_b=sample.target_b.box,
                        pair_metrics=spa_m,
                    ).save(spa_dir / "visuals" / f"{cond.tag}_{sample.sample_id}.png")
                    saved_vis += 1

                # Capture a clean visual example of counterfactual collapse for README diagnostics
                if (
                    out_root is not None
                    and saved_collapse_path is None
                    and cond.corruption == "clean"
                    and raw_m.failure_mode in ("collapse_to_a", "collapse_to_b")
                ):
                    collapse_out = out_root / "counterfactual_collapse_example.png"
                    render_counterfactual_comparison(
                        corrupted_img,
                        raw_res_a,
                        raw_res_b,
                        gt_box_a=sample.target_a.box,
                        gt_box_b=sample.target_b.box,
                        pair_metrics=raw_m,
                    ).save(collapse_out)
                    saved_collapse_path = str(collapse_out)

            raw_by_cond[cond.tag] = aggregate_pair_metrics(raw_cond_recs)
            spa_by_cond[cond.tag] = aggregate_pair_metrics(spa_cond_recs)

        helped = sum(1 for r, s in zip(raw_all, spa_all) if (not r.switched and s.switched))
        hurt = sum(1 for r, s in zip(raw_all, spa_all) if (r.switched and not s.switched))
        changed_pairs = sum(1 for s in spa_all if (s.rerank_changed_a or s.rerank_changed_b))
        changed_prompts = sum(
            int(s.rerank_changed_a) + int(s.rerank_changed_b) for s in spa_all
        )
        total_prompts = max(2 * len(spa_all), 1)

        base_cfg = {
            "detector": self.pipeline.detector.name,
            "segmenter": self.pipeline.segmenter.name,
            "depth_estimator": (
                None if self.pipeline.depth_estimator is None else self.pipeline.depth_estimator.name
            ),
            "depth_mode": depth_mode,
            "box_threshold": b_thresh,
            "candidate_threshold": detect_thresh,
            "spatial_weight": self.pipeline.spatial_weight,
            "point_strategy": self.pipeline.point_strategy,
            "iou_threshold": self.iou_threshold,
            "num_samples": len(samples),
        }

        raw_report: dict[str, Any] = {
            "config": {**base_cfg, "spatial_rerank": False},
            "summary_by_condition": raw_by_cond,
            "summary_by_subset": self._stratified_summary(raw_all),
            "overall": aggregate_pair_metrics(raw_all),
            "records": [r.to_dict() for r in raw_all],
        }
        spa_report: dict[str, Any] = {
            "config": {**base_cfg, "spatial_rerank": True},
            "summary_by_condition": spa_by_cond,
            "summary_by_subset": self._stratified_summary(spa_all),
            "overall": aggregate_pair_metrics(spa_all),
            "records": [r.to_dict() for r in spa_all],
        }
        ablation_comparison = {
            "total_pairs": len(spa_all),
            "rerank_changed_pairs": changed_pairs,
            "rerank_pair_trigger_rate": round(changed_pairs / max(len(spa_all), 1), 4),
            "rerank_prompt_trigger_rate": round(changed_prompts / total_prompts, 4),
            "rerank_helped_pairs": helped,
            "rerank_hurt_pairs": hurt,
            "net_pair_gain": helped - hurt,
            "collapse_example_path": saved_collapse_path,
        }

        if raw_dir is not None and spa_dir is not None and out_root is not None:
            self._export_artifacts(raw_report, raw_dir)
            self._export_artifacts(spa_report, spa_dir)
            with (out_root / "ablation_comparison.json").open("w", encoding="utf-8") as f:
                json.dump(ablation_comparison, f, indent=2)

        return {
            "raw": raw_report,
            "spatial": spa_report,
            "ablation_comparison": ablation_comparison,
        }

    def _export_artifacts(self, report: dict[str, Any], out_path: Path) -> None:
        with (out_path / "results.json").open("w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

        csv_path = out_path / "summary.csv"
        fieldnames = [
            "condition",
            "num_pairs",
            "counterfactual_switch_acc",
            "mean_box_iou",
            "mean_mask_iou",
            "mean_center_err_px",
            "mean_waypoint_err_oracle_rgbd_m",
            "mean_waypoint_err_mono_rgb_m",
            "mean_waypoint_err_mono_aligned_m",
            "mean_depth_abs_rel",
            "rerank_pair_trigger_rate",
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
                        "mean_waypoint_err_oracle_rgbd_m": stats.get(
                            "mean_waypoint_err_oracle_rgbd_m"
                        ),
                        "mean_waypoint_err_mono_rgb_m": stats.get("mean_waypoint_err_mono_rgb_m"),
                        "mean_waypoint_err_mono_aligned_m": stats.get(
                            "mean_waypoint_err_mono_aligned_m"
                        ),
                        "mean_depth_abs_rel": stats.get("mean_depth_abs_rel"),
                        "rerank_pair_trigger_rate": stats.get("rerank_pair_trigger_rate"),
                        "mean_latency_ms": stats.get("mean_latency_ms"),
                        "failure_modes": json.dumps(stats.get("failure_modes", {})),
                    }
                )

        plot_corruption_robustness(
            report["summary_by_condition"],
            output_path=out_path / "robustness_chart.png",
        )
