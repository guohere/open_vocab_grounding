"""CLI runner for the Counterfactual Spatial Grounding & Robustness Benchmark.

Examples:
  # Instant local CPU verification + cached single-pass spatial ablation:
  python scripts/run_benchmark.py --backend mock --ablation-compare --output-dir outputs/mock_ablation

  # Full Colab GPU run on N=100 RefCOCO pairs (single-pass cached Raw vs + Spatial Rerank):
  python scripts/run_benchmark.py --backend grounding_dino --refcoco --num-samples 100 \\
      --ablation-compare --candidate-threshold 0.12 --output-dir outputs/refcoco_100

  # Evaluate dual-mode 3D error (Oracle RGB-D vs Monocular DepthAnythingV2) on MuJoCo frames:
  python scripts/run_benchmark.py --backend grounding_dino --manifest data/mujoco_quarry/manifest.jsonl \\
      --ablation-compare --depth-mode monocular_rgb --output-dir outputs/mujoco_3d
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from ovg.benchmark import BenchmarkCondition, CounterfactualBenchmarkRunner
from ovg.datasets import (
    generate_synthetic_quarry_benchmark,
    load_jsonl_counterfactual_dataset,
    load_refcoco_counterfactual_pairs,
)
from ovg.depth import (
    DEPTH_PRO_2_VARIANTS,
    BaseDepthEstimator,
    DepthAnythingV2Estimator,
    DepthPro2Estimator,
    SyntheticPlanarDepthEstimator,
)
from ovg.detectors import GroundingDINODetector, RFDETRDetector, SpatialColorMockDetector
from ovg.pipeline import DepthMode, OpenVocabGroundingPipeline
from ovg.segmenters import LocalContrastSegmenter, SAM2Segmenter
from ovg.tracking import ExperimentTracker


def build_depth_estimator(
    depth_backend: str,
    depth_model: str | None,
    depth_pro_variant: str = "depthpro2-b",
    use_known_focal: bool = False,
    backend: str = "grounding_dino",
    depth_checkpoint: str | None = None,
    depth_scale_factor: float = 1.0,
) -> BaseDepthEstimator:
    if depth_backend == "depth_pro_2":
        return DepthPro2Estimator(
            model_variant=depth_pro_variant,
            use_known_focal=use_known_focal,
            checkpoint_path=depth_checkpoint,
            scale_factor=depth_scale_factor,
        )
    if depth_backend == "depth_anything_v2":
        if backend == "mock" or not depth_model:
            return SyntheticPlanarDepthEstimator()
        return DepthAnythingV2Estimator(model_id=depth_model)
    raise ValueError(f"Unsupported depth backend: {depth_backend}")


def build_pipeline(
    backend: str,
    use_spatial_rerank: bool,
    gdino_model: str,
    sam_model: str,
    depth_model: str | None,
    box_threshold: float,
    candidate_threshold: float,
    point_strategy: str,
    depth_mode: DepthMode,
    depth_backend: str = "depth_anything_v2",
    depth_pro_variant: str = "depthpro2-b",
    use_known_focal: bool = False,
    depth_checkpoint: str | None = None,
    depth_scale_factor: float = 1.0,
) -> OpenVocabGroundingPipeline:
    if backend == "mock":
        detector = SpatialColorMockDetector(ignore_spatial=True)
        segmenter = LocalContrastSegmenter()
    elif backend == "grounding_dino":
        detector = GroundingDINODetector(model_id=gdino_model)
        segmenter = SAM2Segmenter(model_id=sam_model)
    elif backend == "rfdetr":
        detector = RFDETRDetector(variant="base")
        segmenter = SAM2Segmenter(model_id=sam_model)
    else:
        raise ValueError(f"Unsupported backend: {backend}")

    depth_est = build_depth_estimator(
        depth_backend=depth_backend,
        depth_model=depth_model,
        depth_pro_variant=depth_pro_variant,
        use_known_focal=use_known_focal,
        backend=backend,
        depth_checkpoint=depth_checkpoint,
        depth_scale_factor=depth_scale_factor,
    )

    return OpenVocabGroundingPipeline(
        detector=detector,
        segmenter=segmenter,
        depth_estimator=depth_est,
        use_spatial_rerank=use_spatial_rerank,
        point_strategy=point_strategy,
        box_threshold=box_threshold,
        candidate_threshold=candidate_threshold,
        depth_mode=depth_mode,
    )


def _fmt(val: float | None, spec: str = ".3f", fallback: str = "N/A") -> str:
    return fallback if val is None else format(val, spec)


def print_summary_table(title: str, report: dict) -> None:
    print(f"\n=== {title} ===")
    header = (
        f"{'Condition':<18} {'CSA':>7} {'BoxIoU':>7} {'MaskIoU':>7} "
        f"{'Ctr(px)':>8} {'Oracle3D':>9} {'Mono3D':>8} {'MonoAln':>8} "
        f"{'AbsRel':>7} {'Trig%':>7} {'Lat(ms)':>8}  Failure Modes"
    )
    print(header)
    print("-" * len(header))
    for cond, stats in report["summary_by_condition"].items():
        print(
            f"{cond:<18} "
            f"{stats['counterfactual_switch_acc']:>6.1%} "
            f"{_fmt(stats.get('mean_box_iou')):>7} "
            f"{_fmt(stats.get('mean_mask_iou')):>7} "
            f"{_fmt(stats.get('mean_center_err_px'), '.1f'):>8} "
            f"{_fmt(stats.get('mean_waypoint_err_oracle_rgbd_m')):>9} "
            f"{_fmt(stats.get('mean_waypoint_err_mono_rgb_m')):>8} "
            f"{_fmt(stats.get('mean_waypoint_err_mono_aligned_m')):>8} "
            f"{_fmt(stats.get('mean_depth_abs_rel')):>7} "
            f"{stats.get('rerank_pair_trigger_rate', 0.0):>6.1%} "
            f"{_fmt(stats.get('mean_latency_ms'), '.1f'):>8}  "
            f"{stats['failure_modes']}"
        )
    ov = report["overall"]
    print(
        f"OVERALL ({ov['num_pairs']} pairs): CSA={ov['counterfactual_switch_acc']:.2%}, "
        f"BoxIoU={_fmt(ov.get('mean_box_iou'))}, MaskIoU={_fmt(ov.get('mean_mask_iou'))}, "
        f"Oracle3D={_fmt(ov.get('mean_waypoint_err_oracle_rgbd_m'))}m, "
        f"Mono3D={_fmt(ov.get('mean_waypoint_err_mono_rgb_m'))}m, "
        f"MonoAligned={_fmt(ov.get('mean_waypoint_err_mono_aligned_m'))}m, "
        f"AbsRel={_fmt(ov.get('mean_depth_abs_rel'))}, "
        f"RerankPairTrig={ov.get('rerank_pair_trigger_rate', 0.0):.1%}"
    )
    if report.get("summary_by_subset"):
        for sub_name, sub_stats in report["summary_by_subset"].items():
            print(
                f"  Subset [{sub_name}] ({sub_stats['num_pairs']} pairs): "
                f"CSA={sub_stats['counterfactual_switch_acc']:.2%}, "
                f"BoxIoU={_fmt(sub_stats.get('mean_box_iou'))}, "
                f"RerankPairTrig={sub_stats.get('rerank_pair_trigger_rate', 0.0):.1%}, "
                f"Modes={sub_stats['failure_modes']}"
            )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the Open-Vocabulary Counterfactual Spatial Grounding Benchmark."
    )
    parser.add_argument("--backend", choices=["mock", "grounding_dino", "rfdetr"], default="mock")
    parser.add_argument("--gdino-model", default="IDEA-Research/grounding-dino-base")
    parser.add_argument("--sam-model", default="facebook/sam2.1-hiera-small")
    parser.add_argument(
        "--depth-backend",
        choices=["depth_anything_v2", "depth_pro_2"],
        default="depth_anything_v2",
        help="Monocular depth estimator backend.",
    )
    parser.add_argument(
        "--depth-model",
        default="depth-anything/Depth-Anything-V2-Metric-Outdoor-Base-hf",
        help="HF Depth Anything V2 model ID (empty string uses planar fallback).",
    )
    parser.add_argument(
        "--depth-pro-variant",
        choices=list(DEPTH_PRO_2_VARIANTS.keys()),
        default="depthpro2-b",
        help="Apple Depth Pro 2 model size (used when --depth-backend depth_pro_2).",
    )
    parser.add_argument(
        "--use-known-focal",
        action="store_true",
        help="Forward known CameraIntrinsics.fx to Depth Pro 2 instead of estimating FOV.",
    )
    parser.add_argument(
        "--depth-checkpoint",
        type=str,
        default=None,
        help="Optional path to a fine-tuned Depth Pro 2 decoder checkpoint (.pt).",
    )
    parser.add_argument(
        "--depth-scale-factor",
        type=float,
        default=1.0,
        help="Optional 1-parameter scalar calibration multiplier alpha applied to Depth Pro 2.",
    )
    parser.add_argument(
        "--depth-mode",
        choices=["monocular_rgb", "oracle_rgbd", "auto"],
        default="monocular_rgb",
        help="Primary 3D projection depth mode (benchmark always logs both Oracle & Mono when available).",
    )
    parser.add_argument("--manifest", type=str, default=None, help="Path to custom JSONL manifest.")
    parser.add_argument("--refcoco", action="store_true", help="Evaluate on lmms-lab/RefCOCO pairs.")
    parser.add_argument("--num-samples", type=int, default=12)
    parser.add_argument("--min-explicit-spatial", type=int, default=0)
    parser.add_argument("--severity", type=int, choices=[1, 2, 3], default=2)
    parser.add_argument("--box-threshold", type=float, default=0.22)
    parser.add_argument("--candidate-threshold", type=float, default=0.12)
    parser.add_argument("--point-strategy", choices=["interior", "centroid"], default="interior")
    parser.add_argument("--spatial-rerank", action="store_true")
    parser.add_argument("--ablation-compare", action="store_true")
    parser.add_argument("--warmup-iters", type=int, default=2)
    parser.add_argument("--output-dir", type=str, default="outputs/benchmark")
    parser.add_argument(
        "--tracker",
        choices=["none", "mlflow", "wandb"],
        default="none",
        help="Optional experiment tracker backend (requires `mlflow` or `wandb` installed).",
    )
    parser.add_argument("--experiment-name", type=str, default="open-vocab-grounding")
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument(
        "--tracking-uri",
        type=str,
        default=None,
        help="Optional MLflow tracking URI (defaults to MLFLOW_TRACKING_URI or local ./mlruns).",
    )
    parser.add_argument(
        "--wandb-project",
        type=str,
        default=None,
        help="Optional Weights & Biases project name (defaults to --experiment-name).",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)

    if args.manifest:
        samples = load_jsonl_counterfactual_dataset(args.manifest)
    elif args.refcoco:
        samples = load_refcoco_counterfactual_pairs(
            max_samples=args.num_samples,
            min_explicit_spatial=args.min_explicit_spatial,
        )
    else:
        samples = generate_synthetic_quarry_benchmark(num_samples=args.num_samples, seed=42)

    conditions = [
        BenchmarkCondition("clean", 0),
        BenchmarkCondition("gaussian_blur", args.severity),
        BenchmarkCondition("low_light", args.severity),
        BenchmarkCondition("glare_dust", args.severity),
    ]
    if not args.refcoco:
        conditions.append(BenchmarkCondition("occlusion", args.severity))

    depth_model = args.depth_model.strip() or None
    out_root = Path(args.output_dir)

    pipe = build_pipeline(
        backend=args.backend,
        use_spatial_rerank=args.spatial_rerank,
        gdino_model=args.gdino_model,
        sam_model=args.sam_model,
        depth_model=depth_model,
        box_threshold=args.box_threshold,
        candidate_threshold=args.candidate_threshold,
        point_strategy=args.point_strategy,
        depth_mode=args.depth_mode,
        depth_backend=args.depth_backend,
        depth_pro_variant=args.depth_pro_variant,
        use_known_focal=args.use_known_focal,
        depth_checkpoint=args.depth_checkpoint,
        depth_scale_factor=args.depth_scale_factor,
    )
    runner = CounterfactualBenchmarkRunner(pipe)
    dataset_label = (
        f"manifest:{Path(args.manifest).parent.name}"
        if args.manifest
        else ("refcoco" if args.refcoco else "synthetic_quarry")
    )
    run_name = args.run_name or f"{args.backend}-{args.depth_backend}-{dataset_label}-n{len(samples)}"
    run_params = {
        "backend": args.backend,
        "dataset": dataset_label,
        "num_samples": len(samples),
        "gdino_model": args.gdino_model if args.backend == "grounding_dino" else "n/a",
        "sam_model": args.sam_model if args.backend != "mock" else "local_contrast",
        "depth_backend": args.depth_backend,
        "depth_model": (
            args.depth_pro_variant
            if args.depth_backend == "depth_pro_2"
            else (depth_model if args.backend != "mock" else "synthetic_planar")
        ),
        "use_known_focal": args.use_known_focal,
        "depth_mode": args.depth_mode,
        "box_threshold": args.box_threshold,
        "candidate_threshold": args.candidate_threshold,
        "point_strategy": args.point_strategy,
        "severity": args.severity,
        "ablation_compare": args.ablation_compare,
        "spatial_rerank": args.spatial_rerank,
    }

    with ExperimentTracker(
        tracker=args.tracker,
        experiment_name=args.experiment_name,
        run_name=run_name,
        tracking_uri=args.tracking_uri,
        wandb_project=args.wandb_project,
        tags={"backend": args.backend, "dataset": dataset_label},
    ) as tracker:
        if args.ablation_compare:
            res = runner.run_cached_spatial_ablation(
                samples=samples,
                conditions=conditions,
                output_dir=out_root,
                candidate_threshold=args.candidate_threshold,
                box_threshold=args.box_threshold,
                depth_mode=args.depth_mode,
                run_depth=not args.refcoco,
                warmup_iters=args.warmup_iters,
            )
            print_summary_table(f"{args.backend} | raw_detector", res["raw"])
            print_summary_table(f"{args.backend} | spatial_reranked", res["spatial"])
            print("\nAblation Delta:", res["ablation_comparison"])
            tracker.log_benchmark_run(res, params=run_params, output_dir=out_root, is_ablation=True)
        else:
            report = runner.run(
                samples=samples,
                conditions=conditions,
                output_dir=out_root,
                depth_mode=args.depth_mode,
                warmup_iters=args.warmup_iters,
            )
            print_summary_table(
                f"{args.backend} (spatial_rerank={args.spatial_rerank})", report
            )
            tracker.log_benchmark_run(
                report, params=run_params, output_dir=out_root, is_ablation=False
            )

    print(f"\nSaved JSON, CSV, charts & visual overlays to: {out_root.resolve()}")
    if args.tracker != "none":
        print(f"Logged run '{run_name}' to tracker: {args.tracker}")


if __name__ == "__main__":
    main()
