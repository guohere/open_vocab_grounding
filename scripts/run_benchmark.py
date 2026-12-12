"""CLI runner for the Counterfactual Spatial Grounding & Robustness Benchmark.

Examples:
  # Instant local CPU verification + spatial-rerank ablation on synthetic quarry scenes:
  python scripts/run_benchmark.py --backend mock --ablation-compare --output-dir outputs/mock_ablation

  # Full Colab GPU run with Grounding DINO + SAM 2.1 + Depth Anything V2:
  python scripts/run_benchmark.py --backend grounding_dino --ablation-compare --output-dir outputs/gdino_sam2

  # Evaluate on your own quarry simulator frames via JSONL manifest:
  python scripts/run_benchmark.py --backend grounding_dino --manifest data/quarry_sim/manifest.jsonl
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow running directly without editable install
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
from ovg.depth import DepthAnythingV2Estimator, SyntheticPlanarDepthEstimator
from ovg.detectors import GroundingDINODetector, RFDETRDetector, SpatialColorMockDetector
from ovg.pipeline import OpenVocabGroundingPipeline
from ovg.segmenters import LocalContrastSegmenter, SAM2Segmenter


def build_pipeline(
    backend: str,
    use_spatial_rerank: bool,
    gdino_model: str,
    sam_model: str,
    depth_model: str | None,
    box_threshold: float,
    point_strategy: str,
) -> OpenVocabGroundingPipeline:
    if backend == "mock":
        # When running the mock ablation, make the raw detector spatially blind so the
        # counterfactual collapse -> spatial recovery contrast is directly observable.
        detector = SpatialColorMockDetector(ignore_spatial=True)
        segmenter = LocalContrastSegmenter()
        depth_est = SyntheticPlanarDepthEstimator()
    elif backend == "grounding_dino":
        detector = GroundingDINODetector(model_id=gdino_model)
        segmenter = SAM2Segmenter(model_id=sam_model)
        depth_est = (
            DepthAnythingV2Estimator(model_id=depth_model)
            if depth_model
            else SyntheticPlanarDepthEstimator()
        )
    elif backend == "rfdetr":
        detector = RFDETRDetector(variant="base")
        segmenter = SAM2Segmenter(model_id=sam_model)
        depth_est = (
            DepthAnythingV2Estimator(model_id=depth_model)
            if depth_model
            else SyntheticPlanarDepthEstimator()
        )
    else:
        raise ValueError(f"Unsupported backend: {backend}")

    return OpenVocabGroundingPipeline(
        detector=detector,
        segmenter=segmenter,
        depth_estimator=depth_est,
        use_spatial_rerank=use_spatial_rerank,
        point_strategy=point_strategy,
        box_threshold=box_threshold,
    )


def print_summary_table(title: str, report: dict) -> None:
    print(f"\n=== {title} ===")
    header = (
        f"{'Condition':<20} {'CSA':>7} {'BoxIoU':>8} {'MaskIoU':>8} "
        f"{'CtrErr(px)':>11} {'3DErr(m)':>9} {'Lat(ms)':>9}  Failure Modes"
    )
    print(header)
    print("-" * len(header))
    for cond, stats in report["summary_by_condition"].items():
        csa = f"{stats['counterfactual_switch_acc']:.2%}"
        biou = f"{stats['mean_box_iou']:.3f}" if stats["mean_box_iou"] is not None else "   N/A"
        miou = f"{stats['mean_mask_iou']:.3f}" if stats["mean_mask_iou"] is not None else "   N/A"
        cerr = (
            f"{stats['mean_center_err_px']:.1f}"
            if stats["mean_center_err_px"] is not None
            else "N/A"
        )
        werr = (
            f"{stats['mean_waypoint_err_m']:.3f}"
            if stats["mean_waypoint_err_m"] is not None
            else "N/A"
        )
        lat = f"{stats['mean_latency_ms']:.1f}" if stats["mean_latency_ms"] is not None else "N/A"
        print(
            f"{cond:<20} {csa:>7} {biou:>8} {miou:>8} {cerr:>11} {werr:>9} {lat:>9}  "
            f"{stats['failure_modes']}"
        )
    overall = report["overall"]
    print(
        f"OVERALL ({overall['num_pairs']} pairs): CSA={overall['counterfactual_switch_acc']:.2%}, "
        f"BoxIoU={overall['mean_box_iou']}, MaskIoU={overall['mean_mask_iou']}, "
        f"3DErr={overall['mean_waypoint_err_m']}m"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the Open-Vocabulary Counterfactual Spatial Grounding Benchmark."
    )
    parser.add_argument(
        "--backend",
        choices=["mock", "grounding_dino", "rfdetr"],
        default="mock",
        help="Detection/segmentation backend.",
    )
    parser.add_argument("--gdino-model", default="IDEA-Research/grounding-dino-base")
    parser.add_argument("--sam-model", default="facebook/sam2.1-hiera-small")
    parser.add_argument(
        "--depth-model",
        default="depth-anything/Depth-Anything-V2-Metric-Outdoor-Base-hf",
        help="HF Depth Anything V2 model ID (pass empty string to use ground-truth/planar depth).",
    )
    parser.add_argument("--manifest", type=str, default=None, help="Path to custom JSONL manifest.")
    parser.add_argument(
        "--refcoco", action="store_true", help="Evaluate on HuggingFace RefCOCO counterfactual pairs."
    )
    parser.add_argument("--num-samples", type=int, default=12)
    parser.add_argument("--severity", type=int, choices=[1, 2, 3], default=2)
    parser.add_argument("--box-threshold", type=float, default=0.25)
    parser.add_argument("--point-strategy", choices=["interior", "centroid"], default="interior")
    parser.add_argument("--spatial-rerank", action="store_true")
    parser.add_argument(
        "--ablation-compare",
        action="store_true",
        help="Run both raw (spatial_rerank=False) and reranked (spatial_rerank=True) pipelines.",
    )
    parser.add_argument("--output-dir", type=str, default="outputs/benchmark")
    args = parser.parse_args()

    if args.manifest:
        samples = load_jsonl_counterfactual_dataset(args.manifest)
    elif args.refcoco:
        samples = load_refcoco_counterfactual_pairs(max_samples=args.num_samples)
    else:
        samples = generate_synthetic_quarry_benchmark(num_samples=args.num_samples, seed=42)

    conditions = [
        BenchmarkCondition("clean", 0),
        BenchmarkCondition("gaussian_blur", args.severity),
        BenchmarkCondition("low_light", args.severity),
        BenchmarkCondition("glare_dust", args.severity),
        BenchmarkCondition("occlusion", args.severity),
    ]

    depth_model = args.depth_model.strip() or None
    out_root = Path(args.output_dir)

    if args.ablation_compare:
        for flag, tag in [(False, "raw_detector"), (True, "spatial_reranked")]:
            pipe = build_pipeline(
                backend=args.backend,
                use_spatial_rerank=flag,
                gdino_model=args.gdino_model,
                sam_model=args.sam_model,
                depth_model=depth_model,
                box_threshold=args.box_threshold,
                point_strategy=args.point_strategy,
            )
            runner = CounterfactualBenchmarkRunner(pipe)
            report = runner.run(samples, conditions=conditions, output_dir=out_root / tag)
            print_summary_table(f"{args.backend} | {tag}", report)
    else:
        pipe = build_pipeline(
            backend=args.backend,
            use_spatial_rerank=args.spatial_rerank,
            gdino_model=args.gdino_model,
            sam_model=args.sam_model,
            depth_model=depth_model,
            box_threshold=args.box_threshold,
            point_strategy=args.point_strategy,
        )
        runner = CounterfactualBenchmarkRunner(pipe)
        report = runner.run(samples, conditions=conditions, output_dir=out_root)
        print_summary_table(
            f"{args.backend} (spatial_rerank={args.spatial_rerank})", report
        )

    print(f"\nSaved JSON, CSV, charts & visual overlays to: {out_root.resolve()}")


if __name__ == "__main__":
    main()
