"""Interactive Gradio Demonstrator for Open-Vocabulary Grounding & 3D VLA Waypoints.

Launch locally (CPU mock mode):
    python app/gradio_app.py --backend mock

Launch on Google Colab (GPU with Grounding DINO + SAM 2.1 + Depth Anything V2):
    python app/gradio_app.py --backend grounding_dino --share
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from ovg.corruptions import AVAILABLE_CORRUPTIONS, apply_corruption
from ovg.datasets import generate_synthetic_quarry_benchmark
from ovg.depth import DepthAnythingV2Estimator, SyntheticPlanarDepthEstimator
from ovg.detectors import GroundingDINODetector, SpatialColorMockDetector
from ovg.pipeline import OpenVocabGroundingPipeline
from ovg.segmenters import LocalContrastSegmenter, SAM2Segmenter
from ovg.types import CameraIntrinsics
from ovg.visualization import (
    render_counterfactual_comparison,
    render_depth_heatmap,
    render_grounding_overlay,
)


def create_demo(
    pipeline: OpenVocabGroundingPipeline,
    default_samples: list | None = None,
):
    """Build and return a Gradio Blocks app wired to an OpenVocabGroundingPipeline."""
    import gradio as gr

    samples = default_samples or generate_synthetic_quarry_benchmark(num_samples=4, seed=42)
    sample_img = samples[0].image
    sample_prompt_a = samples[0].target_a.prompt
    sample_prompt_b = samples[0].target_b.prompt

    def run_single(
        image: Image.Image | None,
        prompt: str,
        corruption: str,
        severity: int,
        use_spatial_rerank: bool,
        point_strategy: str,
        hfov_deg: float,
    ) -> tuple[Image.Image | None, Image.Image | None, dict[str, Any]]:
        if image is None or not prompt.strip():
            return None, None, {"error": "Provide both an input image and a text prompt."}

        corrupted = apply_corruption(image, corruption=corruption, severity=int(severity), seed=42)
        pipeline.use_spatial_rerank = bool(use_spatial_rerank)
        pipeline.point_strategy = point_strategy
        intrinsics = CameraIntrinsics.from_fov(
            corrupted.width, corrupted.height, hfov_deg=float(hfov_deg)
        )
        res = pipeline.run(corrupted, prompt.strip(), intrinsics=intrinsics)

        overlay = render_grounding_overlay(corrupted, res)
        depth_vis = (
            render_depth_heatmap(res.depth_map) if res.depth_map is not None else None
        )
        payload = {
            "prompt": res.prompt,
            "found": res.found,
            "num_candidates": len(res.detections),
            "selected_detection": (
                res.selected_detection.to_dict() if res.selected_detection else None
            ),
            "mask_area_px": res.segmentation.area_px if res.segmentation else 0,
            "waypoint_3d_camera_frame_m": (
                res.waypoint_3d.to_dict() if res.waypoint_3d else None
            ),
            "timings_ms": res.timings.to_dict(),
            "metadata": res.metadata,
        }
        return overlay, depth_vis, payload

    def run_counterfactual(
        image: Image.Image | None,
        prompt_a: str,
        prompt_b: str,
        corruption: str,
        severity: int,
        use_spatial_rerank: bool,
        hfov_deg: float,
    ) -> tuple[Image.Image | None, dict[str, Any]]:
        if image is None or not prompt_a.strip() or not prompt_b.strip():
            return None, {"error": "Provide an image and both Prompt A and Prompt B."}

        corrupted = apply_corruption(image, corruption=corruption, severity=int(severity), seed=42)
        pipeline.use_spatial_rerank = bool(use_spatial_rerank)
        intrinsics = CameraIntrinsics.from_fov(
            corrupted.width, corrupted.height, hfov_deg=float(hfov_deg)
        )
        res_a = pipeline.run(corrupted, prompt_a.strip(), intrinsics=intrinsics)
        res_b = pipeline.run(corrupted, prompt_b.strip(), intrinsics=intrinsics)

        panel = render_counterfactual_comparison(corrupted, res_a, res_b)
        shift_px = (
            round(
                float(
                    ((res_a.target_xy[0] - res_b.target_xy[0]) ** 2
                     + (res_a.target_xy[1] - res_b.target_xy[1]) ** 2) ** 0.5
                ),
                2,
            )
            if (res_a.target_xy and res_b.target_xy)
            else None
        )
        shift_3d = (
            round(
                float(
                    (
                        (res_a.waypoint_3d.x - res_b.waypoint_3d.x) ** 2
                        + (res_a.waypoint_3d.y - res_b.waypoint_3d.y) ** 2
                        + (res_a.waypoint_3d.z - res_b.waypoint_3d.z) ** 2
                    )
                    ** 0.5
                ),
                4,
            )
            if (res_a.waypoint_3d and res_b.waypoint_3d)
            else None
        )

        return panel, {
            "prompt_a": prompt_a,
            "prompt_b": prompt_b,
            "target_shift_2d_px": shift_px,
            "target_shift_3d_m": shift_3d,
            "waypoint_a_m": res_a.waypoint_3d.to_dict() if res_a.waypoint_3d else None,
            "waypoint_b_m": res_b.waypoint_3d.to_dict() if res_b.waypoint_3d else None,
            "spatial_rerank": use_spatial_rerank,
        }

    with gr.Blocks(title="Open-Vocabulary Grounding & 3D VLA Bridge") as demo:
        gr.Markdown(
            "# Open-Vocabulary Grounding, Segmentation & 3D VLA Waypoint Bridge\n"
            f"**Active stack:** `{pipeline.detector.name}` -> `{pipeline.segmenter.name}` -> "
            f"`{pipeline.depth_estimator.name if pipeline.depth_estimator else 'none'}`"
        )

        with gr.Tab("1. Grounding -> Mask -> 3D Waypoint"):
            with gr.Row():
                with gr.Column(scale=1):
                    in_img = gr.Image(type="pil", value=sample_img, label="Input RGB Frame")
                    in_prompt = gr.Textbox(value=sample_prompt_a, label="Free-Form Text Prompt")
                    with gr.Row():
                        in_corr = gr.Dropdown(
                            choices=list(AVAILABLE_CORRUPTIONS), value="clean", label="Corruption"
                        )
                        in_sev = gr.Slider(0, 3, value=2, step=1, label="Severity")
                    with gr.Row():
                        in_rerank = gr.Checkbox(value=True, label="Spatial Reranker")
                        in_strategy = gr.Radio(
                            choices=["interior", "centroid"], value="interior", label="2D Target Point"
                        )
                    in_fov = gr.Slider(35, 110, value=60, step=1, label="Camera Horizontal FoV (deg)")
                    btn_run = gr.Button("Ground & Project to 3D", variant="primary")
                with gr.Column(scale=1):
                    out_overlay = gr.Image(type="pil", label="Grounded Mask + 2D/3D Target")
                    out_depth = gr.Image(type="pil", label="Metric Depth Map (Turbo)")
                    out_json = gr.JSON(label="3D Waypoint & Latency Telemetry")

            btn_run.click(
                run_single,
                inputs=[in_img, in_prompt, in_corr, in_sev, in_rerank, in_strategy, in_fov],
                outputs=[out_overlay, out_depth, out_json],
            )

        with gr.Tab("2. Counterfactual Switch Inspector"):
            with gr.Row():
                with gr.Column(scale=1):
                    cf_img = gr.Image(type="pil", value=sample_img, label="Shared Input Frame")
                    cf_pa = gr.Textbox(value=sample_prompt_a, label="Prompt A")
                    cf_pb = gr.Textbox(value=sample_prompt_b, label="Prompt B (Opposite Spatial/Semantic)")
                    with gr.Row():
                        cf_corr = gr.Dropdown(
                            choices=list(AVAILABLE_CORRUPTIONS), value="clean", label="Corruption"
                        )
                        cf_sev = gr.Slider(0, 3, value=2, step=1, label="Severity")
                    with gr.Row():
                        cf_rerank = gr.Checkbox(value=True, label="Spatial Reranker")
                        cf_fov = gr.Slider(35, 110, value=60, step=1, label="Camera HFoV (deg)")
                    btn_cf = gr.Button("Compare Prompt A vs Prompt B", variant="primary")
                with gr.Column(scale=1):
                    cf_panel = gr.Image(type="pil", label="Side-by-Side Counterfactual Grounding")
                    cf_json = gr.JSON(label="Counterfactual Shift Summary")

            btn_cf.click(
                run_counterfactual,
                inputs=[cf_img, cf_pa, cf_pb, cf_corr, cf_sev, cf_rerank, cf_fov],
                outputs=[cf_panel, cf_json],
            )

    return demo


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch the Gradio Open-Vocab Grounding App.")
    parser.add_argument("--backend", choices=["mock", "grounding_dino"], default="mock")
    parser.add_argument("--gdino-model", default="IDEA-Research/grounding-dino-base")
    parser.add_argument("--sam-model", default="facebook/sam2.1-hiera-small")
    parser.add_argument(
        "--depth-model", default="depth-anything/Depth-Anything-V2-Metric-Outdoor-Base-hf"
    )
    parser.add_argument("--share", action="store_true")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()

    if args.backend == "mock":
        pipe = OpenVocabGroundingPipeline(
            detector=SpatialColorMockDetector(ignore_spatial=True),
            segmenter=LocalContrastSegmenter(),
            depth_estimator=SyntheticPlanarDepthEstimator(),
            use_spatial_rerank=True,
        )
    else:
        pipe = OpenVocabGroundingPipeline(
            detector=GroundingDINODetector(model_id=args.gdino_model),
            segmenter=SAM2Segmenter(model_id=args.sam_model),
            depth_estimator=DepthAnythingV2Estimator(model_id=args.depth_model),
            use_spatial_rerank=True,
        )

    demo = create_demo(pipe)
    demo.launch(server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
