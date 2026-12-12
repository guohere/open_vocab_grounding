# Open-Vocabulary Grounding, Segmentation & Language-to-3D Coords (Project 3)

A modular, scientifically rigorous vision-language grounding lab bridging modern open-vocabulary detection & segmentation (**Grounding DINO**, **RF-DETR**, **SAM 2.1**, **Depth Anything V2**) directly into **VLA 3D spatial control**.

---

## Architecture

```mermaid
flowchart LR
    P["Free-Form Text Prompt\n(e.g. 'the red ore on the right')"] --> D["Open-Vocab Detector\n(Grounding DINO / RF-DETR)"]
    I["RGB Image\n(Clean or Corrupted)"] --> D
    D --> R["Optional Spatial Reranker\n(Relational Ablation)"]
    R --> S["Promptable Segmentation\n(SAM 2.1)"]
    I --> S
    I --> DE["Metric Depth\n(Depth Anything V2 / Sim RGB-D)"]
    S --> B["30-Line VLA Bridge\n(Interior Pole + Eroded Median Depth\n→ Pinhole Back-Projection)"]
    DE --> B
    B --> W["3D Target Waypoint\n(X, Y, Z) meters"]
```

---

## Why This Project Bridges CV & VLAs

1. **Learned Queries & Cross-Attention (`DETR` → `ACT` / `SmolVLA` / `BEVFormer`):**
   - `RF-DETR` uses learned object queries attending over image features to predict fixed classes.
   - `Grounding DINO` injects language cross-attention so queries dynamically bind to free-form text prompts.
   - This is the exact cross-attention query mechanism inside modern VLA action heads.
2. **Isolating the Counterfactual Spatial Grounding Bottleneck:**
   - VLAs frequently achieve decent average success while failing **counterfactual switching** (e.g., `"grey rocks on the left"` vs `"red ore on the right"`, or identical objects on opposite sides).
   - Our benchmark scores every opposite-prompt pair on the **exact same image** and breaks failures into an interpretable taxonomy:
     - `correct_switch`
     - `collapse_to_a` / `collapse_to_b` (model ignores prompt change!)
     - `swapped_targets` (left/right inversion)
     - `low_iou`
     - `missed_detection`
3. **The 30-Line VLA Bridge (`src/ovg/bridge_3d.py`):**
   - Naive bounding-box centers can land on background pixels for concave shapes (e.g., curved excavator buckets or handles).
   - `mask_to_3d_waypoint` uses the **Euclidean distance-transform peak ("interior pole")** guaranteed to lie strictly inside the mask, combined with **eroded trimmed-median depth** and pinhole back-projection to output a clean camera-frame 3D waypoint `(X, Y, Z)` in meters (plus `camera_to_robot_base` SE(3) transform).

---

## Project Layout

```text
open_vocabulary_grounding/
├── src/ovg/
│   ├── types.py          # Dataclasses: BoundingBox, Detection, TargetWaypoint3D, etc.
│   ├── detectors.py      # Grounding DINO (HF), RF-DETR baseline, SpatialColorMock, spatial reranker
│   ├── segmenters.py     # SAM 2.1 (HF Sam2Model + SamModel fallback) & local contrast segmenter
│   ├── depth.py          # Depth Anything V2 (metric/relative), simulator RGB-D loader, planar depth
│   ├── bridge_3d.py      # The 30-Line VLA Bridge: mask + depth -> metric 3D waypoint (X, Y, Z)
│   ├── pipeline.py       # End-to-end OpenVocabGroundingPipeline with per-stage latency telemetry
│   ├── corruptions.py    # gaussian_blur, low_light, glare_dust, occlusion, jpeg_compression
│   ├── metrics.py        # Box IoU, Mask IoU, center error, 3D error, Counterfactual Switch Accuracy
│   ├── datasets.py       # Synthetic quarry/tabletop RGB-D, custom JSONL sim loader, RefCOCO loader
│   ├── visualization.py  # Overlays, Turbo depth maps, side-by-side counterfactual panels, charts
│   └── benchmark.py      # Full matrix runner exporting results.json, summary.csv, charts & visuals
├── scripts/
│   └── run_benchmark.py  # CLI for single runs & raw-vs-reranked controlled ablations
├── app/
│   └── gradio_app.py     # 2-tab Gradio demonstrator (3D Waypoint + Counterfactual Inspector)
├── notebooks/
│   └── project3_colab_gpu.ipynb  # Ready-to-run Colab L4/T4 GPU notebook
└── tests/                # Comprehensive unit & end-to-end tests (runs locally on CPU)
```

---

## Quickstart

### 1. Run Locally on CPU (Tests + Synthetic Ablation)

```bash
# Run full unit & integration test suite
python -m unittest discover -s tests -v

# Run raw vs. spatial-reranked counterfactual ablation across 5 visual conditions
python scripts/run_benchmark.py --backend mock --ablation-compare --output-dir outputs/local_ablation
```

This generates:
- `outputs/local_ablation/<variant>/results.json`
- `outputs/local_ablation/<variant>/summary.csv`
- `outputs/local_ablation/<variant>/robustness_chart.png`
- `outputs/local_ablation/<variant>/visuals/*.png` (side-by-side Prompt A vs Prompt B panels)

### 2. Run on Google Colab GPU (Grounding DINO + SAM 2.1 + Depth Anything V2)

Open `notebooks/project3_colab_gpu.ipynb` in Google Colab (T4 or L4 GPU), or run via CLI on any CUDA machine:

```bash
pip install -r requirements-colab.txt
python scripts/run_benchmark.py --backend grounding_dino --ablation-compare --output-dir outputs/gdino_sam2
python app/gradio_app.py --backend grounding_dino --share
```

### 3. Plug In Your Own Quarry Simulator Frames

Create a `manifest.jsonl` alongside your RGB frames and `.npy` (meters) or 16-bit PNG (millimeters) depth maps:

```json
{"sample_id": "sim_001", "image_path": "rgb/001.png", "depth_path": "depth/001.npy", "hfov_deg": 60.0, "prompt_a": "the grey rocks on the left", "box_a": [60, 180, 210, 320], "prompt_b": "the red ore on the right", "box_b": [410, 190, 560, 330]}
```

Then run:

```bash
python scripts/run_benchmark.py --backend grounding_dino --manifest path/to/manifest.jsonl --ablation-compare
```
