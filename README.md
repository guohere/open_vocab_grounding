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

## Benchmark Results (Google Colab NVIDIA L4 GPU)

Executed end-to-end via [`notebooks/project3_colab_gpu.ipynb`](notebooks/project3_colab_gpu.ipynb) on an **NVIDIA L4 (24 GB)** runtime (`PyTorch 2.14.1+cu130`, `Transformers 5.27.1`).

- **Active Model Stack:** `IDEA-Research/grounding-dino-base` → `facebook/sam2.1-hiera-small` → `depth-anything/Depth-Anything-V2-Metric-Outdoor-Base-hf`
- **Warm Per-Query Latency (L4 GPU):** **499.4 ms** end-to-end (`detect`: 366.4 ms, `segment`: 84.2 ms, `depth`: 28.9 ms, `3D project`: 19.9 ms; cold first call: 4.16 s).
- **Sample 3D Waypoint Output (`syn_000_quarry_semantic`):**
  - Prompt A (`"the grey rocks on the left"`): `(-2.45, +0.04, 6.74) m` at pixel `(119, 213)` (`depth_std = 0.14 m`)
  - Prompt B (`"the red ore on the right"`): `(+1.62, +0.65, 5.65) m` at pixel `(479, 274)` (`depth_std = 0.07 m`)

### 1. Synthetic Quarry & Tabletop Counterfactual Benchmark (12 pairs × 5 conditions = 60 pairs)

| Condition | Variant | Switch Acc (CSA) | Mean Box IoU | Mean Mask IoU | Center Err (px) | 3D Waypoint Err (m) | Latency (ms) | Failure Modes |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `clean` | Raw Grounding DINO | **100.0%** | 0.955 | 0.998 | 5.5 | 0.001 | 472.0 | `correct_switch: 12` |
| `clean` | + Spatial Rerank | **100.0%** | 0.955 | 0.998 | 5.5 | 0.001 | 483.7 | `correct_switch: 12` |
| `gaussian_blur_s2` | Raw Grounding DINO | **100.0%** | 0.923 | 0.974 | 5.8 | 0.008 | 472.5 | `correct_switch: 12` |
| `gaussian_blur_s2` | + Spatial Rerank | **100.0%** | 0.923 | 0.974 | 5.8 | 0.008 | 486.0 | `correct_switch: 12` |
| `low_light_s2` | Raw Grounding DINO | 83.3% | 0.875 | 0.911 | 19.3 | 0.125 | 476.7 | `correct_switch: 10`, `low_iou: 2` |
| `low_light_s2` | + Spatial Rerank | **100.0%** | **0.952** | **0.993** | **5.3** | **0.003** | 484.0 | `correct_switch: 12` |
| `glare_dust_s2` | Raw Grounding DINO | 83.3% | 0.878 | 0.913 | 9.4 | 0.073 | 477.3 | `correct_switch: 10`, `low_iou: 2` |
| `glare_dust_s2` | + Spatial Rerank | 83.3% | 0.878 | 0.913 | 9.4 | 0.073 | 480.7 | `correct_switch: 10`, `low_iou: 2` |
| `occlusion_s2` | Raw Grounding DINO | **100.0%** | 0.901 | 0.862 | 10.7 | 0.054 | 481.5 | `correct_switch: 12` |
| `occlusion_s2` | + Spatial Rerank | 91.7% | 0.887 | 0.852 | 11.8 | 0.065 | 482.5 | `correct_switch: 11`, `low_iou: 1` |
| **Overall (60 pairs)** | **Raw Grounding DINO** | **93.3%** | **0.906** | **0.932** | **10.1** | **0.052** | **476.0** | `correct_switch: 56`, `low_iou: 4` |
| **Overall (60 pairs)** | **+ Spatial Rerank** | **95.0%** | **0.919** | **0.946** | **7.5** | **0.030** | **483.4** | `correct_switch: 57`, `low_iou: 3` |

### 2. Natural-Image Counterfactual Benchmark — `lmms-lab/RefCOCO` (`val`, 12 non-overlapping pairs × 4 conditions = 48 pairs)

| Condition | Variant | Switch Acc (CSA) | Mean Box IoU | Center Err (px) | Latency (ms) | Failure Modes |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `clean` | Raw Grounding DINO | 66.7% | 0.795 | 125.8 | 503.2 | `correct: 8`, `low_iou: 2`, `collapse_a: 1`, `collapse_b: 1` |
| `clean` | + Spatial Rerank | 66.7% | 0.795 | 125.8 | 491.9 | `correct: 8`, `low_iou: 2`, `collapse_a: 1`, `collapse_b: 1` |
| `gaussian_blur_s2` | Raw Grounding DINO | 66.7% | 0.791 | 115.3 | 501.6 | `correct: 8`, `low_iou: 2`, `collapse_b: 2` |
| `gaussian_blur_s2` | + Spatial Rerank | 66.7% | 0.791 | 115.3 | 492.1 | `correct: 8`, `low_iou: 2`, `collapse_b: 2` |
| `low_light_s2` | Raw Grounding DINO | **66.7%** | **0.778** | 103.7 | 499.2 | `correct: 8`, `low_iou: 2`, `collapse_b: 2` |
| `low_light_s2` | + Spatial Rerank | 58.3% | 0.749 | 103.8 | 492.1 | `correct: 7`, `low_iou: 3`, `collapse_b: 2` |
| `glare_dust_s2` | Raw Grounding DINO | 75.0% | 0.827 | 99.1 | 496.9 | `correct: 9`, `low_iou: 2`, `collapse_b: 1` |
| `glare_dust_s2` | + Spatial Rerank | 75.0% | 0.827 | 99.1 | 496.4 | `correct: 9`, `low_iou: 2`, `collapse_b: 1` |
| **Overall (48 pairs)** | **Raw Grounding DINO** | **68.8%** | **0.797** | **111.0** | **500.2** | `correct: 33`, `low_iou: 8`, `collapse_b: 6`, `collapse_a: 1` |
| **Overall (48 pairs)** | **+ Spatial Rerank** | **66.7%** | **0.790** | **111.0** | **493.1** | `correct: 32`, `low_iou: 9`, `collapse_b: 6`, `collapse_a: 1` |

### Key Scientific Takeaways

1. **Sub-Centimeter 3D Precision on Structured Scenes, Brittle Under Glare/Dust:** On clean and blurred quarry scenes, `Grounding DINO + SAM 2.1 + interior-pole 3D bridge` reaches **100% CSA** and **1–8 mm** mean 3D error. Adding explicit spatial reranking completely eliminates low-light localization failures (**83.3% → 100% CSA**, cutting overall 3D error by **42%**, from `5.2 cm` down to `3.0 cm`), while **glare/dust (`83.3%`)** remains the primary perceptual bottleneck.
2. **Real-World Counterfactual Collapse Gap (Synthetic 95% vs. RefCOCO 68.8%):** On crowded natural photographs with informal/relational prompts (e.g., `"bowl behind the others can only see part"`, `"bottom box left dude"`, `"cat under sink"`), average Box IoU looks healthy (`~0.80`) yet **14.6% of pairs (7/48) suffer full counterfactual collapse (`collapse_to_a` / `collapse_to_b`)** where opposite prompts select the exact same target.
3. **Limits of Heuristic Spatial Reranking:** Keyword spatial priors boost structured left/right robot commands under low light, but slightly degrade crowded RefCOCO prompts under low light (`66.7% → 58.3%`) because relative/3D prepositions (`"behind"`, `"in back"`, `"under"`) cannot be resolved by 2D image-coordinate heuristics alone—directly motivating learned 3D-aware grounding in VLAs.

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
