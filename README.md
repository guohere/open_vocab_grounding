# Open-Vocabulary Grounding, Segmentation & Language-to-3D Coords

A modular vision-language grounding & robustness lab connecting open-vocabulary detection (**Grounding DINO**), promptable pixel segmentation (**SAM 2.1**), and metric depth projection (**Depth Anything V2** / **MuJoCo RGB-D**) into **3D VLA target waypoints**—evaluated with a **Counterfactual Spatial Grounding Benchmark**.

---

## Architecture

```mermaid
flowchart LR
    P["Free-Form Text Prompt\n(e.g. 'the red ore on the right')"] --> D["Open-Vocab Detector\n(Grounding DINO Base)"]
    I["RGB Image\n(Clean or Corrupted)"] --> D
    D --> R["Cached Candidate Pool\n(Raw vs. + Spatial Rerank Ablation)"]
    R --> S["Promptable Segmentation\n(SAM 2.1 Hiera-Small)"]
    I --> S
    I --> DE["Depth Source\n(Oracle RGB-D  vs.  Monocular DepthAnythingV2)"]
    S --> B["30-Line VLA Bridge\n(Interior Pole + Eroded Median Depth\n→ Pinhole Back-Projection)"]
    DE --> B
    B --> W["3D Target Waypoint\n(X, Y, Z) meters"]
```

---

## Core Design & Evaluation Rigor

1. **Counterfactual Spatial Grounding Taxonomy (`src/ovg/metrics.py`):**
   - Evaluates opposite referring expressions $(p_A, p_B)$ on the **exact same image** and classifies every pair into 6 mutually exclusive outcomes: `correct_switch`, `collapse_to_a`, `collapse_to_b`, `swapped_targets`, `low_iou`, and `missed_detection`.
   - Stratifies natural-image pairs into **`explicit_spatial`** (containing directional/size cues like `left`, `right`, `top`, `bottom`, `center`, `largest`) vs. **`general_relational`** pairs.
2. **Honest Dual-Mode 3D Evaluation (`src/ovg/bridge_3d.py`, `src/ovg/metrics.py`):**
   - Explicitly separates 3D waypoint error so oracle depth is never conflated with monocular depth:
     - **Oracle RGB-D Mode (`waypoint_err_oracle_rgbd_m`):** Predicted SAM 2.1 mask + ground-truth sensor/simulator depth map → isolates **2D grounding + mask + interior-pole bridge error**.
     - **Monocular RGB-Only Mode (`waypoint_err_mono_rgb_m` + `AbsRel`):** Predicted SAM 2.1 mask + `Depth-Anything-V2-Metric-Outdoor-Base` → measures **true monocular metric 3D error** (alongside median-scale-aligned 3D error `waypoint_err_mono_aligned_m` to separate global scale bias from relative geometry).
   - Uses the Euclidean distance-transform peak (`strategy="interior"`) so target pixels stay strictly inside concave masks (e.g., curved excavator buckets) and erodes mask boundaries before trimmed-median depth aggregation.
3. **Single-Pass Cached Spatial Ablation (`src/ovg/benchmark.py`):**
   - Retains multi-box candidates (`candidate_threshold = 0.12`) in a single GPU forward pass per `(image, prompt)`, evaluates **Raw** (`box_threshold = 0.22`) vs. **+ Spatial Rerank** from identical detector outputs, reuses SAM 2.1 masks whenever top-1 is unchanged, and logs exact **`rerank_trigger_rate`**, **`rerank_helped_pairs`**, and **`rerank_hurt_pairs`**.
4. **Optional Codebase Baselines:**
   - [`RFDETRDetector`](src/ovg/detectors.py) is included as an optional closed-vocabulary DETR wrapper (`pip install rfdetr`) for architectural comparison (`learned object queries` vs. `language-conditioned cross-attention`), and is not part of the open-vocabulary RefCOCO tables below.

---

## Benchmark Status & Pilot Results (NVIDIA L4 GPU)

> **Audit Note (v2 Upgrade In Progress):** An initial `n = 12` L4 pilot validated the end-to-end GPU stack (`IDEA-Research/grounding-dino-base` + `facebook/sam2.1-hiera-small` + `Depth-Anything-V2-Metric-Outdoor-Base-hf`, warm steady-state latency **~499 ms/query** on NVIDIA L4) and exposed real **counterfactual collapse (`14.6%`, 7/48 pairs)** on `lmms-lab/RefCOCO` even at `0.80` mean Box IoU. However, that pilot used oracle GT depth on flat 2D synthetic blobs and only `n = 12` RefCOCO pairs (±8.3% per-pair noise, with reranking firing on just 1/48 pairs at `box_threshold = 0.22`).
>
> The codebase is now upgraded for the full **v2 benchmark**:
> - **40 real 3D MuJoCo quarry RGB-D frames** (`scripts/export_mujoco_quarry_manifest.py`) evaluating **Oracle RGB-D Mode** vs. **Monocular DepthAnythingV2 Mode** (`Mono3D`, `MonoAligned`, `AbsRel`).
> - **`N = 100` RefCOCO pairs × 4 conditions = 400 pairs** with single-pass candidate caching (`candidate_threshold = 0.12`), stratified `explicit_spatial` vs. `general_relational` reporting, and `rerank_trigger_rate`.
> - **2 CUDA warmup iterations** before timing and automated export of `assets/` diagnostic visuals.

### Initial L4 Pilot Snapshot (Baseline Before v2 Re-Run)

- **Warm L4 Latency:** `499.4 ms` (`detect`: 366.4 ms, `segment`: 84.2 ms, `depth`: 28.9 ms, `3D project`: 19.9 ms)
- **Synthetic 2D Quarry (Oracle RGB-D Mode only, 60 pairs):** Raw CSA `93.3%` (`Oracle3D = 0.052 m`), Spatial Reranked CSA `95.0%` (`Oracle3D = 0.030 m`) — *reflects 2D mask/bridge accuracy with GT depth, not monocular Depth Anything V2 error.*
- **RefCOCO Pilot (`n = 12` pairs × 4 conditions = 48 pairs):** Raw CSA `68.8%` (`BoxIoU = 0.797`, `collapse_to_a/b = 7/48`, `low_iou = 8/48`). *(To be replaced by the `N = 100` stratified run below.)*

---

## Project Layout

```text
open_vocabulary_grounding/
├── src/ovg/
│   ├── types.py          # Dataclasses: BoundingBox, Detection, TargetWaypoint3D, etc.
│   ├── detectors.py      # Grounding DINO (HF), optional RF-DETR, word-boundary spatial reranker
│   ├── segmenters.py     # SAM 2.1 (HF Sam2Model + SamModel fallback) & local contrast segmenter
│   ├── depth.py          # Depth Anything V2 (metric/relative), simulator RGB-D loader, planar depth
│   ├── bridge_3d.py      # The 30-Line VLA Bridge: mask + depth -> metric 3D waypoint (X, Y, Z)
│   ├── pipeline.py       # Warmup, CUDA-synced timing, explicit monocular_rgb vs. oracle_rgbd modes
│   ├── corruptions.py    # gaussian_blur, low_light, glare_dust, occlusion, jpeg_compression
│   ├── metrics.py        # Dual-mode 3D errors, AbsRel, CSA, 6-way failure taxonomy, trigger rates
│   ├── datasets.py       # Synthetic CPU tests, custom JSONL sim loader, stratified RefCOCO loader
│   ├── visualization.py  # Overlays, Turbo depth maps, side-by-side counterfactual panels, charts
│   └── benchmark.py      # Single-pass cached spatial ablation runner + JSON/CSV/chart exports
├── scripts/
│   ├── export_mujoco_quarry_manifest.py  # Export 3D MuJoCo quarry RGB-D + masks into manifest.jsonl
│   └── run_benchmark.py                  # CLI for single runs & cached dual-mode ablations
├── app/
│   └── gradio_app.py                     # 2-tab Gradio demonstrator
├── notebooks/
│   └── project3_colab_gpu.ipynb          # Colab L4 GPU notebook (40 MuJoCo 3D + N=100 RefCOCO)
└── tests/                                # Comprehensive CPU unit & integration tests
```

---

## Quickstart

### 1. Local CPU Verification & Unit Tests

```bash
python -m unittest discover -s tests -v
python scripts/run_benchmark.py --backend mock --ablation-compare --output-dir outputs/local_ablation
```

### 2. Run the Full v2 Benchmark on Google Colab L4 GPU

Open [`notebooks/project3_colab_gpu.ipynb`](notebooks/project3_colab_gpu.ipynb) on Colab L4 and run Cells 1–5, or run via CLI on any CUDA GPU:

```bash
pip install -r requirements-colab.txt mujoco

# 1) Export 40 real 3D MuJoCo quarry RGB-D frames (or pass --xml /path/to/your_quarry.xml)
MUJOCO_GL=egl python scripts/export_mujoco_quarry_manifest.py --output-dir data/mujoco_quarry --num-frames 40

# 2) Run Dual-Mode 3D Benchmark (Oracle RGB-D vs. Monocular DepthAnythingV2 + Scale-Aligned + AbsRel)
python scripts/run_benchmark.py --backend grounding_dino \
  --manifest data/mujoco_quarry/manifest.jsonl \
  --ablation-compare --depth-mode monocular_rgb --candidate-threshold 0.12 \
  --output-dir outputs/mujoco_3d

# 3) Run N=100 Stratified RefCOCO Counterfactual Ablation (single-pass cached)
python scripts/run_benchmark.py --backend grounding_dino --refcoco \
  --num-samples 100 --min-explicit-spatial 50 \
  --ablation-compare --candidate-threshold 0.12 --box-threshold 0.22 \
  --output-dir outputs/refcoco_100
```
