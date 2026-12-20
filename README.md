# Open-Vocabulary Grounding, Segmentation & Language-to-3D Coords

[![CI](https://github.com/guohere/open_vocab_grounding/actions/workflows/ci.yml/badge.svg)](https://github.com/guohere/open_vocab_grounding/actions/workflows/ci.yml)

A modular vision-language grounding & robustness lab connecting open-vocabulary detection (**Grounding DINO**), promptable pixel segmentation (**SAM 2.1**), and metric depth projection (**Depth Anything V2** / **MuJoCo RGB-D**) into **3D VLA target waypoints**—evaluated with a **Counterfactual Spatial Grounding Benchmark** across **400 natural-image RefCOCO pairs** and **200 real 3D MuJoCo quarry RGB-D pairs** on an NVIDIA L4 GPU.

---

## Architecture

```mermaid
flowchart LR
    P["Free-Form Text Prompt\n(e.g. 'the red ore on the right')"] --> D["Open-Vocab Detector\n(Grounding DINO Base)"]
    I["RGB Image\n(Clean or Corrupted)"] --> D
    D --> R["Single-Pass Cached Candidates\n(Raw vs. + Spatial Rerank Ablation)"]
    R --> S["Promptable Segmentation\n(SAM 2.1 Hiera-Small)"]
    I --> S
    I --> DE["Depth Source\n(Oracle RGB-D  vs.  Monocular DepthAnythingV2)"]
    S --> B["30-Line VLA Bridge\n(Interior Pole + Eroded Median Depth\n→ Pinhole Back-Projection)"]
    DE --> B
    B --> W["3D Target Waypoint\n(X, Y, Z) meters"]
```

---

## Benchmark Results (Google Colab NVIDIA L4 GPU)

All results below were executed on an **NVIDIA L4 (24 GB)** runtime (`PyTorch 2.14.1+cu130`, `Transformers 5.27.1`) after 2 CUDA warmup passes with `torch.cuda.synchronize()` around every stage. Raw verified JSON outputs are committed under [`assets/refcoco_100_summary.json`](assets/refcoco_100_summary.json) and [`assets/mujoco_3d_summary.json`](assets/mujoco_3d_summary.json).

- **Model Stack:** `IDEA-Research/grounding-dino-base` → `facebook/sam2.1-hiera-small` → `depth-anything/Depth-Anything-V2-Metric-Outdoor-Base-hf`
- **Fair Single-Pass Ablation:** Both **Raw** and **+ Spatial Rerank** evaluate the **exact same candidate pool** (`box_threshold = candidate_threshold = 0.15`, zero missed-detection asymmetry, single GPU forward pass per `(image, prompt)`).
- **Warm Steady-State Latency (L4 GPU):** **~495–508 ms / query** end-to-end.

---

### 1. Natural-Image Counterfactual Benchmark — `lmms-lab/RefCOCO` (`N = 100` pairs × 4 conditions = 400 pairs)

Evaluates opposite human referring expressions on the **exact same natural photograph** across 100 distinct images (77 `explicit_spatial` + 23 `general_relational` pairs per condition).

| Condition | Variant | Switch Acc (CSA) | Mean Box IoU | Center Err (px) | Rerank Pair Trigger | Latency (ms) | Failure Modes |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `clean` | Raw Grounding DINO | 73.0% | 0.811 | 77.1 | — | 496.3 | `correct: 73`, `collapse_a: 6`, `collapse_b: 7`, `low_iou: 14` |
| `clean` | **+ Spatial Rerank** | **79.0%** (+6.0) | **0.837** | **69.1** | 11.0% | 496.2 | `correct: 79`, `collapse_a: 3`, `collapse_b: 6`, `low_iou: 12` |
| `gaussian_blur_s2` | Raw Grounding DINO | 68.0% | 0.756 | 86.1 | — | 495.4 | `correct: 68`, `collapse_a: 4`, `collapse_b: 10`, `low_iou: 17`, `swap: 1` |
| `gaussian_blur_s2` | **+ Spatial Rerank** | **71.0%** (+3.0) | **0.768** | **81.2** | 8.0% | 495.3 | `correct: 71`, `collapse_a: 4`, `collapse_b: 9`, `low_iou: 15`, `swap: 1` |
| `low_light_s2` | Raw Grounding DINO | 59.0% | 0.698 | 89.6 | — | 495.0 | `correct: 59`, `collapse_a: 9`, `collapse_b: 13`, `low_iou: 19` |
| `low_light_s2` | **+ Spatial Rerank** | **63.0%** (+4.0) | **0.719** | **83.0** | 15.0% | 494.8 | `correct: 63`, `collapse_a: 7`, `collapse_b: 11`, `low_iou: 19` |
| `glare_dust_s2` | Raw Grounding DINO | 71.0% | 0.790 | 75.5 | — | 495.8 | `correct: 71`, `collapse_a: 5`, `collapse_b: 11`, `low_iou: 13` |
| `glare_dust_s2` | **+ Spatial Rerank** | **77.0%** (+6.0) | **0.817** | **72.4** | 11.0% | 495.6 | `correct: 77`, `collapse_a: 4`, `collapse_b: 8`, `low_iou: 11` |
| **Overall (400 pairs)** | **Raw Grounding DINO** | **67.8%** | **0.764** | **82.1** | **0.0%** | **495.6** | `correct: 271`, `collapse: 65 (16.3%)`, `low_iou: 63`, `swap: 1` |
| **Overall (400 pairs)** | **+ Spatial Rerank** | **72.5%** (**+4.8**) | **0.785** | **76.4** | **11.3%** | **495.5** | `correct: 290`, `collapse: 52 (13.0%)`, `low_iou: 57`, `swap: 1` |

**Stratified RefCOCO Breakdown & Reranker Audit (`ablation_comparison`):**
- **`explicit_spatial` subset (308 pairs):** Raw **67.9%** → **+ Spatial Rerank 74.0%** (**+6.2 pp**, `14.6%` pair trigger rate, **23 pairs helped vs. 4 hurt = +19 net gain**, 5.75:1 win-to-loss ratio).
- **`general_relational` subset (92 pairs):** Raw **67.4%** → **+ Spatial Rerank 67.4%** (`0.0%` trigger rate — zero collateral degradation on non-directional prompts; `18.5%` remain collapsed on relational/3D phrases).

#### Real Counterfactual Collapse Caught by Our Taxonomy (`RefCOCO`, Clean Frame)

![RefCOCO Counterfactual Collapse Example](assets/refcoco_counterfactual_collapse.png)

*Left (`"cat on top"`): Raw Grounding DINO + SAM 2.1 hits the target cleanly (`Box IoU = 0.89`, `seg: 0.93`). Right (`"black cat under sink"`): Even with the target cat clearly visible under the sink (white GT box), Raw Grounding DINO **collapses onto the exact same top cat** (`Shift = 0 px`, `Box IoU B = 0.00`, `FAILED: collapse_to_a`).*

#### RefCOCO Corruption Robustness & Failure-Mode Taxonomy (`N = 100` pairs / condition)

![RefCOCO Robustness and Failure Modes](assets/refcoco_robustness_chart.png)

---

### 2. Real 3D MuJoCo Quarry RGB-D Benchmark (`40` 3D frames × 5 conditions = 200 pairs)

Rendered with headless MuJoCo (`scripts/export_mujoco_quarry_manifest.py`, true 3D perspective bench, real lighting/shadows, metric OpenGL depth `2.43–9.83 m`, median `4.79 m`, `hfov = 66.0°`). Explicitly separates 3D waypoint error into:
- **Oracle RGB-D Mode (`Oracle3D`):** SAM 2.1 mask + GT MuJoCo depth map → isolates 2D grounding, mask, and interior-pole bridge error.
- **Monocular RGB-Only Mode (`Mono3D` + `AbsRel`):** SAM 2.1 mask + zero-shot `Depth-Anything-V2-Metric-Outdoor-Base-hf` vs. GT 3D waypoint.
- **Scale-Aligned Monocular Mode (`MonoAln`):** Per-frame median-scale-aligned monocular depth vs. GT 3D waypoint → isolates relative 3D geometry from global metric scale bias.

| Condition | Variant | Switch Acc (CSA) | Box IoU | Mask IoU | Oracle RGB-D 3D (m) | Mono Raw 3D (m) | Mono Scale-Aligned 3D (m) | Depth AbsRel | Trigger % | Failure Modes |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `clean` | Raw Grounding DINO | **100.0%** | 0.954 | 0.994 | **0.019** | 7.294 | **0.217** | 1.418 | — | `correct: 40` |
| `clean` | + Spatial Rerank | **100.0%** | 0.954 | 0.994 | **0.019** | 7.294 | **0.217** | 1.418 | 0.0% | `correct: 40` |
| `gaussian_blur_s2` | Raw Grounding DINO | **100.0%** | 0.946 | 0.969 | 0.046 | 1.982 | 1.085 | 0.383 | — | `correct: 40` |
| `gaussian_blur_s2` | + Spatial Rerank | **100.0%** | 0.946 | 0.969 | 0.046 | 1.982 | 1.085 | 0.383 | 0.0% | `correct: 40` |
| `low_light_s2` | Raw Grounding DINO | 92.5% | 0.899 | 0.889 | 0.151 | 6.647 | 0.393 | 1.260 | — | `correct: 37`, `low_iou: 3` |
| `low_light_s2` | **+ Spatial Rerank** | **95.0%** | **0.911** | **0.900** | **0.107** | 6.599 | **0.369** | 1.267 | 2.5% | `correct: 38`, `low_iou: 2` |
| `glare_dust_s2` | Raw Grounding DINO | 97.5% | 0.936 | 0.969 | 0.071 | 5.700 | 0.646 | 1.130 | — | `correct: 39`, `collapse_b: 1` |
| `glare_dust_s2` | **+ Spatial Rerank** | **100.0%** | **0.947** | **0.982** | **0.046** | 5.692 | **0.624** | 1.130 | 2.5% | `correct: 40` |
| `occlusion_s2` | Raw Grounding DINO | 85.0% | 0.871 | 0.846 | 0.189 | 7.305 | 0.870 | 1.404 | — | `correct: 34`, `low_iou: 5`, `collapse_a: 1` |
| `occlusion_s2` | **+ Spatial Rerank** | **87.5%** | **0.879** | **0.847** | **0.160** | 7.297 | **0.845** | 1.403 | 2.5% | `correct: 35`, `low_iou: 5` |
| **Overall (200 pairs)** | **Raw Grounding DINO** | **95.0%** | **0.921** | **0.933** | **0.095** | **5.785** | **0.642** | **1.119** | **0.0%** | `correct: 190`, `low_iou: 8`, `collapse: 2` |
| **Overall (200 pairs)** | **+ Spatial Rerank** | **96.5%** | **0.927** | **0.939** | **0.075** | **5.773** | **0.628** | **1.120** | **1.5%** | `correct: 193`, `low_iou: 7` (**3 helped, 0 hurt**) |

#### MuJoCo 3D Quarry Grounding & Monocular Scale-Bias Diagnostic (`clean_mujoco_frame_000`)

![MuJoCo 3D Quarry Waypoint Panel](assets/quarry_3d_waypoint_panel.png)

*Warm L4 inference (~511–514 ms/query), pixel-accurate SAM 2.1 masks (`seg: 0.99`, `Box IoU = 0.95`), and interior-pole crosshairs centered on both 3D piles. Notice how uncalibrated `Depth-Anything-V2-Metric-Outdoor` predicts `z = 12.1–14.1 m` on a `~4.8 m` simulated quarry scene—visually illustrating the sim-to-real metric scale shift quantified in Table 2. See also [`assets/mujoco_robustness_chart.png`](assets/mujoco_robustness_chart.png).*

---

## Key Scientific Takeaways

1. **Counterfactual Collapse Is Hidden by Mean Box IoU:** On `N = 100` RefCOCO pairs (400 evaluations), Raw Grounding DINO achieves a respectable `0.764` mean Box IoU (`0.811` clean), yet **16.3% of pairs (65/400)** suffer full **counterfactual collapse** (`collapse_to_a` / `collapse_to_b`) where opposite prompts select the exact same object—rising to **22.0% collapse** under `low_light_s2` (CSA drops `-14.0 pp` from `73.0%` → `59.0%`).
2. **Spatial Reranking Delivers Clean, Targeted Gains:** On identical `0.15` candidate pools, our word-boundary spatial reranker improves **every single RefCOCO corruption condition** (`+3.0` to `+6.0 pp`), lifting the `explicit_spatial` subset from **67.9% → 74.0% (+6.2 pp, 23 helped vs. 4 hurt)** while leaving `general_relational` prompts untouched (`0.0%` false triggers). On MuJoCo 3D, it fires on 3/200 pairs with **3 wins / 0 regressions**, eliminating all counterfactual collapses (`2 → 0`).
3. **Monocular Metric Depth Suffers Severe Sim-to-Real Scale Shift, While Relative 3D Geometry Holds:** Zero-shot `Depth-Anything-V2-Metric-Outdoor` (trained on real KITTI roads) overestimates MuJoCo quarry depths by ~2.4× (`AbsRel = 1.42`, `7.29 m` clean raw 3D error). However, a single per-frame median scale factor cuts clean 3D error **34× (`7.29 m → 0.217 m`)**, proving relative 3D structure is intact—and showing why robotics pipelines need either calibrated RGB-D/LiDAR (`0.019 m` clean / `0.075 m` across corruptions) or online metric scale anchoring (e.g., known camera height / ground plane).

---

## Core Design & Optional Codebase Baselines

- **The 30-Line VLA Bridge (`src/ovg/bridge_3d.py`):** Uses the Euclidean distance-transform peak (`strategy="interior"`) so target pixels stay strictly inside concave masks (e.g., curved excavator buckets) and erodes mask boundaries before trimmed-median depth aggregation and pinhole back-projection (plus `camera_to_robot_base` SE(3) transform).
- **Optional Codebase Baselines:** [`RFDETRDetector`](src/ovg/detectors.py) is included as an optional closed-vocabulary DETR wrapper (`pip install rfdetr`) for architectural comparison (`learned object queries` vs. `language-conditioned cross-attention`), and is not part of the open-vocabulary tables above.

---

## Project Layout

```text
open_vocabulary_grounding/
├── .github/workflows/
│   └── ci.yml            # GitHub Actions: Ruff lint, unit tests, MLflow regression gate, Docker CPU build
├── Dockerfile            # Multi-target reproducible container (`cpu` slim + `gpu` PyTorch 2.14 / CUDA 12.6)
├── docker-compose.yml    # One-command MLflow Tracking UI (localhost:5000) + CPU/GPU benchmark runners
├── assets/               # Verified Colab L4 diagnostic overlays, robustness charts & compact JSONs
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
│   ├── benchmark.py      # Single-pass cached spatial ablation runner + JSON/CSV/chart exports
│   └── tracking.py       # Optional MLflow & Weights & Biases (`--tracker none|mlflow|wandb`) adapter
├── scripts/
│   ├── export_mujoco_quarry_manifest.py  # Export 3D MuJoCo quarry RGB-D + masks into manifest.jsonl
│   └── run_benchmark.py                  # CLI for single runs, cached ablations & experiment tracking
├── app/
│   └── gradio_app.py                     # 2-tab Gradio demonstrator
├── notebooks/
│   └── project3_colab_gpu.ipynb          # Colab L4 GPU notebook (40 MuJoCo 3D + N=100 RefCOCO)
└── tests/                                # 19 CPU unit & integration tests (incl. tracking tests)
```

---

## Reproducibility, Docker & Experiment Tracking

### 1. Local CPU Unit Tests & Smoke Ablation

```bash
python -m unittest discover -s tests -v
python scripts/run_benchmark.py --backend mock --ablation-compare --output-dir outputs/local_ablation
```

### 2. Optional Experiment Tracking (MLflow & Weights & Biases)

`mlflow` and `wandb` are optional dependencies (`pip install -e ".[tracking]"`). Log all run parameters, per-condition/per-subset metrics, CSV/JSON reports, and PNG charts directly from the CLI:

```bash
# Local offline MLflow tracking (writes to ./mlruns; view via `mlflow ui`)
python scripts/run_benchmark.py --backend mock --ablation-compare \
  --tracker mlflow --experiment-name open-vocab-grounding --output-dir outputs/mlflow_run

# Weights & Biases cloud tracking (set WANDB_API_KEY)
python scripts/run_benchmark.py --backend mock --ablation-compare \
  --tracker wandb --wandb-project open-vocab-grounding --output-dir outputs/wandb_run
```

### 3. Reproducible Docker Containers & Compose Stack

```bash
# Launch MLflow UI (http://localhost:5000) + containerized CPU ablation benchmark
docker compose up --build

# Or build standalone CPU / CUDA GPU images directly
docker build --target cpu -t ovg:cpu .
docker build --target gpu -t ovg:gpu .

# Run full N=100 RefCOCO ablation on an NVIDIA GPU host with cached HF weights + MLflow
docker compose --profile gpu up --build benchmark-gpu
```

### 4. Reproduce Full L4 GPU Benchmarks (`40` MuJoCo 3D + `N = 100` RefCOCO)

```bash
pip install -r requirements-colab.txt mujoco

# 1) Render 40 real 3D MuJoCo quarry RGB-D frames (or pass --xml /path/to/your_quarry.xml)
MUJOCO_GL=egl python scripts/export_mujoco_quarry_manifest.py --output-dir data/mujoco_quarry --num-frames 40 --seed 42

# 2) Run Dual-Mode 3D Benchmark (Oracle RGB-D vs. Monocular DepthAnythingV2 + Scale-Aligned + AbsRel)
python scripts/run_benchmark.py --backend grounding_dino \
  --manifest data/mujoco_quarry/manifest.jsonl \
  --ablation-compare --depth-mode monocular_rgb --candidate-threshold 0.15 --box-threshold 0.15 \
  --output-dir outputs/mujoco_3d

# 3) Run N=100 Stratified RefCOCO Counterfactual Ablation (400 pairs, single-pass cached)
python scripts/run_benchmark.py --backend grounding_dino --refcoco \
  --num-samples 100 --min-explicit-spatial 50 \
  --ablation-compare --candidate-threshold 0.15 --box-threshold 0.15 \
  --output-dir outputs/refcoco_100
```
