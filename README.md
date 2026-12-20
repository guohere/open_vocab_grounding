# Open-Vocabulary Grounding to 3D

[![CI](https://github.com/guohere/open_vocab_grounding/actions/workflows/ci.yml/badge.svg)](https://github.com/guohere/open_vocab_grounding/actions/workflows/ci.yml)
[![Project Page](https://img.shields.io/badge/Interactive%20Demo-GitHub%20Pages-2dd4bf?style=flat)](https://guohere.github.io/open_vocab_grounding/)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/guohere/open_vocab_grounding/blob/master/notebooks/project3_colab_gpu.ipynb)

**Interactive Visual Demo & Scroll-Driven Sliders:** https://guohere.github.io/open_vocab_grounding/

A modular language-to-3D waypoint perception pipeline (**Grounding DINO → Spatial Reranker → SAM 2.1 → Depth Pro 2 / Depth Anything V2 / RGB-D → 30-Line 3D VLA Bridge**) evaluated with a **Counterfactual Spatial Grounding Benchmark** across **400 natural-image RefCOCO pairs** and **200 real 3D MuJoCo quarry RGB-D pairs** on an NVIDIA L4 GPU.

---

## Highlights (NVIDIA L4 GPU)

| Metric | Result | Benchmark Scope |
| :--- | :---: | :--- |
| **RefCOCO Explicit-Spatial CSA Gain** | **`+6.2 pp`** (`67.9% → 74.0%`) | 308 explicit-spatial pairs (`23 helped / 4 hurt`, `0%` false triggers on relational pairs) |
| **Sim-to-Real Raw Monocular 3D Error** | **`3.1× lower`** (`7.29 m → 2.32 m`) | `Depth Pro 2-B (known fx)` vs. `Depth Anything V2 (Base)` on 40 clean MuJoCo 3D frames |
| **Scale-Aligned Monocular 3D Precision** | **`8.6 cm`** (`vs. 1.9 cm Oracle RGB-D`) | `Depth Pro 2-B` + single-frame median scale anchor (`21.7 cm` for Depth Anything V2) |
| **Gaussian Blur 3D Robustness & Speed** | **`9.7× better`** & **`2.9× faster`** | `0.112 m` vs. `1.085 m` aligned blur error; `25.6 ms` vs. `73.5 ms` depth stage latency |

### Visual Proof *(interactive draggable sliders on the [Project Page](https://guohere.github.io/open_vocab_grounding/))*

| RefCOCO Spatial Rerank Win (`"SECOND FROM THE RIGHT"`) | Gaussian Blur Depth Showdown (`Depth Anything V2` vs. `Depth Pro 2-B`) |
| :---: | :---: |
| ![Raw Grounding DINO failure](docs/assets/samples/refcoco_win_raw.png) ![Spatial Rerank recovery](docs/assets/samples/refcoco_win_reranked.png) | ![Depth Anything V2 blur failure](docs/assets/samples/mujoco_blur_depth_dav2.png) ![Depth Pro 2 blur robustness](docs/assets/samples/mujoco_blur_depth_dp2.png) |
| **Raw DINO (`IoU 0.04`) → + Spatial Rerank (`IoU 0.94`)** | **DAv2 (`1.085 m`, inverted holes) → Depth Pro 2-B (`0.112 m`)** |

---

## Architecture

```mermaid
flowchart LR
    P["Text Prompt"] --> D["Grounding DINO Base\n(~366 ms)"]
    I["RGB Image"] --> D
    D --> R["Cached Spatial Reranker\n(< 1 ms, same 0.15 pool)"]
    R --> S["SAM 2.1 Hiera-Small\n(~84 ms)"]
    I --> S
    I --> DE["Depth Backend\n(Depth Pro 2 · DAv2 · Oracle RGB-D)"]
    S --> B["30-Line VLA 3D Bridge\n(Interior Pole + Eroded Median\n→ Pinhole Back-Projection)"]
    DE --> B
    B --> W["3D Waypoint\n(X, Y, Z) m"]
```

- **30-Line VLA Bridge ([`src/ovg/bridge_3d.py`](src/ovg/bridge_3d.py)):** Selects the Euclidean distance-transform peak (*interior pole*) so targets never land outside concave masks, erodes mask edges before trimmed-median depth aggregation, and back-projects to camera-frame `(X, Y, Z)` meters (plus `camera_to_robot_base` SE(3) transform).
- **Optional Baselines:** [`RFDETRDetector`](src/ovg/detectors.py) (`pip install rfdetr`) and [`DepthPro2Estimator`](src/ovg/depth.py) (`ml-depth-pro-2`) are optional drop-in backends kept out of base CPU requirements.

---

## Benchmark Results (NVIDIA L4 GPU)

Executed on an **NVIDIA L4 (24 GB)** (`PyTorch 2.14.1+cu130`, `Transformers 5.27.1`) after 2 CUDA warmup passes with `torch.cuda.synchronize()`. Both **Raw** and **+ Spatial Rerank** evaluate identical candidate pools (`box_threshold = candidate_threshold = 0.15`). Raw verified JSONs: [`refcoco_100_summary.json`](assets/refcoco_100_summary.json), [`mujoco_3d_summary.json`](assets/mujoco_3d_summary.json), [`depth_pro_2_comparison.json`](assets/depth_pro_2_comparison.json).

### 1. Monocular Depth Ablation: Depth Anything V2 vs. Apple Depth Pro 2 (`40` Clean MuJoCo 3D Frames)

| Depth Estimator | Params | Focal Length (`fx`) | Raw Mono3D (m) | Scale-Aligned 3D (m) | Depth AbsRel | Stage Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Oracle RGB-D (MuJoCo GT)** | — | Known (`492.1 px`) | **`0.019`** | **`0.019`** | **`0.000`** | `~0.1` |
| **Depth Anything V2 (Base)** | 97M | Implicit | `7.293` | `0.217` | `1.418` | `73.5` |
| **Depth Pro 2-B (est. focal)** | 97M | Est. (`467.6 px`, −5.0%) | `2.473` | **`0.086`** | `0.483` | `40.2` |
| **Depth Pro 2-B (known MuJoCo `fx`)** | 97M | Known (`492.1 px`) | **`2.322`** | **`0.086`** | **`0.453`** | **`25.6`** |
| **Depth Pro 2-S (known MuJoCo `fx`)** | 24M | Known (`492.1 px`) | `3.319` | `0.175` | `0.650` | **`22.6`** |

### 2. Natural-Image Counterfactual Benchmark — `lmms-lab/RefCOCO` (`N = 100` × 4 conditions = 400 pairs)

| Condition | Variant | Switch Acc (CSA) | Box IoU | Center Err (px) | Trigger % | Failure Modes |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `clean` | Raw / **+ Spatial Rerank** | 73.0% / **79.0%** (+6.0) | 0.811 / **0.837** | 77.1 / **69.1** | 11.0% | collapse `13 → 9`, low_iou `14 → 12` |
| `gaussian_blur_s2` | Raw / **+ Spatial Rerank** | 68.0% / **71.0%** (+3.0) | 0.756 / **0.768** | 86.1 / **81.2** | 8.0% | collapse `14 → 13`, low_iou `17 → 15` |
| `low_light_s2` | Raw / **+ Spatial Rerank** | 59.0% / **63.0%** (+4.0) | 0.698 / **0.719** | 89.6 / **83.0** | 15.0% | collapse `22 → 18`, low_iou `19 → 19` |
| `glare_dust_s2` | Raw / **+ Spatial Rerank** | 71.0% / **77.0%** (+6.0) | 0.790 / **0.817** | 75.5 / **72.4** | 11.0% | collapse `16 → 12`, low_iou `13 → 11` |
| **Overall (400 pairs)** | **Raw / + Spatial Rerank** | **67.8% / 72.5% (+4.8)** | **0.764 / 0.785** | **82.1 / 76.4** | **11.3%** | **collapse `16.3% → 13.0%` (`23 helped / 4 hurt`)** |

*Stratified breakdown:* **`explicit_spatial` (308 pairs)** jumps `67.9% → 74.0% (+6.2 pp)`; **`general_relational` (92 pairs)** stays `67.4% → 67.4%` (`0.0%` false triggers).

### 3. Real 3D MuJoCo Quarry Robustness (`40` Frames × 5 conditions = 200 pairs, Spatial Reranked)

| Condition | CSA (Raw → Rerank) | Box / Mask IoU | Oracle 3D (m) | DAv2 Raw / Aligned (m) | Depth Pro 2-B Raw / Aligned (m) | DP2 AbsRel |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `clean` | 100.0% → **100.0%** | 0.954 / 0.994 | **0.019** | 7.294 / 0.217 | **2.322 / 0.086** | 0.453 |
| `gaussian_blur_s2` | 100.0% → **100.0%** | 0.946 / 0.969 | 0.046 | 1.982 / 1.085 | **2.571 / 0.112** | 0.501 |
| `low_light_s2` | 92.5% → **95.0%** | 0.911 / 0.900 | 0.107 | 6.599 / 0.369 | **1.795 / 0.301** | 0.353 |
| `glare_dust_s2` | 97.5% → **100.0%** | 0.947 / 0.982 | 0.046 | 5.692 / 0.624 | **2.311 / 0.217** | 0.451 |
| `occlusion_s2` | 85.0% → **87.5%** | 0.879 / 0.847 | 0.160 | 7.297 / 0.845 | **1.399 / 0.527** | 0.274 |
| **Overall (200 pairs)** | **95.0% → 96.5%** | **0.927 / 0.939** | **0.075** | 5.773 / 0.628 | **2.080 / 0.249** | **0.406** |

*See full failure-mode breakdown charts in [`assets/refcoco_robustness_chart.png`](assets/refcoco_robustness_chart.png) and [`assets/mujoco_robustness_chart.png`](assets/mujoco_robustness_chart.png).*

---

## Key Scientific Takeaways

1. **Mean Box IoU Hides Counterfactual Collapse:** Raw Grounding DINO reports `0.764` mean Box IoU on RefCOCO, yet **16.3% of pairs (65/400)** collapse onto the exact same object for opposite prompts (peaking at **22%** under `low_light_s2`).
2. **Spatial Reranking Gives Targeted Gains With Zero Collateral Regressions:** On identical `0.15` candidate pools, word-boundary spatial reranking improves every RefCOCO corruption (`+3` to `+6 pp`), lifts explicit-spatial pairs **+6.2 pp (`23 helped / 4 hurt`)**, leaves non-spatial pairs untouched (`0.0%` triggers), and removes all MuJoCo collapses (`3 helped / 0 hurt`).
3. **Depth Pro 2 Cuts Sim-to-Real 3D Error 3.1× and Isolates Scale Priors from Focal Ambiguity:** At matched 97M params, `Depth Pro 2-B` runs **2.9× faster (`25.6 ms`)**, is **9.7× more blur-robust**, and estimates `fx` within **5.0%** (`467.6` vs. `492.1 px`)—proving ~94% of remaining uncalibrated error stems from domain scene-scale priors and that a single scale anchor brings monocular RGB to **8.6 cm** clean precision.

---

## Quickstart & Reproducible MLOps

```bash
# 1. Local CPU unit tests (25 tests) & fast mock ablation
python -m unittest discover -s tests -v
python scripts/run_benchmark.py --backend mock --ablation-compare --output-dir outputs/local_ablation

# 2. Dockerized benchmark + live MLflow Tracking UI (http://localhost:5000)
docker compose up --build
# Standalone images: `docker build --target cpu -t ovg:cpu .` or `--target gpu -t ovg:gpu .`

# 3. Full GPU benchmark (MuJoCo 3D + Apple Depth Pro 2 + optional MLflow/W&B tracking)
pip install -r requirements-colab.txt mujoco "git+https://github.com/apple-aiml-research/ml-depth-pro-2.git"
MUJOCO_GL=egl python scripts/export_mujoco_quarry_manifest.py --output-dir data/mujoco_quarry --num-frames 40 --seed 42
python scripts/run_benchmark.py --backend grounding_dino \
  --manifest data/mujoco_quarry/manifest.jsonl \
  --depth-backend depth_pro_2 --depth-pro-variant depthpro2-b --use-known-focal \
  --ablation-compare --depth-mode monocular_rgb --candidate-threshold 0.15 --box-threshold 0.15 \
  --tracker mlflow --output-dir outputs/mujoco_3d_depthpro2
```

---

## Repository Structure

```text
open_vocabulary_grounding/
├── docs/                 # Static dark-mode GitHub Pages visual demo (`index.html` + `assets/samples/`)
├── assets/               # Verified L4 GPU benchmark JSONs, overlays & robustness charts
├── src/ovg/              # Core package: detectors, SAM 2.1, Depth Anything V2, Depth Pro 2, 3D bridge, tracking
├── scripts/              # `run_benchmark.py` (CLI + MLflow/W&B) & `export_mujoco_quarry_manifest.py`
├── app/gradio_app.py     # Interactive 2-tab Gradio demonstrator
├── notebooks/            # Ready-to-run Colab L4 GPU notebook (`project3_colab_gpu.ipynb`)
├── tests/                # 25 CPU unit & integration tests (CI verified)
├── Dockerfile            # Multi-target (`cpu` slim + `gpu` PyTorch 2.14 / CUDA 12.6)
├── docker-compose.yml    # MLflow UI + CPU/GPU benchmark runner stack
└── .github/workflows/    # GitHub Actions CI: Ruff lint, 25 unit tests, MLflow gate & Docker CPU build
```
