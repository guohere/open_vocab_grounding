# Open-Vocabulary Grounding to 3D

[![CI](https://github.com/guohere/open_vocab_grounding/actions/workflows/ci.yml/badge.svg)](https://github.com/guohere/open_vocab_grounding/actions/workflows/ci.yml)
[![Project Page](https://img.shields.io/badge/Interactive%20Demo-GitHub%20Pages-2dd4bf?style=flat)](https://guohere.github.io/open_vocab_grounding/)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/guohere/open_vocab_grounding/blob/master/notebooks/project3_colab_gpu.ipynb)

**Interactive Visual Demo & Scroll-Driven Sliders:** https://guohere.github.io/open_vocab_grounding/

A modular language-to-3D waypoint perception pipeline (**Grounding DINO → Spatial Reranker → SAM 2.1 → Depth Pro 2 / Depth Anything V2 / RGB-D → 30-Line 3D VLA Bridge**) evaluated across **400 natural-image RefCOCO pairs**, **200 real 3D MuJoCo quarry pairs**, and a **4-tier Depth Pro 2 decoder fine-tuning ladder** with unseen-camera OOD generalization on an NVIDIA L4 GPU.

---

## Highlights (NVIDIA L4 GPU)

| Metric | Result | Benchmark Scope |
| :--- | :---: | :--- |
| **Decoder Fine-Tuning (`Depth Pro 2-B`)** | **`18.9× lower`** (`2.322 m → 0.123 m`) | Locked 40-frame clean MuJoCo 3D test (`4.16M` decoder params = `3.5%` of model, `AbsRel = 2.4%`) |
| **All-5 Corruptions & Unseen-Camera OOD** | **`9.0×` & `3.4×` lower** (`0.232 m` / `0.489 m`) | 200-pair 5-corruption test + 30-frame OOD camera split (`fovy 42–62°`, unseen height `1.5–3.35 m`) |
| **RefCOCO Explicit-Spatial CSA Gain** | **`+6.2 pp`** (`67.9% → 74.0%`) | 308 explicit-spatial pairs (`23 helped / 4 hurt`, `0%` false triggers on relational pairs) |
| **Zero-Shot Depth Showdown (`DP2-B` vs `DAv2`)** | **`3.1× lower`** & **`2.9× faster`** | `2.322 m` / `25.6 ms` (`DP2-B`) vs. `7.293 m` / `73.5 ms` (`DAv2`); **9.7×** better under blur |

### Visual Proof *(interactive draggable sliders on the [Project Page](https://guohere.github.io/open_vocab_grounding/))*

| Original 3D RGB → Zero-Shot → Fine-Tuned `Depth Pro 2-B` | RefCOCO Spatial Rerank Win (`"SECOND FROM THE RIGHT"`) |
| :---: | :---: |
| ![Original MuJoCo 3D RGB](docs/assets/samples/ft_id0_rgb.png) ![Zero-shot Depth Pro 2](docs/assets/samples/ft_id0_zs_dp2b.png) ![Fine-tuned Depth Pro 2](docs/assets/samples/ft_id0_ft_dp2b.png) | ![Raw Grounding DINO failure](docs/assets/samples/refcoco_win_raw.png) ![Spatial Rerank recovery](docs/assets/samples/refcoco_win_reranked.png) |
| **3D RGB → Zero-Shot (`2.32 m`) → Fine-Tuned (`0.12 m`, `2.4% AbsRel`)** | **Raw DINO (`IoU 0.04`) → + Spatial Rerank (`IoU 0.94`)** |

---

## Architecture

```mermaid
flowchart LR
    P["Text Prompt"] --> D["Grounding DINO Base\n(~366 ms)"]
    I["RGB Image"] --> D
    D --> R["Cached Spatial Reranker\n(< 1 ms, same 0.15 pool)"]
    R --> S["SAM 2.1 Hiera-Small\n(~84 ms)"]
    I --> S
    I --> DE["Depth Backend\n(Fine-Tuned Depth Pro 2 · DAv2 · RGB-D)"]
    S --> B["30-Line VLA 3D Bridge\n(Interior Pole + Eroded Median\n→ Pinhole Back-Projection)"]
    DE --> B
    B --> W["3D Waypoint\n(X, Y, Z) m"]
```

- **30-Line VLA Bridge ([`src/ovg/bridge_3d.py`](src/ovg/bridge_3d.py)):** Picks the Euclidean distance-transform peak (*interior pole*) guaranteed to lie inside concave masks, erodes mask edges before trimmed-median depth aggregation, and back-projects via pinhole intrinsics to `(X, Y, Z)` meters (plus `camera_to_robot_base` SE(3) transform).
- **Decoder-Only Fine-Tuning ([`src/ovg/depth_finetune.py`](src/ovg/depth_finetune.py)):** Freezes ViT `encoder` + `fov`, trains only `decoder` + `head` (`4.16M` on `2-B`, `1.05M` on `2-S`) with **Canonical Inverse-Depth Trimmed L1 + SILog ($\gamma=0.5$) + 3-Scale Gradient Loss** using single-frame encoding + gradient accumulation (preventing cross-frame attention leakage across unrelated images).

---

## Benchmark Results (NVIDIA L4 GPU)

Executed on an **NVIDIA L4 (24 GB)** (`PyTorch 2.14.1+cu130`, `Transformers 5.27.1`) after 2 CUDA warmup passes with `torch.cuda.synchronize()`. Raw verified JSONs: [`ft_ladder_summary.json`](assets/ft_ladder_summary.json), [`depth_pro_2_comparison.json`](assets/depth_pro_2_comparison.json), [`refcoco_100_summary.json`](assets/refcoco_100_summary.json), [`mujoco_3d_summary.json`](assets/mujoco_3d_summary.json).

### 1. 4-Tier Depth Pro 2 Fine-Tuning Ladder (`400` Train / `60` Val / Locked `40` Test `seed=42` + `30` OOD Camera)

Disjoint splits with zero leakage (`train: seed 1000`, `val: seed 2000`, locked `in-domain test: seed 42`, `OOD unseen-camera test: seed 3000` with unseen `fovy 42–62°` & height `1.50–3.35 m`). Val LR sweep (`3e-5`: `0.124 m`, `1e-4`: `0.099 m`, **`3e-4`: `0.096 m`**) selected `lr=3e-4` with `p=0.4` severity-1 corruption augmentation (`10` epochs, ~6.5 min on L4).

| Tier / Method | Trainable Params | Clean Raw 3D (m) | All-5 Corrupt Raw 3D (m) | Clean Scale-Aligned (m) | OOD Camera Raw 3D (m) | Clean AbsRel | Depth ms |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0. Oracle RGB-D (MuJoCo GT)** | — | **`0.019`** | **`0.075`** | **`0.019`** | **`0.013`** | `0.000` | `~0.1` |
| **1. Zero-Shot `DepthPro2-B` (known `fx`)** | 0 | `2.322` | `2.080` | `0.086` | `1.647` | `0.453` | `24.9` |
| **2. 1-Param Scalar Cal ($\alpha=1.954$)** | 1 | `0.854` | `1.488` | `0.086` | `2.237` *(worse)* | `0.170` | `26.5` |
| **3b. Fine-Tuned `DepthPro2-B` (Clean-Only)** | 4.16M (3.5%) | `0.141` | `0.292` | `0.074` | `0.499` | `0.028` | `25.7` |
| **3. Fine-Tuned `DepthPro2-B` (Decoder + Aug)** | **4.16M (3.5%)** | **`0.123`** (**18.9×**) | **`0.232`** (**9.0×**) | **`0.056`** | **`0.489`** (**3.4×**) | **`0.024`** | **`25.1`** |
| **4. Fine-Tuned `DepthPro2-S` (Edge Decoder)** | **1.05M (2.2%)** | **`0.191`** (**12.2×**) | **`0.251`** (**8.3×**) | **`0.067`** | **`0.732`** (**2.3×**) | **`0.039`** | **`23.0`** |

*OOD Generalization & Natural-Image Drift Check (12 RefCOCO photos):* Fine-tuning shifts natural-image global scale by `3.61×` (`raw_abs_rel = 3.47`), while scale-aligned relative geometry stays largely intact (`scale_aligned_abs_rel = 0.209`) because the ViT encoder stays frozen—supporting **hot-swappable ~16 MB domain decoder checkpoints** over one shared backbone.

### 2. Zero-Shot Monocular Depth Showdown (`40` Clean MuJoCo 3D Frames)

| Depth Estimator | Params | Focal Length (`fx`) | Raw Mono3D (m) | Scale-Aligned 3D (m) | Depth AbsRel | Stage Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Depth Anything V2 (Base)** | 97M | Implicit | `7.293` | `0.217` | `1.418` | `73.5` |
| **Depth Pro 2-B (est. focal)** | 97M | Est. (`467.6 px`, −5.0%) | `2.473` | **`0.086`** | `0.483` | `40.2` |
| **Depth Pro 2-B (known `fx`)** | 97M | Known (`492.1 px`) | **`2.322`** | **`0.086`** | **`0.453`** | **`25.6`** |
| **Depth Pro 2-S (known `fx`)** | 24M | Known (`492.1 px`) | `3.319` | `0.175` | `0.650` | **`22.6`** |

### 3. Natural-Image Counterfactual Benchmark — `lmms-lab/RefCOCO` (`N = 100` × 4 conditions = 400 pairs)

| Condition | Variant | Switch Acc (CSA) | Box IoU | Center Err (px) | Trigger % | Failure Modes |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `clean` | Raw / **+ Spatial Rerank** | 73.0% / **79.0%** (+6.0) | 0.811 / **0.837** | 77.1 / **69.1** | 11.0% | collapse `13 → 9`, low_iou `14 → 12` |
| `gaussian_blur_s2` | Raw / **+ Spatial Rerank** | 68.0% / **71.0%** (+3.0) | 0.756 / **0.768** | 86.1 / **81.2** | 8.0% | collapse `14 → 13`, low_iou `17 → 15` |
| `low_light_s2` | Raw / **+ Spatial Rerank** | 59.0% / **63.0%** (+4.0) | 0.698 / **0.719** | 89.6 / **83.0** | 15.0% | collapse `22 → 18`, low_iou `19 → 19` |
| `glare_dust_s2` | Raw / **+ Spatial Rerank** | 71.0% / **77.0%** (+6.0) | 0.790 / **0.817** | 75.5 / **72.4** | 11.0% | collapse `16 → 12`, low_iou `13 → 11` |
| **Overall (400 pairs)** | **Raw / + Spatial Rerank** | **67.8% / 72.5% (+4.8)** | **0.764 / 0.785** | **82.1 / 76.4** | **11.3%** | **collapse `16.3% → 13.0%` (`23 helped / 4 hurt`)** |

*Stratified RefCOCO:* **`explicit_spatial` (308 pairs)** jumps `67.9% → 74.0% (+6.2 pp)`; **`general_relational` (92 pairs)** stays `67.4% → 67.4%` (`0.0%` false triggers). Charts: [`refcoco_robustness_chart.png`](assets/refcoco_robustness_chart.png), [`mujoco_robustness_chart.png`](assets/mujoco_robustness_chart.png).

---

## Key Scientific Takeaways

1. **Mean Box IoU Hides Counterfactual Collapse:** Raw Grounding DINO hits `0.764` mean Box IoU on RefCOCO, yet **16.3% of pairs (65/400)** collapse onto the exact same object for opposite prompts (rising to **22%** under `low_light_s2`). Spatial reranking recovers **+6.2 pp** on explicit-spatial pairs with zero regressions on relational prompts.
2. **Why Decoder Fine-Tuning Beats 1-Parameter Calibration:** A single scalar multiplier ($\alpha=1.954$) helps clean frames (`2.32 → 0.85 m`) but **breaks under occlusion (`2.44 m`) and unseen cameras (`2.24 m`, worse than zero-shot)**. Fine-tuning only the 4.16M-param decoder (`3.5%`) cuts clean error **18.9× (`12.3 cm`, `2.4% AbsRel`)**, all-5-corruption error **9.0× (`23.2 cm`)**, and OOD unseen-camera error **3.4× (`48.9 cm`)**.
3. **Mild Corruption Augmentation & Hot-Swappable Decoders:** Adding `p=0.4` severity-1 quarry corruptions cuts severe (`sev 2`) blur error **−41%** (`0.354 → 0.208 m`) and low-light error **−33%** (`0.341 → 0.227 m`), while keeping the ViT encoder frozen lets one shared backbone hot-swap 16 MB domain decoders without losing open-world capability.

---

## Quickstart & Reproducible MLOps

```bash
# 1. Local CPU unit tests (29 tests) & fast mock ablation
python -m unittest discover -s tests -v
python scripts/run_benchmark.py --backend mock --ablation-compare --output-dir outputs/local_ablation

# 2. Dockerized benchmark + live MLflow Tracking UI (http://localhost:5000)
docker compose up --build

# 3. Generate disjoint MuJoCo 3D splits & fine-tune Depth Pro 2 decoder on GPU
pip install -r requirements-colab.txt mujoco "git+https://github.com/apple-aiml-research/ml-depth-pro-2.git"
MUJOCO_GL=egl python scripts/export_mujoco_quarry_manifest.py --output-dir data/mujoco_train --num-frames 400 --seed 1000 --light-jitter
MUJOCO_GL=egl python scripts/export_mujoco_quarry_manifest.py --output-dir data/mujoco_val --num-frames 60 --seed 2000 --light-jitter
MUJOCO_GL=egl python scripts/export_mujoco_quarry_manifest.py --output-dir data/mujoco_test_ood --num-frames 30 --seed 3000 --split-mode ood_camera

python scripts/train_depth_pro_2.py --variant depthpro2-b \
  --train-manifest data/mujoco_train/manifest.jsonl --val-manifest data/mujoco_val/manifest.jsonl \
  --lr 3e-4 --epochs 10 --batch-size 8 --corruption-prob 0.4 --tracker mlflow --output-dir outputs/ft_dp2b

# 4. Evaluate fine-tuned decoder checkpoint end-to-end on locked test set
python scripts/run_benchmark.py --backend grounding_dino --manifest data/mujoco_quarry/manifest.jsonl \
  --depth-backend depth_pro_2 --depth-pro-variant depthpro2-b --use-known-focal \
  --depth-checkpoint outputs/ft_dp2b/best_decoder.pt \
  --ablation-compare --depth-mode monocular_rgb --candidate-threshold 0.15 --box-threshold 0.15
```

---

## Repository Structure

```text
open_vocabulary_grounding/
├── docs/                 # Static dark-mode GitHub Pages visual demo (`index.html` + `assets/samples/`)
├── assets/               # Verified L4 GPU JSONs (`ft_ladder_summary.json`, etc.), overlays & charts
├── src/ovg/              # Core package: Grounding DINO, SAM 2.1, Depth Pro 2, fine-tuning, 3D bridge, tracking
├── scripts/              # `run_benchmark.py`, `train_depth_pro_2.py`, `export_mujoco_quarry_manifest.py`
├── app/gradio_app.py     # Interactive 2-tab Gradio demonstrator
├── notebooks/            # Ready-to-run Colab L4 GPU notebook (`project3_colab_gpu.ipynb`)
├── tests/                # 29 CPU unit & integration tests (CI verified)
├── Dockerfile            # Multi-target (`cpu` slim + `gpu` PyTorch 2.14 / CUDA 12.6)
├── docker-compose.yml    # MLflow UI + CPU/GPU benchmark runner stack
└── .github/workflows/    # GitHub Actions CI: Ruff lint, 29 unit tests, MLflow gate & Docker CPU build
```

---

## References & Acknowledgments

- **Apple Depth Pro 2 (`DepthPro2-B` / `DepthPro2-S`):** [Project Page](https://apple-aiml-research.github.io/ml-depth-pro-2/) · [GitHub](https://github.com/apple-aiml-research/ml-depth-pro-2) · [HF Weights](https://huggingface.co/apple/DepthPro2-B) *(also the visual layout inspiration for our interactive GitHub Pages demo)*
- **Grounding DINO (Base):** [Paper (arXiv:2303.05499)](https://arxiv.org/abs/2303.05499) · [GitHub](https://github.com/IDEA-Research/GroundingDINO) · [HF Model](https://huggingface.co/IDEA-Research/grounding-dino-base)
- **SAM 2.1 (Hiera-Small):** [Paper (arXiv:2408.00714)](https://arxiv.org/abs/2408.00714) · [GitHub](https://github.com/facebookresearch/sam2) · [HF Model](https://huggingface.co/facebook/sam2.1-hiera-small)
- **Depth Anything V2 (Metric-Outdoor Base):** [Paper (arXiv:2406.09414)](https://arxiv.org/abs/2406.09414) · [GitHub](https://github.com/DepthAnything/Depth-Anything-V2) · [HF Model](https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Outdoor-Base-hf)
- **RF-DETR *(optional baseline)*:** [GitHub](https://github.com/roboflow/rf-detr)
- **Datasets & 3D Simulator:** [RefCOCO (`lmms-lab/RefCOCO`)](https://huggingface.co/datasets/lmms-lab/RefCOCO) ([EMNLP 2014](https://aclanthology.org/D14-1086/)) · [MuJoCo](https://mujoco.org/) ([GitHub](https://github.com/google-deepmind/mujoco))
- **Loss Functions & Stack:** [SILog (Eigen et al.)](https://arxiv.org/abs/1406.2283) · [Depth Pro](https://arxiv.org/abs/2410.02073) · [Hugging Face Transformers](https://github.com/huggingface/transformers) · [MLflow](https://mlflow.org/) · [Weights & Biases](https://wandb.ai/) · [Gradio](https://www.gradio.app/)
