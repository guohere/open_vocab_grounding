"""Fine-tune Apple Depth Pro 2 (decoder-only) on MuJoCo 3D quarry RGB-D manifests.

Key design choices:
  1. Freeze ViT `encoder` and `fov` (`requires_grad=False`, `.eval()`); train only
     `decoder` + `head` so zero-shot visual features stay intact on small datasets.
  2. Encode each training image independently as `(1, 3, H, W)` and accumulate gradients
     across `effective_batch_size` frames — preventing `MultiViewEncoder` from running
     cross-frame attention between unrelated training scenes!
  3. Composite loss: Canonical inverse-depth trimmed L1 + SILog (gamma=0.5) + 3-scale
     finite-difference inverse-depth gradient loss, strictly masked to finite GT pixels
     in [0.5, 25.0] meters.
  4. Best checkpoint selected strictly by Validation `Raw Mono3D (m)` on disjoint val split.

Example (Colab L4 GPU):
    python scripts/train_depth_pro_2.py \
      --variant depthpro2-b \
      --train-manifest data/mujoco_train/manifest.jsonl \
      --val-manifest data/mujoco_val/manifest.jsonl \
      --lr 1e-4 --epochs 12 --batch-size 8 --corruption-prob 0.4 \
      --output-dir outputs/ft_dp2_b
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from ovg.datasets import load_jsonl_counterfactual_dataset
from ovg.depth import DEPTH_PRO_2_VARIANTS, DepthPro2Estimator
from ovg.depth_finetune import (
    MetricDepthCompositeLoss,
    QuarryDepthDataset,
    evaluate_depth_on_samples,
    freeze_backbone_for_decoder_finetune,
    save_decoder_checkpoint,
)
from ovg.tracking import ExperimentTracker


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Decoder-only metric depth fine-tuning for Apple Depth Pro 2."
    )
    parser.add_argument(
        "--variant",
        choices=list(DEPTH_PRO_2_VARIANTS.keys()),
        default="depthpro2-b",
    )
    parser.add_argument("--train-manifest", type=str, required=True)
    parser.add_argument("--val-manifest", type=str, required=True)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--warmup-epochs", type=float, default=1.0)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--lambda-silog", type=float, default=0.5)
    parser.add_argument("--lambda-grad", type=float, default=0.5)
    parser.add_argument("--trim-fraction", type=float, default=0.15)
    parser.add_argument(
        "--corruption-prob",
        type=float,
        default=0.4,
        help="Probability of applying mild (sev=1) quarry corruption during training.",
    )
    parser.add_argument("--no-augment", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=str, default="outputs/ft_depth_pro_2")
    parser.add_argument(
        "--tracker",
        choices=["none", "mlflow", "wandb"],
        default="none",
    )
    parser.add_argument("--experiment-name", type=str, default="depth-pro-2-finetune")
    parser.add_argument("--run-name", type=str, default=None)
    return parser


def _lr_multiplier(step: int, total_steps: int, warmup_steps: int) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        return float(step + 1) / float(warmup_steps)
    progress = float(step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
    progress = min(1.0, max(0.0, progress))
    return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress))


def train(args: argparse.Namespace) -> dict:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_ds = QuarryDepthDataset(
        args.train_manifest,
        augment=not args.no_augment,
        corruption_prob=0.0 if args.no_augment else args.corruption_prob,
        seed=args.seed,
    )
    val_samples = load_jsonl_counterfactual_dataset(args.val_manifest)
    print(f"Loaded {len(train_ds)} train frames and {len(val_samples)} val frames.")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    # Keep weights in float32 for stable AdamW updates; run forward under bfloat16 autocast on CUDA!
    estimator = DepthPro2Estimator(
        model_variant=args.variant,
        use_known_focal=True,
        device=device,
        precision=torch.float32,
    )
    model = estimator.model
    trainable_n, total_n = freeze_backbone_for_decoder_finetune(model)
    print(
        f"Loaded {args.variant} on {device}: "
        f"trainable={trainable_n / 1e6:.2f}M / total={total_n / 1e6:.2f}M "
        f"({100.0 * trainable_n / max(total_n, 1):.1f}%)"
    )

    criterion = MetricDepthCompositeLoss(
        lambda_silog=args.lambda_silog,
        lambda_grad=args.lambda_grad,
        trim_fraction=args.trim_fraction,
    )
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params, lr=args.lr, weight_decay=args.weight_decay
    )

    steps_per_epoch = max(1, math.ceil(len(train_ds) / args.batch_size))
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = max(1, int(round(steps_per_epoch * args.warmup_epochs)))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda s: _lr_multiplier(s, total_steps, warmup_steps),
    )

    use_bf16 = device == "cuda"
    rng = np.random.default_rng(args.seed)

    # Epoch 0 zero-shot baseline on Val
    model.eval()
    val0 = evaluate_depth_on_samples(estimator, val_samples, corruption="clean", severity=0)
    print(
        f"Epoch 00 (Zero-Shot) | Val Raw3D={val0['raw_mono3d_m']:.4f}m | "
        f"Val Aligned3D={val0['aligned_mono3d_m']:.4f}m | Val AbsRel={val0['abs_rel']:.4f}"
    )

    best_val_3d = val0["raw_mono3d_m"]
    best_epoch = 0
    best_ckpt = out_dir / "best_decoder.pt"
    history: list[dict] = [{"epoch": 0, "val": val0}]

    run_name = args.run_name or f"{args.variant}-lr{args.lr:g}-corr{args.corruption_prob:g}"
    t_start = time.perf_counter()

    with ExperimentTracker(
        tracker=args.tracker,
        experiment_name=args.experiment_name,
        run_name=run_name,
        tags={"variant": args.variant},
    ) as tracker:
        tracker.log_params(
            {
                "variant": args.variant,
                "lr": args.lr,
                "weight_decay": args.weight_decay,
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "corruption_prob": args.corruption_prob,
                "augment": not args.no_augment,
                "lambda_silog": args.lambda_silog,
                "lambda_grad": args.lambda_grad,
                "trainable_params": trainable_n,
                "total_params": total_n,
                "train_frames": len(train_ds),
                "val_frames": len(val_samples),
            }
        )

        for epoch in range(1, args.epochs + 1):
            t_ep = time.perf_counter()
            # Keep encoder & fov in eval mode, decoder & head in train mode
            model.eval()
            if hasattr(model, "decoder"):
                model.decoder.train()
            if hasattr(model, "head"):
                model.head.train()

            indices = rng.permutation(len(train_ds))
            loss_sums = {"total": 0.0, "inv_l1": 0.0, "silog": 0.0, "grad": 0.0}
            count = 0

            optimizer.zero_grad(set_to_none=True)
            accum_in_batch = 0

            for step_i, ds_idx in enumerate(indices):
                item = train_ds[int(ds_idx)]
                rgb = item["image"]
                gt_depth = torch.from_numpy(item["depth"]).to(device=device, dtype=torch.float32)
                intr = item["intrinsics"]

                x = estimator._prepare_tensor(rgb)
                if x.ndim == 3:
                    x = x.unsqueeze(0)  # (1, 3, H, W) — single frame avoids cross-frame attention

                # Determine how many items are in this accumulation micro-group
                remaining = len(indices) - step_i
                group_denom = min(args.batch_size, remaining + accum_in_batch)

                with torch.amp.autocast(
                    device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16
                ):
                    pred_inv = model.predict_inverse_depth(x)[0]  # (H, W)
                    loss, comps = criterion(
                        pred_inv, gt_depth, fx=intr.fx, width=rgb.width
                    )

                (loss / float(group_denom)).backward()
                for k in loss_sums:
                    loss_sums[k] += comps[k]
                count += 1
                accum_in_batch += 1

                is_last = step_i == len(indices) - 1
                if accum_in_batch >= args.batch_size or is_last:
                    if args.grad_clip > 0:
                        torch.nn.utils.clip_grad_norm_(trainable_params, args.grad_clip)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    scheduler.step()
                    accum_in_batch = 0

            avg_losses = {k: round(v / max(count, 1), 5) for k, v in loss_sums.items()}

            model.eval()
            val_m = evaluate_depth_on_samples(
                estimator, val_samples, corruption="clean", severity=0
            )
            val_blur = evaluate_depth_on_samples(
                estimator, val_samples[:20], corruption="gaussian_blur", severity=2
            )
            ep_sec = time.perf_counter() - t_ep
            cur_lr = optimizer.param_groups[0]["lr"]

            improved = val_m["raw_mono3d_m"] < best_val_3d
            if improved:
                best_val_3d = val_m["raw_mono3d_m"]
                best_epoch = epoch
                save_decoder_checkpoint(
                    model,
                    best_ckpt,
                    metadata={
                        "variant": args.variant,
                        "epoch": epoch,
                        "lr": args.lr,
                        "corruption_prob": args.corruption_prob,
                        "val_clean": val_m,
                        "val_blur": val_blur,
                        "trainable_params": trainable_n,
                    },
                )

            ep_record = {
                "epoch": epoch,
                "lr": round(cur_lr, 7),
                "train_loss": avg_losses,
                "val": val_m,
                "val_blur": val_blur,
                "epoch_sec": round(ep_sec, 1),
                "is_best": improved,
            }
            history.append(ep_record)
            tracker.log_metrics(
                {
                    "train/loss_total": avg_losses["total"],
                    "train/loss_inv_l1": avg_losses["inv_l1"],
                    "train/loss_silog": avg_losses["silog"],
                    "train/loss_grad": avg_losses["grad"],
                    "val/raw_mono3d_m": val_m["raw_mono3d_m"],
                    "val/aligned_mono3d_m": val_m["aligned_mono3d_m"],
                    "val/abs_rel": val_m["abs_rel"],
                    "val_blur/raw_mono3d_m": val_blur["raw_mono3d_m"],
                }
            )
            star = " *" if improved else ""
            print(
                f"Epoch {epoch:02d}/{args.epochs} ({ep_sec:4.1f}s) | "
                f"Loss={avg_losses['total']:.4f} (inv={avg_losses['inv_l1']:.4f}, "
                f"silog={avg_losses['silog']:.4f}, grad={avg_losses['grad']:.4f}) | "
                f"Val Raw3D={val_m['raw_mono3d_m']:.4f}m | Aln={val_m['aligned_mono3d_m']:.4f}m | "
                f"AbsRel={val_m['abs_rel']:.4f} | Blur3D={val_blur['raw_mono3d_m']:.4f}m{star}"
            )

    summary = {
        "variant": args.variant,
        "lr": args.lr,
        "epochs": args.epochs,
        "corruption_prob": args.corruption_prob,
        "trainable_params": trainable_n,
        "total_params": total_n,
        "zero_shot_val": val0,
        "best_epoch": best_epoch,
        "best_val_raw_mono3d_m": best_val_3d,
        "best_checkpoint": str(best_ckpt),
        "total_train_sec": round(time.perf_counter() - t_start, 1),
        "history": history,
    }
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"\nFinished in {summary['total_train_sec']}s | Best Epoch={best_epoch} | "
        f"Best Val Raw3D={best_val_3d:.4f}m -> {best_ckpt}"
    )
    return summary


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    train(args)


if __name__ == "__main__":
    main()
