"""Export real 3D RGB-D counterfactual frames from a MuJoCo quarry scene into `manifest.jsonl`.

Connects Project 1 (MuJoCo `vla-quarry-benchmark` simulator) directly into Project 3's
3D Open-Vocabulary Grounding & Monocular Depth benchmark!

Supports two modes:
  1. Custom Project 1 MuJoCo XML (`--xml path/to/quarry_scene.xml`):
     Point to your existing MuJoCo scene XML, specify `--camera`, `--geom-a`, `--geom-b`,
     and export 30-50 randomized camera/object frames with exact RGB, metric `.npy` depth,
     segmentation masks, and camera intrinsics into `manifest.jsonl`.
  2. Built-in 3D Perspective Quarry MJCF (`--use-builtin-scene`, default when `--xml` omitted):
     Renders a true 3D MuJoCo quarry bench with 3D perspective camera, directional sun +
     shadows, uneven quarry ground plane, 3D grey rock pile & red ore mound + excavator
     bucket/cone distractors, and exact MuJoCo OpenGL metric depth maps.

Usage (on Colab L4 GPU or any machine with `mujoco` installed):
    MUJOCO_GL=egl python scripts/export_mujoco_quarry_manifest.py \\
        --output-dir data/mujoco_quarry --num-frames 40

    # Or with your Project 1 simulator XML:
    MUJOCO_GL=egl python scripts/export_mujoco_quarry_manifest.py \\
        --xml ../vla-quarry-benchmark/assets/quarry.xml \\
        --camera cab_cam --geom-a grey_rocks --geom-b red_ore \\
        --prompt-a "the grey rocks on the left" \\
        --prompt-b "the red ore on the right" \\
        --output-dir data/mujoco_quarry --num-frames 40
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import numpy as np
from PIL import Image


BUILTIN_QUARRY_MJCF = """
<mujoco model="quarry_3d_grounding">
  <option gravity="0 0 -9.81"/>
  <visual>
    <global offwidth="640" offheight="480"/>
    <headlight ambient="0.32 0.30 0.28" diffuse="0.65 0.62 0.58" specular="0.15 0.15 0.15"/>
    <rgba haze="0.82 0.85 0.88 1"/>
  </visual>
  <asset>
    <texture name="sky" type="skybox" builtin="gradient" rgb1="0.62 0.76 0.92" rgb2="0.86 0.88 0.90" width="256" height="256"/>
    <texture name="dirt_tex" type="2d" builtin="checker" rgb1="0.62 0.55 0.45" rgb2="0.56 0.49 0.40" width="256" height="256" mark="random" markrgb="0.48 0.42 0.34"/>
    <material name="dirt_mat" texture="dirt_tex" texrepeat="10 10" reflectance="0.05" roughness="0.9"/>
    <material name="grey_rock_mat" rgba="0.48 0.50 0.52 1" roughness="0.85"/>
    <material name="red_ore_mat" rgba="0.74 0.22 0.17 1" roughness="0.80"/>
    <material name="yellow_bucket_mat" rgba="0.88 0.72 0.14 1" roughness="0.45"/>
    <material name="orange_cone_mat" rgba="0.92 0.42 0.12 1" roughness="0.55"/>
    <material name="wall_mat" rgba="0.52 0.46 0.39 1" roughness="0.95"/>
  </asset>
  <worldbody>
    <light name="sun" pos="3 -4 8" dir="-0.3 0.4 -0.9" diffuse="0.95 0.92 0.86" castshadow="true"/>
    <geom name="ground" type="plane" size="25 25 0.1" material="dirt_mat"/>
    <geom name="quarry_wall_back" type="box" pos="0 7.5 1.8" size="12 0.6 1.8" material="wall_mat"/>
    <geom name="quarry_wall_left" type="box" pos="-7.5 3.0 1.4" size="0.6 6.0 1.4" material="wall_mat"/>
    <geom name="quarry_wall_right" type="box" pos="7.5 3.0 1.4" size="0.6 6.0 1.4" material="wall_mat"/>

    <!-- Excavator cab camera looking down across the quarry bench -->
    <camera name="cab_cam" pos="0.0 -3.2 2.35" xyaxes="1 0 0 0 0.42 0.91" fovy="52"/>

    <!-- Target A: Grey rock pile (repositioned per frame) -->
    <body name="target_a_body" pos="-1.35 1.4 0.0">
      <geom name="target_a_main" type="ellipsoid" pos="0 0 0.28" size="0.58 0.46 0.32" material="grey_rock_mat"/>
      <geom name="target_a_sub1" type="sphere" pos="0.28 -0.18 0.20" size="0.24" material="grey_rock_mat"/>
      <geom name="target_a_sub2" type="sphere" pos="-0.30 0.16 0.22" size="0.25" material="grey_rock_mat"/>
    </body>

    <!-- Target B: Red ore pile (repositioned per frame) -->
    <body name="target_b_body" pos="1.35 1.6 0.0">
      <geom name="target_b_main" type="ellipsoid" pos="0 0 0.30" size="0.56 0.48 0.34" material="red_ore_mat"/>
      <geom name="target_b_sub1" type="sphere" pos="-0.26 -0.16 0.22" size="0.24" material="red_ore_mat"/>
      <geom name="target_b_sub2" type="sphere" pos="0.28 0.14 0.20" size="0.22" material="red_ore_mat"/>
    </body>

    <!-- Background distractors for realistic 3D depth cues -->
    <body name="distractor_cone" pos="0.0 3.8 0.0">
      <geom name="cone_base" type="box" pos="0 0 0.04" size="0.22 0.22 0.04" material="orange_cone_mat"/>
      <geom name="cone_body" type="cylinder" pos="0 0 0.32" size="0.14 0.28" material="orange_cone_mat"/>
    </body>
    <body name="distractor_bucket" pos="-0.4 4.8 0.0">
      <geom name="bucket_box" type="box" pos="0 0 0.35" size="0.55 0.36 0.35" material="yellow_bucket_mat"/>
    </body>
  </worldbody>
</mujoco>
"""


def compute_hfov_from_fovy(fovy_deg: float, width: int, height: int) -> float:
    """Convert MuJoCo vertical FoV (degrees) to horizontal FoV (degrees)."""
    fovy_rad = math.radians(fovy_deg)
    hfov_rad = 2.0 * math.atan(math.tan(fovy_rad / 2.0) * (width / float(height)))
    return math.degrees(hfov_rad)


def mask_to_bbox(mask: np.ndarray) -> list[float] | None:
    ys, xs = np.nonzero(mask)
    if xs.size < 25:
        return None
    return [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)]


def export_mujoco_dataset(
    output_dir: Path,
    num_frames: int = 40,
    width: int = 640,
    height: int = 480,
    xml_path: Path | None = None,
    camera_name: str = "cab_cam",
    geom_prefix_a: str = "target_a",
    geom_prefix_b: str = "target_b",
    prompt_a: str = "the grey rocks on the left",
    prompt_b: str = "the red ore on the right",
    seed: int = 42,
    split_mode: str = "in_domain",
    light_jitter: bool = False,
) -> Path:
    """Render 3D RGB + metric depth + exact segmentation masks from MuJoCo into manifest.jsonl.

    Args:
        split_mode:
            - "in_domain": Exact locked benchmark camera distribution (fovy=52 deg,
              cam_z in [2.0, 2.7]m). Preserves exact bit-for-bit reproducibility for seed=42.
            - "ood_camera": Out-of-distribution camera geometry with unseen vertical FoV
              (42-62 deg -> hfov ~54-77 deg), unseen camera elevation (1.55-3.25m), wider
              lateral/range shifts, and varied lighting to test true 3D generalization.
    """
    # Default to EGL headless rendering on Linux/Colab if unset
    if os.name != "nt" and "MUJOCO_GL" not in os.environ:
        os.environ["MUJOCO_GL"] = "egl"

    try:
        import mujoco  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "MuJoCo exporter requires `mujoco`. Install via: `pip install mujoco`"
        ) from exc

    output_dir.mkdir(parents=True, exist_ok=True)
    rgb_dir = output_dir / "rgb"
    depth_dir = output_dir / "depth"
    mask_dir = output_dir / "masks"
    for d in (rgb_dir, depth_dir, mask_dir):
        d.mkdir(parents=True, exist_ok=True)

    if xml_path is not None:
        model = mujoco.MjModel.from_xml_path(str(xml_path))
    else:
        model = mujoco.MjModel.from_xml_string(BUILTIN_QUARRY_MJCF)
    data = mujoco.MjData(model)

    cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, camera_name)
    if cam_id < 0:
        raise ValueError(f"Camera '{camera_name}' not found in MuJoCo model.")
    fovy_deg = float(model.cam_fovy[cam_id])
    hfov_deg = compute_hfov_from_fovy(fovy_deg, width, height)

    # Identify geom IDs belonging to Target A and Target B
    geoms_a = {
        gid
        for gid in range(model.ngeom)
        if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or "").startswith(geom_prefix_a)
    }
    geoms_b = {
        gid
        for gid in range(model.ngeom)
        if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or "").startswith(geom_prefix_b)
    }
    if not geoms_a or not geoms_b:
        raise ValueError(
            f"Could not find geoms matching prefixes '{geom_prefix_a}' ({len(geoms_a)}) "
            f"and '{geom_prefix_b}' ({len(geoms_b)})."
        )

    body_a_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "target_a_body")
    body_b_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "target_b_body")
    cone_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "distractor_cone")
    mat_a_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_MATERIAL, "grey_rock_mat")
    mat_b_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_MATERIAL, "red_ore_mat")
    sun_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_LIGHT, "sun")

    rgb_renderer = mujoco.Renderer(model, height=height, width=width)
    depth_renderer = mujoco.Renderer(model, height=height, width=width)
    depth_renderer.enable_depth_rendering()
    seg_renderer = mujoco.Renderer(model, height=height, width=width)
    seg_renderer.enable_segmentation_rendering()

    rng = np.random.default_rng(seed)
    manifest_path = output_dir / "manifest.jsonl"
    exported = 0

    with manifest_path.open("w", encoding="utf-8") as mf:
        for idx in range(num_frames):
            # Randomize object positions, camera yaw/pitch jitter, and alternate semantic vs hard same-color pairs
            is_hard_spatial = (xml_path is None) and (idx % 3 == 2)

            if body_a_id >= 0 and body_b_id >= 0:
                ax = float(rng.uniform(-1.95, -0.75))
                ay = float(rng.uniform(0.6, 2.8))
                bx = float(rng.uniform(0.75, 1.95))
                by = float(rng.uniform(0.6, 2.8))
                model.body_pos[body_a_id] = [ax, ay, 0.0]
                model.body_pos[body_b_id] = [bx, by, 0.0]

            if cone_body_id >= 0:
                model.body_pos[cone_body_id] = [
                    float(rng.uniform(-1.6, 1.6)),
                    float(rng.uniform(3.2, 5.2)),
                    0.0,
                ]

            if xml_path is None and mat_a_id >= 0 and mat_b_id >= 0:
                if is_hard_spatial:
                    # Identical red ore piles on left vs right (hard spatial counterfactual!)
                    model.mat_rgba[mat_a_id] = [0.74, 0.22, 0.17, 1.0]
                    model.mat_rgba[mat_b_id] = [0.74, 0.22, 0.17, 1.0]
                    pa, pb = "the red ore on the left", "the red ore on the right"
                    domain = "mujoco_quarry_spatial_hard"
                else:
                    model.mat_rgba[mat_a_id] = [0.48, 0.50, 0.52, 1.0]
                    model.mat_rgba[mat_b_id] = [0.74, 0.22, 0.17, 1.0]
                    pa, pb = prompt_a, prompt_b
                    domain = "mujoco_quarry_semantic"
            else:
                pa, pb = prompt_a, prompt_b
                domain = "mujoco_quarry_custom"

            # Camera & lighting randomization
            frame_hfov_deg = hfov_deg
            if xml_path is None:
                if split_mode == "ood_camera":
                    # Sample unseen camera elevation (either lower or higher than [2.0, 2.7]m)
                    cam_z = (
                        float(rng.uniform(1.50, 1.90))
                        if idx % 2 == 0
                        else float(rng.uniform(2.85, 3.35))
                    )
                    # Sample unseen fovy (outside 52 deg -> hfov ~55 deg or ~76 deg)
                    frame_fovy = (
                        float(rng.uniform(42.0, 46.0))
                        if (idx // 2) % 2 == 0
                        else float(rng.uniform(58.0, 62.0))
                    )
                    model.cam_fovy[cam_id] = frame_fovy
                    frame_hfov_deg = compute_hfov_from_fovy(frame_fovy, width, height)
                    model.cam_pos[cam_id] = [
                        float(rng.uniform(-0.70, 0.70)),
                        float(rng.uniform(-4.0, -2.55)),
                        cam_z,
                    ]
                    domain = "mujoco_quarry_ood_camera"
                else:
                    model.cam_pos[cam_id] = [
                        float(rng.uniform(-0.35, 0.35)),
                        float(rng.uniform(-3.6, -2.8)),
                        float(rng.uniform(2.0, 2.7)),
                    ]

                if (light_jitter or split_mode == "ood_camera") and sun_id >= 0:
                    model.light_pos[sun_id] = [
                        float(rng.uniform(-5.0, 5.0)),
                        float(rng.uniform(-5.5, -1.5)),
                        float(rng.uniform(5.5, 10.0)),
                    ]
                    shade = float(rng.uniform(0.75, 1.05))
                    model.light_diffuse[sun_id] = [0.95 * shade, 0.92 * shade, 0.86 * shade]

            mujoco.mj_forward(model, data)

            rgb_renderer.update_scene(data, camera=camera_name)
            rgb = rgb_renderer.render()

            depth_renderer.update_scene(data, camera=camera_name)
            depth_m = depth_renderer.render().astype(np.float32)

            seg_renderer.update_scene(data, camera=camera_name)
            seg = seg_renderer.render()
            # seg[..., 0] is object id, seg[..., 1] is mjtObj type (mjOBJ_GEOM == 5)
            is_geom = seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM)
            mask_a = is_geom & np.isin(seg[..., 0], list(geoms_a))
            mask_b = is_geom & np.isin(seg[..., 0], list(geoms_b))

            box_a = mask_to_bbox(mask_a)
            box_b = mask_to_bbox(mask_b)
            if box_a is None or box_b is None:
                continue

            stem = f"frame_{exported:03d}"
            rgb_rel = f"rgb/{stem}.png"
            depth_rel = f"depth/{stem}.npy"
            mask_a_rel = f"masks/{stem}_a.png"
            mask_b_rel = f"masks/{stem}_b.png"

            Image.fromarray(rgb).save(output_dir / rgb_rel)
            np.save(output_dir / depth_rel, depth_m)
            Image.fromarray((mask_a.astype(np.uint8)) * 255).save(output_dir / mask_a_rel)
            Image.fromarray((mask_b.astype(np.uint8)) * 255).save(output_dir / mask_b_rel)

            record = {
                "sample_id": f"mujoco_{stem}",
                "image_path": rgb_rel,
                "depth_path": depth_rel,
                "hfov_deg": round(frame_hfov_deg, 3),
                "domain": domain,
                "prompt_a": pa,
                "box_a": box_a,
                "mask_a_path": mask_a_rel,
                "prompt_b": pb,
                "box_b": box_b,
                "mask_b_path": mask_b_rel,
            }
            mf.write(json.dumps(record) + "\n")
            exported += 1

    rgb_renderer.close()
    depth_renderer.close()
    seg_renderer.close()
    print(f"Exported {exported} MuJoCo 3D RGB-D counterfactual pairs to {manifest_path}")
    return manifest_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export MuJoCo 3D quarry RGB-D frames + masks into manifest.jsonl."
    )
    parser.add_argument("--xml", type=str, default=None, help="Optional custom MuJoCo XML scene.")
    parser.add_argument("--camera", type=str, default="cab_cam")
    parser.add_argument("--geom-a", type=str, default="target_a")
    parser.add_argument("--geom-b", type=str, default="target_b")
    parser.add_argument("--prompt-a", type=str, default="the grey rocks on the left")
    parser.add_argument("--prompt-b", type=str, default="the red ore on the right")
    parser.add_argument("--num-frames", type=int, default=40)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--split-mode",
        choices=["in_domain", "ood_camera"],
        default="in_domain",
        help="Use 'ood_camera' for unseen camera height + unseen fovy generalization test split.",
    )
    parser.add_argument(
        "--light-jitter",
        action="store_true",
        help="Randomize directional sun position/intensity (for train/val splits).",
    )
    parser.add_argument("--output-dir", type=str, default="data/mujoco_quarry")
    args = parser.parse_args()

    export_mujoco_dataset(
        output_dir=Path(args.output_dir),
        num_frames=args.num_frames,
        width=args.width,
        height=args.height,
        xml_path=Path(args.xml) if args.xml else None,
        camera_name=args.camera,
        geom_prefix_a=args.geom_a,
        geom_prefix_b=args.geom_b,
        prompt_a=args.prompt_a,
        prompt_b=args.prompt_b,
        seed=args.seed,
        split_mode=args.split_mode,
        light_jitter=args.light_jitter,
    )


if __name__ == "__main__":
    main()
