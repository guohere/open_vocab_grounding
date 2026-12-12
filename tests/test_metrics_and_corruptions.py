"""Unit tests for IoU metrics, counterfactual taxonomy, corruptions, and spatial reranker."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ovg.corruptions import AVAILABLE_CORRUPTIONS, apply_corruption
from ovg.detectors import (
    apply_spatial_reranking,
    format_grounding_dino_prompt,
    has_explicit_spatial_cue,
    parse_spatial_cues,
)
from ovg.metrics import (
    box_iou,
    classify_counterfactual_outcome,
    depth_abs_rel,
    mask_iou,
    scale_align_depth_map,
)
from ovg.types import BoundingBox, Detection


class TestMetricsAndCorruptions(unittest.TestCase):
    def test_box_and_mask_iou(self) -> None:
        b1 = BoundingBox(0, 0, 10, 10)
        b2 = BoundingBox(5, 0, 15, 10)
        b3 = BoundingBox(20, 20, 30, 30)
        self.assertAlmostEqual(box_iou(b1, b1), 1.0)
        self.assertAlmostEqual(box_iou(b1, b3), 0.0)
        # Intersection = 50, Union = 100 + 100 - 50 = 150 -> 1/3
        self.assertAlmostEqual(box_iou(b1, b2), 1.0 / 3.0, places=5)

        m1 = np.zeros((20, 20), dtype=bool)
        m2 = np.zeros((20, 20), dtype=bool)
        m1[0:10, 0:10] = True
        m2[0:10, 5:15] = True
        self.assertAlmostEqual(mask_iou(m1, m2), 1.0 / 3.0, places=5)

    def test_counterfactual_failure_taxonomy(self) -> None:
        self.assertEqual(
            classify_counterfactual_outcome(0.85, 0.0, 0.0, 0.80, True, True),
            (True, "correct_switch"),
        )
        self.assertEqual(
            classify_counterfactual_outcome(0.80, 0.0, 0.78, 0.0, True, True),
            (False, "collapse_to_a"),
        )
        self.assertEqual(
            classify_counterfactual_outcome(0.0, 0.75, 0.0, 0.82, True, True),
            (False, "collapse_to_b"),
        )
        self.assertEqual(
            classify_counterfactual_outcome(0.0, 0.80, 0.75, 0.0, True, True),
            (False, "swapped_targets"),
        )
        self.assertEqual(
            classify_counterfactual_outcome(0.80, 0.0, 0.0, 0.0, True, False),
            (False, "missed_detection"),
        )
        self.assertEqual(
            classify_counterfactual_outcome(0.35, 0.0, 0.0, 0.30, True, True, iou_threshold=0.5),
            (False, "low_iou"),
        )

    def test_prompt_formatting_and_spatial_reranking(self) -> None:
        self.assertEqual(format_grounding_dino_prompt("  The RED Ore  "), "the red ore.")
        self.assertEqual(format_grounding_dino_prompt("grey rocks."), "grey rocks.")

        # Two detections with identical raw scores: left box vs right box
        det_left = Detection(box=BoundingBox(20, 80, 120, 180), score=0.80, label="ore", raw_score=0.80)
        det_right = Detection(box=BoundingBox(480, 80, 580, 180), score=0.80, label="ore", raw_score=0.80)

        res_left = apply_spatial_reranking([det_right, det_left], "the ore on the left", 640, 420)
        self.assertEqual(res_left[0].box, det_left.box)

        res_right = apply_spatial_reranking([det_left, det_right], "the ore on the right", 640, 420)
        self.assertEqual(res_right[0].box, det_right.box)

        # Verify word-boundary spatial cue parsing catches leading/informal RefCOCO phrases
        self.assertEqual(parse_spatial_cues("left sandwich")["horizontal"], "left")
        self.assertEqual(parse_spatial_cues("lady on right")["horizontal"], "right")
        self.assertEqual(parse_spatial_cues("bottom box left dude")["vertical"], "bottom")
        self.assertEqual(parse_spatial_cues("cat under sink")["vertical"], "bottom")
        self.assertTrue(has_explicit_spatial_cue("left sandwich"))
        self.assertFalse(has_explicit_spatial_cue("man in black coat"))

    def test_depth_abs_rel_and_scale_alignment(self) -> None:
        gt = np.full((40, 40), 4.0, dtype=np.float32)
        pred_2x = np.full((40, 40), 8.0, dtype=np.float32)
        mask = np.zeros((40, 40), dtype=bool)
        mask[10:30, 10:30] = True

        self.assertAlmostEqual(depth_abs_rel(pred_2x, gt, mask=mask), 1.0, places=5)
        aligned = scale_align_depth_map(pred_2x, gt)
        self.assertAlmostEqual(depth_abs_rel(aligned, gt, mask=mask), 0.0, places=5)

    def test_refcoco_image_id_normalization(self) -> None:
        from ovg.datasets import _extract_refcoco_image_id

        self.assertEqual(
            _extract_refcoco_image_id({"file_name": "COCO_train2014_000000580957_4.jpg"}),
            "COCO_train2014_000000580957",
        )
        self.assertEqual(
            _extract_refcoco_image_id({"file_name": "COCO_train2014_000000580957_12.jpg"}),
            "COCO_train2014_000000580957",
        )
        self.assertEqual(
            _extract_refcoco_image_id({"image_id": 580957}),
            "580957",
        )

    def test_all_corruptions_reproducible_and_valid(self) -> None:
        rng = np.random.default_rng(0)
        img = Image.fromarray(rng.integers(40, 220, size=(120, 160, 3), dtype=np.uint8))

        for name in AVAILABLE_CORRUPTIONS:
            sev = 0 if name == "clean" else 2
            out1 = apply_corruption(img, name, severity=sev, seed=123)
            out2 = apply_corruption(img, name, severity=sev, seed=123)
            self.assertEqual(out1.size, img.size)
            self.assertEqual(out1.mode, "RGB")
            np.testing.assert_array_equal(np.asarray(out1), np.asarray(out2))
            if name != "clean":
                self.assertFalse(np.array_equal(np.asarray(out1), np.asarray(img)))


if __name__ == "__main__":
    unittest.main()
