from __future__ import annotations

from pathlib import Path
import unittest

import numpy as np
import torch

from fvmap.config import CameraIntrinsics, PipelineConfig
from fvmap.features.sam_clip import erode_boolean_masks, prepare_sam_masks_for_pooling
from fvmap.geometry import depth_edge_keep_mask
from fvmap.pipeline import MappingPipeline


def _intrinsics() -> CameraIntrinsics:
    return CameraIntrinsics(
        width=6,
        height=5,
        fx=1.0,
        fy=1.0,
        cx=0.0,
        cy=0.0,
        depth_scale=1000.0,
        depth_trunc=10.0,
    )


def _depth_with_jump() -> np.ndarray:
    depth = np.full((5, 6), 1000, dtype=np.uint16)
    depth[:, 3:] = 2000
    return depth


class BoundaryFilterTest(unittest.TestCase):
    def test_depth_edge_keep_mask_rejects_both_sides_of_depth_jump(self) -> None:
        keep = depth_edge_keep_mask(
            _depth_with_jump(),
            _intrinsics(),
            depth_min=0.1,
            abs_threshold_m=0.25,
            rel_threshold=0.0,
            dilation_px=0,
        )

        self.assertTrue(bool(keep[2, 0]))
        self.assertTrue(bool(keep[2, 1]))
        self.assertFalse(bool(keep[2, 2]))
        self.assertFalse(bool(keep[2, 3]))
        self.assertTrue(bool(keep[2, 4]))
        self.assertTrue(bool(keep[2, 5]))

    def test_depth_edge_keep_mask_can_dilate_rejected_band(self) -> None:
        keep = depth_edge_keep_mask(
            _depth_with_jump(),
            _intrinsics(),
            depth_min=0.1,
            abs_threshold_m=0.25,
            rel_threshold=0.0,
            dilation_px=1,
        )

        self.assertTrue(bool(keep[2, 0]))
        self.assertFalse(bool(keep[2, 1]))
        self.assertFalse(bool(keep[2, 2]))
        self.assertFalse(bool(keep[2, 3]))
        self.assertFalse(bool(keep[2, 4]))
        self.assertTrue(bool(keep[2, 5]))

    def test_pipeline_depth_edge_filter_removes_backprojected_boundary_points(self) -> None:
        pipeline = MappingPipeline.__new__(MappingPipeline)
        intrinsics = _intrinsics()
        pipeline.dataset = type("_Dataset", (), {"intrinsics": intrinsics})()
        pipeline.config = PipelineConfig(
            dataset_root=Path(__file__),
            intrinsics=intrinsics,
            point_stride=1,
            depth_min=0.1,
            depth_edge_filter=True,
            depth_edge_abs_threshold_m=0.25,
            depth_edge_rel_threshold=0.0,
            depth_edge_dilate_px=0,
        )

        points_cam, pixels_xy, depths_m = pipeline._backproject_depth(_depth_with_jump())

        self.assertEqual(points_cam.shape[0], 20)
        self.assertEqual(pixels_xy.shape[0], 20)
        self.assertEqual(depths_m.shape[0], 20)
        self.assertNotIn(2.0, set(pixels_xy[:, 0].tolist()))
        self.assertNotIn(3.0, set(pixels_xy[:, 0].tolist()))
        self.assertEqual(pipeline.last_depth_edge_filter_info["depth_edge_filter_input_points"], 30)
        self.assertEqual(pipeline.last_depth_edge_filter_info["depth_edge_filter_rejected_points"], 10)

    def test_sam_mask_erosion_uses_false_outside_image_border(self) -> None:
        masks = torch.ones((1, 5, 5), dtype=torch.bool)

        eroded = erode_boolean_masks(masks, erosion_px=1)

        expected = torch.zeros((1, 5, 5), dtype=torch.bool)
        expected[:, 1:4, 1:4] = True
        self.assertTrue(torch.equal(eroded, expected))

    def test_prepare_sam_masks_drops_masks_that_disappear_after_erosion(self) -> None:
        masks = torch.zeros((2, 5, 5), dtype=torch.bool)
        masks[0, 2, 2] = True
        masks[1, 1:4, 1:4] = True
        debug_info: dict[str, object] = {}

        prepared = prepare_sam_masks_for_pooling(masks, erosion_px=1, debug_info=debug_info)

        self.assertIsNotNone(prepared)
        assert prepared is not None
        self.assertEqual(tuple(prepared.shape), (1, 5, 5))
        self.assertTrue(bool(prepared[0, 2, 2]))
        self.assertEqual(debug_info["sam_mask_count_raw"], 2)
        self.assertEqual(debug_info["sam_mask_count_after_erosion"], 1)
        self.assertEqual(debug_info["sam_mask_dropped_by_erosion"], 1)


if __name__ == "__main__":
    unittest.main()
