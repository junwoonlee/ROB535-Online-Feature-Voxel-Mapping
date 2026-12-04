from __future__ import annotations

import unittest

import numpy as np

from fvmap.visualization.rerun_logger import RerunLogger


class _FakeRerun:
    def __init__(self) -> None:
        self.logged: list[tuple[str, dict[str, object]]] = []

    @staticmethod
    def Points3D(points, colors=None, radii=None):
        return {
            "kind": "Points3D",
            "points": np.asarray(points),
            "colors": None if colors is None else np.asarray(colors),
            "radii": radii,
        }

    @staticmethod
    def Boxes3D(centers=None, sizes=None, colors=None, radii=None):
        return {
            "kind": "Boxes3D",
            "centers": None if centers is None else np.asarray(centers),
            "sizes": None if sizes is None else np.asarray(sizes),
            "colors": None if colors is None else np.asarray(colors),
            "radii": radii,
        }

    def log(self, path, payload) -> None:
        self.logged.append((str(path), payload))


class RerunLoggerDepthOverlayTest(unittest.TestCase):
    def test_depth_overlay_returns_original_when_depth_is_empty(self) -> None:
        rgb = np.full((6, 8, 3), 127, dtype=np.uint8)
        depth = np.zeros((6, 8), dtype=np.float32)

        overlay = RerunLogger._make_depth_overlay(rgb, depth)

        self.assertEqual(overlay.dtype, np.uint8)
        self.assertEqual(overlay.shape, rgb.shape)
        self.assertTrue(np.array_equal(overlay, rgb))

    def test_depth_overlay_marks_sparse_projected_points(self) -> None:
        rgb = np.zeros((16, 16, 3), dtype=np.uint8)
        depth = np.zeros((16, 16), dtype=np.float32)
        depth[8, 8] = 2.0

        overlay = RerunLogger._make_depth_overlay(rgb, depth)

        self.assertEqual(overlay.dtype, np.uint8)
        self.assertEqual(overlay.shape, rgb.shape)
        self.assertGreater(int(overlay.sum()), 0)
        self.assertGreater(int(overlay[7:10, 7:10].sum()), 0)
        self.assertEqual(int(overlay[0, 0].sum()), 0)

    def test_log_map_geometry_uses_points_for_point_mode(self) -> None:
        logger = RerunLogger(enabled=False)
        logger.enabled = True
        logger.rr = _FakeRerun()

        logger._log_map_geometry(
            "world/map/test",
            np.asarray([[0.0, 0.0, 0.0]], dtype=np.float32),
            np.asarray([[255, 0, 0]], dtype=np.uint8),
            radii=0.02,
            voxel_size=0.5,
            map_geometry="points",
        )

        self.assertEqual(len(logger.rr.logged), 1)
        path, payload = logger.rr.logged[0]
        self.assertEqual(path, "world/map/test")
        self.assertEqual(payload["kind"], "Points3D")
        self.assertEqual(tuple(payload["points"].shape), (1, 3))

    def test_log_map_geometry_uses_boxes_for_voxel_mode(self) -> None:
        logger = RerunLogger(enabled=False)
        logger.enabled = True
        logger.rr = _FakeRerun()

        logger._log_map_geometry(
            "world/map/test",
            np.asarray([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32),
            np.asarray([[255, 0, 0], [0, 255, 0]], dtype=np.uint8),
            radii=0.02,
            voxel_size=0.5,
            map_geometry="voxels",
        )

        self.assertEqual(len(logger.rr.logged), 1)
        path, payload = logger.rr.logged[0]
        self.assertEqual(path, "world/map/test")
        self.assertEqual(payload["kind"], "Boxes3D")
        self.assertEqual(tuple(payload["centers"].shape), (2, 3))
        self.assertTrue(np.allclose(payload["sizes"], np.full((2, 3), 0.5, dtype=np.float32)))


if __name__ == "__main__":
    unittest.main()
