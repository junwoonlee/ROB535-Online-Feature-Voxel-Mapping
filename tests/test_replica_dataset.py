from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from fvmap.datasets.replica import ReplicaDataset


class ReplicaDatasetTest(unittest.TestCase):
    def test_pairs_frames_and_loads_pose(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            (root / "images").mkdir()
            (root / "depth_images").mkdir()

            rgb = np.zeros((4, 6, 3), dtype=np.uint8)
            depth = np.ones((4, 6), dtype=np.uint16) * 100
            for idx in range(2):
                Image.fromarray(rgb + idx).save(root / "images" / f"frame{idx:06d}.jpg")
                Image.fromarray(depth + idx).save(root / "depth_images" / f"depth{idx:06d}.png")

            pose0 = np.eye(4, dtype=np.float32)
            pose1 = np.eye(4, dtype=np.float32)
            pose1[0, 3] = 1.0
            with (root / "traj.txt").open("w", encoding="utf-8") as handle:
                handle.write(" ".join(str(x) for x in pose0.reshape(-1)) + "\n")
                handle.write(" ".join(str(x) for x in pose1.reshape(-1)) + "\n")

            dataset = ReplicaDataset(root)
            self.assertEqual(len(dataset), 2)
            frame, rgb_loaded, depth_loaded = dataset.load_frame(1)
            self.assertEqual(frame.index, 1)
            self.assertEqual(rgb_loaded.shape, (4, 6, 3))
            self.assertEqual(depth_loaded.shape, (4, 6))
            self.assertAlmostEqual(float(frame.c2w[0, 3]), 1.0)

    def test_rebases_poses_to_identity_when_requested(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            (root / "images").mkdir()
            (root / "depth_images").mkdir()

            rgb = np.zeros((4, 6, 3), dtype=np.uint8)
            depth = np.ones((4, 6), dtype=np.uint16) * 100
            for idx in range(2):
                Image.fromarray(rgb + idx).save(root / "images" / f"frame{idx:06d}.jpg")
                Image.fromarray(depth + idx).save(root / "depth_images" / f"depth{idx:06d}.png")

            pose0 = np.eye(4, dtype=np.float32)
            pose0[:3, 3] = np.asarray([2.0, -1.0, 0.5], dtype=np.float32)
            pose1 = pose0.copy()
            pose1[0, 3] += 1.25
            with (root / "traj.txt").open("w", encoding="utf-8") as handle:
                handle.write(" ".join(str(x) for x in pose0.reshape(-1)) + "\n")
                handle.write(" ".join(str(x) for x in pose1.reshape(-1)) + "\n")

            dataset = ReplicaDataset(root, rebase_first_pose=True)
            self.assertEqual(len(dataset), 2)
            self.assertTrue(np.allclose(dataset[0].c2w, np.eye(4, dtype=np.float32)))
            self.assertAlmostEqual(float(dataset[1].c2w[0, 3]), 1.25)
            self.assertAlmostEqual(float(dataset[1].c2w[1, 3]), 0.0)
            self.assertAlmostEqual(float(dataset[1].c2w[2, 3]), 0.0)


if __name__ == "__main__":
    unittest.main()
