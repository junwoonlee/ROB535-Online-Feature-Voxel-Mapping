from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from fvmap.config import CameraIntrinsics
from fvmap.datasets import KittiOdometryDataset, build_dataset


def _write_kitti_sequence(
    root: Path,
    *,
    sequence_id: str = "00",
    projection_tx_m: float = 0.0,
    pose_translations_x: tuple[float, ...] = (0.0, 1.0),
    points_velodyne: np.ndarray | None = None,
) -> Path:
    sequence = root / "sequences" / sequence_id
    image_dir = sequence / "image_2"
    velodyne_dir = sequence / "velodyne"
    poses_dir = root / "poses"
    image_dir.mkdir(parents=True)
    velodyne_dir.mkdir(parents=True)
    poses_dir.mkdir(parents=True)

    width = 100
    height = 80
    fx = 100.0
    fy = 100.0
    cx = 50.0
    cy = 40.0
    tx_pixels = -fx * float(projection_tx_m)
    calib_lines = [
        "P2: "
        + " ".join(
            [
                f"{fx:.6f}", "0.000000", f"{cx:.6f}", f"{tx_pixels:.6f}",
                "0.000000", f"{fy:.6f}", f"{cy:.6f}", "0.000000",
                "0.000000", "0.000000", "1.000000", "0.000000",
            ]
        ),
        "Tr: " + " ".join(
            [
                "1.000000", "0.000000", "0.000000", "0.000000",
                "0.000000", "1.000000", "0.000000", "0.000000",
                "0.000000", "0.000000", "1.000000", "0.000000",
            ]
        ),
    ]
    (sequence / "calib.txt").write_text("\n".join(calib_lines) + "\n", encoding="utf-8")
    (sequence / "times.txt").write_text("\n".join(f"{0.1 * i:.6f}" for i in range(len(pose_translations_x))) + "\n", encoding="utf-8")

    pose_lines: list[str] = []
    for translation_x in pose_translations_x:
        pose = np.eye(4, dtype=np.float64)
        pose[0, 3] = float(translation_x)
        pose_lines.append(" ".join(f"{value:.6f}" for value in pose[:3, :].reshape(-1)))
    (poses_dir / f"{sequence_id}.txt").write_text("\n".join(pose_lines) + "\n", encoding="utf-8")

    if points_velodyne is None:
        points_velodyne = np.asarray([[0.0, 0.0, 5.0, 1.0]], dtype=np.float32)
    points_velodyne = np.asarray(points_velodyne, dtype=np.float32).reshape(-1, 4)

    for frame_index in range(len(pose_translations_x)):
        image = np.zeros((height, width, 3), dtype=np.uint8)
        Image.fromarray(image).save(image_dir / f"{frame_index:06d}.png")
        points_velodyne.tofile(velodyne_dir / f"{frame_index:06d}.bin")

    return sequence


class KittiOdometryDatasetTest(unittest.TestCase):
    def test_resolves_intrinsics_and_build_dataset(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir) / "kitti"
            sequence = _write_kitti_sequence(root)

            intrinsics = CameraIntrinsics.resolve_for_dataset(sequence)
            self.assertEqual(intrinsics.width, 100)
            self.assertEqual(intrinsics.height, 80)
            self.assertAlmostEqual(intrinsics.fx, 100.0)
            self.assertAlmostEqual(intrinsics.fy, 100.0)
            self.assertEqual(intrinsics.dataset_type, "kitti_odometry")

            dataset = build_dataset(sequence, intrinsics=intrinsics)
            self.assertIsInstance(dataset, KittiOdometryDataset)
            assert isinstance(dataset, KittiOdometryDataset)
            self.assertEqual(len(dataset), 2)
            self.assertEqual(dataset[0].timestamp, 0.0)
            self.assertAlmostEqual(float(dataset[1].timestamp or -1.0), 0.1, places=6)
            self.assertTrue(str(dataset[0].depth_path).endswith(".bin"))

    def test_projects_velodyne_to_depth_and_backprojects(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir) / "kitti"
            sequence = _write_kitti_sequence(root)
            dataset = KittiOdometryDataset(sequence)

            frame = dataset[0]
            rgb = dataset.load_rgb(frame.rgb_path)
            depth = dataset.load_depth_for_frame(frame, rgb=rgb)
            self.assertEqual(depth.dtype, np.uint16)
            self.assertEqual(int(depth[40, 50]), int(round(5.0 * dataset.intrinsics.depth_scale)))

            points_cam, pixels_xy, depths_m = dataset.backproject_depth_image(depth, stride=1, depth_min=0.1)
            self.assertEqual(points_cam.shape, (1, 3))
            self.assertEqual(pixels_xy.shape, (1, 2))
            self.assertEqual(depths_m.shape, (1,))
            self.assertTrue(np.allclose(pixels_xy[0], np.asarray([50.0, 40.0], dtype=np.float32), atol=0.5))
            self.assertTrue(np.allclose(points_cam[0], np.asarray([0.0, 0.0, 5.0], dtype=np.float32), atol=2e-2))

    def test_converts_reference_pose_to_image_camera_pose(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir) / "kitti"
            sequence = _write_kitti_sequence(
                root,
                projection_tx_m=0.5,
                pose_translations_x=(0.0,),
            )
            dataset = KittiOdometryDataset(sequence)
            self.assertAlmostEqual(float(dataset[0].c2w[0, 3]), 0.5, places=5)

    def test_rebases_camera_poses_to_first_frame(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir) / "kitti"
            sequence = _write_kitti_sequence(
                root,
                projection_tx_m=0.5,
                pose_translations_x=(3.0, 5.0),
            )
            dataset = KittiOdometryDataset(sequence, rebase_first_pose=True)
            self.assertTrue(np.allclose(dataset[0].c2w, np.eye(4, dtype=np.float32), atol=1e-6))
            self.assertAlmostEqual(float(dataset[1].c2w[0, 3]), 2.0, places=5)


if __name__ == "__main__":
    unittest.main()
