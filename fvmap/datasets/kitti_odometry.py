from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from fvmap.config import CameraIntrinsics
from fvmap.datasets.common import DatasetFrame


class KittiOdometryDataset:
    DEFAULT_IMAGE_DIR = "image_2"
    CAMERA_TO_PROJECTION = {
        "image_0": "P0",
        "image_1": "P1",
        "image_2": "P2",
        "image_3": "P3",
    }

    def __init__(
        self,
        root: str | Path,
        intrinsics: CameraIntrinsics | None = None,
        trajectory_path: str | Path | None = None,
        rebase_first_pose: bool = False,
        image_subdir: str = DEFAULT_IMAGE_DIR,
        kitti_depth_root: str | Path | None = None,
        kitti_depth_scale: float | None = None,
    ) -> None:
        self.root = Path(root).expanduser().resolve()
        self.sequence_root = self._resolve_sequence_root(self.root)
        self.sequence_id = self.sequence_root.name
        self.image_subdir = str(image_subdir)
        if self.image_subdir not in self.CAMERA_TO_PROJECTION:
            raise ValueError(f"Unsupported KITTI camera directory: {self.image_subdir}")
        self.image_dir = self.sequence_root / self.image_subdir
        self.velodyne_dir = self.sequence_root / "velodyne"
        self.label_dir = self._resolve_default_label_dir(self.sequence_root)
        self.times_path = self.sequence_root / "times.txt"
        self.poses_root = self._resolve_poses_root(self.sequence_root)
        self.trajectory_path = (
            Path(trajectory_path).expanduser().resolve()
            if trajectory_path is not None
            else self.poses_root / f"{self.sequence_id}.txt"
        )
        if not self.trajectory_path.exists():
            raise FileNotFoundError(
                f"Could not find KITTI odometry pose file for sequence {self.sequence_id}: {self.trajectory_path}. "
                "GT poses are only available for sequences 00-10."
            )
        self.calib_path = self.sequence_root / "calib.txt"
        if not self.calib_path.exists():
            raise FileNotFoundError(f"Could not find KITTI calibration file: {self.calib_path}")
        if not self.image_dir.exists():
            raise FileNotFoundError(f"Could not find KITTI image directory: {self.image_dir}")
        if not self.velodyne_dir.exists():
            raise FileNotFoundError(f"Could not find KITTI velodyne directory: {self.velodyne_dir}")

        calibration = self._load_calibration(self.calib_path, image_subdir=self.image_subdir)
        self.K = calibration["K"]
        self.depth_factor = float(calibration["depth_scale"])
        self.external_depth_root = self._resolve_external_depth_root(kitti_depth_root)
        self.external_depth_scale = float(kitti_depth_scale) if kitti_depth_scale is not None else self.depth_factor
        if self.external_depth_scale <= 0.0:
            raise ValueError(f"KITTI external depth scale must be positive, got {self.external_depth_scale}")
        self.T_camera_from_reference = calibration["T_camera_from_reference"]
        self.T_reference_from_camera = np.linalg.inv(self.T_camera_from_reference)
        self.T_reference_from_velodyne = calibration["T_reference_from_velodyne"]
        self.T_camera_from_velodyne = self.T_camera_from_reference @ self.T_reference_from_velodyne
        self.intrinsics = intrinsics or self._build_intrinsics_from_calibration(calibration)

        poses_reference = self._load_poses(self.trajectory_path)
        poses_camera = np.matmul(poses_reference, self.T_reference_from_camera[None, :, :]).astype(np.float32)
        if rebase_first_pose:
            poses_camera = self._rebase_poses_to_first_frame(poses_camera)

        timestamps = self._load_timestamps(self.times_path)
        rgb_files = sorted(self.image_dir.glob("*.png"))
        lidar_files = sorted(self.velodyne_dir.glob("*.bin"))
        if not rgb_files:
            raise FileNotFoundError(f"No KITTI RGB images found in {self.image_dir}")
        if not lidar_files:
            raise FileNotFoundError(f"No KITTI velodyne scans found in {self.velodyne_dir}")

        rgb_by_index = {int(path.stem): path for path in rgb_files}
        lidar_by_index = {int(path.stem): path for path in lidar_files}
        frame_indices = sorted(set(rgb_by_index.keys()) & set(lidar_by_index.keys()))
        self.frames: list[DatasetFrame] = []
        for frame_index in frame_indices:
            if frame_index >= poses_camera.shape[0]:
                continue
            timestamp = None
            if timestamps is not None and frame_index < len(timestamps):
                timestamp = float(timestamps[frame_index])
            self.frames.append(
                DatasetFrame(
                    index=int(frame_index),
                    rgb_path=rgb_by_index[frame_index],
                    depth_path=lidar_by_index[frame_index],
                    c2w=poses_camera[frame_index],
                    timestamp=timestamp,
                )
            )

        if not self.frames:
            raise RuntimeError(f"Failed to pair KITTI frames under {self.sequence_root}")

    @classmethod
    def looks_like_dataset(cls, root: str | Path) -> bool:
        root_path = Path(root).expanduser().resolve()
        if cls._contains_sequence_files(root_path):
            return True
        sequences_dir = root_path / "sequences"
        if sequences_dir.exists():
            return any(
                child.is_dir() and cls._contains_sequence_files(child)
                for child in sequences_dir.iterdir()
            )
        return False

    @classmethod
    def _contains_sequence_files(cls, root: Path) -> bool:
        return (
            (root / "calib.txt").exists()
            and (root / "velodyne").exists()
            and any((root / image_dir).exists() for image_dir in cls.CAMERA_TO_PROJECTION)
        )

    @classmethod
    def _resolve_sequence_root(cls, root: Path) -> Path:
        if cls._contains_sequence_files(root):
            return root
        sequences_dir = root / "sequences"
        if sequences_dir.exists():
            candidates = [
                child
                for child in sequences_dir.iterdir()
                if child.is_dir() and cls._contains_sequence_files(child)
            ]
            if len(candidates) == 1:
                return candidates[0]
            if len(candidates) > 1:
                raise ValueError(
                    f"Dataset root {root} contains multiple KITTI sequences; point to a single sequence directory "
                    "such as .../kitti/sequences/00."
                )
        raise FileNotFoundError(f"Could not find a KITTI odometry sequence under {root}")

    @staticmethod
    def _resolve_poses_root(sequence_root: Path) -> Path:
        candidates = [
            sequence_root.parent.parent / "poses",
            sequence_root.parent / "poses",
        ]
        for candidate in candidates:
            if candidate.exists():
                return candidate
        raise FileNotFoundError(f"Could not find KITTI poses directory for sequence {sequence_root}")

    @staticmethod
    def _resolve_default_label_dir(sequence_root: Path) -> Path | None:
        sequence_id = sequence_root.name
        kitti_root = sequence_root.parent.parent if sequence_root.parent.name == "sequences" else sequence_root.parent
        candidates = [
            sequence_root / "labels",
            kitti_root / "data_odometry_labels" / "dataset" / "sequences" / sequence_id / "labels",
            kitti_root / "dataset" / "sequences" / sequence_id / "labels",
            sequence_root.parent / "dataset" / "sequences" / sequence_id / "labels",
        ]
        for candidate in candidates:
            if candidate.exists():
                return candidate.resolve()
        return None

    def _resolve_external_depth_root(self, depth_root: str | Path | None) -> Path | None:
        if depth_root is None or str(depth_root).strip() == "":
            return None

        root = Path(depth_root).expanduser().resolve()
        sequence_id = self.sequence_id
        candidates = [
            root / sequence_id / "depth",
            root / sequence_id / "depth_2",
            root / sequence_id / self.image_subdir,
            root / sequence_id / "data",
            root / "sequences" / sequence_id / "depth",
            root / "sequences" / sequence_id / "depth_2",
            root / "sequences" / sequence_id / self.image_subdir,
            root / "sequences" / sequence_id / "data",
            root / "depth",
            root / "depth_2",
            root / self.image_subdir,
            root / "data",
            root / sequence_id,
            root,
        ]
        for candidate in candidates:
            if candidate.exists() and candidate.is_dir() and self._contains_external_depth_files(candidate):
                return candidate.resolve()
        raise FileNotFoundError(
            f"Could not resolve external KITTI depth root for sequence {sequence_id} from {root}"
        )

    @staticmethod
    def _contains_external_depth_files(candidate: Path) -> bool:
        for suffix in ("*.png", "*.tif", "*.tiff", "*.npy", "*.npz"):
            if next(candidate.glob(suffix), None) is not None:
                return True
        return False

    def _external_depth_path_for_index(self, frame_index: int) -> Path | None:
        if self.external_depth_root is None:
            return None
        stems = [f"{int(frame_index):06d}", str(int(frame_index))]
        suffixes = (".png", ".tif", ".tiff", ".npy", ".npz")
        for stem in stems:
            for suffix in suffixes:
                candidate = self.external_depth_root / f"{stem}{suffix}"
                if candidate.exists():
                    return candidate
        return None

    def resolve_semantic_label_dir(self, label_root: str | Path | None = None) -> Path:
        if label_root is None:
            if self.label_dir is None:
                raise FileNotFoundError(
                    f"Could not find SemanticKITTI labels for sequence {self.sequence_id}. "
                    "Expected either sequences/<seq>/labels or data_odometry_labels/dataset/sequences/<seq>/labels."
                )
            return self.label_dir

        root = Path(label_root).expanduser().resolve()
        sequence_id = self.sequence_id
        candidates = [
            (root, True),
            (root / "labels", False),
            (root / "sequences" / sequence_id / "labels", False),
            (root / "dataset" / "sequences" / sequence_id / "labels", False),
            (root / "data_odometry_labels" / "dataset" / "sequences" / sequence_id / "labels", False),
        ]
        for candidate, direct in candidates:
            if candidate.exists() and candidate.is_dir():
                if direct and candidate.name != "labels" and next(candidate.glob("*.label"), None) is None:
                    continue
                return candidate
        raise FileNotFoundError(f"Could not resolve SemanticKITTI label directory from {root}")

    @staticmethod
    def _load_timestamps(path: Path) -> np.ndarray | None:
        if not path.exists():
            return None
        values = [
            float(line.strip())
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        return np.asarray(values, dtype=np.float32)

    @staticmethod
    def _load_poses(path: Path) -> np.ndarray:
        rows: list[np.ndarray] = []
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            values = np.fromstring(line, sep=" ", dtype=np.float64)
            if values.size != 12:
                raise ValueError(f"Expected 12 pose values per KITTI row, got {values.size} in {path}")
            pose = np.eye(4, dtype=np.float64)
            pose[:3, :] = values.reshape(3, 4)
            rows.append(pose)
        if not rows:
            raise ValueError(f"No KITTI poses found in {path}")
        return np.stack(rows, axis=0).astype(np.float32)

    @staticmethod
    def _rebase_poses_to_first_frame(poses: np.ndarray) -> np.ndarray:
        if poses.shape[0] == 0:
            return poses
        first_inv = np.linalg.inv(poses[0].astype(np.float64, copy=False))
        rebased = first_inv[None, :, :] @ poses.astype(np.float64, copy=False)
        return rebased.astype(np.float32)

    @classmethod
    def _load_calibration(cls, path: Path, *, image_subdir: str) -> dict[str, np.ndarray | float]:
        entries: dict[str, np.ndarray] = {}
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            key, values_text = line.split(":", maxsplit=1)
            values = np.fromstring(values_text, sep=" ", dtype=np.float64)
            if key.startswith("P"):
                entries[key] = values.reshape(3, 4)
            elif key in {"Tr", "Tr_velo_to_cam"}:
                entries["Tr"] = values.reshape(3, 4)
        projection_key = cls.CAMERA_TO_PROJECTION[image_subdir]
        if projection_key not in entries:
            raise KeyError(f"Missing {projection_key} in KITTI calibration {path}")
        if "Tr" not in entries:
            raise KeyError(f"Missing Tr in KITTI calibration {path}")

        projection = entries[projection_key]
        K = projection[:, :3].copy()
        translation = np.linalg.solve(K, projection[:, 3].copy())
        T_camera_from_reference = np.eye(4, dtype=np.float64)
        T_camera_from_reference[:3, 3] = translation

        T_reference_from_velodyne = np.eye(4, dtype=np.float64)
        T_reference_from_velodyne[:3, :] = entries["Tr"]

        return {
            "projection": projection.astype(np.float64),
            "K": K.astype(np.float64),
            "T_camera_from_reference": T_camera_from_reference,
            "T_reference_from_velodyne": T_reference_from_velodyne,
            "depth_scale": 256.0,
            "depth_trunc": 100.0,
        }

    def _build_intrinsics_from_calibration(self, calibration: dict[str, np.ndarray | float]) -> CameraIntrinsics:
        width, height = self._load_image_size(self.image_dir)
        K = np.asarray(calibration["K"], dtype=np.float64)
        return CameraIntrinsics(
            width=int(width),
            height=int(height),
            fx=float(K[0, 0]),
            fy=float(K[1, 1]),
            cx=float(K[0, 2]),
            cy=float(K[1, 2]),
            depth_scale=float(calibration["depth_scale"]),
            depth_trunc=float(calibration["depth_trunc"]),
            dataset_type="kitti_odometry",
        )

    @staticmethod
    def _load_image_size(image_dir: Path) -> tuple[int, int]:
        image_path = next(image_dir.glob("*.png"), None)
        if image_path is None:
            raise FileNotFoundError(f"Could not infer KITTI image size from {image_dir}")
        with Image.open(image_path) as image:
            return image.size

    def __len__(self) -> int:
        return len(self.frames)

    def __getitem__(self, index: int) -> DatasetFrame:
        return self.frames[index]

    def planned_frame_count(self, max_frames: int | None = None, stride: int = 1) -> int:
        strided = self.frames[:: max(1, stride)]
        count = len(strided)
        if max_frames is not None:
            count = min(count, max_frames)
        return count

    def iter_frames(self, max_frames: int | None = None, stride: int = 1):
        count = 0
        for frame in self.frames[:: max(1, stride)]:
            yield frame
            count += 1
            if max_frames is not None and count >= max_frames:
                break

    @staticmethod
    def load_rgb(path: Path) -> np.ndarray:
        return np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)

    @staticmethod
    def load_depth(path: Path) -> np.ndarray:
        return np.asarray(Image.open(path), dtype=np.uint16)

    def _load_external_depth(self, path: Path) -> np.ndarray:
        suffix = path.suffix.lower()
        if suffix == ".npy":
            raw = np.load(path)
        elif suffix == ".npz":
            with np.load(path, allow_pickle=False) as payload:
                key = "depth" if "depth" in payload.files else payload.files[0]
                raw = payload[key]
        else:
            raw = np.asarray(Image.open(path))

        depth = np.asarray(raw)
        if depth.ndim == 3 and depth.shape[-1] == 1:
            depth = depth[..., 0]
        if depth.ndim != 2:
            raise ValueError(f"Expected external KITTI depth image [H, W], got {depth.shape} from {path}")
        expected_shape = (int(self.intrinsics.height), int(self.intrinsics.width))
        if tuple(depth.shape) != expected_shape:
            raise ValueError(
                f"External KITTI depth shape mismatch for {path}: got {depth.shape}, expected {expected_shape}"
            )

        if np.issubdtype(depth.dtype, np.floating):
            depth_m = depth.astype(np.float32, copy=False)
        else:
            depth_m = depth.astype(np.float32, copy=False) / float(self.external_depth_scale)
        depth_m = np.where(np.isfinite(depth_m) & (depth_m > 0.0), depth_m, 0.0)
        encoded = np.clip(
            np.round(depth_m * float(self.intrinsics.depth_scale)),
            0.0,
            65535.0,
        ).astype(np.uint16)
        return encoded

    def backproject_depth_image(
        self,
        depth_image: np.ndarray,
        *,
        stride: int = 1,
        depth_min: float = 0.1,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if depth_image.ndim != 2:
            raise ValueError(f"Expected KITTI depth image with shape [H, W], got {depth_image.shape}")

        stride = max(1, int(stride))
        height, width = depth_image.shape
        vv, uu = np.mgrid[0:height:stride, 0:width:stride]
        z = depth_image[vv, uu].astype(np.float32) / float(self.intrinsics.depth_scale)
        valid = (z > float(depth_min)) & (z <= float(self.intrinsics.depth_trunc))
        if not np.any(valid):
            return (
                np.zeros((0, 3), dtype=np.float32),
                np.zeros((0, 2), dtype=np.float32),
                np.zeros((0,), dtype=np.float32),
            )

        u = uu[valid].astype(np.float32)
        v = vv[valid].astype(np.float32)
        z = z[valid].astype(np.float32)
        x = ((u - float(self.intrinsics.cx)) / float(self.intrinsics.fx)) * z
        y = ((v - float(self.intrinsics.cy)) / float(self.intrinsics.fy)) * z
        points_cam = np.stack([x, y, z], axis=-1).astype(np.float32)
        pixels_xy = np.stack([u, v], axis=-1).astype(np.float32)
        return points_cam, pixels_xy, z

    def _load_velodyne_points(self, path: Path) -> np.ndarray:
        values = np.fromfile(path, dtype=np.float32)
        if values.size % 4 != 0:
            raise ValueError(f"Invalid KITTI velodyne scan {path}: expected multiples of 4 floats")
        return values.reshape(-1, 4)[:, :3].astype(np.float32, copy=False)

    def load_velodyne_points_for_frame(self, frame: DatasetFrame) -> np.ndarray:
        if frame.depth_path is None:
            raise RuntimeError("KITTI frame is missing velodyne path")
        return self._load_velodyne_points(frame.depth_path)

    def load_semantic_labels_for_frame(
        self,
        frame: DatasetFrame,
        *,
        label_root: str | Path | None = None,
    ) -> np.ndarray:
        label_dir = self.resolve_semantic_label_dir(label_root)
        label_path = label_dir / f"{int(frame.index):06d}.label"
        if not label_path.exists():
            raise FileNotFoundError(f"SemanticKITTI label file not found: {label_path}")
        labels = np.fromfile(label_path, dtype=np.uint32)
        if labels.ndim != 1:
            labels = labels.reshape((-1,))
        return labels

    def load_labeled_velodyne_for_frame(
        self,
        frame: DatasetFrame,
        *,
        label_root: str | Path | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        points_velodyne = self.load_velodyne_points_for_frame(frame)
        labels = self.load_semantic_labels_for_frame(frame, label_root=label_root)
        if int(labels.shape[0]) != int(points_velodyne.shape[0]):
            raise ValueError(
                f"SemanticKITTI label count does not match scan point count for frame {frame.index}: "
                f"labels={labels.shape[0]} points={points_velodyne.shape[0]}"
            )
        return points_velodyne, labels

    def transform_velodyne_to_world(self, frame: DatasetFrame, points_velodyne: np.ndarray) -> np.ndarray:
        points = np.asarray(points_velodyne, dtype=np.float32).reshape((-1, 3))
        if points.shape[0] == 0:
            return np.zeros((0, 3), dtype=np.float32)
        points_h = np.concatenate(
            [points.astype(np.float64, copy=False), np.ones((points.shape[0], 1), dtype=np.float64)],
            axis=1,
        )
        points_camera = (self.T_camera_from_velodyne @ points_h.T).T
        points_world = (np.asarray(frame.c2w, dtype=np.float64).reshape(4, 4) @ points_camera.T).T[:, :3]
        return points_world.astype(np.float32, copy=False)

    def _project_velodyne_to_depth(self, path: Path) -> np.ndarray:
        points_velodyne = self._load_velodyne_points(path)
        if points_velodyne.shape[0] == 0:
            return np.zeros((self.intrinsics.height, self.intrinsics.width), dtype=np.uint16)

        points_h = np.concatenate(
            [points_velodyne.astype(np.float64, copy=False), np.ones((points_velodyne.shape[0], 1), dtype=np.float64)],
            axis=1,
        )
        points_camera = (self.T_camera_from_velodyne @ points_h.T).T[:, :3]
        z = points_camera[:, 2]
        valid = (z > 1e-4) & (z <= float(self.intrinsics.depth_trunc))
        points_camera = points_camera[valid]
        z = z[valid]
        if points_camera.shape[0] == 0:
            return np.zeros((self.intrinsics.height, self.intrinsics.width), dtype=np.uint16)

        projected = (self.K @ points_camera.T).T
        pixels = projected[:, :2] / np.maximum(projected[:, 2:3], 1e-12)
        pixel_x = np.round(pixels[:, 0]).astype(np.int32)
        pixel_y = np.round(pixels[:, 1]).astype(np.int32)
        in_image = (
            (pixel_x >= 0)
            & (pixel_x < int(self.intrinsics.width))
            & (pixel_y >= 0)
            & (pixel_y < int(self.intrinsics.height))
        )
        if not bool(np.any(in_image)):
            return np.zeros((self.intrinsics.height, self.intrinsics.width), dtype=np.uint16)

        pixel_x = pixel_x[in_image]
        pixel_y = pixel_y[in_image]
        z = z[in_image]
        sort_indices = np.argsort(z, kind="stable")
        z_sorted = z[sort_indices]
        flat_sorted = (
            pixel_y[sort_indices].astype(np.int64) * int(self.intrinsics.width)
            + pixel_x[sort_indices].astype(np.int64)
        )
        unique_flat, first_indices = np.unique(flat_sorted, return_index=True)
        chosen_depths = z_sorted[first_indices]
        depth_image = np.zeros((self.intrinsics.height, self.intrinsics.width), dtype=np.uint16)
        encoded_depths = np.clip(
            np.round(chosen_depths * float(self.intrinsics.depth_scale)),
            0.0,
            65535.0,
        ).astype(np.uint16)
        depth_image[
            (unique_flat // int(self.intrinsics.width)).astype(np.int32),
            (unique_flat % int(self.intrinsics.width)).astype(np.int32),
        ] = encoded_depths
        return depth_image

    def load_depth_for_frame(
        self,
        frame: DatasetFrame,
        *,
        rgb: np.ndarray | None = None,
        output_dir: Path | None = None,
    ) -> np.ndarray:
        del rgb, output_dir
        if self.external_depth_root is not None:
            external_path = self._external_depth_path_for_index(frame.index)
            if external_path is None:
                raise FileNotFoundError(
                    f"External KITTI depth is enabled but frame {int(frame.index):06d} was not found under "
                    f"{self.external_depth_root}"
                )
            return self._load_external_depth(external_path)
        if frame.depth_path is None:
            raise RuntimeError("KITTI frame is missing depth_path")
        return self._project_velodyne_to_depth(frame.depth_path)

    def depth_debug_info(self) -> dict[str, object]:
        if self.external_depth_root is None:
            return {
                "source": "velodyne_lidar_projected_to_image_2",
                "depth_scale": float(self.depth_factor),
            }
        return {
            "source": "external_depth_image",
            "root": str(self.external_depth_root),
            "input_depth_scale": float(self.external_depth_scale),
            "encoded_depth_scale": float(self.intrinsics.depth_scale),
        }

    def load_frame(self, index: int) -> tuple[DatasetFrame, np.ndarray, np.ndarray]:
        frame = self.frames[index]
        rgb = self.load_rgb(frame.rgb_path)
        depth = self.load_depth_for_frame(frame, rgb=rgb)
        return frame, rgb, depth
