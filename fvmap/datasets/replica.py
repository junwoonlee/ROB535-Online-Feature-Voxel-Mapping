from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

from fvmap.config import CameraIntrinsics
from fvmap.datasets.common import DatasetFrame


FRAME_RE = re.compile(r"(\d+)$")


def _frame_index_from_path(path: Path) -> int:
    match = FRAME_RE.search(path.stem)
    if match is None:
        raise ValueError(f"Could not parse frame index from {path.name}")
    return int(match.group(1))


def reorganize_replica_dataset(root_dir: str | Path) -> None:
    root_dir = Path(root_dir)
    if not root_dir.exists():
        raise FileNotFoundError(root_dir)

    rooms = [root_dir] if (root_dir / "results").exists() else [p for p in root_dir.iterdir() if p.is_dir()]
    for room in rooms:
        results_path = room / "results"
        if not results_path.exists():
            continue

        image_path = room / "images"
        depth_path = room / "depth_images"
        image_path.mkdir(exist_ok=True)
        depth_path.mkdir(exist_ok=True)

        for file_path in results_path.iterdir():
            if file_path.name.startswith("frame") and file_path.suffix.lower() == ".jpg":
                shutil.move(str(file_path), str(image_path / file_path.name))
            elif file_path.name.startswith("depth") and file_path.suffix.lower() == ".png":
                shutil.move(str(file_path), str(depth_path / file_path.name))

        if results_path.exists() and not any(results_path.iterdir()):
            results_path.rmdir()


ReplicaFrame = DatasetFrame


class ReplicaDataset:
    def __init__(
        self,
        root: str | Path,
        intrinsics: CameraIntrinsics | None = None,
        trajectory_path: str | Path | None = None,
        rebase_first_pose: bool = False,
    ) -> None:
        self.root = Path(root).expanduser().resolve()
        self.intrinsics = intrinsics or self._load_intrinsics_from_disk() or CameraIntrinsics.from_dataset_root(self.root)
        self.trajectory_path = Path(trajectory_path).expanduser().resolve() if trajectory_path else self.root / "traj.txt"

        rgb_dir, depth_dir = self._resolve_frame_dirs()
        poses = self._load_poses(self.trajectory_path)
        if rebase_first_pose:
            poses = self._rebase_poses_to_first_frame(poses)
        rgb_files = sorted(rgb_dir.glob("frame*.jpg"), key=_frame_index_from_path)
        depth_files = sorted(depth_dir.glob("depth*.png"), key=_frame_index_from_path)

        if not rgb_files:
            raise FileNotFoundError(f"No Replica RGB images found in {rgb_dir}")
        if not depth_files:
            raise FileNotFoundError(f"No Replica depth images found in {depth_dir}")

        depth_by_index = {_frame_index_from_path(path): path for path in depth_files}
        self.frames: list[ReplicaFrame] = []
        for rgb_path in rgb_files:
            frame_idx = _frame_index_from_path(rgb_path)
            if frame_idx not in depth_by_index:
                continue
            if frame_idx >= len(poses):
                break
            self.frames.append(
                ReplicaFrame(
                    index=frame_idx,
                    rgb_path=rgb_path,
                    depth_path=depth_by_index[frame_idx],
                    c2w=poses[frame_idx],
                    timestamp=None,
                )
            )

        if not self.frames:
            raise RuntimeError(f"Failed to pair Replica frames under {self.root}")

    def _resolve_frame_dirs(self) -> tuple[Path, Path]:
        if (self.root / "images").exists() and (self.root / "depth_images").exists():
            return self.root / "images", self.root / "depth_images"
        if (self.root / "results").exists():
            return self.root / "results", self.root / "results"
        raise FileNotFoundError(f"Could not find Replica image folders under {self.root}")

    def _load_intrinsics_from_disk(self) -> CameraIntrinsics | None:
        cam_json_candidates = [self.root / "cam_params.json", self.root.parent / "cam_params.json"]
        for candidate in cam_json_candidates:
            if not candidate.exists():
                continue
            with candidate.open("r", encoding="utf-8") as handle:
                payload = json.load(handle)
            camera = payload.get("camera", {})
            return CameraIntrinsics(
                width=int(camera["w"]),
                height=int(camera["h"]),
                fx=float(camera["fx"]),
                fy=float(camera["fy"]),
                cx=float(camera["cx"]),
                cy=float(camera["cy"]),
                depth_scale=float(camera["scale"]),
                depth_trunc=12.0,
                dataset_type="replica",
            )
        return None

    @staticmethod
    def _load_poses(path: Path) -> np.ndarray:
        tokens: list[float] = []
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                tokens.extend(float(value) for value in line.split())
        if len(tokens) % 16 != 0:
            raise ValueError(f"Replica trajectory {path} does not contain 4x4 poses")
        return np.asarray(tokens, dtype=np.float32).reshape(-1, 4, 4)

    @staticmethod
    def _rebase_poses_to_first_frame(poses: np.ndarray) -> np.ndarray:
        if poses.shape[0] == 0:
            return poses
        first_inv = np.linalg.inv(poses[0].astype(np.float64, copy=False))
        rebased = first_inv[None, :, :] @ poses.astype(np.float64, copy=False)
        return rebased.astype(np.float32)

    def __len__(self) -> int:
        return len(self.frames)

    def __getitem__(self, index: int) -> ReplicaFrame:
        return self.frames[index]

    def planned_frame_count(self, max_frames: int | None = None, stride: int = 1) -> int:
        strided = self.frames[:: max(1, stride)]
        n = len(strided)
        if max_frames is not None:
            n = min(n, max_frames)
        return n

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

    def load_depth_for_frame(
        self,
        frame: ReplicaFrame,
        *,
        rgb: np.ndarray | None = None,
        output_dir: Path | None = None,
    ) -> np.ndarray:
        del rgb, output_dir
        if frame.depth_path is None:
            raise RuntimeError("Replica frame is missing depth_path")
        return self.load_depth(frame.depth_path)

    def load_frame(self, index: int) -> tuple[ReplicaFrame, np.ndarray, np.ndarray]:
        frame = self.frames[index]
        return frame, self.load_rgb(frame.rgb_path), self.load_depth_for_frame(frame)
