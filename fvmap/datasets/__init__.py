from __future__ import annotations

from pathlib import Path

from fvmap.config import CameraIntrinsics

from .common import DatasetFrame
from .kitti_odometry import KittiOdometryDataset
from .replica import ReplicaDataset, ReplicaFrame, reorganize_replica_dataset


def build_dataset(
    root: str | Path,
    intrinsics: CameraIntrinsics | None = None,
    rebase_first_pose: bool = False,
    kitti_depth_root: str | Path | None = None,
    kitti_depth_scale: float | None = None,
):
    if KittiOdometryDataset.looks_like_dataset(root):
        return KittiOdometryDataset(
            root,
            intrinsics=intrinsics,
            rebase_first_pose=rebase_first_pose,
            kitti_depth_root=kitti_depth_root,
            kitti_depth_scale=kitti_depth_scale,
        )
    return ReplicaDataset(
        root,
        intrinsics=intrinsics,
        rebase_first_pose=rebase_first_pose,
    )


__all__ = [
    "DatasetFrame",
    "ReplicaDataset",
    "ReplicaFrame",
    "KittiOdometryDataset",
    "build_dataset",
    "reorganize_replica_dataset",
]
