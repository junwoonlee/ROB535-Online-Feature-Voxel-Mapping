from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any

import numpy as np


@dataclass(slots=True)
class OccupancyUpdateStats:
    voxel_count: int
    projected_voxel_count: int
    valid_depth_voxel_count: int
    free_update_count: int
    hit_update_count: int
    elapsed_seconds: float


class RayfrontSemanticOccupancyEvidence:
    """Track RayFront-style occupancy evidence for semantic-map voxels.

    The original RayFront implementation rasterizes every depth ray into a
    separate OpenVDB occupancy volume.  For a semantic-only filter we only need
    occupancy values at semantic voxel centers.  This implementation obtains
    the same hit/free evidence signs by projecting existing semantic centers
    into each depth image, without materializing the unused empty-space grid.

    A depth-hit observation contributes ``occupied_observation_weight`` and a
    later ray passing in front of the measured surface contributes ``-1``.
    Evidence is clamped to ``[-max_empty_count, max_occupied_count]``.  The
    semantic export keeps voxels whose evidence is greater than
    ``semantic_threshold``.
    """

    def __init__(
        self,
        *,
        voxel_size: float,
        point_stride: int = 1,
        occupied_observation_weight: int = 7,
        max_empty_count: int = 5,
        max_occupied_count: int = 30,
        semantic_threshold: int = 0,
        surface_margin_voxels: float = 1.0,
        depth_min: float = 0.1,
    ) -> None:
        if float(voxel_size) <= 0.0:
            raise ValueError("voxel_size must be positive")
        if int(occupied_observation_weight) <= 0:
            raise ValueError("occupied_observation_weight must be positive")
        if int(max_empty_count) < 0 or int(max_occupied_count) < 0:
            raise ValueError("occupancy evidence caps must be non-negative")
        if float(surface_margin_voxels) < 0.0:
            raise ValueError("surface_margin_voxels must be non-negative")

        self.voxel_size = float(voxel_size)
        self.point_stride = max(1, int(point_stride))
        self.occupied_observation_weight = int(occupied_observation_weight)
        self.max_empty_count = int(max_empty_count)
        self.max_occupied_count = int(max_occupied_count)
        self.semantic_threshold = int(semantic_threshold)
        self.surface_margin_voxels = float(surface_margin_voxels)
        self.depth_min = float(depth_min)

        self._evidence = np.zeros((0,), dtype=np.int16)
        self._ever_hit = np.zeros((0,), dtype=bool)
        self.frames_updated = 0
        self.total_projected_voxels = 0
        self.total_valid_depth_voxels = 0
        self.total_free_updates = 0
        self.total_hit_updates = 0
        self.total_update_seconds = 0.0

    def _ensure_size(self, voxel_count: int) -> None:
        required = max(0, int(voxel_count))
        if required <= int(self._evidence.shape[0]):
            return
        new_capacity = max(8, int(self._evidence.shape[0]))
        while new_capacity < required:
            new_capacity *= 2
        evidence = np.zeros((new_capacity,), dtype=np.int16)
        ever_hit = np.zeros((new_capacity,), dtype=bool)
        if self._evidence.size > 0:
            evidence[: self._evidence.shape[0]] = self._evidence
            ever_hit[: self._ever_hit.shape[0]] = self._ever_hit
        self._evidence = evidence
        self._ever_hit = ever_hit

    @staticmethod
    def _intrinsic_value(intrinsics: Any, name: str) -> float:
        value = getattr(intrinsics, name, None)
        if value is None and isinstance(intrinsics, dict):
            value = intrinsics.get(name)
        if value is None:
            raise ValueError(f"intrinsics do not provide {name}")
        return float(value)

    def update(
        self,
        *,
        voxel_centers_world: np.ndarray,
        depth_image: np.ndarray,
        camera_to_world: np.ndarray,
        intrinsics: Any,
        hit_voxel_indices: np.ndarray,
    ) -> OccupancyUpdateStats:
        start_t = time.perf_counter()
        centers = np.asarray(voxel_centers_world, dtype=np.float32).reshape((-1, 3))
        depth = np.asarray(depth_image, dtype=np.float32)
        if depth.ndim == 3 and depth.shape[-1] == 1:
            depth = depth[..., 0]
        if depth.ndim != 2:
            raise ValueError(f"depth_image must have shape (H, W), got {depth.shape}")
        c2w = np.asarray(camera_to_world, dtype=np.float32).reshape((4, 4))
        self._ensure_size(int(centers.shape[0]))

        projected_count = 0
        valid_depth_count = 0
        free_rows = np.zeros((0,), dtype=np.int64)
        if centers.shape[0] > 0:
            world_to_camera = np.linalg.inv(c2w).astype(np.float32, copy=False)
            centers_h = np.concatenate(
                [centers, np.ones((centers.shape[0], 1), dtype=np.float32)],
                axis=1,
            )
            centers_camera = centers_h @ world_to_camera.T
            xyz_camera = centers_camera[:, :3]
            z = xyz_camera[:, 2]
            in_front = np.isfinite(z) & (z > max(self.depth_min, 1e-6))
            projected_count = int(in_front.sum())
            if projected_count > 0:
                rows = np.nonzero(in_front)[0].astype(np.int64, copy=False)
                z_rows = z[rows]
                fx = self._intrinsic_value(intrinsics, "fx")
                fy = self._intrinsic_value(intrinsics, "fy")
                cx = self._intrinsic_value(intrinsics, "cx")
                cy = self._intrinsic_value(intrinsics, "cy")
                u = fx * xyz_camera[rows, 0] / z_rows + cx
                v = fy * xyz_camera[rows, 1] / z_rows + cy

                # Match the strided depth rays used to create semantic hits.
                stride = float(self.point_stride)
                u_idx = np.rint(u / stride).astype(np.int64, copy=False) * self.point_stride
                v_idx = np.rint(v / stride).astype(np.int64, copy=False) * self.point_stride
                height, width = depth.shape
                in_image = (
                    np.isfinite(u)
                    & np.isfinite(v)
                    & (u_idx >= 0)
                    & (u_idx < width)
                    & (v_idx >= 0)
                    & (v_idx < height)
                )
                if bool(in_image.any()):
                    rows = rows[in_image]
                    z_rows = z_rows[in_image]
                    observed_depth = depth[v_idx[in_image], u_idx[in_image]]
                    valid_depth = np.isfinite(observed_depth) & (observed_depth >= self.depth_min)
                    valid_depth_count = int(valid_depth.sum())
                    if valid_depth_count > 0:
                        rows = rows[valid_depth]
                        z_rows = z_rows[valid_depth]
                        observed_depth = observed_depth[valid_depth]
                        margin_m = self.surface_margin_voxels * self.voxel_size
                        free_rows = rows[z_rows < (observed_depth - margin_m)]

        if free_rows.size > 0:
            updated = self._evidence[free_rows].astype(np.int32, copy=False) - 1
            self._evidence[free_rows] = np.maximum(updated, -self.max_empty_count).astype(np.int16)

        hits = np.asarray(hit_voxel_indices, dtype=np.int64).reshape((-1,))
        if hits.size > 0:
            hits = np.unique(hits[(hits >= 0) & (hits < centers.shape[0])])
        if hits.size > 0:
            updated = self._evidence[hits].astype(np.int32, copy=False) + self.occupied_observation_weight
            self._evidence[hits] = np.minimum(updated, self.max_occupied_count).astype(np.int16)
            self._ever_hit[hits] = True

        elapsed = float(time.perf_counter() - start_t)
        self.frames_updated += 1
        self.total_projected_voxels += int(projected_count)
        self.total_valid_depth_voxels += int(valid_depth_count)
        self.total_free_updates += int(free_rows.size)
        self.total_hit_updates += int(hits.size)
        self.total_update_seconds += elapsed
        return OccupancyUpdateStats(
            voxel_count=int(centers.shape[0]),
            projected_voxel_count=int(projected_count),
            valid_depth_voxel_count=int(valid_depth_count),
            free_update_count=int(free_rows.size),
            hit_update_count=int(hits.size),
            elapsed_seconds=elapsed,
        )

    def evidence(self, voxel_count: int) -> np.ndarray:
        count = max(0, int(voxel_count))
        self._ensure_size(count)
        return self._evidence[:count].copy()

    def keep_mask(self, voxel_count: int) -> np.ndarray:
        count = max(0, int(voxel_count))
        self._ensure_size(count)
        return (
            self._ever_hit[:count]
            & (self._evidence[:count].astype(np.int32, copy=False) > self.semantic_threshold)
        )

    def summary(self, voxel_count: int) -> dict[str, object]:
        count = max(0, int(voxel_count))
        keep = self.keep_mask(count)
        evidence = self._evidence[:count]
        kept = int(keep.sum())
        removed = int(count - kept)
        return {
            "enabled": True,
            "implementation": "semantic_voxel_projection_evidence",
            "rayfront_equivalent_signs": True,
            "materializes_empty_space_grid": False,
            "point_stride": int(self.point_stride),
            "occupied_observation_weight": int(self.occupied_observation_weight),
            "max_empty_count": int(self.max_empty_count),
            "max_occupied_count": int(self.max_occupied_count),
            "semantic_threshold": int(self.semantic_threshold),
            "surface_margin_voxels": float(self.surface_margin_voxels),
            "surface_margin_m": float(self.surface_margin_voxels * self.voxel_size),
            "source_voxel_count": int(count),
            "kept_voxel_count": kept,
            "removed_voxel_count": removed,
            "removed_voxel_fraction": 0.0 if count <= 0 else float(removed) / float(count),
            "frames_updated": int(self.frames_updated),
            "total_projected_voxels": int(self.total_projected_voxels),
            "total_valid_depth_voxels": int(self.total_valid_depth_voxels),
            "total_free_updates": int(self.total_free_updates),
            "total_hit_updates": int(self.total_hit_updates),
            "total_update_seconds": float(self.total_update_seconds),
            "mean_update_ms_per_frame": (
                0.0
                if self.frames_updated <= 0
                else 1000.0 * float(self.total_update_seconds) / float(self.frames_updated)
            ),
            "evidence_min": None if count <= 0 else int(evidence.min()),
            "evidence_max": None if count <= 0 else int(evidence.max()),
            "evidence_mean": None if count <= 0 else float(evidence.astype(np.float32).mean()),
        }
