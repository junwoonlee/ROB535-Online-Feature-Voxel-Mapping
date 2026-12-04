from __future__ import annotations

from dataclasses import dataclass, field
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np

from fvmap.geometry import voxel_centers_from_ijk

LOGGER = logging.getLogger(__name__)

_PACKED_COORD_BITS = 21
_PACKED_COORD_BIAS = 1 << (_PACKED_COORD_BITS - 1)
_PACKED_COORD_LIMIT = 1 << _PACKED_COORD_BITS


def packed_voxel_keys(coords: np.ndarray) -> np.ndarray | None:
    """Pack signed xyz int coordinates into lexicographically ordered int64 keys."""
    coords64 = np.asarray(coords, dtype=np.int64)
    if coords64.ndim != 2 or coords64.shape[1] != 3:
        raise ValueError("coords must have shape (N, 3)")
    shifted = coords64 + _PACKED_COORD_BIAS
    if shifted.size and (
        int(shifted.min()) < 0 or int(shifted.max()) >= _PACKED_COORD_LIMIT
    ):
        return None
    return (
        (shifted[:, 0] << (2 * _PACKED_COORD_BITS))
        | (shifted[:, 1] << _PACKED_COORD_BITS)
        | shifted[:, 2]
    ).astype(np.int64, copy=False)


def unique_voxel_coords(
    coords: np.ndarray,
    *,
    packed: bool,
    return_inverse: bool = False,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Return unique xyz rows, optional inverse rows, and optional packed keys."""
    coords = np.asarray(coords)
    keys = packed_voxel_keys(coords) if packed else None
    if keys is None:
        if return_inverse:
            unique_coords, inverse = np.unique(coords, axis=0, return_inverse=True)
            return unique_coords, inverse, None
        return np.unique(coords, axis=0), None, None
    if return_inverse:
        unique_keys, first_rows, inverse = np.unique(
            keys,
            return_index=True,
            return_inverse=True,
        )
        return coords[first_rows], inverse, unique_keys
    unique_keys, first_rows = np.unique(keys, return_index=True)
    return coords[first_rows], None, unique_keys


@dataclass(slots=True)
class ObservationBatch:
    voxel_indices: np.ndarray
    voxel_coords: np.ndarray
    positions_world: np.ndarray
    colors: np.ndarray
    features: np.ndarray | None
    depths: np.ndarray | None
    observation_counts: np.ndarray
    is_new: np.ndarray
    feature_observation_weights: np.ndarray | None
    feature_cosine_to_prior: np.ndarray | None
    feature_rejected: np.ndarray | None
    extra_features: dict[str, np.ndarray] = field(default_factory=dict)
    # Optional device-resident copy of ``features`` in the same row order.
    # The mapping pipeline uses this to avoid copying per-voxel targets back to
    # CUDA immediately after device-side aggregation. It is transient and is
    # never part of the stored map representation.
    features_device: Any | None = None


class SparseVoxelMap:
    def __init__(
        self,
        voxel_size: float,
        origin: tuple[float, float, float] = (0.0, 0.0, 0.0),
        backend: str = "auto",
        device: str = "cuda",
        packed_coordinate_keys: bool = False,
    ) -> None:
        self.voxel_size = float(voxel_size)
        self.origin = np.asarray(origin, dtype=np.float32)
        self.device = device
        self.backend = self._resolve_backend(backend)
        self.packed_coordinate_keys = bool(packed_coordinate_keys)

        self.coord_to_index: dict[tuple[int, int, int], int] = {}
        self._packed_coord_to_index: dict[int, int] = {}
        self._size = 0
        self._capacity = 0
        self._ijk_storage = np.zeros((0, 3), dtype=np.int32)
        self._counts_storage = np.zeros((0,), dtype=np.int32)
        self._color_sums_storage = np.zeros((0, 3), dtype=np.float32)
        self._depth_sums_storage = np.zeros((0,), dtype=np.float32)
        self._feature_sums_storage: np.ndarray | None = None
        self._feature_dim: int | None = None
        self._feature_counts_storage = np.zeros((0,), dtype=np.int32)
        self._feature_weight_sums_storage = np.zeros((0,), dtype=np.float32)
        self._feature_observation_counts_storage = np.zeros((0,), dtype=np.int32)
        self.ijk = self._ijk_storage
        self.counts = self._counts_storage
        self.color_sums = self._color_sums_storage
        self.depth_sums = self._depth_sums_storage
        self.feature_sums: np.ndarray | None = None
        self.feature_counts = self._feature_counts_storage
        self.feature_weight_sums = self._feature_weight_sums_storage
        self.feature_observation_counts = self._feature_observation_counts_storage

        self._fvdb_grid: Any | None = None
        self._fvdb_dirty = True

    def _resolve_backend(self, backend: str) -> str:
        if backend == "hash":
            return backend
        try:
            import fvdb  # noqa: F401
            import torch  # noqa: F401
        except ModuleNotFoundError as exc:
            LOGGER.warning(
                "fVDB could not be imported (%s). Falling back to the hash voxel backend.",
                exc,
            )
            return "hash"
        return "fvdb"

    def __len__(self) -> int:
        return int(self._size)

    @staticmethod
    def _next_capacity(current: int, required: int) -> int:
        if required <= current:
            return current
        new_capacity = max(8, current)
        while new_capacity < required:
            new_capacity *= 2
        return new_capacity

    def _refresh_views(self) -> None:
        self.ijk = self._ijk_storage[: self._size]
        self.counts = self._counts_storage[: self._size]
        self.color_sums = self._color_sums_storage[: self._size]
        self.depth_sums = self._depth_sums_storage[: self._size]
        self.feature_counts = self._feature_counts_storage[: self._size]
        self.feature_weight_sums = self._feature_weight_sums_storage[: self._size]
        self.feature_observation_counts = self._feature_observation_counts_storage[: self._size]
        if self._feature_sums_storage is None:
            self.feature_sums = None
        else:
            self.feature_sums = self._feature_sums_storage[: self._size]

    def _ensure_voxel_capacity(self, required: int) -> None:
        if required <= self._capacity:
            return

        new_capacity = self._next_capacity(self._capacity, required)
        old_size = self._size

        new_ijk = np.zeros((new_capacity, 3), dtype=np.int32)
        new_counts = np.zeros((new_capacity,), dtype=np.int32)
        new_color_sums = np.zeros((new_capacity, 3), dtype=np.float32)
        new_depth_sums = np.zeros((new_capacity,), dtype=np.float32)
        new_feature_counts = np.zeros((new_capacity,), dtype=np.int32)
        new_feature_weight_sums = np.zeros((new_capacity,), dtype=np.float32)
        new_feature_observation_counts = np.zeros((new_capacity,), dtype=np.int32)

        if old_size > 0:
            new_ijk[:old_size] = self._ijk_storage[:old_size]
            new_counts[:old_size] = self._counts_storage[:old_size]
            new_color_sums[:old_size] = self._color_sums_storage[:old_size]
            new_depth_sums[:old_size] = self._depth_sums_storage[:old_size]
            new_feature_counts[:old_size] = self._feature_counts_storage[:old_size]
            new_feature_weight_sums[:old_size] = self._feature_weight_sums_storage[:old_size]
            new_feature_observation_counts[:old_size] = self._feature_observation_counts_storage[:old_size]

        self._ijk_storage = new_ijk
        self._counts_storage = new_counts
        self._color_sums_storage = new_color_sums
        self._depth_sums_storage = new_depth_sums
        self._feature_counts_storage = new_feature_counts
        self._feature_weight_sums_storage = new_feature_weight_sums
        self._feature_observation_counts_storage = new_feature_observation_counts

        if self._feature_sums_storage is not None:
            feature_dim = int(self._feature_sums_storage.shape[1])
            new_feature_sums = np.zeros((new_capacity, feature_dim), dtype=np.float32)
            if old_size > 0:
                new_feature_sums[:old_size] = self._feature_sums_storage[:old_size]
            self._feature_sums_storage = new_feature_sums

        self._capacity = new_capacity
        self._refresh_views()

    @staticmethod
    def _mean_rows(sums: np.ndarray, counts: np.ndarray) -> np.ndarray:
        denom = np.clip(counts[:, None], 1, None).astype(np.float32, copy=False)
        return sums / denom

    @property
    def centers(self) -> np.ndarray:
        if len(self) == 0:
            return np.zeros((0, 3), dtype=np.float32)
        return voxel_centers_from_ijk(self.ijk, self.voxel_size, self.origin).astype(np.float32)

    @property
    def colors(self) -> np.ndarray:
        if len(self) == 0:
            return np.zeros((0, 3), dtype=np.float32)
        return self._mean_rows(self.color_sums, self.counts)

    @property
    def depth_means(self) -> np.ndarray:
        if len(self) == 0:
            return np.zeros((0,), dtype=np.float32)
        denom = np.clip(self.counts, 1, None).astype(np.float32)
        return self.depth_sums / denom

    @property
    def feature_means(self) -> np.ndarray | None:
        if self.feature_sums is None:
            return None
        denom = np.clip(self.feature_weight_sums[:, None], 1e-8, None)
        return self.feature_sums / denom

    def feature_means_for_indices(self, indices: np.ndarray) -> np.ndarray | None:
        if self.feature_sums is None:
            return None
        rows = np.asarray(indices, dtype=np.int64)
        if rows.size == 0:
            return np.zeros((0, self.feature_sums.shape[1]), dtype=np.float32)
        denom = np.clip(self.feature_weight_sums[rows, None], 1e-8, None)
        return self.feature_sums[rows] / denom

    def sample_feature_replay(self, sample_count: int) -> tuple[np.ndarray, np.ndarray] | None:
        if self.feature_sums is None or len(self) == 0:
            return None
        count = min(max(0, int(sample_count)), len(self))
        if count <= 0:
            return None
        indices = np.random.choice(len(self), size=count, replace=False).astype(np.int64)
        features = self.feature_means_for_indices(indices)
        if features is None:
            return None
        return indices, features.astype(np.float32, copy=False)

    def accumulate_existing_feature_observations(
        self,
        points_world: np.ndarray,
        features: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        if len(self) == 0:
            return None
        points_world = np.asarray(points_world, dtype=np.float32)
        features = np.asarray(features, dtype=np.float32)
        if points_world.ndim != 2 or points_world.shape[1] != 3:
            raise ValueError("points_world must have shape (N, 3)")
        if features.ndim != 2:
            raise ValueError("features must be rank-2")
        if int(points_world.shape[0]) != int(features.shape[0]):
            raise ValueError("points_world and features must have the same number of rows")
        if points_world.shape[0] == 0:
            return None

        ijk = np.floor((points_world - self.origin[None, :]) / self.voxel_size + 0.5).astype(np.int32)
        unique_coords, inverse, unique_keys = unique_voxel_coords(
            ijk,
            packed=self.packed_coordinate_keys,
            return_inverse=True,
        )
        assert inverse is not None
        if unique_coords.shape[0] == 0:
            return None

        feature_sums = np.zeros((unique_coords.shape[0], features.shape[1]), dtype=np.float32)
        np.add.at(feature_sums, inverse, features)
        counts = np.bincount(inverse, minlength=unique_coords.shape[0]).astype(np.int32, copy=False)

        matched_rows: list[int] = []
        matched_indices: list[int] = []
        for row, coord in enumerate(unique_coords):
            idx = (
                self._packed_coord_to_index.get(int(unique_keys[row]))
                if unique_keys is not None
                else self.coord_to_index.get(
                    (int(coord[0]), int(coord[1]), int(coord[2]))
                )
            )
            if idx is None:
                continue
            matched_rows.append(row)
            matched_indices.append(int(idx))
        if not matched_rows:
            return None

        row_ids = np.asarray(matched_rows, dtype=np.int64)
        voxel_indices = np.asarray(matched_indices, dtype=np.int64)
        return (
            voxel_indices,
            feature_sums[row_ids].astype(np.float32, copy=False),
            counts[row_ids].astype(np.int32, copy=False),
        )

    def integrate(
        self,
        points_world: np.ndarray,
        colors: np.ndarray,
        features: Any | None = None,
        feature_weights: np.ndarray | None = None,
        feature_consistency_weighting: bool = False,
        feature_consistency_floor: float = 0.5,
        feature_consistency_power: float = 2.0,
        feature_consistency_min_weight: float = 0.1,
        angular_outlier_cosine_threshold: float = -1.0,
        angular_outlier_min_observations: int = 2,
        extra_features: dict[str, np.ndarray] | None = None,
        depths: np.ndarray | None = None,
        frame_index: int | None = None,
        store_features: bool = True,
    ) -> ObservationBatch:
        del frame_index
        store_features = bool(store_features)
        points_world = np.asarray(points_world, dtype=np.float32)
        colors = np.asarray(colors, dtype=np.float32)
        if points_world.shape[0] != colors.shape[0]:
            raise ValueError("points_world and colors must have the same number of rows")
        if features is not None and int(features.shape[0]) != int(points_world.shape[0]):
            raise ValueError("features must have one row per point")
        torch_features = None
        feature_dim = None
        normalized_feature_weights = None
        if features is not None:
            try:
                import torch
            except ModuleNotFoundError:
                torch = None
            if torch is not None and torch.is_tensor(features):
                if features.ndim != 2:
                    raise ValueError("features must be rank-2")
                torch_features = features.detach().to(dtype=torch.float32)
                feature_dim = int(torch_features.shape[1])
            else:
                features = np.asarray(features, dtype=np.float32)
                if features.ndim != 2:
                    raise ValueError("features must be rank-2")
                feature_dim = int(features.shape[1])
            if feature_weights is None:
                normalized_feature_weights = np.ones((points_world.shape[0],), dtype=np.float32)
            else:
                normalized_feature_weights = np.asarray(feature_weights, dtype=np.float32).reshape((-1,))
                if int(normalized_feature_weights.shape[0]) != int(points_world.shape[0]):
                    raise ValueError("feature_weights must have one value per point")
                normalized_feature_weights = np.nan_to_num(
                    normalized_feature_weights,
                    nan=0.0,
                    posinf=0.0,
                    neginf=0.0,
                )
                normalized_feature_weights = np.clip(normalized_feature_weights, 0.0, None)
        normalized_extra_features: dict[str, np.ndarray] = {}
        if extra_features is not None:
            for raw_name, raw_values in extra_features.items():
                name = str(raw_name)
                values = np.asarray(raw_values, dtype=np.float32)
                if values.ndim != 2:
                    raise ValueError(f"extra_features[{name!r}] must be rank-2")
                if int(values.shape[0]) != int(points_world.shape[0]):
                    raise ValueError(f"extra_features[{name!r}] must have one row per point")
                normalized_extra_features[name] = values
        if depths is not None and int(depths.shape[0]) != int(points_world.shape[0]):
            raise ValueError("depths must have one value per point")

        if points_world.shape[0] == 0:
            return ObservationBatch(
                voxel_indices=np.zeros((0,), dtype=np.int64),
                voxel_coords=np.zeros((0, 3), dtype=np.int32),
                positions_world=np.zeros((0, 3), dtype=np.float32),
                colors=np.zeros((0, 3), dtype=np.float32),
                features=None if features is None else np.zeros((0, int(feature_dim or 0)), dtype=np.float32),
                depths=None if depths is None else np.zeros((0,), dtype=np.float32),
                observation_counts=np.zeros((0,), dtype=np.int32),
                is_new=np.zeros((0,), dtype=bool),
                feature_observation_weights=None if features is None else np.zeros((0,), dtype=np.float32),
                feature_cosine_to_prior=None if features is None else np.zeros((0,), dtype=np.float32),
                feature_rejected=None if features is None else np.zeros((0,), dtype=bool),
                extra_features={
                    name: np.zeros((0, values.shape[1]), dtype=np.float32)
                    for name, values in normalized_extra_features.items()
                },
            )

        ijk = np.floor((points_world - self.origin[None, :]) / self.voxel_size + 0.5).astype(np.int32)
        unique_coords, inverse, unique_keys = unique_voxel_coords(
            ijk,
            packed=self.packed_coordinate_keys,
            return_inverse=True,
        )
        assert inverse is not None
        num_unique = int(unique_coords.shape[0])

        counts = np.bincount(inverse, minlength=num_unique).astype(np.int32)
        color_sums = np.zeros((num_unique, 3), dtype=np.float32)
        np.add.at(color_sums, inverse, colors)

        depth_sums = None
        if depths is not None:
            depth_sums = np.zeros((num_unique,), dtype=np.float32)
            np.add.at(depth_sums, inverse, depths.astype(np.float32))

        feature_sums = None
        features_device = None
        preaggregated_feature_means = None
        feature_observation_weights = None
        if features is not None:
            if torch_features is not None:
                import torch

                inverse_t = torch.as_tensor(
                    inverse,
                    device=torch_features.device,
                    dtype=torch.long,
                )
                counts_t = torch.as_tensor(
                    counts,
                    device=torch_features.device,
                    dtype=torch.float32,
                )
                feature_sums_t = torch.zeros(
                    (num_unique, int(feature_dim or 0)),
                    device=torch_features.device,
                    dtype=torch.float32,
                )
                feature_sums_t.index_add_(0, inverse_t, torch_features)
                features_device = feature_sums_t / counts_t[:, None].clamp_min_(1.0)
                # Only per-frame voxel means cross the device boundary. Keeping
                # the device tensor lets the current training batch reuse the
                # same values without an immediate CPU -> GPU round trip.
                preaggregated_feature_means = (
                    features_device.detach().cpu().numpy().astype(np.float32, copy=False)
                )
            else:
                feature_sums = np.zeros((num_unique, int(feature_dim or 0)), dtype=np.float32)
                # Feature variation inside one 5 cm voxel is small. Aggregate the
                # observation feature once, then use the summed geometric/SAM
                # reliability as its temporal fusion weight. This avoids an extra
                # N x feature_dim multiplication on every frame.
                np.add.at(feature_sums, inverse, features.astype(np.float32, copy=False))
            feature_observation_weights = np.bincount(
                inverse,
                weights=normalized_feature_weights,
                minlength=num_unique,
            ).astype(np.float32, copy=False)
            if store_features:
                self._ensure_feature_storage(int(feature_dim or 0))
        extra_feature_sums: dict[str, np.ndarray] = {}
        for name, values in normalized_extra_features.items():
            sums = np.zeros((num_unique, values.shape[1]), dtype=np.float32)
            np.add.at(sums, inverse, values.astype(np.float32))
            extra_feature_sums[name] = sums

        voxel_indices = np.empty((num_unique,), dtype=np.int64)
        is_new = np.zeros((num_unique,), dtype=bool)
        new_rows: list[int] = []
        new_coords: list[np.ndarray] = []

        for row, coord in enumerate(unique_coords):
            key = (int(coord[0]), int(coord[1]), int(coord[2]))
            idx = (
                self._packed_coord_to_index.get(int(unique_keys[row]))
                if unique_keys is not None
                else self.coord_to_index.get(key)
            )
            if idx is None:
                new_rows.append(row)
                new_coords.append(coord)
            else:
                voxel_indices[row] = idx

        if new_rows:
            new_coords_arr = np.asarray(new_coords, dtype=np.int32)
            old_count = self._size
            num_new = int(new_coords_arr.shape[0])
            dict_old_count = len(self.coord_to_index)
            new_indices = np.arange(old_count, old_count + num_new, dtype=np.int64)
            voxel_indices[np.asarray(new_rows, dtype=np.int64)] = new_indices
            is_new[np.asarray(new_rows, dtype=np.int64)] = True

            for offset, coord in enumerate(new_coords_arr):
                index = dict_old_count + offset
                self.coord_to_index[
                    (int(coord[0]), int(coord[1]), int(coord[2]))
                ] = index
                if unique_keys is not None:
                    source_row = new_rows[offset]
                    self._packed_coord_to_index[int(unique_keys[source_row])] = index

            self._ensure_voxel_capacity(self._size + num_new)
            new_slice = slice(old_count, old_count + num_new)
            self._ijk_storage[new_slice] = new_coords_arr
            self._counts_storage[new_slice] = 0
            self._color_sums_storage[new_slice] = 0.0
            self._depth_sums_storage[new_slice] = 0.0
            self._feature_counts_storage[new_slice] = 0
            self._feature_weight_sums_storage[new_slice] = 0.0
            self._feature_observation_counts_storage[new_slice] = 0
            if self._feature_sums_storage is not None:
                self._feature_sums_storage[new_slice] = 0.0
            self._size += num_new
            self._refresh_views()
            self._fvdb_dirty = True

        self.counts[voxel_indices] += counts
        self.color_sums[voxel_indices] += color_sums
        if depth_sums is not None:
            self.depth_sums[voxel_indices] += depth_sums
        features_out = None
        feature_cosine_to_prior = None
        feature_rejected = None
        if feature_sums is not None or preaggregated_feature_means is not None:
            if feature_observation_weights is None:
                raise RuntimeError("Internal feature observation weights were not initialized")
            features_out = (
                preaggregated_feature_means
                if preaggregated_feature_means is not None
                else feature_sums / np.clip(counts[:, None], 1, None).astype(np.float32)
            )
            feature_norms = np.linalg.norm(features_out, axis=1)
            feature_valid = (feature_observation_weights > 1e-8) & (feature_norms > 1e-8)
            feature_cosine_to_prior = np.full((num_unique,), np.nan, dtype=np.float32)
            feature_rejected = ~feature_valid

            if store_features and self.feature_sums is not None:
                prior_observations = self.feature_observation_counts[voxel_indices].copy()
                prior_weights = self.feature_weight_sums[voxel_indices].copy()
                has_prior = (
                    feature_valid
                    & (prior_observations >= max(1, int(angular_outlier_min_observations)))
                    & (prior_weights > 1e-8)
                )
                if bool(has_prior.any()):
                    prior_means = self.feature_sums[voxel_indices[has_prior]] / prior_weights[has_prior, None]
                    prior_norms = np.linalg.norm(prior_means, axis=1)
                    current = features_out[has_prior]
                    current_norms = feature_norms[has_prior]
                    valid_cos = (prior_norms > 1e-8) & (current_norms > 1e-8)
                    cosine = np.full((int(has_prior.sum()),), np.nan, dtype=np.float32)
                    if bool(valid_cos.any()):
                        cosine[valid_cos] = np.sum(
                            prior_means[valid_cos] * current[valid_cos],
                            axis=1,
                        ) / (prior_norms[valid_cos] * current_norms[valid_cos])
                        cosine[valid_cos] = np.clip(cosine[valid_cos], -1.0, 1.0)
                    feature_cosine_to_prior[has_prior] = cosine

                    if bool(feature_consistency_weighting):
                        floor = float(np.clip(feature_consistency_floor, -0.999, 0.999))
                        minimum = float(np.clip(feature_consistency_min_weight, 0.0, 1.0))
                        scaled = np.clip((cosine - floor) / (1.0 - floor), 0.0, 1.0)
                        scaled = scaled ** max(0.0, float(feature_consistency_power))
                        factor = minimum + (1.0 - minimum) * scaled
                        factor[~np.isfinite(factor)] = minimum
                        feature_observation_weights[has_prior] *= factor.astype(np.float32, copy=False)

                    threshold = float(angular_outlier_cosine_threshold)
                    if threshold > -1.0:
                        local_reject = np.isfinite(cosine) & (cosine < threshold)
                        prior_rows = np.flatnonzero(has_prior)
                        feature_rejected[prior_rows[local_reject]] = True

                accepted = feature_valid & ~feature_rejected & (feature_observation_weights > 1e-8)
                if bool(accepted.any()):
                    accepted_rows = voxel_indices[accepted]
                    accepted_sums = features_out[accepted] * feature_observation_weights[accepted, None]
                    self.feature_sums[accepted_rows] += accepted_sums
                    self.feature_weight_sums[accepted_rows] += feature_observation_weights[accepted]
                    self.feature_counts[accepted_rows] += counts[accepted]
                    self.feature_observation_counts[accepted_rows] += 1
                feature_observation_weights[~accepted] = 0.0
            else:
                # Keep only a scalar temporal observation count when full
                # feature history is disabled. Compressed-prior training uses
                # this for warm-up, without retaining a 768-D mean per voxel.
                accepted = feature_valid & ~feature_rejected & (feature_observation_weights > 1e-8)
                if bool(accepted.any()):
                    self.feature_observation_counts[voxel_indices[accepted]] += 1
                feature_observation_weights[~accepted] = 0.0

        depths_out = None
        if depth_sums is not None:
            depths_out = depth_sums / np.clip(counts, 1, None).astype(np.float32)
        extra_features_out = {
            name: sums / np.clip(counts[:, None], 1, None).astype(np.float32)
            for name, sums in extra_feature_sums.items()
        }

        coords_out = unique_coords.astype(np.int32)
        return ObservationBatch(
            voxel_indices=voxel_indices,
            voxel_coords=coords_out,
            positions_world=voxel_centers_from_ijk(coords_out, self.voxel_size, self.origin),
            colors=color_sums / np.clip(counts[:, None], 1, None).astype(np.float32),
            features=features_out,
            depths=depths_out,
            observation_counts=counts.astype(np.int32, copy=False),
            is_new=is_new,
            feature_observation_weights=feature_observation_weights,
            feature_cosine_to_prior=feature_cosine_to_prior,
            feature_rejected=feature_rejected,
            extra_features=extra_features_out,
            features_device=features_device,
        )

    def _ensure_feature_storage(self, feature_dim: int) -> None:
        if self._feature_sums_storage is None:
            self._feature_dim = int(feature_dim)
            self._feature_sums_storage = np.zeros((self._capacity, feature_dim), dtype=np.float32)
            self._refresh_views()
            return
        if self._feature_sums_storage.shape[1] != feature_dim:
            raise ValueError(
                f"Feature dimension changed from {self._feature_sums_storage.shape[1]} to {feature_dim}; "
                "create a fresh map for a different VLM feature size."
            )
        if self._feature_sums_storage.shape[0] < self._capacity:
            new_feature_sums = np.zeros((self._capacity, feature_dim), dtype=np.float32)
            if self._size > 0:
                new_feature_sums[: self._size] = self._feature_sums_storage[: self._size]
            self._feature_sums_storage = new_feature_sums
            self._refresh_views()

    @property
    def fvdb_grid(self):
        if self.backend != "fvdb":
            return None
        if self._fvdb_grid is None or self._fvdb_dirty:
            self._build_fvdb_grid()
        return self._fvdb_grid

    def _build_fvdb_grid(self) -> None:
        try:
            import fvdb
            import torch
        except ModuleNotFoundError as exc:
            LOGGER.warning(
                "Failed to import fVDB while building the sparse grid (%s). "
                "Returning to the hash voxel backend for this run.",
                exc,
            )
            self.backend = "hash"
            self._fvdb_grid = None
            self._fvdb_dirty = False
            return

        device = torch.device(self.device)
        if len(self) == 0:
            self._fvdb_grid = fvdb.Grid.from_zero_voxels(device=device, voxel_size=self.voxel_size, origin=self.origin)
            self._fvdb_dirty = False
            return
        ijk_tensor = torch.from_numpy(self.ijk.astype(np.int32)).to(device)
        self._fvdb_grid = fvdb.Grid.from_ijk(ijk_tensor, voxel_size=self.voxel_size, origin=self.origin)
        self._fvdb_dirty = False

    def export_npz(
        self,
        path: str | Path,
        *,
        extra_payload: dict[str, np.ndarray] | None = None,
        feature_metadata: dict[str, object] | None = None,
        include_feature_means: bool = True,
        include_feature_history: bool = True,
        compressed: bool = True,
        voxel_keep_mask: np.ndarray | None = None,
    ) -> Path:
        del include_feature_history
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if voxel_keep_mask is None:
            keep = np.ones((len(self),), dtype=bool)
        else:
            keep = np.asarray(voxel_keep_mask, dtype=bool).reshape((-1,))
            if int(keep.shape[0]) != int(len(self)):
                raise ValueError(
                    f"voxel_keep_mask has {keep.shape[0]} rows, expected {len(self)}"
                )
        payload = {
            "backend": np.asarray(self.backend),
            "voxel_size": np.asarray(self.voxel_size, dtype=np.float32),
            "origin": self.origin.astype(np.float32),
            "ijk": self.ijk[keep].astype(np.int32),
            "centers": self.centers[keep].astype(np.float32),
            "colors": self.colors[keep].astype(np.float32),
            "depth_means": self.depth_means[keep].astype(np.float32),
            "counts": self.counts[keep].astype(np.int32),
        }
        if bool(include_feature_means) and self.feature_means is not None:
            payload["feature_means"] = self.feature_means[keep].astype(np.float32)
            payload["feature_weight_sums"] = self.feature_weight_sums[keep].astype(np.float32)
            payload["feature_observation_counts"] = self.feature_observation_counts[keep].astype(np.int32)
        resolved_feature_metadata = feature_metadata
        if resolved_feature_metadata is None:
            resolved_feature_metadata = getattr(self, "feature_metadata", None)
        if isinstance(resolved_feature_metadata, dict):
            payload["feature_metadata_json"] = np.asarray(json.dumps(resolved_feature_metadata, sort_keys=True))
        if isinstance(extra_payload, dict):
            for key, value in extra_payload.items():
                if value is None:
                    continue
                payload[str(key)] = np.asarray(value)
        savez_fn = np.savez_compressed if bool(compressed) else np.savez
        savez_fn(path, **payload)
        return path

    def storage_stats(self) -> dict[str, object]:
        components = {
            "ijk_bytes": int(self._ijk_storage.nbytes),
            "counts_bytes": int(self._counts_storage.nbytes),
            "color_sums_bytes": int(self._color_sums_storage.nbytes),
            "depth_sums_bytes": int(self._depth_sums_storage.nbytes),
            "feature_counts_bytes": int(self._feature_counts_storage.nbytes),
            "feature_weight_sums_bytes": int(self._feature_weight_sums_storage.nbytes),
            "feature_observation_counts_bytes": int(self._feature_observation_counts_storage.nbytes),
            "feature_sums_bytes": int(0 if self._feature_sums_storage is None else self._feature_sums_storage.nbytes),
        }
        total_array_bytes = int(sum(components.values()))
        return {
            "num_voxels": int(len(self)),
            "storage_capacity": int(self._capacity),
            "coord_to_index_entries": int(len(self.coord_to_index)),
            "total_array_bytes": total_array_bytes,
            "feature_history_bytes": int(
                components["feature_sums_bytes"]
                + components["feature_weight_sums_bytes"]
                + components["feature_observation_counts_bytes"]
            ),
            "components": components,
        }
