from __future__ import annotations

import numpy as np


class ObservationReplayBuffer:
    def __init__(
        self,
        capacity: int,
        *,
        chunked: bool = False,
        chunk_rows: int = 65536,
        fast_sampling: bool = False,
        random_seed: int = 0,
    ) -> None:
        raw_capacity = int(capacity)
        self.capacity: int | None = None if raw_capacity <= 0 else raw_capacity
        self.chunked = bool(chunked and self.capacity is None)
        self.chunk_rows = max(1, int(chunk_rows))
        self.fast_sampling = bool(fast_sampling)
        self._rng = (
            np.random.default_rng(int(random_seed))
            if self.fast_sampling
            else None
        )
        self.feature_dim: int | None = None
        initial_capacity = 0 if self.capacity is None else self.capacity
        self._storage_capacity = int(initial_capacity)
        self._voxel_indices = np.zeros((self._storage_capacity,), dtype=np.int64)
        self._features: np.ndarray | None = None
        self._voxel_index_chunks: list[np.ndarray] = []
        self._feature_chunks: list[np.ndarray] = []
        self._size = 0
        self._total_added = 0
        self._write_pos = 0

    def __len__(self) -> int:
        return int(self._size)

    @property
    def total_added(self) -> int:
        return int(self._total_added)

    def _ensure_feature_storage(self, feature_dim: int) -> None:
        if self.chunked:
            if self.feature_dim is None:
                self.feature_dim = int(feature_dim)
                return
            if int(self.feature_dim) != int(feature_dim):
                raise ValueError(
                    f"Replay buffer feature dimension changed from {self.feature_dim} to {feature_dim}"
                )
            return
        if self._features is None:
            self.feature_dim = int(feature_dim)
            self._features = np.zeros((self._storage_capacity, feature_dim), dtype=np.float32)
            return
        if int(self._features.shape[1]) != int(feature_dim):
            raise ValueError(
                f"Replay buffer feature dimension changed from {self._features.shape[1]} to {feature_dim}"
            )

    def _ensure_storage_capacity(self, required: int) -> None:
        if required <= self._storage_capacity:
            return
        new_capacity = max(8, self._storage_capacity)
        while new_capacity < required:
            new_capacity *= 2
        new_voxel_indices = np.zeros((new_capacity,), dtype=np.int64)
        if self._size > 0:
            new_voxel_indices[: self._size] = self._voxel_indices[: self._size]
        self._voxel_indices = new_voxel_indices
        if self.feature_dim is not None:
            new_features = np.zeros((new_capacity, int(self.feature_dim)), dtype=np.float32)
            if self._features is not None and self._size > 0:
                new_features[: self._size] = self._features[: self._size]
            self._features = new_features
        self._storage_capacity = int(new_capacity)

    def add(
        self,
        voxel_indices: np.ndarray,
        features: np.ndarray,
    ) -> None:
        voxel_indices = np.asarray(voxel_indices, dtype=np.int64)
        features = np.asarray(features, dtype=np.float32)
        if voxel_indices.ndim != 1:
            raise ValueError("voxel_indices must be rank-1")
        if features.ndim != 2:
            raise ValueError("features must be rank-2")
        if int(voxel_indices.shape[0]) != int(features.shape[0]):
            raise ValueError("voxel_indices and features must have the same number of rows")
        if voxel_indices.shape[0] == 0:
            return

        self._ensure_feature_storage(int(features.shape[1]))
        if self.chunked:
            start = 0
            batch_size = int(voxel_indices.shape[0])
            while start < batch_size:
                chunk_id = self._size // self.chunk_rows
                chunk_offset = self._size % self.chunk_rows
                if chunk_id == len(self._feature_chunks):
                    self._voxel_index_chunks.append(
                        np.empty((self.chunk_rows,), dtype=np.int64)
                    )
                    self._feature_chunks.append(
                        np.empty(
                            (self.chunk_rows, int(self.feature_dim or 0)),
                            dtype=np.float32,
                        )
                    )
                take = min(batch_size - start, self.chunk_rows - chunk_offset)
                end = start + take
                self._voxel_index_chunks[chunk_id][chunk_offset : chunk_offset + take] = (
                    voxel_indices[start:end]
                )
                self._feature_chunks[chunk_id][chunk_offset : chunk_offset + take] = (
                    features[start:end]
                )
                self._size += take
                self._total_added += take
                start = end
            self._storage_capacity = len(self._feature_chunks) * self.chunk_rows
            return
        if self._features is None:
            return

        if self.capacity is None:
            batch_size = int(voxel_indices.shape[0])
            self._ensure_storage_capacity(self._size + batch_size)
            end = self._size + batch_size
            self._voxel_indices[self._size : end] = voxel_indices
            self._features[self._size : end] = features
            self._size = end
            self._total_added += batch_size
            return

        for voxel_index, feature in zip(voxel_indices, features, strict=False):
            if self._size < int(self.capacity):
                self._voxel_indices[self._size] = int(voxel_index)
                self._features[self._size] = feature
                self._size += 1
                self._total_added += 1
                self._write_pos = self._size % int(self.capacity)
                continue

            slot = int(self._write_pos)
            self._voxel_indices[slot] = int(voxel_index)
            self._features[slot] = feature
            self._write_pos = (slot + 1) % int(self.capacity)
            self._total_added += 1

    def sample(self, sample_count: int) -> tuple[np.ndarray, np.ndarray] | None:
        if self.chunked:
            if self.feature_dim is None or self._size <= 0:
                return None
            count = min(max(0, int(sample_count)), self._size)
            if count <= 0:
                return None
            ids = self._sample_ids(count)
            chunk_ids = np.floor_divide(ids, self.chunk_rows)
            offsets = np.remainder(ids, self.chunk_rows)
            voxel_indices = np.empty((count,), dtype=np.int64)
            features = np.empty((count, int(self.feature_dim)), dtype=np.float32)
            for chunk_id in np.unique(chunk_ids):
                output_rows = np.flatnonzero(chunk_ids == chunk_id)
                chunk_offsets = offsets[output_rows]
                voxel_indices[output_rows] = self._voxel_index_chunks[int(chunk_id)][
                    chunk_offsets
                ]
                features[output_rows] = self._feature_chunks[int(chunk_id)][
                    chunk_offsets
                ]
            return voxel_indices, features
        if self._features is None or self._size <= 0:
            return None
        count = min(max(0, int(sample_count)), self._size)
        if count <= 0:
            return None
        ids = self._sample_ids(count)
        return (
            self._voxel_indices[ids].astype(np.int64, copy=False),
            self._features[ids].astype(np.float32, copy=False),
        )

    def _sample_ids(self, count: int) -> np.ndarray:
        if self._rng is not None:
            return self._rng.choice(
                self._size,
                size=int(count),
                replace=False,
                shuffle=False,
            ).astype(np.int64, copy=False)
        return np.random.choice(
            self._size,
            size=int(count),
            replace=False,
        ).astype(np.int64, copy=False)

    def stats(self) -> dict[str, object]:
        return {
            "capacity": None if self.capacity is None else int(self.capacity),
            "storage_mode": "chunked" if self.chunked else "contiguous",
            "storage_capacity_rows": int(self._storage_capacity),
            "chunk_rows": int(self.chunk_rows) if self.chunked else None,
            "chunk_count": len(self._feature_chunks) if self.chunked else None,
            "fast_sampling": bool(self.fast_sampling),
            "size": int(self._size),
            "feature_dim": None if self.feature_dim is None else int(self.feature_dim),
            "total_added": int(self._total_added),
            "replacement_policy": "append_all"
            if self.capacity is None
            else "fifo_overwrite_oldest",
        }
