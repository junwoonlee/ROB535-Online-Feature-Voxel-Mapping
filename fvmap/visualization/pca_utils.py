from __future__ import annotations

import numpy as np


def fit_pca_state(features: np.ndarray) -> dict[str, np.ndarray]:
    feats = np.asarray(features, dtype=np.float32)
    if feats.ndim != 2 or feats.shape[0] == 0:
        raise ValueError("fit_pca_state expects a non-empty 2D feature array")
    mean = feats.mean(axis=0, keepdims=True).astype(np.float32)
    centered = feats - mean
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    components = vt[:3].T.astype(np.float32)
    if components.shape[1] < 3:
        pad = np.zeros((components.shape[0], 3 - components.shape[1]), dtype=np.float32)
        components = np.concatenate([components, pad], axis=1)
    reduced = centered @ components
    mins = reduced.min(axis=0, keepdims=True).astype(np.float32)
    maxs = reduced.max(axis=0, keepdims=True).astype(np.float32)
    return {
        "mean": mean,
        "components": components,
        "mins": mins,
        "maxs": maxs,
    }


def pca_rgb(features: np.ndarray, state: dict[str, np.ndarray]) -> np.ndarray:
    feats = np.asarray(features, dtype=np.float32)
    if feats.shape[0] == 0:
        return np.zeros((0, 3), dtype=np.uint8)
    mean = np.asarray(state["mean"], dtype=np.float32)
    components = np.asarray(state["components"], dtype=np.float32)
    mins = np.asarray(state["mins"], dtype=np.float32)
    maxs = np.asarray(state["maxs"], dtype=np.float32)
    reduced = (feats - mean) @ components
    denom = np.clip(maxs - mins, 1e-6, None)
    reduced = (reduced - mins) / denom
    reduced = np.clip(reduced, 0.0, 1.0)
    return (reduced * 255.0).astype(np.uint8)


def serialize_pca_state(state: dict[str, np.ndarray] | None) -> dict[str, object] | None:
    if state is None:
        return None
    return {
        "mean": np.asarray(state["mean"], dtype=np.float32).tolist(),
        "components": np.asarray(state["components"], dtype=np.float32).tolist(),
        "mins": np.asarray(state["mins"], dtype=np.float32).tolist(),
        "maxs": np.asarray(state["maxs"], dtype=np.float32).tolist(),
    }


def deserialize_pca_state(payload: dict[str, object] | None) -> dict[str, np.ndarray] | None:
    if payload is None:
        return None
    return {
        "mean": np.asarray(payload["mean"], dtype=np.float32),
        "components": np.asarray(payload["components"], dtype=np.float32),
        "mins": np.asarray(payload["mins"], dtype=np.float32),
        "maxs": np.asarray(payload["maxs"], dtype=np.float32),
    }
