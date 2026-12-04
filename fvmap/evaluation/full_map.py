from __future__ import annotations

from collections.abc import Callable, Iterable

import numpy as np
import torch

from fvmap.config import PipelineConfig
from fvmap.evaluation.feature_metrics import (
    evaluate_feature_predictions,
    evaluate_feature_predictions_stream,
)


def evaluate_full_map_features(
    *,
    config: PipelineConfig,
    voxel_map: object,
    learner: object,
    gt_feature_means: np.ndarray | None = None,
    voxel_ids: np.ndarray | None = None,
    observation_stream_fn: Callable[[], Iterable[tuple[np.ndarray, np.ndarray]]] | None = None,
    chunk_size: int = 4096,
) -> dict[str, float | int] | None:
    """Compare decoded voxel features against VLM observations (L2 and cosine)."""

    def _predict(batch_voxel_ids: torch.Tensor) -> torch.Tensor:
        return learner.decode_voxel_indices(batch_voxel_ids)

    if observation_stream_fn is not None:
        return evaluate_feature_predictions_stream(
            device=config.device,
            predict_fn=_predict,
            observation_stream_fn=observation_stream_fn,
        )

    if gt_feature_means is None:
        gt_feature_means = getattr(voxel_map, "feature_means", None)
    if not isinstance(gt_feature_means, np.ndarray) or len(voxel_map) == 0 or gt_feature_means.shape[0] == 0:
        return None

    return evaluate_feature_predictions(
        num_voxels=len(voxel_map),
        gt_feature_means=gt_feature_means,
        device=config.device,
        chunk_size=chunk_size,
        predict_fn=_predict,
        voxel_ids=voxel_ids,
    )
