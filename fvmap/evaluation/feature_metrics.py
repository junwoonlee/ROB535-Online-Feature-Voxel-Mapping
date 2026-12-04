from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
import math
import sys

import numpy as np
import torch
import torch.nn.functional as F


def init_feature_eval_accumulator() -> dict[str, float | int]:
    return {
        "rows": 0,
        "cols": 0,
        "sum_sq_error": 0.0,
        "sum_cosine": 0.0,
    }


def update_feature_eval_accumulator(
    acc: dict[str, float | int],
    predicted: torch.Tensor,
    target: torch.Tensor,
) -> None:
    if predicted.numel() == 0:
        return
    diff = predicted - target
    acc["rows"] = int(acc["rows"]) + int(predicted.shape[0])
    acc["cols"] = int(predicted.shape[1])
    acc["sum_sq_error"] = float(acc["sum_sq_error"]) + float((diff * diff).sum().item())
    acc["sum_cosine"] = float(acc["sum_cosine"]) + float(F.cosine_similarity(predicted, target, dim=-1).sum().item())


def finalize_feature_eval_accumulator(
    acc: dict[str, float | int],
) -> dict[str, float | int] | None:
    rows = int(acc["rows"])
    cols = int(acc["cols"])
    if rows <= 0 or cols <= 0:
        return None
    l2_loss = float(acc["sum_sq_error"]) / float(rows * cols)
    cosine_mean = float(acc["sum_cosine"]) / float(rows)
    return {
        "samples": rows,
        "feature_dim": cols,
        "l2_loss": float(l2_loss),
        "cosine_mean": float(cosine_mean),
        "cos_loss": float(1.0 - cosine_mean),
    }


def _make_feature_eval_progress(
    *,
    num_voxels: int,
    chunk_size: int,
    progress_desc: str | None,
):
    if not progress_desc or num_voxels <= 0:
        return None
    try:
        from tqdm import tqdm
    except ImportError:
        return None
    total_chunks = max(1, int(math.ceil(float(num_voxels) / float(max(1, int(chunk_size))))))
    return tqdm(
        total=total_chunks,
        desc=str(progress_desc),
        unit="chunk",
        file=sys.stdout,
        dynamic_ncols=True,
        leave=True,
    )


def evaluate_feature_predictions(
    *,
    num_voxels: int,
    gt_feature_means: np.ndarray,
    device: str,
    chunk_size: int,
    predict_fn: Callable[[torch.Tensor], torch.Tensor],
    voxel_ids: np.ndarray | None = None,
    progress_desc: str | None = None,
) -> dict[str, float | int] | None:
    if num_voxels <= 0 or gt_feature_means.shape[0] == 0:
        return None
    eval_voxel_ids = None if voxel_ids is None else np.asarray(voxel_ids, dtype=np.int64)
    eval_count = int(num_voxels if eval_voxel_ids is None else eval_voxel_ids.shape[0])
    if eval_count <= 0:
        return None
    if eval_voxel_ids is not None and int(gt_feature_means.shape[0]) != int(eval_voxel_ids.shape[0]):
        raise ValueError("gt_feature_means and voxel_ids must have the same number of rows")
    acc = init_feature_eval_accumulator()
    progress = _make_feature_eval_progress(
        num_voxels=eval_count,
        chunk_size=chunk_size,
        progress_desc=progress_desc,
    )
    for start in range(0, eval_count, int(chunk_size)):
        end = min(eval_count, start + int(chunk_size))
        if eval_voxel_ids is None:
            voxel_ids_t = torch.arange(start, end, device=device, dtype=torch.long)
        else:
            voxel_ids_t = torch.from_numpy(eval_voxel_ids[start:end]).to(device=device, dtype=torch.long)
        predicted = predict_fn(voxel_ids_t)
        target = torch.from_numpy(gt_feature_means[start:end].astype(np.float32, copy=False)).to(
            predicted.device,
            dtype=torch.float32,
        )
        update_feature_eval_accumulator(acc, predicted, target)
        if progress is not None:
            progress.update(1)
    if progress is not None:
        progress.close()
    return finalize_feature_eval_accumulator(acc)


def evaluate_feature_prediction_series(
    *,
    num_voxels: int,
    gt_feature_means: np.ndarray,
    device: str,
    chunk_size: int,
    predict_fn: Callable[[torch.Tensor], Mapping[str, torch.Tensor]],
    voxel_ids: np.ndarray | None = None,
    progress_desc: str | None = None,
) -> dict[str, dict[str, float | int]]:
    accumulators: dict[str, dict[str, float | int]] = {}
    eval_voxel_ids = None if voxel_ids is None else np.asarray(voxel_ids, dtype=np.int64)
    eval_count = int(num_voxels if eval_voxel_ids is None else eval_voxel_ids.shape[0])
    if eval_voxel_ids is not None and int(gt_feature_means.shape[0]) != int(eval_voxel_ids.shape[0]):
        raise ValueError("gt_feature_means and voxel_ids must have the same number of rows")
    progress = _make_feature_eval_progress(
        num_voxels=eval_count,
        chunk_size=chunk_size,
        progress_desc=progress_desc,
    )
    for start in range(0, eval_count, int(chunk_size)):
        end = min(eval_count, start + int(chunk_size))
        if eval_voxel_ids is None:
            voxel_ids_t = torch.arange(start, end, device=device, dtype=torch.long)
        else:
            voxel_ids_t = torch.from_numpy(eval_voxel_ids[start:end]).to(device=device, dtype=torch.long)
        predicted_series = predict_fn(voxel_ids_t)
        target = torch.from_numpy(gt_feature_means[start:end].astype(np.float32, copy=False)).to(
            device,
            dtype=torch.float32,
        )
        for key, predicted in predicted_series.items():
            acc = accumulators.setdefault(key, init_feature_eval_accumulator())
            update_feature_eval_accumulator(acc, predicted, target)
        if progress is not None:
            progress.update(1)
    if progress is not None:
        progress.close()

    finalized: dict[str, dict[str, float | int]] = {}
    for key, acc in accumulators.items():
        metrics = finalize_feature_eval_accumulator(acc)
        if metrics is not None:
            finalized[key] = metrics
    return finalized


def evaluate_feature_predictions_stream(
    *,
    device: str,
    predict_fn: Callable[[torch.Tensor], torch.Tensor],
    observation_stream_fn: Callable[[], Iterable[tuple[np.ndarray, np.ndarray]]],
) -> dict[str, float | int] | None:
    acc = init_feature_eval_accumulator()
    for voxel_ids_np, target_np in observation_stream_fn():
        if target_np.size == 0 or voxel_ids_np.size == 0:
            continue
        voxel_ids_t = torch.from_numpy(np.asarray(voxel_ids_np, dtype=np.int64)).to(device=device, dtype=torch.long)
        predicted = predict_fn(voxel_ids_t)
        target = torch.from_numpy(np.asarray(target_np, dtype=np.float32)).to(predicted.device, dtype=torch.float32)
        update_feature_eval_accumulator(acc, predicted, target)
    return finalize_feature_eval_accumulator(acc)


def evaluate_feature_prediction_series_stream(
    *,
    device: str,
    predict_fn: Callable[[torch.Tensor], Mapping[str, torch.Tensor]],
    observation_stream_fn: Callable[[], Iterable[tuple[np.ndarray, np.ndarray]]],
) -> dict[str, dict[str, float | int]]:
    accumulators: dict[str, dict[str, float | int]] = {}
    for voxel_ids_np, target_np in observation_stream_fn():
        if target_np.size == 0 or voxel_ids_np.size == 0:
            continue
        voxel_ids_t = torch.from_numpy(np.asarray(voxel_ids_np, dtype=np.int64)).to(device=device, dtype=torch.long)
        target = torch.from_numpy(np.asarray(target_np, dtype=np.float32)).to(device=device, dtype=torch.float32)
        predicted_series = predict_fn(voxel_ids_t)
        for key, predicted in predicted_series.items():
            acc = accumulators.setdefault(key, init_feature_eval_accumulator())
            update_feature_eval_accumulator(acc, predicted, target)

    finalized: dict[str, dict[str, float | int]] = {}
    for key, acc in accumulators.items():
        metrics = finalize_feature_eval_accumulator(acc)
        if metrics is not None:
            finalized[key] = metrics
    return finalized
