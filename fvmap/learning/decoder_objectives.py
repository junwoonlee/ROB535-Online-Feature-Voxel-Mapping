from __future__ import annotations

import torch
import torch.nn.functional as F

from fvmap.learning.fused_decoder import (
    fused_decoder_available,
    fused_temperature_softmax,
)


def sparse_dictionary_decode(
    projected_features: torch.Tensor,
    dictionary_weight: torch.Tensor,
    *,
    temperature: float,
    topk: int = 0,
    dense_backend: str = "torch",
) -> torch.Tensor:
    """Decode projected features through a dense or top-k dictionary mixture."""

    projected = F.normalize(projected_features.to(dtype=torch.float32), dim=-1)
    dictionary_unit = F.normalize(dictionary_weight.to(dtype=torch.float32), dim=-1)
    similarity = projected @ dictionary_unit.t()
    resolved_temperature = max(float(temperature), 1e-6)
    resolved_topk = max(0, int(topk))

    if resolved_topk <= 0 or resolved_topk >= int(dictionary_weight.shape[0]):
        resolved_backend = str(dense_backend).strip().lower()
        if resolved_backend not in {"torch", "triton", "auto"}:
            raise ValueError(
                f"Unsupported dense decoder backend {dense_backend!r}; "
                "expected torch, triton, or auto"
            )
        use_triton = resolved_backend == "triton" or (
            resolved_backend == "auto"
            and fused_decoder_available()
            and similarity.is_cuda
            and similarity.dtype == torch.float32
        )
        if use_triton:
            try:
                weights = fused_temperature_softmax(
                    similarity.contiguous(),
                    temperature=resolved_temperature,
                )
            except Exception:
                # Auto is the portable deployment mode: unsupported CUDA
                # architectures, Triton resource limits, and CPU-only installs
                # retain the reference PyTorch implementation.
                if resolved_backend == "triton":
                    raise
                weights = torch.softmax(similarity / resolved_temperature, dim=-1)
        else:
            weights = torch.softmax(similarity / resolved_temperature, dim=-1)
        return weights @ dictionary_weight.to(dtype=torch.float32)
    else:
        top_values, top_indices = torch.topk(similarity, k=resolved_topk, dim=-1)
        top_weights = torch.softmax(top_values / resolved_temperature, dim=-1)
        selected_dictionary = dictionary_weight.to(dtype=torch.float32).index_select(
            0,
            top_indices.reshape(-1),
        ).reshape(*top_indices.shape, int(dictionary_weight.shape[1]))
        return torch.einsum("...k,...kf->...f", top_weights, selected_dictionary)


def residual_dictionary_decode(
    projected_features: torch.Tensor,
    dictionary_weight: torch.Tensor,
    *,
    temperature: float,
    topk: int = 0,
    residual_fraction: torch.Tensor | float = 0.0,
    dense_backend: str = "torch",
) -> torch.Tensor:
    """Blend the dictionary reconstruction with the direct projected direction."""

    decoded = sparse_dictionary_decode(
        projected_features,
        dictionary_weight,
        temperature=temperature,
        topk=topk,
        dense_backend=dense_backend,
    )
    if not isinstance(residual_fraction, torch.Tensor) and float(residual_fraction) <= 0.0:
        return decoded
    projected = F.normalize(projected_features.to(dtype=torch.float32), dim=-1)
    fraction = torch.as_tensor(
        residual_fraction,
        device=decoded.device,
        dtype=decoded.dtype,
    ).clamp(0.0, 1.0)
    mixed = (1.0 - fraction) * decoded + fraction * projected
    return F.normalize(mixed, dim=-1)


def projection_orthogonality_loss(projection_weight: torch.Tensor) -> torch.Tensor:
    """Penalize redundant normalized columns in a feature-by-latent projection."""

    if projection_weight.ndim != 2:
        raise ValueError("projection_weight must be rank-2")
    latent_dim = int(projection_weight.shape[1])
    if latent_dim <= 0:
        return projection_weight.new_zeros(())
    columns = F.normalize(projection_weight.to(dtype=torch.float32), dim=0)
    gram = columns.t() @ columns
    identity = torch.eye(latent_dim, device=gram.device, dtype=gram.dtype)
    return (gram - identity).square().sum() / float(latent_dim)


def feature_reconstruction_loss(
    decoded: torch.Tensor,
    target: torch.Tensor,
    *,
    voxel_indices: torch.Tensor | None = None,
    voxel_balanced: bool = False,
    robust_angular: bool = False,
    angular_huber_beta: float = 0.1,
) -> torch.Tensor:
    """Compute the feature objective with optional angular Huber and voxel balancing.

    Voxel balancing changes only the reduction: observations belonging to the
    same voxel are averaged first, then every unique voxel receives equal
    weight. The per-observation loss and raw targets are otherwise unchanged.
    """

    cosine_distance = 1.0 - F.cosine_similarity(decoded, target, dim=-1)
    if robust_angular:
        beta = float(angular_huber_beta)
        if beta <= 0.0:
            raise ValueError("angular_huber_beta must be positive")
        per_observation = F.smooth_l1_loss(
            cosine_distance.clamp(0.0, 2.0),
            torch.zeros_like(cosine_distance),
            reduction="none",
            beta=beta,
        )
    else:
        per_observation = (
            F.mse_loss(decoded, target, reduction="none").mean(dim=-1)
            + cosine_distance
        )
    if not voxel_balanced:
        return per_observation.mean()
    if voxel_indices is None:
        raise ValueError("voxel_indices are required for voxel-balanced feature loss")
    if voxel_indices.ndim != 1 or int(voxel_indices.shape[0]) != int(per_observation.shape[0]):
        raise ValueError("voxel_indices must be rank-1 and match the observation count")
    if per_observation.numel() == 0:
        return per_observation.sum()

    _, inverse, counts = torch.unique(
        voxel_indices.long(),
        sorted=False,
        return_inverse=True,
        return_counts=True,
    )
    per_voxel_sum = torch.zeros(
        (int(counts.numel()),),
        device=per_observation.device,
        dtype=per_observation.dtype,
    )
    per_voxel_sum.scatter_add_(0, inverse, per_observation)
    return (per_voxel_sum / counts.to(dtype=per_observation.dtype)).mean()


def compressed_prior_reconstruction_loss(
    decoded: torch.Tensor,
    target: torch.Tensor,
    prior: torch.Tensor,
    *,
    observation_weights: torch.Tensor | None = None,
    prior_observation_counts: torch.Tensor | None = None,
    consistency_floor: float = 0.5,
    consistency_power: float = 2.0,
    consistency_min_weight: float = 0.25,
    min_prior_observations: int = 2,
    temporal_weight: float = 0.25,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Raw MSE+cosine supervision stabilized by a detached compressed prior.

    The raw loss is normalized by the sum of reliability weights, preserving
    its overall scale. The full-dimensional prior is only a transient decode
    of the compressed state and is never stored in the voxel map.
    """

    if decoded.shape != target.shape or prior.shape != target.shape:
        raise ValueError("decoded, target, and prior must have matching shapes")
    count = int(target.shape[0])
    if observation_weights is None:
        base_weights = target.new_ones((count,))
    else:
        base_weights = observation_weights.to(device=target.device, dtype=target.dtype).reshape((-1,))
        if int(base_weights.shape[0]) != count:
            raise ValueError("observation_weights must match the observation count")
        base_weights = base_weights.clamp(0.0, 1.0)
    if prior_observation_counts is None:
        has_prior = torch.ones((count,), device=target.device, dtype=torch.bool)
    else:
        counts = prior_observation_counts.to(device=target.device).reshape((-1,))
        if int(counts.shape[0]) != count:
            raise ValueError("prior_observation_counts must match the observation count")
        has_prior = counts >= max(0, int(min_prior_observations))

    with torch.no_grad():
        agreement = F.cosine_similarity(prior, target, dim=-1).clamp(-1.0, 1.0)
        floor = min(max(float(consistency_floor), -0.999), 0.999)
        scaled = ((agreement - floor) / (1.0 - floor)).clamp(0.0, 1.0)
        scaled = scaled.pow(max(0.0, float(consistency_power)))
        minimum = min(max(float(consistency_min_weight), 0.0), 1.0)
        reliability = minimum + (1.0 - minimum) * scaled
        reliability = torch.where(has_prior, reliability, torch.ones_like(reliability))
        raw_weights = base_weights * reliability

    raw_per_observation = F.mse_loss(decoded, target, reduction="none").mean(dim=-1) + (
        1.0 - F.cosine_similarity(decoded, target, dim=-1)
    )
    raw_loss = (raw_weights * raw_per_observation).sum() / raw_weights.sum().clamp_min(1e-8)

    prior_distance = 1.0 - F.cosine_similarity(decoded, prior, dim=-1)
    temporal_gate = has_prior.to(dtype=target.dtype) * (1.0 - reliability)
    temporal_loss = (
        max(0.0, float(temporal_weight))
        * (temporal_gate * prior_distance).mean()
    )
    total = raw_loss + temporal_loss
    stats = {
        "raw_loss": raw_loss,
        "temporal_loss": temporal_loss,
        "mean_reliability": reliability.mean(),
        "mean_raw_weight": raw_weights.mean(),
        "prior_fraction": has_prior.to(dtype=target.dtype).mean(),
        "mean_prior_agreement": torch.where(
            has_prior,
            agreement,
            torch.zeros_like(agreement),
        ).sum()
        / has_prior.to(dtype=target.dtype).sum().clamp_min(1.0),
    }
    return total, stats
