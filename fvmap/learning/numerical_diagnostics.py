from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def _safe_float(value: torch.Tensor | float | int) -> float:
    if isinstance(value, torch.Tensor):
        return float(value.detach().item())
    return float(value)


def _sample_row_indices(num_rows: int, max_rows: int, device: torch.device) -> torch.Tensor:
    total = max(0, int(num_rows))
    limit = max(1, int(max_rows))
    if total <= limit:
        return torch.arange(total, device=device, dtype=torch.long)
    ids = torch.linspace(0, total - 1, steps=limit, device=device)
    return ids.round().to(dtype=torch.long)


def _sample_rows(matrix: torch.Tensor, max_rows: int) -> torch.Tensor:
    if matrix.ndim < 2:
        return matrix
    ids = _sample_row_indices(int(matrix.shape[0]), max_rows=max_rows, device=matrix.device)
    return matrix.index_select(0, ids)


def _svd_stats(matrix: torch.Tensor, prefix: str, rank_rtol: float = 1e-5) -> dict[str, float | int | None]:
    stats: dict[str, float | int | None] = {
        f"{prefix}_rows": int(matrix.shape[0]) if matrix.ndim >= 1 else 0,
        f"{prefix}_cols": int(matrix.shape[1]) if matrix.ndim >= 2 else 0,
        f"{prefix}_rank": 0,
        f"{prefix}_rank_frac": 0.0,
        f"{prefix}_effective_rank": 0.0,
        f"{prefix}_sv_max": 0.0,
        f"{prefix}_sv_min": 0.0,
        f"{prefix}_sv_min_nonzero": None,
        f"{prefix}_cond": None,
    }
    if matrix.ndim != 2 or matrix.numel() == 0:
        return stats

    singular_values = torch.linalg.svdvals(matrix)
    if singular_values.numel() == 0:
        return stats

    s_max = _safe_float(singular_values[0])
    if s_max <= 0.0:
        return stats

    tol = max(float(rank_rtol) * s_max, 1e-12)
    rank = int((singular_values > tol).sum().item())
    min_dim = max(1, min(int(matrix.shape[0]), int(matrix.shape[1])))
    stats[f"{prefix}_rank"] = rank
    stats[f"{prefix}_rank_frac"] = float(rank) / float(min_dim)
    stats[f"{prefix}_sv_max"] = s_max
    stats[f"{prefix}_sv_min"] = _safe_float(singular_values[-1])
    if rank > 0:
        min_nonzero = _safe_float(singular_values[rank - 1])
        stats[f"{prefix}_sv_min_nonzero"] = min_nonzero
        stats[f"{prefix}_cond"] = (s_max / min_nonzero) if min_nonzero > 0.0 else None

    sv_sum = float(singular_values.sum().item())
    if sv_sum > 0.0:
        probs = singular_values / sv_sum
        entropy = -(probs * torch.log(torch.clamp(probs, min=1e-12))).sum()
        stats[f"{prefix}_effective_rank"] = float(torch.exp(entropy).item())
    return stats


def _series_stats(values: torch.Tensor) -> tuple[float | None, float | None, float | None]:
    if values.numel() == 0:
        return None, None, None
    return (
        float(values.mean().item()),
        float(values.min().item()),
        float(values.max().item()),
    )


def _batched_operator_stats(
    matrices: torch.Tensor,
    prefix: str,
    *,
    rank_rtol: float = 1e-5,
    stack_max_rows: int = 4096,
) -> dict[str, float | int | None]:
    stats: dict[str, float | int | None] = {
        f"{prefix}_samples": int(matrices.shape[0]) if matrices.ndim == 3 else 0,
        f"{prefix}_input_dim": int(matrices.shape[1]) if matrices.ndim == 3 else 0,
        f"{prefix}_output_dim": int(matrices.shape[2]) if matrices.ndim == 3 else 0,
        f"{prefix}_rank_mean": 0.0,
        f"{prefix}_rank_min": 0,
        f"{prefix}_rank_max": 0,
        f"{prefix}_rank_frac_mean": 0.0,
        f"{prefix}_effective_rank_mean": 0.0,
        f"{prefix}_effective_rank_min": 0.0,
        f"{prefix}_effective_rank_max": 0.0,
        f"{prefix}_sv_max_mean": 0.0,
        f"{prefix}_sv_min_mean": 0.0,
        f"{prefix}_sv_min_nonzero_mean": None,
        f"{prefix}_cond_mean": None,
        f"{prefix}_cond_median": None,
        f"{prefix}_cond_max": None,
        f"{prefix}_cond_finite_fraction": 0.0,
    }
    if matrices.ndim != 3 or matrices.numel() == 0:
        return stats

    singular_values = torch.linalg.svdvals(matrices)
    if singular_values.numel() == 0:
        return stats

    s_max = singular_values[:, 0]
    tol = torch.clamp(s_max * float(rank_rtol), min=1e-12)
    rank = (singular_values > tol.unsqueeze(-1)).sum(dim=-1)
    min_dim = max(1, min(int(matrices.shape[1]), int(matrices.shape[2])))
    rank_frac = rank.to(dtype=torch.float32) / float(min_dim)
    sv_sum = singular_values.sum(dim=-1)
    probs = singular_values / torch.clamp(sv_sum.unsqueeze(-1), min=1e-12)
    entropy = -(probs * torch.log(torch.clamp(probs, min=1e-12))).sum(dim=-1)
    effective_rank = torch.exp(entropy)
    sv_min = singular_values[:, -1]

    min_nonzero = torch.full_like(s_max, float("nan"))
    has_rank = rank > 0
    if bool(has_rank.any()):
        row_ids = torch.nonzero(has_rank, as_tuple=False).squeeze(-1)
        nz_ids = (rank.index_select(0, row_ids) - 1).to(dtype=torch.long)
        min_nonzero[row_ids] = singular_values.index_select(0, row_ids).gather(1, nz_ids.unsqueeze(-1)).squeeze(-1)

    finite_min_nonzero = min_nonzero[torch.isfinite(min_nonzero)]
    cond = torch.full_like(s_max, float("nan"))
    valid_cond = torch.isfinite(min_nonzero) & (min_nonzero > 0.0)
    if bool(valid_cond.any()):
        cond[valid_cond] = s_max[valid_cond] / min_nonzero[valid_cond]

    rank_mean, rank_min, rank_max = _series_stats(rank.to(dtype=torch.float32))
    eff_mean, eff_min, eff_max = _series_stats(effective_rank)
    sv_max_mean, _, _ = _series_stats(s_max)
    sv_min_mean, _, _ = _series_stats(sv_min)
    _, _, _ = _series_stats(rank_frac)
    stats[f"{prefix}_rank_mean"] = 0.0 if rank_mean is None else rank_mean
    stats[f"{prefix}_rank_min"] = 0 if rank_min is None else int(round(rank_min))
    stats[f"{prefix}_rank_max"] = 0 if rank_max is None else int(round(rank_max))
    stats[f"{prefix}_rank_frac_mean"] = float(rank_frac.mean().item()) if rank_frac.numel() > 0 else 0.0
    stats[f"{prefix}_effective_rank_mean"] = 0.0 if eff_mean is None else eff_mean
    stats[f"{prefix}_effective_rank_min"] = 0.0 if eff_min is None else eff_min
    stats[f"{prefix}_effective_rank_max"] = 0.0 if eff_max is None else eff_max
    stats[f"{prefix}_sv_max_mean"] = 0.0 if sv_max_mean is None else sv_max_mean
    stats[f"{prefix}_sv_min_mean"] = 0.0 if sv_min_mean is None else sv_min_mean
    if finite_min_nonzero.numel() > 0:
        stats[f"{prefix}_sv_min_nonzero_mean"] = float(finite_min_nonzero.mean().item())

    finite_cond = cond[torch.isfinite(cond)]
    stats[f"{prefix}_cond_finite_fraction"] = float(finite_cond.numel()) / float(max(1, cond.numel()))
    if finite_cond.numel() > 0:
        stats[f"{prefix}_cond_mean"] = float(finite_cond.mean().item())
        stats[f"{prefix}_cond_median"] = float(finite_cond.median().item())
        stats[f"{prefix}_cond_max"] = float(finite_cond.max().item())

    stats.update(_svd_stats(matrices.mean(dim=0), f"{prefix}_mean", rank_rtol=rank_rtol))
    stack = matrices.reshape(-1, matrices.shape[-1])
    stack = _sample_rows(stack, max_rows=stack_max_rows)
    stats.update(_svd_stats(stack, f"{prefix}_stack", rank_rtol=rank_rtol))
    return stats


def _decoder_forward_state(
    latent: torch.Tensor,
    projection: torch.Tensor,
    dictionary: torch.Tensor,
    temperature: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    projected_raw = latent @ projection.t()
    projected = F.normalize(projected_raw, dim=-1)
    dictionary_normalized = F.normalize(dictionary, dim=-1)
    similarity = projected @ dictionary_normalized.t()
    assignments = torch.softmax(similarity / max(float(temperature), 1e-6), dim=-1)
    decoded = assignments @ dictionary
    return projected_raw, dictionary_normalized, assignments, decoded


def _decoder_local_linear_operator(
    latent: torch.Tensor,
    projection: torch.Tensor,
    dictionary: torch.Tensor,
    dictionary_normalized: torch.Tensor,
    projected_raw: torch.Tensor,
    assignments: torch.Tensor,
    decoded: torch.Tensor,
    temperature: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    if latent.ndim != 2:
        raise ValueError("latent must be rank-2")
    if latent.shape[0] == 0:
        empty_operator = torch.zeros(
            (0, projection.shape[1], dictionary.shape[1]),
            dtype=torch.float32,
            device=latent.device,
        )
        return empty_operator, torch.zeros((0, dictionary.shape[1]), dtype=torch.float32, device=latent.device)

    input_dim = int(latent.shape[1])
    feature_dim = int(dictionary.shape[1])
    dictionary_size = int(dictionary.shape[0])
    target_rows = 2_500_000
    chunk = max(1, min(int(latent.shape[0]), target_rows // max(1, input_dim * (feature_dim + dictionary_size))))
    projection_t = projection.t().contiguous()
    local_ops: list[torch.Tensor] = []
    linear_predictions: list[torch.Tensor] = []
    eps = 1e-12
    temp = max(float(temperature), 1e-6)

    for start in range(0, int(latent.shape[0]), chunk):
        stop = min(int(latent.shape[0]), start + chunk)
        latent_chunk = latent[start:stop]
        raw_chunk = projected_raw[start:stop]
        assignment_chunk = assignments[start:stop]
        decoded_chunk = decoded[start:stop]

        norms = torch.linalg.norm(raw_chunk, dim=-1)
        safe_norms = torch.clamp(norms, min=eps)
        base = projection_t.unsqueeze(0) / safe_norms.view(-1, 1, 1)
        projected_pullback = base.clone()
        normalized_mask = norms > eps
        if bool(normalized_mask.any()):
            wt_z = torch.einsum("bf,df->bd", raw_chunk[normalized_mask], projection_t)
            correction = torch.einsum("bd,bf->bdf", wt_z, raw_chunk[normalized_mask])
            correction = correction / safe_norms[normalized_mask].pow(3).view(-1, 1, 1)
            projected_pullback[normalized_mask] = projected_pullback[normalized_mask] - correction

        attention_pullback = torch.einsum("bdf,kf->bdk", projected_pullback, dictionary_normalized)
        weighted_attention_pullback = attention_pullback * assignment_chunk.unsqueeze(1)
        centered_dictionary = torch.einsum("bdk,kf->bdf", weighted_attention_pullback, dictionary)
        mean_dictionary = weighted_attention_pullback.sum(dim=-1).unsqueeze(-1) * decoded_chunk.unsqueeze(1)
        local_operator = (centered_dictionary - mean_dictionary) / temp

        local_ops.append(local_operator)
        linear_predictions.append(torch.einsum("bd,bdf->bf", latent_chunk, local_operator))

    return torch.cat(local_ops, dim=0), torch.cat(linear_predictions, dim=0)


def compute_decoder_local_operator(
    latent_batch: torch.Tensor,
    projection_weight: torch.Tensor,
    dictionary_weight: torch.Tensor,
    temperature: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    latent = torch.as_tensor(latent_batch, dtype=torch.float32)
    projection = torch.as_tensor(projection_weight, dtype=torch.float32)
    dictionary = torch.as_tensor(dictionary_weight, dtype=torch.float32)
    projected_raw, dictionary_normalized, assignments, decoded = _decoder_forward_state(
        latent=latent,
        projection=projection,
        dictionary=dictionary,
        temperature=temperature,
    )
    local_operator, _ = _decoder_local_linear_operator(
        latent=latent,
        projection=projection,
        dictionary=dictionary,
        dictionary_normalized=dictionary_normalized,
        projected_raw=projected_raw,
        assignments=assignments,
        decoded=decoded,
        temperature=temperature,
    )
    return local_operator, decoded, assignments


def decoder_operator_spectral_regularizer(
    local_operator: torch.Tensor,
    *,
    structural_nullity: int = 1,
    eps: float = 1e-8,
) -> tuple[torch.Tensor, dict[str, float]]:
    if local_operator.ndim != 3:
        raise ValueError("local_operator must be rank-3")
    if local_operator.numel() == 0:
        zero = torch.zeros((), dtype=torch.float32, device=local_operator.device)
        return zero, {
            "a_reg_entropy_gap": 0.0,
            "a_reg_effective_rank_frac": 0.0,
            "a_reg_min_sv_ratio": 0.0,
            "a_reg_active_dims": 0.0,
        }

    singular_values = torch.linalg.svdvals(local_operator)
    max_rank = min(int(local_operator.shape[1]), int(local_operator.shape[2]))
    active_dims = max(1, max_rank - max(0, int(structural_nullity)))
    active_sv = singular_values[:, :active_dims]
    sv_sum = torch.clamp(active_sv.sum(dim=-1, keepdim=True), min=float(eps))
    probs = active_sv / sv_sum
    entropy = -(probs * torch.log(torch.clamp(probs, min=float(eps)))).sum(dim=-1)
    max_entropy = math.log(max(2, active_dims)) if active_dims > 1 else 0.0
    entropy_gap = (
        torch.zeros_like(entropy)
        if active_dims <= 1
        else (torch.as_tensor(max_entropy, dtype=entropy.dtype, device=entropy.device) - entropy)
    )
    effective_rank_frac = torch.exp(entropy) / float(max(1, active_dims))
    min_sv_ratio = active_sv[:, -1] / torch.clamp(active_sv[:, 0], min=float(eps))
    loss = entropy_gap.mean()
    return loss, {
        "a_reg_entropy_gap": float(entropy_gap.mean().detach().item()),
        "a_reg_effective_rank_frac": float(effective_rank_frac.mean().detach().item()),
        "a_reg_min_sv_ratio": float(min_sv_ratio.mean().detach().item()),
        "a_reg_active_dims": float(active_dims),
    }


@torch.no_grad()
def analyze_decoder_numerics(
    latent_batch: torch.Tensor,
    gt_features: torch.Tensor,
    projection_weight: torch.Tensor,
    dictionary_weight: torch.Tensor,
    temperature: float,
    *,
    max_samples: int = 2048,
    assignment_topk: int = 8,
    rank_rtol: float = 1e-5,
) -> dict[str, float | int | None]:
    latent = torch.as_tensor(latent_batch, dtype=torch.float32).detach()
    features = torch.as_tensor(gt_features, dtype=torch.float32).detach()
    projection = torch.as_tensor(projection_weight, dtype=torch.float32).detach()
    dictionary = torch.as_tensor(dictionary_weight, dtype=torch.float32).detach()

    if latent.ndim != 2 or features.ndim != 2 or projection.ndim != 2 or dictionary.ndim != 2:
        raise ValueError("Decoder numerical diagnostics expect rank-2 tensors")
    if latent.shape[0] != features.shape[0]:
        raise ValueError(
            f"latent_batch and gt_features must share the same row count, got {latent.shape[0]} and {features.shape[0]}"
        )
    if latent.shape[0] == 0:
        return {
            "diagnostic_samples": 0,
            "diagnostic_assignment_topk": int(max(1, assignment_topk)),
            "residual_rel_l2": 0.0,
            "decoded_rel_l2": 0.0,
            "local_linear_rel_l2": 0.0,
            "cosine_mean": 0.0,
        }

    sample_ids = _sample_row_indices(int(latent.shape[0]), max_rows=max_samples, device=latent.device)
    latent = latent.index_select(0, sample_ids).cpu()
    features = features.index_select(0, sample_ids.to(features.device)).cpu()
    projection = projection.cpu()
    dictionary = dictionary.cpu()
    projected_raw, dictionary_normalized, assignments, decoded = _decoder_forward_state(
        latent=latent,
        projection=projection,
        dictionary=dictionary,
        temperature=temperature,
    )

    diff = decoded - features
    feature_norm = float(torch.linalg.norm(features).item())
    residual_norm = float(torch.linalg.norm(diff).item())
    residual_rel_l2 = residual_norm / max(feature_norm, 1e-12)
    cosine_mean = float(F.cosine_similarity(decoded, features, dim=-1).mean().item())

    local_operator, local_linear_prediction = _decoder_local_linear_operator(
        latent=latent,
        projection=projection,
        dictionary=dictionary,
        dictionary_normalized=dictionary_normalized,
        projected_raw=projected_raw,
        assignments=assignments,
        decoded=decoded,
        temperature=temperature,
    )
    local_linear_diff = local_linear_prediction - features
    local_linear_residual_norm = float(torch.linalg.norm(local_linear_diff).item())
    local_linear_rel_l2 = local_linear_residual_norm / max(feature_norm, 1e-12)
    local_linear_cosine_mean = float(F.cosine_similarity(local_linear_prediction, features, dim=-1).mean().item())

    k = min(max(1, int(assignment_topk)), int(assignments.shape[1]))
    top_vals, top_ids = torch.topk(assignments, k=k, dim=1)
    sparse_assignments = torch.zeros_like(assignments)
    sparse_assignments.scatter_(1, top_ids, top_vals)
    sparse_assignments = sparse_assignments / torch.clamp(sparse_assignments.sum(dim=1, keepdim=True), min=1e-12)
    active_mask = sparse_assignments.sum(dim=0) > 1e-8
    active_assignments = sparse_assignments[:, active_mask]

    assignment_entropy = -(assignments * torch.log(torch.clamp(assignments, min=1e-12))).sum(dim=1)
    assignment_entropy = assignment_entropy / math.log(max(2, int(assignments.shape[1])))
    top1_mass = assignments.max(dim=1).values

    stats: dict[str, float | int | None] = {
        "diagnostic_samples": int(latent.shape[0]),
        "diagnostic_assignment_topk": int(k),
        "residual_rel_l2": float(residual_rel_l2),
        "residual_rmse": float(torch.sqrt(torch.mean(diff * diff)).item()),
        "cosine_mean": float(cosine_mean),
        "decoded_rel_l2": float(residual_rel_l2),
        "decoded_rmse": float(torch.sqrt(torch.mean(diff * diff)).item()),
        "decoded_cosine_mean": float(cosine_mean),
        "local_linear_rel_l2": float(local_linear_rel_l2),
        "local_linear_rmse": float(torch.sqrt(torch.mean(local_linear_diff * local_linear_diff)).item()),
        "local_linear_cosine_mean": float(local_linear_cosine_mean),
        "assignment_entropy_mean": float(assignment_entropy.mean().item()),
        "assignment_top1_mass_mean": float(top1_mass.mean().item()),
        "assignment_active_cols": int(active_assignments.shape[1]),
        "assignment_active_col_fraction": float(active_assignments.shape[1]) / float(max(1, assignments.shape[1])),
        "assignment_ls_underdetermined": int(active_assignments.shape[1] > active_assignments.shape[0]),
    }
    stats.update(_svd_stats(latent, "latent_batch", rank_rtol=rank_rtol))
    stats.update(_svd_stats(features, "feature_batch", rank_rtol=rank_rtol))
    stats.update(_svd_stats(projection, "projection", rank_rtol=rank_rtol))
    stats.update(_svd_stats(active_assignments, "assignment_ls", rank_rtol=rank_rtol))
    stats.update(_batched_operator_stats(local_operator, "local_operator", rank_rtol=rank_rtol))
    return stats
