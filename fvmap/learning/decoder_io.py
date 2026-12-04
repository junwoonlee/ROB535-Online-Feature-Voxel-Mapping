from __future__ import annotations

from pathlib import Path

import torch


def _load_torch_payload(path: str | Path) -> object:
    return torch.load(Path(path), map_location="cpu", weights_only=False)


def _extract_tensor(payload: object, candidate_keys: tuple[str, ...], path: Path, label: str) -> torch.Tensor:
    if torch.is_tensor(payload):
        return payload.detach().cpu().to(dtype=torch.float32)
    if isinstance(payload, dict):
        for key in candidate_keys:
            value = payload.get(key)
            if torch.is_tensor(value):
                return value.detach().cpu().to(dtype=torch.float32)
    raise ValueError(f"Could not find a tensor for {label} in {path}")


def load_decoder_payload(path: str | Path) -> dict[str, object]:
    path = Path(path)
    payload = _load_torch_payload(path)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected decoder payload dict in {path}, got {type(payload).__name__}")

    if "projection_weight" in payload and "dictionary_weight" in payload:
        normalized = dict(payload)
        normalized.setdefault("decoder_state_version", 1)
        return normalized

    model_state = payload.get("model_state")
    if not isinstance(model_state, dict):
        raise ValueError(f"Unsupported decoder payload format in {path}")

    projection_weight = model_state.get("projection.weight")
    dictionary_weight = model_state.get("dictionary_learnable.weight")
    if projection_weight is None or dictionary_weight is None:
        raise ValueError(f"Checkpoint {path} is missing projection/dictionary weights")

    return {
        "decoder_state_version": 1,
        "storage_model": payload.get("storage_model", "voxel"),
        "latent_dim": int(payload["latent_dim"]),
        "dictionary_size": int(payload["dictionary_size"]),
        "temperature": float(payload["temperature"]),
        "feature_dim": int(payload.get("feature_dim") or projection_weight.shape[0]),
        "projection_weight": torch.as_tensor(projection_weight, dtype=torch.float32).cpu(),
        "dictionary_weight": torch.as_tensor(dictionary_weight, dtype=torch.float32).cpu(),
        "stream_dictionary": None,
    }


def build_decoder_payload_from_components(
    *,
    projection_path: str | Path,
    dictionary_path: str | Path,
    latent_dim: int,
    dictionary_size: int,
    temperature: float,
    storage_model: str,
) -> dict[str, object]:
    projection_path = Path(projection_path)
    dictionary_path = Path(dictionary_path)

    projection_weight = _extract_tensor(
        _load_torch_payload(projection_path),
        ("projection_weight", "projection.weight", "weight"),
        projection_path,
        "projection matrix",
    )
    dictionary_weight = _extract_tensor(
        _load_torch_payload(dictionary_path),
        ("dictionary_weight", "dictionary_learnable.weight", "weight"),
        dictionary_path,
        "dictionary",
    )

    if projection_weight.ndim != 2:
        raise ValueError(
            f"Projection matrix in {projection_path} must be rank-2, got shape {tuple(projection_weight.shape)}"
        )
    if dictionary_weight.ndim != 2:
        raise ValueError(
            f"Dictionary tensor in {dictionary_path} must be rank-2, got shape {tuple(dictionary_weight.shape)}"
        )
    if int(projection_weight.shape[1]) != int(latent_dim):
        raise ValueError(
            "Projection matrix latent dimension "
            f"{int(projection_weight.shape[1])} does not match requested latent_dim {latent_dim}"
        )
    if int(dictionary_weight.shape[0]) != int(dictionary_size):
        raise ValueError(
            "Dictionary row count "
            f"{int(dictionary_weight.shape[0])} does not match requested dictionary_size {dictionary_size}"
        )
    if int(dictionary_weight.shape[1]) != int(projection_weight.shape[0]):
        raise ValueError(
            "Dictionary feature dimension "
            f"{int(dictionary_weight.shape[1])} does not match projection output dim {int(projection_weight.shape[0])}"
        )

    return {
        "decoder_state_version": 1,
        "storage_model": str(storage_model),
        "latent_dim": int(latent_dim),
        "dictionary_size": int(dictionary_size),
        "temperature": float(temperature),
        "feature_dim": int(projection_weight.shape[0]),
        "projection_weight": projection_weight,
        "dictionary_weight": dictionary_weight,
        "stream_dictionary": dictionary_weight.detach().clone(),
    }
