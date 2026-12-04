from __future__ import annotations

import numpy as np


def bytes_to_mb(num_bytes: int | float) -> float:
    return float(num_bytes) / (1024.0 * 1024.0)


def augment_storage_metrics(record: dict[str, object]) -> dict[str, object]:
    enriched = dict(record)
    for bytes_key, mb_key in (
        ("latent_parameter_bytes", "latent_parameter_mb"),
        ("latent_support_index_bytes", "latent_support_index_mb"),
        ("latent_map_storage_bytes", "latent_map_storage_mb"),
    ):
        if bytes_key not in enriched:
            continue
        try:
            enriched[mb_key] = bytes_to_mb(int(enriched[bytes_key]))
        except (TypeError, ValueError):
            continue
    return enriched


def fmt_numeric(
    value: object,
    *,
    digits: int = 3,
    scientific: bool = False,
) -> str:
    if value is None:
        return "na"
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not np.isfinite(numeric):
        return "na"
    if scientific:
        return f"{numeric:.{digits}e}"
    return f"{numeric:.{digits}f}"
