from __future__ import annotations

from typing import Any

import numpy as np


def depth_incidence_weights(
    depth_m: np.ndarray,
    pixels_xy: np.ndarray,
    *,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    neighbor_offset: int = 2,
    min_weight: float = 0.35,
    power: float = 1.0,
) -> np.ndarray:
    """Estimate a front-facing observation weight from local depth geometry.

    Invalid finite-difference neighborhoods receive a neutral weight of one so
    missing depth does not silently remove otherwise valid observations.
    """

    depth = np.asarray(depth_m, dtype=np.float32)
    pixels = np.asarray(pixels_xy, dtype=np.float32).reshape((-1, 2))
    count = int(pixels.shape[0])
    if count == 0:
        return np.zeros((0,), dtype=np.float32)
    if depth.ndim != 2:
        raise ValueError(f"depth_m must be rank-2, got {depth.shape}")
    if fx <= 0.0 or fy <= 0.0:
        return np.ones((count,), dtype=np.float32)

    height, width = depth.shape
    offset = max(1, int(neighbor_offset))
    x = np.rint(pixels[:, 0]).astype(np.int64)
    y = np.rint(pixels[:, 1]).astype(np.int64)
    interior = (
        (x >= offset)
        & (x < width - offset)
        & (y >= offset)
        & (y < height - offset)
    )
    weights = np.ones((count,), dtype=np.float32)
    rows = np.flatnonzero(interior)
    if rows.size == 0:
        return weights

    xr = x[rows]
    yr = y[rows]
    zc = depth[yr, xr]
    zl = depth[yr, xr - offset]
    zr = depth[yr, xr + offset]
    zu = depth[yr - offset, xr]
    zd = depth[yr + offset, xr]
    valid = (
        np.isfinite(zc)
        & np.isfinite(zl)
        & np.isfinite(zr)
        & np.isfinite(zu)
        & np.isfinite(zd)
        & (zc > 0.0)
        & (zl > 0.0)
        & (zr > 0.0)
        & (zu > 0.0)
        & (zd > 0.0)
    )
    if not bool(valid.any()):
        return weights

    def _camera_points(px: np.ndarray, py: np.ndarray, z: np.ndarray) -> np.ndarray:
        return np.stack(
            [
                (px.astype(np.float32) - float(cx)) * z / float(fx),
                (py.astype(np.float32) - float(cy)) * z / float(fy),
                z,
            ],
            axis=1,
        )

    p_center = _camera_points(xr, yr, zc)
    p_left = _camera_points(xr - offset, yr, zl)
    p_right = _camera_points(xr + offset, yr, zr)
    p_up = _camera_points(xr, yr - offset, zu)
    p_down = _camera_points(xr, yr + offset, zd)
    tangent_x = p_right - p_left
    tangent_y = p_down - p_up
    normals = np.cross(tangent_x, tangent_y)
    normal_norm = np.linalg.norm(normals, axis=1)
    ray_norm = np.linalg.norm(p_center, axis=1)
    reliable = valid & (normal_norm > 1e-8) & (ray_norm > 1e-8)
    if bool(reliable.any()):
        cosine = np.abs(
            np.sum(normals[reliable] * p_center[reliable], axis=1)
            / (normal_norm[reliable] * ray_norm[reliable])
        )
        lower = float(np.clip(min_weight, 0.0, 1.0))
        powered = np.clip(cosine, 0.0, 1.0) ** max(0.0, float(power))
        weights[rows[reliable]] = lower + (1.0 - lower) * powered.astype(np.float32)
    return weights


def sam_mask_interior_weights(
    masks: Any,
    pixels_xy: np.ndarray,
    image_shape: tuple[int, int] | tuple[int, int, int],
    *,
    min_weight: float = 0.35,
    grid_size: int = 128,
    kernel_size: int = 9,
) -> np.ndarray:
    """Return cheap label-free confidence weights for SAM-mask interiors.

    The maximum local mask occupancy across masks is used, so overlapping SAM
    proposals do not suppress a pixel. Pixels outside all masks retain a small
    weight because structural/background semantics remain useful in Replica.
    """

    pixels = np.asarray(pixels_xy, dtype=np.float32).reshape((-1, 2))
    count = int(pixels.shape[0])
    if count == 0:
        return np.zeros((0,), dtype=np.float32)
    if masks is None:
        return np.ones((count,), dtype=np.float32)

    try:
        import torch
        import torch.nn.functional as F
    except ImportError:
        return np.ones((count,), dtype=np.float32)

    mask_tensor = torch.as_tensor(masks)
    if mask_tensor.numel() == 0:
        return np.ones((count,), dtype=np.float32)
    if mask_tensor.ndim == 4 and int(mask_tensor.shape[1]) == 1:
        mask_tensor = mask_tensor[:, 0]
    if mask_tensor.ndim != 3:
        return np.ones((count,), dtype=np.float32)

    size = max(16, int(grid_size))
    kernel = max(1, int(kernel_size))
    if kernel % 2 == 0:
        kernel += 1
    with torch.no_grad():
        source_h, source_w = int(mask_tensor.shape[-2]), int(mask_tensor.shape[-1])
        stride_h = max(1, source_h // size)
        stride_w = max(1, source_w // size)
        coarse_masks = mask_tensor[:, ::stride_h, ::stride_w]
        small_masks = F.interpolate(
            coarse_masks[:, None].to(dtype=torch.float32),
            size=(size, size),
            mode="nearest",
        )
        local_support = F.avg_pool2d(
            small_masks,
            kernel_size=kernel,
            stride=1,
            padding=kernel // 2,
        )
        confidence = (local_support * small_masks).amax(dim=0)

        height, width = int(image_shape[0]), int(image_shape[1])
        coords = torch.as_tensor(pixels, device=confidence.device, dtype=torch.float32)
        x = (coords[:, 0] / max(width - 1, 1)) * 2.0 - 1.0
        y = (coords[:, 1] / max(height - 1, 1)) * 2.0 - 1.0
        grid = torch.stack([x, y], dim=-1).view(1, -1, 1, 2)
        sampled = F.grid_sample(
            confidence[None],
            grid,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=True,
        ).reshape((-1,))
        lower = float(np.clip(min_weight, 0.0, 1.0))
        sampled = lower + (1.0 - lower) * sampled.clamp(0.0, 1.0)
        return sampled.detach().cpu().numpy().astype(np.float32, copy=False)


def combine_observation_weights(*weights: np.ndarray) -> np.ndarray:
    arrays = [np.asarray(value, dtype=np.float32).reshape((-1,)) for value in weights]
    if not arrays:
        return np.zeros((0,), dtype=np.float32)
    size = int(arrays[0].shape[0])
    if any(int(value.shape[0]) != size for value in arrays):
        raise ValueError("All observation-weight arrays must have the same length")
    combined = np.ones((size,), dtype=np.float32)
    for value in arrays:
        combined *= np.clip(value, 0.0, 1.0)
    return combined
