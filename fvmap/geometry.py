from __future__ import annotations

import numpy as np

from fvmap.config import CameraIntrinsics


def _depth_image_to_meters(depth_image: np.ndarray, intrinsics: CameraIntrinsics) -> np.ndarray:
    if depth_image.ndim != 2:
        raise ValueError(f"Expected depth image with shape [H, W], got {depth_image.shape}")
    return depth_image.astype(np.float32) / float(intrinsics.depth_scale)


def backproject_depth(
    depth_image: np.ndarray,
    intrinsics: CameraIntrinsics,
    stride: int = 1,
    depth_min: float = 0.1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    stride = max(1, int(stride))
    depth_m = _depth_image_to_meters(depth_image, intrinsics)
    height, width = depth_image.shape
    vv, uu = np.mgrid[0:height:stride, 0:width:stride]
    z = depth_m[vv, uu]
    valid = (z > float(depth_min)) & (z <= float(intrinsics.depth_trunc))

    if not np.any(valid):
        return (
            np.zeros((0, 3), dtype=np.float32),
            np.zeros((0, 2), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
        )

    u = uu[valid].astype(np.float32)
    v = vv[valid].astype(np.float32)
    z = z[valid]
    x = ((u - float(intrinsics.cx)) / float(intrinsics.fx)) * z
    y = ((v - float(intrinsics.cy)) / float(intrinsics.fy)) * z

    points_cam = np.stack([x, y, z], axis=-1).astype(np.float32)
    pixels_xy = np.stack([u, v], axis=-1).astype(np.float32)
    return points_cam, pixels_xy, z.astype(np.float32)


def _dilate_bool_mask(mask: np.ndarray, radius: int) -> np.ndarray:
    radius = max(0, int(radius))
    mask_bool = np.asarray(mask, dtype=bool)
    if radius == 0 or mask_bool.size == 0 or not bool(mask_bool.any()):
        return mask_bool.copy()

    height, width = mask_bool.shape
    padded = np.pad(mask_bool, radius, mode="constant", constant_values=False)
    dilated = np.zeros_like(mask_bool, dtype=bool)
    kernel_size = radius * 2 + 1
    for dy in range(kernel_size):
        for dx in range(kernel_size):
            dilated |= padded[dy : dy + height, dx : dx + width]
    return dilated


def depth_edge_keep_mask(
    depth_image: np.ndarray,
    intrinsics: CameraIntrinsics,
    *,
    depth_min: float = 0.1,
    abs_threshold_m: float = 0.08,
    rel_threshold: float = 0.03,
    dilation_px: int = 1,
) -> np.ndarray:
    """Return valid depth pixels that are not near a depth discontinuity."""

    depth_m = _depth_image_to_meters(depth_image, intrinsics)
    valid = np.isfinite(depth_m) & (depth_m > float(depth_min)) & (depth_m <= float(intrinsics.depth_trunc))
    if not bool(valid.any()):
        return np.zeros_like(valid, dtype=bool)

    abs_threshold = max(0.0, float(abs_threshold_m))
    rel_threshold = max(0.0, float(rel_threshold))
    edge = np.zeros_like(valid, dtype=bool)

    neighbor_offsets = (
        (-1, -1),
        (-1, 0),
        (-1, 1),
        (0, -1),
        (0, 1),
        (1, -1),
        (1, 0),
        (1, 1),
    )
    height, width = depth_m.shape
    for dy, dx in neighbor_offsets:
        y0 = max(0, dy)
        y1 = min(height, height + dy)
        x0 = max(0, dx)
        x1 = min(width, width + dx)
        ny0 = y0 - dy
        ny1 = y1 - dy
        nx0 = x0 - dx
        nx1 = x1 - dx

        center = depth_m[y0:y1, x0:x1]
        neighbor = depth_m[ny0:ny1, nx0:nx1]
        pair_valid = valid[y0:y1, x0:x1] & valid[ny0:ny1, nx0:nx1]
        threshold = np.maximum(abs_threshold, rel_threshold * np.minimum(center, neighbor))
        jump = pair_valid & (np.abs(center - neighbor) > threshold)
        if bool(jump.any()):
            edge[y0:y1, x0:x1] |= jump
            edge[ny0:ny1, nx0:nx1] |= jump

    if dilation_px > 0:
        edge = _dilate_bool_mask(edge, int(dilation_px))
    return valid & ~edge


def transform_points(c2w: np.ndarray, points_cam: np.ndarray) -> np.ndarray:
    if points_cam.size == 0:
        return np.zeros((0, 3), dtype=np.float32)
    rotation = c2w[:3, :3].astype(np.float32)
    translation = c2w[:3, 3].astype(np.float32)
    return (points_cam @ rotation.T + translation[None, :]).astype(np.float32)


def voxel_centers_from_ijk(ijk: np.ndarray, voxel_size: float, origin: np.ndarray) -> np.ndarray:
    return origin[None, :] + ijk.astype(np.float32) * float(voxel_size)
