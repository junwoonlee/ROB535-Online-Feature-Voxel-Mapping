from __future__ import annotations

import logging
import os
from pathlib import Path

import numpy as np
import torch


LOGGER = logging.getLogger(__name__)
_TORCHVISION_NMS_WARNED = False
_ULTRALYTICS_NO_FUSE_PATCHED = False


def _tensor_storage_mb(tensor: torch.Tensor | None) -> float:
    if tensor is None:
        return 0.0
    return float(tensor.numel() * tensor.element_size()) / (1024.0 * 1024.0)


def erode_boolean_masks(masks: torch.Tensor | None, erosion_px: int = 0) -> torch.Tensor | None:
    if masks is None:
        return None
    radius = max(0, int(erosion_px))
    mask_tensor = masks.bool() if torch.is_tensor(masks) else torch.as_tensor(masks, dtype=torch.bool)
    if radius == 0 or mask_tensor.numel() == 0:
        return mask_tensor.clone()

    import torch.nn.functional as F

    original_ndim = int(mask_tensor.ndim)
    if original_ndim == 2:
        working = mask_tensor[None, None]
    elif original_ndim == 3:
        working = mask_tensor[:, None]
    elif original_ndim == 4 and int(mask_tensor.shape[1]) == 1:
        working = mask_tensor
    else:
        raise ValueError(f"Expected masks with shape (H, W), (N, H, W), or (N, 1, H, W), got {tuple(mask_tensor.shape)}")

    inverse = (~working).to(dtype=torch.float32)
    inverse = F.pad(inverse, (radius, radius, radius, radius), mode="constant", value=1.0)
    pooled_inverse = F.max_pool2d(inverse, kernel_size=radius * 2 + 1, stride=1)
    eroded = pooled_inverse <= 0.0

    if original_ndim == 2:
        return eroded[0, 0]
    if original_ndim == 3:
        return eroded[:, 0]
    return eroded


def prepare_sam_masks_for_pooling(
    masks: torch.Tensor | None,
    erosion_px: int = 0,
    *,
    debug_info: dict[str, object] | None = None,
) -> torch.Tensor | None:
    radius = max(0, int(erosion_px))
    raw_count = 0
    if masks is not None:
        raw_count = 1 if int(masks.ndim) == 2 else int(masks.shape[0])
    if debug_info is not None:
        debug_info["sam_mask_erosion_px"] = radius
        debug_info["sam_mask_count_raw"] = raw_count
    if masks is None:
        if debug_info is not None:
            debug_info["sam_mask_count_after_erosion"] = 0
            debug_info["sam_mask_dropped_by_erosion"] = 0
            debug_info["sam_mask_empty_after_erosion"] = False
        return None

    eroded = erode_boolean_masks(masks, radius)
    if eroded is None:
        return None
    if eroded.ndim == 2:
        eroded = eroded[None]
    if eroded.ndim == 4 and int(eroded.shape[1]) == 1:
        eroded = eroded[:, 0]
    if eroded.ndim != 3:
        raise ValueError(f"Expected prepared SAM masks with shape (N, H, W), got {tuple(eroded.shape)}")

    if eroded.shape[0] > 0:
        keep = eroded.reshape(int(eroded.shape[0]), -1).any(dim=1)
        dropped = int((~keep).sum().item())
        if dropped > 0:
            eroded = eroded[keep]
    else:
        dropped = 0

    if debug_info is not None:
        debug_info["sam_mask_count_after_erosion"] = int(eroded.shape[0])
        debug_info["sam_mask_dropped_by_erosion"] = dropped
        debug_info["sam_mask_empty_after_erosion"] = bool(raw_count > 0 and eroded.shape[0] == 0)
    return eroded


def _prepare_maskclip_onnx_import() -> None:
    # Newer setuptools versions no longer expose ``pkg_resources.packaging``.
    import sys
    import types

    import packaging
    import packaging.version

    try:
        import pkg_resources
    except ModuleNotFoundError:
        pkg_resources = types.ModuleType("pkg_resources")
        pkg_resources.packaging = packaging
        pkg_resources.parse_version = packaging.version.parse
        sys.modules["pkg_resources"] = pkg_resources
        return

    if not hasattr(pkg_resources, "packaging"):
        pkg_resources.packaging = packaging
    if not hasattr(pkg_resources, "parse_version"):
        pkg_resources.parse_version = packaging.version.parse


def _torchvision_nms_fallback(boxes, scores, iou_threshold: float):
    import torch

    if boxes.numel() == 0:
        return torch.empty((0,), dtype=torch.int64, device=boxes.device)

    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    areas = (x2 - x1).clamp(min=0) * (y2 - y1).clamp(min=0)
    order = scores.argsort(descending=True)
    keep: list[int] = []

    while order.numel() > 0:
        current = int(order[0].item())
        keep.append(current)
        if order.numel() == 1:
            break

        remaining = order[1:]
        xx1 = torch.maximum(x1[current], x1[remaining])
        yy1 = torch.maximum(y1[current], y1[remaining])
        xx2 = torch.minimum(x2[current], x2[remaining])
        yy2 = torch.minimum(y2[current], y2[remaining])

        inter_w = (xx2 - xx1).clamp(min=0)
        inter_h = (yy2 - yy1).clamp(min=0)
        inter = inter_w * inter_h
        union = areas[current] + areas[remaining] - inter
        iou = torch.where(union > 0, inter / union, torch.zeros_like(inter))
        order = remaining[iou <= float(iou_threshold)]

    return torch.tensor(keep, dtype=torch.int64, device=boxes.device)


def _prepare_torchvision_import() -> None:
    global _TORCHVISION_NMS_LIB, _TORCHVISION_NMS_WARNED

    import torch

    try:
        if hasattr(torch.ops, "torchvision") and hasattr(torch.ops.torchvision, "nms"):
            return
    except Exception:
        pass

    #try:
    #    _TORCHVISION_NMS_LIB = torch.library.Library("torchvision", "DEF")
    #    _TORCHVISION_NMS_LIB.define("nms(Tensor dets, Tensor scores, float iou_threshold) -> Tensor")
    #except Exception:
    #    # If the op already exists or the library is already defined, we can safely continue.
    #    pass

    import torchvision

    original_nms = torchvision.ops.nms
    if getattr(original_nms, "__fvmap_patched__", False):
        return

    def safe_nms(boxes, scores, iou_threshold):
        global _TORCHVISION_NMS_WARNED

        try:
            return original_nms(boxes, scores, iou_threshold)
        except RuntimeError as exc:
            message = str(exc)
            if (
                "Couldn't load custom C++ ops" not in message
                and "operator torchvision::nms does not exist" not in message
            ):
                raise
            if not _TORCHVISION_NMS_WARNED:
                LOGGER.warning(
                    "torchvision NMS C++ ops are unavailable; using a slower pure PyTorch fallback."
                )
                _TORCHVISION_NMS_WARNED = True
            return _torchvision_nms_fallback(boxes, scores, iou_threshold)

    safe_nms.__fvmap_patched__ = True
    torchvision.ops.nms = safe_nms
    if hasattr(torchvision.ops, "boxes"):
        torchvision.ops.boxes.nms = safe_nms


def _patch_ultralytics_predictor_no_fuse() -> None:
    global _ULTRALYTICS_NO_FUSE_PATCHED
    if _ULTRALYTICS_NO_FUSE_PATCHED:
        return

    from ultralytics.nn.autobackend import AutoBackend
    from ultralytics.yolo.engine import predictor as yolo_predictor
    from ultralytics.yolo.utils.torch_utils import select_device

    def setup_model_no_fuse(self, model, verbose=True):
        device = select_device(self.args.device, verbose=verbose)
        model = model or self.args.model
        self.args.half &= device.type != "cpu"
        self.model = AutoBackend(
            model,
            device=device,
            dnn=self.args.dnn,
            data=self.args.data,
            fp16=self.args.half,
            fuse=False,
            verbose=verbose,
        )
        self.device = device
        self.model.eval()

    yolo_predictor.BasePredictor.setup_model = setup_model_no_fuse
    _ULTRALYTICS_NO_FUSE_PATCHED = True


def _extract_langslam_clip_only_feature_map(
    rgb_img,
    clip_model,
    *,
    debug_info: dict[str, object] | None = None,
):
    import torch.nn.functional as F

    if debug_info is not None:
        debug_info["clip_only"] = True

    whole_image_feature = _extract_langslam_whole_image_feature_map(rgb_img, clip_model)
    return F.interpolate(
        whole_image_feature.unsqueeze(0).float(),
        size=(64, 64),
        mode="bilinear",
        align_corners=False,
    )[0]


def _extract_langslam_whole_image_feature_map(
    rgb_img,
    clip_model,
):
    import torch
    from PIL import Image

    if isinstance(rgb_img, torch.Tensor):
        rgb_img = rgb_img.squeeze(0).permute(1, 2, 0).cpu().numpy()
        rgb_img = (rgb_img * 255).astype(np.uint8)

    rgb_bgr = np.asarray(rgb_img, dtype=np.uint8)
    if rgb_bgr.ndim != 3 or rgb_bgr.shape[2] != 3:
        raise ValueError(f"Expected BGR image with shape (H, W, 3), got {rgb_bgr.shape}")
    rgb_for_clip = np.ascontiguousarray(rgb_bgr[:, :, ::-1])

    clip_device = next(clip_model.parameters()).device
    mean = torch.tensor([0.485, 0.456, 0.406], device=clip_device, dtype=torch.float32)[:, None, None]
    std = torch.tensor([0.229, 0.224, 0.225], device=clip_device, dtype=torch.float32)[:, None, None]

    image_tensor = torch.from_numpy(np.asarray(Image.fromarray(rgb_for_clip), dtype=np.float32) / 255.0)
    image_tensor = image_tensor.permute(2, 0, 1).to(device=clip_device, dtype=torch.float32)
    image_tensor = (image_tensor - mean) / std
    return clip_model(image_tensor[None])[0]


def _extract_clip_sam_features_langslam(
    rgb_img,
    obj_aware_model,
    clip_model,
    predictor,
    mobilesamv2,
    device,
    sam_mask_erosion_px: int = 0,
    debug_info: dict[str, object] | None = None,
    return_auxiliary: bool = False,
    raw_masks_out: dict[str, object] | None = None,
):
    import torch
    import torch.nn.functional as F

    if isinstance(rgb_img, torch.Tensor):
        rgb_img = rgb_img.squeeze(0).permute(1, 2, 0).cpu().numpy()
        rgb_img = (rgb_img * 255).astype(np.uint8)

    rgb_bgr = np.asarray(rgb_img, dtype=np.uint8)
    if rgb_bgr.ndim != 3 or rgb_bgr.shape[2] != 3:
        raise ValueError(f"Expected BGR image with shape (H, W, 3), got {rgb_bgr.shape}")

    if debug_info is not None:
        preserved = {key: value for key, value in debug_info.items() if key in {"sam_init_error", "sam_runtime_error"}}
        debug_info.clear()
        debug_info.update(
            {
                "backend": "langslam",
                "boxes": 0,
                "sam_batch_size": 0,
                "sam_decode_batches": 0,
                "clip_only": False,
                "image_embedding_repeat_mb": 0.0,
                "prompt_embedding_repeat_mb": 0.0,
                "sam_mask_mb": 0.0,
                "sam_mask_shape": "0x0x0",
                "sam_mask_erosion_px": max(0, int(sam_mask_erosion_px)),
                "sam_mask_count_raw": 0,
                "sam_mask_count_after_erosion": 0,
                **preserved,
            }
        )

    if obj_aware_model is None or predictor is None or mobilesamv2 is None:
        if debug_info is not None:
            debug_info["sam_skip_reason"] = "sam_unavailable"
        if raw_masks_out is not None:
            raw_masks_out["masks"] = None
            raw_masks_out["image_shape"] = (int(rgb_bgr.shape[0]), int(rgb_bgr.shape[1]))
        dense_feature_map = _extract_langslam_clip_only_feature_map(
            rgb_bgr,
            clip_model,
            debug_info=debug_info,
        )
        if return_auxiliary:
            zeros = torch.zeros((1, 64, 64), device=dense_feature_map.device, dtype=torch.float32)
            return dense_feature_map, {
                "dense_feature_means": dense_feature_map,
                "sam_mask_support_means": zeros,
            }
        return dense_feature_map

    import cv2

    rgb_for_sam = np.ascontiguousarray(rgb_bgr[:, :, ::-1])
    sam_size = 1024
    if max(rgb_for_sam.shape[:2]) > sam_size:
        if rgb_for_sam.shape[0] > rgb_for_sam.shape[1]:
            rgb_for_sam = cv2.resize(
                rgb_for_sam,
                (int(sam_size * rgb_for_sam.shape[1] / rgb_for_sam.shape[0]), sam_size),
            )
        else:
            rgb_for_sam = cv2.resize(
                rgb_for_sam,
                (sam_size, int(sam_size * rgb_for_sam.shape[0] / rgb_for_sam.shape[1])),
            )
    if debug_info is not None:
        debug_info["sam_input_hw"] = f"{int(rgb_for_sam.shape[0])}x{int(rgb_for_sam.shape[1])}"

    sam_device = torch.device(device)
    device_str = str(sam_device)
    try:
        obj_results = obj_aware_model(
            rgb_for_sam,
            device=device_str,
            imgsz=sam_size,
            conf=0.4,
            iou=0.9,
            verbose=False,
        )
    except RuntimeError as exc:
        message = str(exc)
        if "CUBLAS_STATUS_INVALID_VALUE" not in message and "fuse_conv_and_bn" not in message:
            raise
        LOGGER.warning(
            "MobileSAM detector failed on CUDA during model fuse; disabling ultralytics fuse and retrying on CUDA."
        )
        _patch_ultralytics_predictor_no_fuse()
        obj_results = obj_aware_model(
            rgb_for_sam,
            device=device_str,
            imgsz=sam_size,
            conf=0.4,
            iou=0.9,
            verbose=False,
        )
    if obj_results is None or len(obj_results) == 0 or obj_results[0] is None:
        LOGGER.warning(
            "langSLAM MobileSAM detector returned no results; using CLIP-only feature map for this frame."
        )
        if debug_info is not None:
            debug_info["sam_runtime_error"] = "detector_returned_no_results"
            debug_info["sam_skip_reason"] = "detector_no_results"
        if raw_masks_out is not None:
            raw_masks_out["masks"] = None
            raw_masks_out["image_shape"] = (int(rgb_for_sam.shape[0]), int(rgb_for_sam.shape[1]))
        dense_feature_map = _extract_langslam_clip_only_feature_map(
            rgb_bgr,
            clip_model,
            debug_info=debug_info,
        )
        if return_auxiliary:
            zeros = torch.zeros((1, 64, 64), device=dense_feature_map.device, dtype=torch.float32)
            return dense_feature_map, {
                "dense_feature_means": dense_feature_map,
                "sam_mask_support_means": zeros,
            }
        return dense_feature_map
    boxes = getattr(obj_results[0], "boxes", None)
    if boxes is None:
        if debug_info is not None:
            debug_info["sam_runtime_error"] = "detector_missing_boxes"
            debug_info["sam_skip_reason"] = "detector_no_results"
        if raw_masks_out is not None:
            raw_masks_out["masks"] = None
            raw_masks_out["image_shape"] = (int(rgb_for_sam.shape[0]), int(rgb_for_sam.shape[1]))
        dense_feature_map = _extract_langslam_clip_only_feature_map(
            rgb_bgr,
            clip_model,
            debug_info=debug_info,
        )
        if return_auxiliary:
            zeros = torch.zeros((1, 64, 64), device=dense_feature_map.device, dtype=torch.float32)
            return dense_feature_map, {
                "dense_feature_means": dense_feature_map,
                "sam_mask_support_means": zeros,
            }
        return dense_feature_map
    box_count = int(len(boxes))
    if debug_info is not None:
        debug_info["boxes"] = box_count

    if box_count == 0:
        if debug_info is not None:
            debug_info["sam_skip_reason"] = "detector_zero_boxes"
            debug_info["clip_only"] = True
        if raw_masks_out is not None:
            raw_masks_out["masks"] = None
            raw_masks_out["image_shape"] = (int(rgb_for_sam.shape[0]), int(rgb_for_sam.shape[1]))
        dense_feature_map = _extract_langslam_clip_only_feature_map(
            rgb_bgr,
            clip_model,
            debug_info=debug_info,
        )
        if return_auxiliary:
            zeros = torch.zeros((1, 64, 64), device=dense_feature_map.device, dtype=torch.float32)
            return dense_feature_map, {
                "dense_feature_means": dense_feature_map,
                "sam_mask_support_means": zeros,
            }
        return dense_feature_map

    try:
        predictor.set_image(rgb_for_sam)
    except RuntimeError as exc:
        message = str(exc)
        if "CUBLAS_STATUS_INVALID_VALUE" not in message:
            raise
        LOGGER.warning(
            "MobileSAM image encoder failed on CUDA; using CLIP-only feature map for this frame."
        )
        if debug_info is not None:
            debug_info["sam_runtime_error"] = message
            debug_info["sam_skip_reason"] = "predictor_runtime_error"
            debug_info["clip_only"] = True
        if raw_masks_out is not None:
            raw_masks_out["masks"] = None
            raw_masks_out["image_shape"] = (int(rgb_for_sam.shape[0]), int(rgb_for_sam.shape[1]))
        dense_feature_map = _extract_langslam_clip_only_feature_map(
            rgb_bgr,
            clip_model,
            debug_info=debug_info,
        )
        if return_auxiliary:
            zeros = torch.zeros((1, 64, 64), device=dense_feature_map.device, dtype=torch.float32)
            return dense_feature_map, {
                "dense_feature_means": dense_feature_map,
                "sam_mask_support_means": zeros,
            }
        return dense_feature_map

    input_boxes = boxes.xyxy.cpu().numpy()
    input_boxes = predictor.transform.apply_boxes(input_boxes, predictor.original_size)
    input_boxes = torch.from_numpy(input_boxes).to(sam_device)

    sam_mask = []
    image_embedding_base = predictor.features
    prompt_embedding_base = mobilesamv2.prompt_encoder.get_dense_pe()

    batch_size = 320
    if debug_info is not None:
        debug_info["sam_batch_size"] = batch_size
        debug_info["sam_decode_batches"] = (box_count + batch_size - 1) // batch_size
        debug_info["image_embedding_repeat_mb"] = _tensor_storage_mb(image_embedding_base)
        debug_info["prompt_embedding_repeat_mb"] = _tensor_storage_mb(prompt_embedding_base)
    for start in range(0, len(input_boxes), batch_size):
        boxes_batch = input_boxes[start : start + batch_size]
        n_b = int(boxes_batch.shape[0])
        with torch.no_grad():
            image_emb = image_embedding_base.expand(n_b, -1, -1, -1)
            prompt_emb = prompt_embedding_base.expand(n_b, -1, -1, -1)

            sparse_embeddings, dense_embeddings = mobilesamv2.prompt_encoder(
                points=None,
                boxes=boxes_batch,
                masks=None,
            )
            low_res_masks, _ = mobilesamv2.mask_decoder(
                image_embeddings=image_emb,
                image_pe=prompt_emb,
                sparse_prompt_embeddings=sparse_embeddings,
                dense_prompt_embeddings=dense_embeddings,
                multimask_output=False,
                simple_type=True,
            )
            low_res_masks = predictor.model.postprocess_masks(
                low_res_masks,
                predictor.input_size,
                predictor.original_size,
            )
            sam_mask.append((low_res_masks > mobilesamv2.mask_threshold).squeeze(1))

    sam_mask = torch.cat(sam_mask, dim=0)
    sam_mask = prepare_sam_masks_for_pooling(
        sam_mask,
        sam_mask_erosion_px,
        debug_info=debug_info,
    )
    if sam_mask is None or sam_mask.numel() == 0:
        if debug_info is not None:
            debug_info["sam_skip_reason"] = "sam_masks_empty_after_erosion"
            debug_info["clip_only"] = True
        if raw_masks_out is not None:
            raw_masks_out["masks"] = sam_mask
            raw_masks_out["image_shape"] = (int(rgb_for_sam.shape[0]), int(rgb_for_sam.shape[1]))
        dense_feature_map = _extract_langslam_clip_only_feature_map(
            rgb_bgr,
            clip_model,
            debug_info=debug_info,
        )
        if return_auxiliary:
            zeros = torch.zeros((1, 64, 64), device=dense_feature_map.device, dtype=torch.float32)
            return dense_feature_map, {
                "dense_feature_means": dense_feature_map,
                "sam_mask_support_means": zeros,
            }
        return dense_feature_map
    if raw_masks_out is not None:
        raw_masks_out["masks"] = sam_mask
        raw_masks_out["image_shape"] = (int(rgb_for_sam.shape[0]), int(rgb_for_sam.shape[1]))
    if debug_info is not None:
        debug_info["sam_mask_mb"] = _tensor_storage_mb(sam_mask)
        debug_info["sam_mask_shape"] = "x".join(str(int(dim)) for dim in sam_mask.shape)
    whole_image_feature = _extract_langslam_whole_image_feature_map(rgb_bgr, clip_model)
    clip_feat_shape = whole_image_feature.shape[0]
    clip_device = whole_image_feature.device

    object_h, object_w = 100, 100
    final_h, final_w = 64, 64
    dense_feature_map = F.interpolate(
        whole_image_feature.unsqueeze(0).float(),
        size=(final_h, final_w),
        mode="bilinear",
        align_corners=False,
    )[0]

    resized_clip_feat_map = F.interpolate(
        whole_image_feature.unsqueeze(0).float(),
        size=(object_h, object_w),
        mode="bilinear",
        align_corners=False,
    )[0]

    resized_mask_tensor = F.interpolate(
        sam_mask.unsqueeze(1).float(),
        size=(object_h, object_w),
        mode="nearest",
    ).bool()

    resized_mask_tensor = resized_mask_tensor.to(clip_device)
    aggregated_feat_map = torch.zeros((clip_feat_shape, object_h, object_w), dtype=torch.float32, device=clip_device)
    aggregated_feat_cnt_map = torch.zeros((object_h, object_w), dtype=torch.int32, device=clip_device)

    for mask_idx in range(resized_mask_tensor.shape[0]):
        mask = resized_mask_tensor[mask_idx, 0]
        if int(mask.sum().item()) == 0:
            continue
        masked_features = resized_clip_feat_map[:, mask]
        avg_features = masked_features.mean(dim=1)
        aggregated_feat_map[:, mask] += avg_features[:, None]
        aggregated_feat_cnt_map[mask] += 1

    aggregated_feat_map = aggregated_feat_map / (aggregated_feat_cnt_map[None, :, :] + 1e-6)
    pooled_feature_map = F.interpolate(
        aggregated_feat_map.unsqueeze(0),
        size=(final_h, final_w),
        mode="bilinear",
        align_corners=False,
    )[0]
    if return_auxiliary:
        support_map = F.interpolate(
            (aggregated_feat_cnt_map > 0).to(dtype=torch.float32)[None, None],
            size=(final_h, final_w),
            mode="nearest",
        )[0]
        return pooled_feature_map, {
            "dense_feature_means": dense_feature_map,
            "sam_mask_support_means": support_map,
        }
    return pooled_feature_map


def sample_feature_map(feature_map, pixels_xy: np.ndarray, image_shape: tuple[int, int, int] | tuple[int, int]):
    import torch
    import torch.nn.functional as F

    if pixels_xy.shape[0] == 0:
        return torch.zeros((0, int(feature_map.shape[0])), device=feature_map.device, dtype=feature_map.dtype)

    height, width = int(image_shape[0]), int(image_shape[1])
    coords = torch.as_tensor(pixels_xy, device=feature_map.device, dtype=feature_map.dtype)
    x = (coords[:, 0] / max(width - 1, 1)) * 2.0 - 1.0
    y = (coords[:, 1] / max(height - 1, 1)) * 2.0 - 1.0
    grid = torch.stack([x, y], dim=-1)
    chunk_size = max(1, int(os.getenv("FVMAP_SAMPLE_FEATURE_CHUNK", "65536")))
    if grid.shape[0] <= chunk_size:
        sampled = F.grid_sample(
            feature_map.unsqueeze(0),
            grid.view(1, -1, 1, 2),
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        )
        return sampled.squeeze(0).squeeze(-1).transpose(0, 1).contiguous()

    sampled_chunks: list[torch.Tensor] = []
    for start in range(0, int(grid.shape[0]), chunk_size):
        stop = min(int(grid.shape[0]), start + chunk_size)
        sampled_chunk = F.grid_sample(
            feature_map.unsqueeze(0),
            grid[start:stop].view(1, -1, 1, 2),
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        )
        sampled_chunks.append(sampled_chunk.squeeze(0).squeeze(-1).transpose(0, 1))
    return torch.cat(sampled_chunks, dim=0).contiguous()


def resize_masks_to_feature_grid(
    masks: torch.Tensor,
    target_hw: tuple[int, int],
) -> torch.Tensor:
    if masks.shape[0] == 0:
        return torch.zeros((0, target_hw[0], target_hw[1]), dtype=torch.bool)

    resized = torch.nn.functional.interpolate(
        masks[:, None].float(),
        size=target_hw,
        mode="nearest",
    )
    return resized[:, 0].bool()


def aggregate_features_by_masks(
    dense_feat_map_chw: torch.Tensor,
    token_masks: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    channels, height, width = dense_feat_map_chw.shape
    device = dense_feat_map_chw.device

    if token_masks.shape[0] == 0:
        empty_counts = torch.zeros((height, width), dtype=torch.int32, device=device)
        return dense_feat_map_chw.clone(), empty_counts

    aggregated_sum = torch.zeros_like(dense_feat_map_chw)
    aggregated_count = torch.zeros((height, width), dtype=torch.int32, device=device)

    for mask in token_masks.to(device):
        if not bool(mask.any()):
            continue
        avg_features = dense_feat_map_chw[:, mask].mean(dim=1)
        aggregated_sum[:, mask] += avg_features[:, None]
        aggregated_count[mask] += 1

    aggregated_feat_map = dense_feat_map_chw.clone()
    covered = aggregated_count > 0
    if covered.any():
        aggregated_feat_map[:, covered] = (
            aggregated_sum[:, covered]
            / aggregated_count[covered].to(aggregated_feat_map.dtype).unsqueeze(0)
        )

    return aggregated_feat_map, aggregated_count


def _load_mobilesamv2(device: str):
    import torch

    _prepare_maskclip_onnx_import()

    hub_dir = Path(torch.hub.get_dir())
    cache_path = hub_dir / "RogerQi_MobileSAMV2_main"
    original = torch.hub._parse_repo_info

    def patched_parse_repo_info(github: str):
        if cache_path.exists():
            owner, repo = "RogerQi", "MobileSAMV2"
            ref = "main"
            parts = github.split("/")
            if len(parts) >= 2:
                owner, repo = parts[0], parts[1]
            if len(parts) >= 3:
                ref = parts[2]
            return owner, repo, ref
        return original(github)

    torch.hub._parse_repo_info = patched_parse_repo_info
    try:
        mobilesamv2, obj_aware_model, predictor = torch.hub.load(
            "RogerQi/MobileSAMV2",
            "mobilesamv2_efficientvit_l2",
            force_reload=False,
            trust_repo=True,
        )
    finally:
        torch.hub._parse_repo_info = original

    mobilesamv2.to(device=device)
    mobilesamv2.eval()
    return mobilesamv2, obj_aware_model, predictor


class DummyFeatureExtractor:
    def __init__(self, device: str = "cuda", feature_dim: int = 32, feature_map_size: int = 64) -> None:
        self.device = device
        self.feature_dim = int(feature_dim)
        self.feature_map_size = int(feature_map_size)
        self.last_debug_info: dict[str, object] = {}
        self.last_sam_masks = None
        self.last_sam_image_shape: tuple[int, int] | None = None

    def extract(self, rgb: np.ndarray):
        import torch
        import torch.nn.functional as F

        image = torch.from_numpy(rgb.astype(np.float32) / 255.0).to(self.device).permute(2, 0, 1).unsqueeze(0)
        image = F.interpolate(image, size=(self.feature_map_size, self.feature_map_size), mode="bilinear", align_corners=False)[0]
        ys, xs = torch.meshgrid(
            torch.linspace(-1.0, 1.0, self.feature_map_size, device=image.device),
            torch.linspace(-1.0, 1.0, self.feature_map_size, device=image.device),
            indexing="ij",
        )
        basis = [
            image[0],
            image[1],
            image[2],
            xs,
            ys,
            xs * ys,
            xs.square(),
            ys.square(),
            1.0 - image[0],
            1.0 - image[1],
            1.0 - image[2],
        ]
        feature_map = torch.stack(basis, dim=0)
        if feature_map.shape[0] < self.feature_dim:
            repeats = (self.feature_dim + feature_map.shape[0] - 1) // feature_map.shape[0]
            feature_map = feature_map.repeat(repeats, 1, 1)
        feature_map = feature_map[: self.feature_dim]
        self.last_debug_info = {
            "backend": "dummy",
            "feature_shape": "x".join(str(int(dim)) for dim in feature_map.shape),
        }
        self.last_sam_masks = None
        self.last_sam_image_shape = (int(rgb.shape[0]), int(rgb.shape[1]))
        return torch.nn.functional.normalize(feature_map, dim=0)


class LangSLAMSamClipExtractor:
    """Local port of langSLAM CLIP+MobileSAM pipeline (no external path imports)."""

    def __init__(
        self,
        device: str = "cuda",
        feature_map_size: int = 64,
        export_sam_maps: bool = False,
        expose_sam_masks: bool = False,
        sam_mask_erosion_px: int = 0,
    ) -> None:
        import torch
        import torch.nn as nn

        _prepare_maskclip_onnx_import()
        import maskclip_onnx

        if feature_map_size != 64:
            LOGGER.warning("langslam backend uses fixed 64x64 feature maps; ignoring feature_map_size=%s", feature_map_size)

        class _MaskCLIPFeaturizer(nn.Module):
            def __init__(self):
                super().__init__()
                self.model, self.preprocess = maskclip_onnx.clip.load(
                    "ViT-L/14@336px",
                    device=device,
                    convert_to_fp16=False,
                    download_root=os.getenv("TORCH_HOME", os.path.join(os.path.expanduser("~"), ".cache", "torch")),
                )
                self.model = self.model.float().eval()
                self.patch_size = self.model.visual.patch_size

            def forward(self, img):
                b, _, input_size_h, input_size_w = img.shape
                patch_h = input_size_h // self.patch_size
                patch_w = input_size_w // self.patch_size
                features = self.model.get_patch_encodings(img).to(torch.float32)
                return features.reshape(b, patch_h, patch_w, -1).permute(0, 3, 1, 2)

        _prepare_torchvision_import()
        self.device = torch.device(device)
        self.clip_model = _MaskCLIPFeaturizer().to(self.device).eval()
        self.mobilesamv2 = None
        self.obj_aware_model = None
        self.predictor = None
        self.sam_init_error: str | None = None
        try:
            self.mobilesamv2, self.obj_aware_model, self.predictor = _load_mobilesamv2(str(self.device))
        except Exception as exc:
            self.sam_init_error = f"{type(exc).__name__}: {exc}"
            LOGGER.warning(
                "langslam backend could not initialize MobileSAMV2 (%s); falling back to dense CLIP patch features.",
                self.sam_init_error,
            )
        self._extract_clip_sam_features = _extract_clip_sam_features_langslam
        self.last_debug_info: dict[str, object] = {}
        self.export_sam_maps = bool(export_sam_maps)
        self.expose_sam_masks = bool(expose_sam_masks)
        self.sam_mask_erosion_px = max(0, int(sam_mask_erosion_px))
        self.last_sam_masks = None
        self.last_sam_image_shape: tuple[int, int] | None = None
        self.last_auxiliary_feature_maps: dict[str, torch.Tensor] = {}
        self.last_auxiliary_feature_metadata = {
            "dense_feature_means": {
                "feature_semantics": "clip_vit_l14_336_maskclip_patch_tokens",
                "feature_source": "foundation_backbone_dense",
                "feature_dim": 768,
            },
            "sam_mask_support_means": {
                "feature_semantics": "sam_mask_support_probability",
                "feature_source": "mobilesamv2_mask_support",
                "feature_dim": 1,
            },
        }
        self._metadata = {
            "feature_backend": "langslam",
            "feature_semantics": "clip_vit_l14_336_maskclip_patch_tokens",
            "sam_backend": "mobilesamv2",
            "sam_pooling_enabled": True,
            "sam_init_error": self.sam_init_error,
            "sam_export_enabled": self.export_sam_maps,
            "sam_masks_exposed": self.expose_sam_masks,
            "sam_mask_erosion_px": int(self.sam_mask_erosion_px),
        }

    def export_metadata(self) -> dict[str, object]:
        return dict(self._metadata)

    def _extract_clip_only_feature_map(self, rgb_bgr: np.ndarray, *, debug_info: dict[str, object] | None = None):
        return _extract_langslam_clip_only_feature_map(
            rgb_bgr,
            self.clip_model,
            debug_info=debug_info,
        )

    def extract(self, rgb: np.ndarray):
        import torch

        export_sam_maps = bool(getattr(self, "export_sam_maps", False))
        rgb_bgr = rgb[:, :, ::-1].copy()
        self.last_auxiliary_feature_maps = {}
        self.last_sam_masks = None
        self.last_sam_image_shape = (int(rgb.shape[0]), int(rgb.shape[1]))
        debug_info: dict[str, object] = {
            "backend": "langslam",
            "clip_only": False,
            "boxes": 0,
            "sam_init_error": self.sam_init_error,
            "sam_mask_erosion_px": int(getattr(self, "sam_mask_erosion_px", 0)),
        }
        with torch.inference_mode():
            if self.obj_aware_model is None or self.predictor is None or self.mobilesamv2 is None:
                debug_info["sam_skip_reason"] = "sam_init_failed"
                self.last_sam_masks = None
                feature_map = self._extract_clip_only_feature_map(rgb_bgr, debug_info=debug_info)
                if export_sam_maps:
                    self.last_auxiliary_feature_maps = {
                        "dense_feature_means": feature_map,
                        "sam_mask_support_means": torch.zeros(
                            (1, int(feature_map.shape[1]), int(feature_map.shape[2])),
                            device=feature_map.device,
                            dtype=torch.float32,
                        ),
                    }
            else:
                try:
                    raw_masks_out: dict[str, object] = {}
                    extraction_result = self._extract_clip_sam_features(
                        rgb_bgr,
                        self.obj_aware_model,
                        self.clip_model,
                        self.predictor,
                        self.mobilesamv2,
                        self.device,
                        sam_mask_erosion_px=int(getattr(self, "sam_mask_erosion_px", 0)),
                        debug_info=debug_info,
                        return_auxiliary=export_sam_maps,
                        raw_masks_out=raw_masks_out,
                    )
                    self.last_sam_masks = raw_masks_out.get("masks")
                    image_shape = raw_masks_out.get("image_shape")
                    if isinstance(image_shape, tuple) and len(image_shape) == 2:
                        self.last_sam_image_shape = (int(image_shape[0]), int(image_shape[1]))
                    if export_sam_maps:
                        feature_map, auxiliary_maps = extraction_result
                        self.last_auxiliary_feature_maps = dict(auxiliary_maps)
                    else:
                        feature_map = extraction_result
                except Exception as exc:
                    self.last_sam_masks = None
                    debug_info["sam_runtime_error"] = f"{type(exc).__name__}: {exc}"
                    debug_info["sam_skip_reason"] = "runtime_exception"
                    LOGGER.warning(
                        "langslam backend MobileSAM failed during runtime (%s); using CLIP-only feature map for this frame.",
                        debug_info["sam_runtime_error"],
                    )
                    feature_map = self._extract_clip_only_feature_map(rgb_bgr, debug_info=debug_info)
                    if export_sam_maps:
                        self.last_auxiliary_feature_maps = {
                            "dense_feature_means": feature_map,
                            "sam_mask_support_means": torch.zeros(
                                (1, int(feature_map.shape[1]), int(feature_map.shape[2])),
                                device=feature_map.device,
                                dtype=torch.float32,
                            ),
                        }
        self.last_debug_info = debug_info
        return feature_map

    def encode_text_queries(self, queries: list[str] | tuple[str, ...]) -> torch.Tensor:
        import torch

        _prepare_maskclip_onnx_import()
        import maskclip_onnx

        prompts = [str(query).strip() for query in queries if str(query).strip() != ""]
        if not prompts:
            return torch.zeros((0, 768), device=self.device, dtype=torch.float32)
        with torch.no_grad():
            tokens = maskclip_onnx.clip.tokenize(prompts).to(self.device)
            text_features = self.clip_model.model.encode_text(tokens).float()
            return torch.nn.functional.normalize(text_features, dim=-1)


class HFClipSamExtractor:
    def __init__(
        self,
        device: str = "cuda",
        feature_map_size: int = 64,
        export_sam_maps: bool = False,
        expose_sam_masks: bool = False,
        sam_mask_erosion_px: int = 0,
    ) -> None:
        import torch

        _prepare_torchvision_import()
        from transformers import CLIPImageProcessor, CLIPModel, CLIPTokenizerFast

        self.device = torch.device(device)
        self.feature_map_size = int(feature_map_size)
        self.processor = CLIPImageProcessor.from_pretrained("openai/clip-vit-large-patch14-336")
        self.tokenizer = CLIPTokenizerFast.from_pretrained("openai/clip-vit-large-patch14-336")
        self.clip_model = CLIPModel.from_pretrained("openai/clip-vit-large-patch14-336").to(self.device).eval()
        self.patch_size = int(self.clip_model.vision_model.config.patch_size)
        self.mobilesamv2 = None
        self.obj_aware_model = None
        self.predictor = None
        self.sam_init_error: str | None = None
        try:
            self.mobilesamv2, self.obj_aware_model, self.predictor = _load_mobilesamv2(str(self.device))
        except Exception as exc:
            self.sam_init_error = f"{type(exc).__name__}: {exc}"
            LOGGER.warning(
                "hf backend could not initialize MobileSAMV2 (%s); falling back to dense CLIP patch features.",
                self.sam_init_error,
            )
        self.last_debug_info: dict[str, object] = {}
        self.export_sam_maps = bool(export_sam_maps)
        self.expose_sam_masks = bool(expose_sam_masks)
        self.sam_mask_erosion_px = max(0, int(sam_mask_erosion_px))
        self.last_sam_masks = None
        self.last_sam_image_shape: tuple[int, int] | None = None
        self.last_auxiliary_feature_maps: dict[str, torch.Tensor] = {}
        self._metadata = {
            "feature_backend": "hf",
            "feature_semantics": "clip_vit_l14_336_projected_patch_tokens",
            "sam_backend": "mobilesamv2",
            "sam_pooling_enabled": True,
            "sam_init_error": self.sam_init_error,
            "sam_export_enabled": self.export_sam_maps,
            "sam_masks_exposed": self.expose_sam_masks,
            "sam_mask_erosion_px": int(self.sam_mask_erosion_px),
        }
        text_dim = int(self.clip_model.text_projection.out_features)
        self.last_auxiliary_feature_metadata = {
            "dense_feature_means": {
                "feature_semantics": "clip_vit_l14_336_projected_patch_tokens",
                "feature_source": "foundation_backbone_dense",
                "feature_dim": text_dim,
            },
            "sam_mask_support_means": {
                "feature_semantics": "sam_mask_support_probability",
                "feature_source": "mobilesamv2_mask_support",
                "feature_dim": 1,
            },
        }

    def export_metadata(self) -> dict[str, object]:
        return dict(self._metadata)

    def _extract_masks(self, rgb: np.ndarray):
        if self.obj_aware_model is None or self.predictor is None or self.mobilesamv2 is None:
            return None
        import cv2
        import torch

        working = rgb
        sam_size = 1024
        if max(working.shape[:2]) > sam_size:
            if working.shape[0] > working.shape[1]:
                resized = (int(sam_size * working.shape[1] / working.shape[0]), sam_size)
            else:
                resized = (sam_size, int(sam_size * working.shape[0] / working.shape[1]))
            working = cv2.resize(working, resized)

        results = self.obj_aware_model(working, device=str(self.device), imgsz=sam_size, conf=0.4, iou=0.9, verbose=False)
        if results is None or len(results) == 0 or results[0] is None:
            return None
        result0 = results[0]
        boxes = getattr(result0, "boxes", None)
        if boxes is None or len(boxes) == 0:
            return None

        self.predictor.set_image(working)
        input_boxes = boxes.xyxy.cpu().numpy()
        if input_boxes.size == 0:
            return None
        input_boxes = self.predictor.transform.apply_boxes(input_boxes, self.predictor.original_size)
        input_boxes = torch.from_numpy(input_boxes).to(self.device)

        image_embedding_base = self.predictor.features
        prompt_embedding_base = self.mobilesamv2.prompt_encoder.get_dense_pe()

        masks = []
        for start in range(0, len(input_boxes), 320):
            boxes_batch = input_boxes[start : start + 320]
            n_b = int(boxes_batch.shape[0])
            with torch.no_grad():
                sparse_embeddings, dense_embeddings = self.mobilesamv2.prompt_encoder(
                    points=None,
                    boxes=boxes_batch,
                    masks=None,
                )
                low_res_masks, _ = self.mobilesamv2.mask_decoder(
                    image_embeddings=image_embedding_base.expand(n_b, -1, -1, -1),
                    image_pe=prompt_embedding_base.expand(n_b, -1, -1, -1),
                    sparse_prompt_embeddings=sparse_embeddings,
                    dense_prompt_embeddings=dense_embeddings,
                    multimask_output=False,
                    simple_type=True,
                )
                low_res_masks = self.predictor.model.postprocess_masks(
                    low_res_masks,
                    self.predictor.input_size,
                    self.predictor.original_size,
                )
                masks.append((low_res_masks > self.mobilesamv2.mask_threshold).squeeze(1))

        return torch.cat(masks, dim=0) if masks else None

    def extract(self, rgb: np.ndarray):
        import torch
        import torch.nn.functional as F

        self.last_auxiliary_feature_maps = {}
        self.last_sam_masks = None
        self.last_sam_image_shape = (int(rgb.shape[0]), int(rgb.shape[1]))
        debug_info: dict[str, object] = {
            "backend": "hf",
            "clip_only": False,
            "boxes": 0,
            "sam_init_error": self.sam_init_error,
        }
        with torch.no_grad():
            inputs = self.processor(images=rgb, return_tensors="pt")
            pixel_values = inputs["pixel_values"].to(self.device)
            outputs = self.clip_model.vision_model(pixel_values=pixel_values)
            tokens = outputs.last_hidden_state[:, 1:, :]
            tokens = self.clip_model.visual_projection(tokens)
            side = int(tokens.shape[1] ** 0.5)
            feature_map = tokens.reshape(1, side, side, -1).permute(0, 3, 1, 2)[0].float()
            dense_feature_map = F.normalize(
                F.interpolate(
                    feature_map.unsqueeze(0),
                    size=(self.feature_map_size, self.feature_map_size),
                    mode="bilinear",
                    align_corners=False,
                )[0],
                dim=0,
            )
            support_map = torch.zeros(
                (1, self.feature_map_size, self.feature_map_size),
                device=self.device,
                dtype=torch.float32,
            )

            try:
                masks = self._extract_masks(rgb)
            except Exception as exc:
                debug_info["sam_runtime_error"] = f"{type(exc).__name__}: {exc}"
                masks = None
            masks = prepare_sam_masks_for_pooling(
                masks,
                self.sam_mask_erosion_px,
                debug_info=debug_info,
            )
            self.last_sam_masks = masks
            if masks is not None and masks.ndim >= 3:
                self.last_sam_image_shape = (int(masks.shape[-2]), int(masks.shape[-1]))
            if masks is None or masks.numel() == 0:
                debug_info["clip_only"] = True
                if self.export_sam_maps:
                    self.last_auxiliary_feature_maps = {
                        "dense_feature_means": dense_feature_map,
                        "sam_mask_support_means": support_map,
                    }
                self.last_debug_info = debug_info
                return dense_feature_map
            debug_info["boxes"] = int(masks.shape[0])
            debug_info["sam_mask_shape"] = "x".join(str(int(dim)) for dim in masks.shape)
            debug_info["sam_mask_mb"] = _tensor_storage_mb(masks)

            resized_masks = F.interpolate(
                masks.unsqueeze(1).float(),
                size=(self.feature_map_size, self.feature_map_size),
                mode="nearest",
            ).bool()
            aggregated = torch.zeros_like(dense_feature_map)
            counts = torch.zeros((self.feature_map_size, self.feature_map_size), device=self.device, dtype=dense_feature_map.dtype)

            for mask in resized_masks[:, 0]:
                if not bool(mask.any()):
                    continue
                avg_feature = dense_feature_map[:, mask].mean(dim=1)
                aggregated[:, mask] += avg_feature[:, None]
                counts[mask] += 1.0

            counts_safe = counts.clamp(min=1.0)
            aggregated = aggregated / counts_safe.unsqueeze(0)
            fill_mask = counts == 0
            aggregated[:, fill_mask] = dense_feature_map[:, fill_mask]
            support_map = resized_masks[:, 0].any(dim=0, keepdim=True).to(dtype=torch.float32)
            if self.export_sam_maps:
                self.last_auxiliary_feature_maps = {
                    "dense_feature_means": dense_feature_map,
                    "sam_mask_support_means": support_map,
                }
            self.last_debug_info = debug_info
            return F.normalize(aggregated, dim=0)

    def encode_text_queries(self, queries: list[str] | tuple[str, ...]) -> torch.Tensor:
        import torch

        prompts = [str(query).strip() for query in queries if str(query).strip() != ""]
        if not prompts:
            text_dim = int(self.clip_model.text_projection.out_features)
            return torch.zeros((0, text_dim), device=self.device, dtype=torch.float32)
        with torch.no_grad():
            tokens = self.tokenizer(
                prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
            )
            tokens = {key: value.to(self.device) for key, value in tokens.items()}
            text_outputs = self.clip_model.text_model(**tokens)
            pooled_output = text_outputs.pooler_output
            text_features = self.clip_model.text_projection(pooled_output).float()
            return torch.nn.functional.normalize(text_features, dim=-1)


def build_feature_extractor(
    backend: str = "auto",
    device: str = "cuda",
    feature_map_size: int = 64,
    export_sam_maps: bool = False,
    expose_sam_masks: bool = False,
    sam_mask_erosion_px: int = 0,
):
    backend = (backend or "auto").lower()
    errors: list[str] = []
    if backend == "dummy":
        return DummyFeatureExtractor(device=device, feature_map_size=feature_map_size)
    if backend in {"rayfront_naradio", "naradio"}:
        from fvmap.features.rayfront_naradio import RayFrontNARadioExtractor

        return RayFrontNARadioExtractor(
            device=device,
            feature_map_size=feature_map_size,
        )
    if backend in {"langslam", "auto"}:
        try:
            return LangSLAMSamClipExtractor(
                device=device,
                feature_map_size=feature_map_size,
                export_sam_maps=bool(export_sam_maps),
                expose_sam_masks=bool(expose_sam_masks),
                sam_mask_erosion_px=int(sam_mask_erosion_px),
            )
        except Exception as exc:
            errors.append(f"langslam: {type(exc).__name__}: {exc}")
            if backend == "langslam":
                raise
    if backend in {"hf", "auto"}:
        try:
            return HFClipSamExtractor(
                device=device,
                feature_map_size=feature_map_size,
                export_sam_maps=bool(export_sam_maps),
                expose_sam_masks=bool(expose_sam_masks),
                sam_mask_erosion_px=int(sam_mask_erosion_px),
            )
        except Exception as exc:
            errors.append(f"hf: {type(exc).__name__}: {exc}")
            if backend == "hf":
                raise
    if errors:
        raise RuntimeError(
            "Failed to initialize a feature extractor.\n"
            + "\n".join(errors)
            + "\nTry --feature-backend hf or --feature-backend dummy to isolate dependency issues."
        )
    raise ValueError(f"Unknown feature backend: {backend}")
