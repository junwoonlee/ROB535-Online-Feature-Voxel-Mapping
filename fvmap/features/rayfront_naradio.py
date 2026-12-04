from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F


def _env_flag(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None:
        return bool(default)
    return str(value).strip().lower() in {"1", "true", "yes", "y", "on"}


class RayFrontNARadioExtractor:
    """Adapter exposing RayFront's NARADIO encoder to the mapping pipeline.

    The encoder is initialized lazily so parser/configuration tests do not load
    RADIO.  By default the dense RADIO tokens are projected to NARADIO's SigLIP
    language space before mapping.  This makes image and text features directly
    comparable and gives our map and the RayFronts baseline exactly the same encoder output.
    """

    def __init__(
        self,
        device: str = "cuda",
        feature_map_size: int = 64,
        **_: object,
    ) -> None:
        self.device = torch.device(device)
        self.feature_map_size = int(feature_map_size)
        self.rayfront_root = Path(
            os.environ.get("RAYFRONTS_REPO", "third_party/RayFronts")
        ).expanduser().resolve()
        self.model_version = os.environ.get(
            "RAYFRONT_ENCODER_MODEL_VERSION", "radio_v2.5-l"
        )
        self.lang_model = os.environ.get("RAYFRONT_ENCODER_LANG_MODEL", "siglip")
        self.gauss_std = float(os.environ.get("RAYFRONT_ENCODER_GAUSS_STD", "7.0"))
        self.compile = _env_flag("RAYFRONT_ENCODER_COMPILE", False)
        self.amp = _env_flag("RAYFRONT_ENCODER_AMP", True) and self.device.type == "cuda"
        self.return_radio_features = _env_flag(
            "RAYFRONT_ENCODER_RETURN_RADIO_FEATURES", False
        )
        self.default_input_resolution = (
            int(os.environ.get("RAYFRONT_ENCODER_INPUT_HEIGHT", "480")),
            int(os.environ.get("RAYFRONT_ENCODER_INPUT_WIDTH", "640")),
        )
        self.encoder = None
        self.last_debug_info: dict[str, object] = {}
        self.last_sam_masks = None
        self.last_sam_image_shape: tuple[int, int] | None = None
        self.last_auxiliary_feature_maps: dict[str, torch.Tensor] = {}
        self._feature_dim: int | None = None

    @property
    def feature_semantics(self) -> str:
        suffix = (
            "radio_spatial_features"
            if self.return_radio_features
            else f"{self.lang_model}_language_aligned_spatial_features"
        )
        return f"rayfront_naradio_{self.model_version}_{suffix}"

    def export_metadata(self) -> dict[str, object]:
        metadata: dict[str, object] = {
            "feature_backend": "rayfront_naradio",
            "feature_semantics": self.feature_semantics,
            "feature_source": "rayfronts.image_encoders.NARadioEncoder",
            "rayfronts_repo": str(self.rayfront_root),
            "rayfront_encoder": "NARadioEncoder",
            "rayfront_encoder_model_version": self.model_version,
            "rayfront_encoder_lang_model": self.lang_model,
            "rayfront_encoder_return_radio_features": self.return_radio_features,
            "rayfront_encoder_compile": self.compile,
            "rayfront_encoder_amp": self.amp,
            "sam_backend": "disabled",
            "sam_pooling_enabled": False,
        }
        if self._feature_dim is not None:
            metadata["feature_dim"] = int(self._feature_dim)
        return metadata

    @staticmethod
    def _patch_compatible_resolution(height: int, width: int) -> tuple[int, int]:
        # RADIO's patch size is 16 for the supported NARADIO models.  Start from
        # a compatible size; the live model gets the final say through
        # get_nearest_size once it has been constructed.
        height = max(16, int(round(float(height) / 16.0)) * 16)
        width = max(16, int(round(float(width) / 16.0)) * 16)
        return height, width

    def _import_encoder_class(self):
        if not self.rayfront_root.exists():
            raise FileNotFoundError(
                f"RayFront repository does not exist: {self.rayfront_root}"
            )
        root = str(self.rayfront_root)
        if root not in sys.path:
            sys.path.insert(0, root)
        try:
            from rayfronts.image_encoders import NARadioEncoder
        except Exception as exc:
            raise RuntimeError(
                "Could not import RayFront NARADIO. Run this backend with the "
                "RayFronts dependencies installed and RAYFRONTS_REPO pointing at a RayFronts checkout."
            ) from exc
        return NARadioEncoder

    def _ensure_encoder(self, height: int | None = None, width: int | None = None):
        requested = self.default_input_resolution
        if height is not None and width is not None:
            requested = (int(height), int(width))
        initial_resolution = self._patch_compatible_resolution(*requested)
        if self.encoder is None:
            encoder_class = self._import_encoder_class()
            self.encoder = encoder_class(
                device=str(self.device),
                model_version=self.model_version,
                lang_model=self.lang_model,
                input_resolution=initial_resolution,
                gauss_std=self.gauss_std,
                return_radio_features=self.return_radio_features,
                compile=self.compile,
                amp=self.amp,
            )

        target = tuple(
            int(value) for value in self.encoder.get_nearest_size(*requested)
        )
        if tuple(int(value) for value in self.encoder.input_resolution) != target:
            self.encoder.input_resolution = target
        return self.encoder, target

    def prepare(self, *, height: int, width: int) -> tuple[int, int]:
        """Load NARADIO and configure its patch grid before FPS timing starts."""
        _, target = self._ensure_encoder(int(height), int(width))
        return target

    def extract(self, rgb: np.ndarray) -> torch.Tensor:
        image = np.asarray(rgb)
        if image.ndim != 3 or int(image.shape[2]) < 3:
            raise ValueError(f"Expected RGB image with shape (H, W, 3), got {image.shape}")
        height, width = int(image.shape[0]), int(image.shape[1])
        encoder, target = self._ensure_encoder(height, width)
        # Some dataset readers expose a read-only NumPy view.  Make an owned
        # copy before handing it to torch so it cannot warn about undefined
        # writes through a non-writable buffer.
        image_t = torch.from_numpy(np.array(image[:, :, :3], copy=True, order="C")).to(
            device=self.device, dtype=torch.float32
        )
        image_t = image_t.permute(2, 0, 1).unsqueeze(0) / 255.0
        if tuple(image_t.shape[-2:]) != target:
            image_t = F.interpolate(
                image_t,
                size=target,
                mode="bilinear",
                align_corners=False,
                antialias=True,
            )
        with torch.inference_mode():
            feature_map = encoder.encode_image_to_feat_map(image_t)[0].float()
        self._feature_dim = int(feature_map.shape[0])
        self.last_sam_masks = None
        self.last_sam_image_shape = (height, width)
        self.last_auxiliary_feature_maps = {}
        self.last_debug_info = {
            "backend": "rayfront_naradio",
            "model_version": self.model_version,
            "lang_model": self.lang_model,
            "return_radio_features": self.return_radio_features,
            "input_hw": f"{height}x{width}",
            "encoder_input_hw": f"{target[0]}x{target[1]}",
            "feature_shape": "x".join(str(int(dim)) for dim in feature_map.shape),
        }
        return feature_map

    def encode_text_queries(
        self, queries: Sequence[str]
    ) -> torch.Tensor:
        prompts = [str(query).strip() for query in queries if str(query).strip()]
        encoder, _ = self._ensure_encoder()
        if not prompts:
            with torch.inference_mode():
                probe = encoder.encode_prompts(["object"])
            return torch.zeros(
                (0, int(probe.shape[1])), device=self.device, dtype=torch.float32
            )
        with torch.inference_mode():
            return encoder.encode_prompts(prompts).float()

    def encode_label_queries(
        self, labels: Sequence[str]
    ) -> torch.Tensor:
        names = [str(label).strip() for label in labels if str(label).strip()]
        encoder, _ = self._ensure_encoder()
        if not names:
            return self.encode_text_queries([])
        with torch.inference_mode():
            return encoder.encode_labels(names).float()

    def project_feature_tokens(
        self,
        raw_features: np.ndarray,
        *,
        batch_size: int = 4096,
    ) -> np.ndarray:
        """Project saved raw RADIO tokens when raw-token storage is requested."""
        features = np.asarray(raw_features, dtype=np.float32)
        if not self.return_radio_features:
            return features
        encoder, _ = self._ensure_encoder()
        outputs: list[np.ndarray] = []
        with torch.inference_mode():
            for start in range(0, features.shape[0], max(1, int(batch_size))):
                batch = torch.from_numpy(features[start : start + batch_size]).to(
                    device=self.device, dtype=torch.float32
                )
                projected = encoder.align_spatial_features_with_language(
                    batch[:, :, None, None]
                )[:, :, 0, 0]
                outputs.append(projected.detach().cpu().float().numpy())
        if not outputs:
            return np.zeros((0, 0), dtype=np.float32)
        return np.concatenate(outputs, axis=0).astype(np.float32, copy=False)
