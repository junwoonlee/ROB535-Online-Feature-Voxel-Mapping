from __future__ import annotations

import unittest

import numpy as np
import torch

from fvmap.features.sam_clip import (
    LangSLAMSamClipExtractor,
    _extract_clip_sam_features_langslam,
)


class _DummyClipModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(1, dtype=torch.float32))

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        batch = int(image.shape[0])
        return torch.ones((batch, 4, 8, 8), device=image.device, dtype=torch.float32)


class LangslamSamFallbackTest(unittest.TestCase):
    def test_detector_none_falls_back_to_clip_only(self) -> None:
        debug_info: dict[str, object] = {}
        feature_map = _extract_clip_sam_features_langslam(
            np.zeros((16, 16, 3), dtype=np.uint8),
            lambda *args, **kwargs: None,
            _DummyClipModel(),
            predictor=None,
            mobilesamv2=None,
            device="cpu",
            debug_info=debug_info,
        )

        self.assertEqual(tuple(feature_map.shape), (4, 64, 64))
        self.assertTrue(bool(debug_info["clip_only"]))
        self.assertEqual(debug_info["sam_skip_reason"], "sam_unavailable")

    def test_extractor_runtime_exception_falls_back_to_clip_only(self) -> None:
        extractor = LangSLAMSamClipExtractor.__new__(LangSLAMSamClipExtractor)
        extractor.device = torch.device("cpu")
        extractor.clip_model = _DummyClipModel()
        extractor.mobilesamv2 = object()
        extractor.obj_aware_model = object()
        extractor.predictor = object()
        extractor.sam_init_error = None
        extractor.last_debug_info = {}
        extractor._metadata = {}
        extractor._extract_clip_sam_features = lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("boom"))

        feature_map = extractor.extract(np.zeros((16, 16, 3), dtype=np.uint8))

        self.assertEqual(tuple(feature_map.shape), (4, 64, 64))
        self.assertTrue(bool(extractor.last_debug_info["clip_only"]))
        self.assertEqual(extractor.last_debug_info["sam_skip_reason"], "runtime_exception")
        self.assertIn("RuntimeError: boom", str(extractor.last_debug_info["sam_runtime_error"]))


if __name__ == "__main__":
    unittest.main()
