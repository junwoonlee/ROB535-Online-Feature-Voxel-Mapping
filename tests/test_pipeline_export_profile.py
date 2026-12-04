from __future__ import annotations

import unittest

from fvmap.pipeline import _runtime_export_profile_options


class RuntimeExportProfileTest(unittest.TestCase):
    def test_full_profile_keeps_decoded_features_and_history(self) -> None:
        options = _runtime_export_profile_options("full")
        self.assertEqual(options["name"], "full")
        self.assertTrue(bool(options["include_decoded_features"]))
        self.assertTrue(bool(options["include_feature_history"]))
        self.assertTrue(bool(options["compressed"]))

    def test_lightweight_profile_skips_decoded_features_and_history(self) -> None:
        options = _runtime_export_profile_options("lightweight")
        self.assertEqual(options["name"], "lightweight")
        self.assertFalse(bool(options["include_decoded_features"]))
        self.assertFalse(bool(options["include_feature_history"]))
        self.assertFalse(bool(options["compressed"]))

    def test_unknown_profile_raises(self) -> None:
        with self.assertRaises(ValueError):
            _runtime_export_profile_options("unknown")


if __name__ == "__main__":
    unittest.main()
