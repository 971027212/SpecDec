from __future__ import annotations

import unittest

from specplatform.methods import DEFAULT_METHOD_REGISTRY
from specplatform.verification import (
    TARGET_ONLY_KV_DECODE_BASELINE,
    TARGET_ONLY_SAMPLING_BASELINE,
    apply_target_only_sampling_baseline_config,
    default_target_only_baseline,
    normalize_target_only_baseline,
    target_only_backend_matches,
    target_only_sampling_baseline_enabled,
    target_only_sampling_request_metadata,
)


class TargetOnlyBaselinePolicyTest(unittest.TestCase):
    def test_sampling_aliases_are_normalized_for_backend_matching(self) -> None:
        self.assertEqual(normalize_target_only_baseline(" Sampling "), "sampling")
        self.assertTrue(target_only_sampling_baseline_enabled("official_sampling"))
        self.assertTrue(target_only_backend_matches("target_only_sampling", "sampling"))
        self.assertTrue(target_only_backend_matches("target_only_kv_decode", "graph_cached"))
        self.assertFalse(target_only_backend_matches("target_only_sampling", "graph_cached"))

    def test_sampling_request_metadata_pins_sampling_mode(self) -> None:
        metadata = target_only_sampling_request_metadata(
            {"mode": "greedy", "temperature": 0.7, "top_k": 16}
        )

        self.assertEqual(metadata["target_only_baseline"], TARGET_ONLY_SAMPLING_BASELINE)
        self.assertEqual(metadata["decoding_mode"], "sampling")
        self.assertEqual(metadata["decoding"]["mode"], "sampling")
        self.assertEqual(metadata["decoding"]["temperature"], 0.7)
        self.assertEqual(metadata["decoding"]["top_k"], 16)

    def test_sampling_baseline_config_uses_registry_capability_and_method_decoding(self) -> None:
        config = {
            "generation": {"decoding": {"temperature": 0.8}},
            "target": {"target_only_baseline": "target_only_kv_decode"},
            "classic_spec": {"decoding": {"top_k": 16, "top_p": 1.0}},
        }

        applied = apply_target_only_sampling_baseline_config(
            config,
            methods=["target_only", "classic_spec"],
            sampling_baseline_methods=DEFAULT_METHOD_REGISTRY.method_names_with_platform_capability(
                "target_only_sampling_baseline"
            ),
            method_decoding_keys=DEFAULT_METHOD_REGISTRY.config_prefixes_with_platform_capability(
                "target_only_sampling_baseline"
            ),
        )

        self.assertTrue(applied)
        self.assertEqual(config["target"]["target_only_baseline"], TARGET_ONLY_SAMPLING_BASELINE)
        self.assertEqual(
            config["generation"]["decoding"],
            {"temperature": 0.8, "top_k": 16, "top_p": 1.0, "mode": "sampling"},
        )

    def test_non_sampling_methods_keep_default_kv_baseline(self) -> None:
        baseline = default_target_only_baseline(
            decoding={},
            methods=["target_only", "sled_async"],
            sampling_baseline_methods=DEFAULT_METHOD_REGISTRY.method_names_with_platform_capability(
                "target_only_sampling_baseline"
            ),
        )

        self.assertEqual(baseline, TARGET_ONLY_KV_DECODE_BASELINE)


if __name__ == "__main__":
    unittest.main()
