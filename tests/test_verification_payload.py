"""Verifier payload compaction helper tests."""

from __future__ import annotations

import unittest

from specplatform.verification import (
    LINEAR_VERIFY_TRANSPORT_METADATA_KEYS,
    LinearVerifyResponse,
    compact_linear_response_payload,
    compact_linear_result_timing_metadata,
    compact_linear_verify_transport_metadata,
)


class VerificationPayloadCompactionTest(unittest.TestCase):
    def test_linear_verify_transport_metadata_keeps_only_verifier_fields(self) -> None:
        metadata = compact_linear_verify_transport_metadata(
            {
                "prefix_ids": [1, 2],
                "target_session_run_id": "run-1",
                "linear_verify_backend": "session_block",
                "draft_distribution_format": "sparse_nonzero",
                "draft_token_distribution_indices": [[3]],
                "draft_token_distribution_values": [[1.0]],
                "draft_sample_trace": [{"token_id": 3}],
                "draft_token_forward_events": [{"duration_ms": 1.0}],
                "backend_capabilities": {"graph_sample": True},
            }
        )

        self.assertIn("draft_distribution_format", LINEAR_VERIFY_TRANSPORT_METADATA_KEYS)
        self.assertEqual(metadata["target_session_run_id"], "run-1")
        self.assertEqual(metadata["linear_verify_backend"], "session_block")
        self.assertEqual(metadata["draft_token_distribution_indices"], [[3]])
        self.assertTrue(metadata["linear_verify_transport_metadata_compacted"])
        self.assertEqual(metadata["linear_verify_transport_original_key_count"], 9)
        self.assertNotIn("prefix_ids", metadata)
        self.assertNotIn("draft_sample_trace", metadata)
        self.assertNotIn("draft_token_forward_events", metadata)
        self.assertNotIn("backend_capabilities", metadata)

    def test_linear_response_payload_records_removed_metadata_and_timing_keys(self) -> None:
        response = LinearVerifyResponse(
            request_id="req-1",
            proposal_id="p-1",
            accepted_prefix_len=1,
            verified_tokens=[7],
            correction_token=None,
            bonus_token=8,
            decoding={"mode": "sampling"},
            metadata={"sampling_trace": [{"step": 0}], "sampling_bonus": True},
            timing={"target_forward_total_ms": 1.5, "client_events": []},
        )

        payload = compact_linear_response_payload(response)

        self.assertEqual(payload["accepted_prefix_len"], 1)
        self.assertEqual(payload["verified_tokens"], [7])
        self.assertEqual(payload["bonus_token"], 8)
        self.assertTrue(payload["linear_response_payload_compacted"])
        self.assertEqual(payload["linear_response_payload_removed_keys"], ["metadata", "timing"])
        self.assertEqual(payload["linear_response_payload_metadata_keys"], ["sampling_bonus", "sampling_trace"])
        self.assertEqual(payload["linear_response_payload_timing_keys"], ["client_events", "target_forward_total_ms"])
        self.assertNotIn("metadata", payload)
        self.assertNotIn("timing", payload)

    def test_linear_result_timing_metadata_keeps_only_timing_key_provenance(self) -> None:
        compacted = compact_linear_result_timing_metadata(
            {"client_events": [], "response_timing": {}, "network_or_queue_residual_ms": 0.1}
        )

        self.assertTrue(compacted["linear_result_metadata_timing_compacted"])
        self.assertEqual(
            compacted["linear_result_timing_keys"],
            ["client_events", "network_or_queue_residual_ms", "response_timing"],
        )


if __name__ == "__main__":
    unittest.main()
