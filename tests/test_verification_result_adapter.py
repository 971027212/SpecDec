"""Verifier response-to-result adapter tests."""

from __future__ import annotations

import unittest

from specplatform.core import CandidateProposal
from specplatform.verification import LinearVerifyResponse, linear_verification_result_from_response


class VerificationResultAdapterTest(unittest.TestCase):
    def test_linear_adapter_supports_http_compact_payload_mode(self) -> None:
        proposal = CandidateProposal(
            proposal_id="p-http",
            request_id="req-http",
            worker_id="draft",
            shape="linear",
            tokens=[4],
            metadata={"prefix_ids": [1, 2]},
        )
        response = LinearVerifyResponse(
            request_id="req-http",
            proposal_id="p-http",
            accepted_prefix_len=0,
            verified_tokens=[],
            correction_token=5,
            metadata={"sampling_correction": True},
            timing={"server_total_ms": 0.5},
        )
        timing = {"client_events": [], "response_timing": dict(response.timing)}

        result = linear_verification_result_from_response(
            proposal=proposal,
            response=response,
            backend_name="linear_http",
            timing=timing,
            compact_payload=True,
            compact_timing_metadata=True,
        )

        self.assertEqual(result.request_id, "req-http")
        self.assertEqual(result.proposal_id, "p-http")
        self.assertEqual(result.accepted_prefix_len, 0)
        self.assertEqual(result.correction_token, 5)
        self.assertTrue(result.payload["linear_response_payload_compacted"])
        self.assertNotIn("metadata", result.payload)
        self.assertNotIn("timing", result.payload)
        self.assertEqual(result.metadata["backend_name"], "linear_http")
        self.assertTrue(result.metadata["sampling_correction"])
        self.assertTrue(result.metadata["linear_result_metadata_timing_compacted"])
        self.assertNotIn("timing", result.metadata)

    def test_linear_adapter_supports_full_local_payload_mode(self) -> None:
        proposal = CandidateProposal(
            proposal_id="p-local",
            request_id="req-local",
            worker_id="draft",
            shape="linear",
            tokens=[4],
            metadata={"prefix_ids": [1, 2]},
        )
        response = LinearVerifyResponse(
            request_id="req-local",
            proposal_id="p-local",
            accepted_prefix_len=1,
            verified_tokens=[4],
            bonus_token=6,
            decoding={"mode": "sampling"},
            metadata={"sampling_bonus": True},
            timing={"target_forward_total_ms": 1.0},
        )

        result = linear_verification_result_from_response(
            proposal=proposal,
            response=response,
            backend_name="linear_sampling_local",
            verifier_metadata={"verifier_id": "local-1"},
            include_response_decoding=True,
            include_timing_in_metadata=True,
        )

        self.assertEqual(result.verified_tokens, [4])
        self.assertEqual(result.bonus_token, 6)
        self.assertEqual(result.payload, response.to_dict())
        self.assertEqual(result.metadata["backend_name"], "linear_sampling_local")
        self.assertEqual(result.metadata["verifier_id"], "local-1")
        self.assertEqual(result.metadata["decoding"], {"mode": "sampling"})
        self.assertEqual(result.metadata["timing"], {"target_forward_total_ms": 1.0})


if __name__ == "__main__":
    unittest.main()
