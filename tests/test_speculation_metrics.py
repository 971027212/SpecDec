"""Speculative verification metrics helper tests."""

from __future__ import annotations

import unittest

from specplatform.core import CandidateNode, CandidateProposal, CandidateTree, VerificationResult
from specplatform.metrics import (
    summarize_verification_metrics,
    target_forward_calls_for_result,
    verify_batch_size_for_result,
    verify_http_total_ms_for_result,
)


class SpeculationMetricsTest(unittest.TestCase):
    def test_summarize_linear_verification_metrics(self) -> None:
        proposals = [
            CandidateProposal(
                proposal_id="p-accept",
                request_id="req-1",
                worker_id="draft",
                shape="linear",
                tokens=[1, 2],
                metadata={"prefix_ids": [0]},
            ),
            CandidateProposal(
                proposal_id="p-reject",
                request_id="req-2",
                worker_id="draft",
                shape="linear",
                tokens=[3, 4, 5],
                metadata={"prefix_ids": [0]},
            ),
        ]
        results = [
            VerificationResult(
                request_id="req-1",
                proposal_id="p-accept",
                shape="linear",
                accepted_prefix_len=2,
                verified_tokens=[1, 2],
                bonus_token=9,
                timing={
                    "request_bytes": 100,
                    "response_bytes": 40,
                    "response_timing": {"target_forward_call_count": 1, "batch_size": 2},
                    "client_events": [{"phase": "verify.http_total", "duration_ms": 3.5}],
                },
            ),
            VerificationResult(
                request_id="req-2",
                proposal_id="p-reject",
                shape="linear",
                accepted_prefix_len=1,
                verified_tokens=[3],
                correction_token=8,
                timing={
                    "request_bytes": 120,
                    "response_bytes": 50,
                    "response_timing": {
                        "target_forward_events": [
                            {"metadata": {"shared_forward_id": "fwd-1", "target_forward_call_count": 1}},
                            {"metadata": {"shared_forward_id": "fwd-1", "target_forward_call_count": 1}},
                            {"metadata": {"target_forward_call_count": 2}},
                        ],
                        "batch_size": 2,
                    },
                    "client_events": [{"phase": "verify.http_total", "duration_ms": 4.5}],
                },
            ),
        ]

        summary = summarize_verification_metrics(proposals, results)

        self.assertEqual(summary.proposal_count, 2)
        self.assertEqual(summary.draft_token_count, 5)
        self.assertEqual(summary.accepted_draft_tokens, 3)
        self.assertEqual(summary.rejected_draft_tokens, 2)
        self.assertEqual(summary.correction_events, 1)
        self.assertEqual(summary.bonus_events, 1)
        self.assertEqual(summary.target_forward_call_count, 4)
        self.assertEqual(summary.request_bytes, 220)
        self.assertEqual(summary.response_bytes, 90)
        self.assertEqual(summary.http_total_ms, 8.0)
        self.assertEqual(summary.avg_verify_batch_size, 2.0)
        self.assertEqual(summary.draft_token_acceptance_rate, 0.6)
        self.assertEqual(summary.to_dict()["draft_token_acceptance_rate"], 0.6)

    def test_tree_proposal_uses_tree_node_count_as_draft_length(self) -> None:
        tree = CandidateTree(
            root_prefix_len=1,
            nodes=[
                CandidateNode(1, None, 10, 1, -0.1, "draft"),
                CandidateNode(2, 1, 11, 2, -0.2, "draft"),
            ],
        )
        proposal = CandidateProposal(
            proposal_id="p-tree",
            request_id="req-tree",
            worker_id="draft",
            shape="tree",
            tree=tree,
            metadata={"prefix_ids": [0]},
        )
        result = VerificationResult(
            request_id="req-tree",
            proposal_id="p-tree",
            shape="tree",
            accepted_prefix_len=1,
            verified_tokens=[10],
            timing={
                "response_timing": {
                    "target_tree_forward_events": [
                        {"metadata": {"target_forward_call_count": 3}},
                    ],
                    "batch_size": 4,
                }
            },
        )

        summary = summarize_verification_metrics([proposal], [result])

        self.assertEqual(summary.draft_token_count, 2)
        self.assertEqual(summary.accepted_draft_tokens, 1)
        self.assertEqual(summary.rejected_draft_tokens, 1)
        self.assertEqual(target_forward_calls_for_result(result), 3)
        self.assertEqual(verify_batch_size_for_result(result), 4)
        self.assertEqual(verify_http_total_ms_for_result(result), 0.0)


if __name__ == "__main__":
    unittest.main()
