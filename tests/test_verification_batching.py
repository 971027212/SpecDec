"""Verifier batch dispatch helper tests."""

from __future__ import annotations

import unittest

from specplatform.core import CandidateProposal, VerificationResult
from specplatform.verification import verify_batch_with_chunking


def _proposal(index: int) -> CandidateProposal:
    return CandidateProposal(
        proposal_id=f"p-{index}",
        request_id=f"req-{index}",
        worker_id="draft",
        shape="linear",
        tokens=[index],
        metadata={"prefix_ids": [1]},
    )


def _result(proposal: CandidateProposal, *, mode: str) -> VerificationResult:
    return VerificationResult(
        request_id=proposal.request_id,
        proposal_id=proposal.proposal_id,
        shape=proposal.shape,
        accepted_prefix_len=0,
        verified_tokens=[],
        timing={"mode": mode},
        payload={},
        metadata={"mode": mode},
    )


class VerificationBatchingTest(unittest.TestCase):
    def test_empty_batch_returns_empty_without_calling_backends(self) -> None:
        calls: list[str] = []

        results = verify_batch_with_chunking(
            [],
            None,
            verify_single=lambda proposal, context: calls.append("single") or _result(proposal, mode="single"),
            verify_many=lambda proposals, context: calls.append("many") or [],
            max_batch_items=2,
        )

        self.assertEqual(results, [])
        self.assertEqual(calls, [])

    def test_single_item_uses_single_callback(self) -> None:
        calls: list[str] = []

        results = verify_batch_with_chunking(
            [_proposal(0)],
            None,
            verify_single=lambda proposal, context: calls.append(proposal.proposal_id) or _result(proposal, mode="single"),
            verify_many=lambda proposals, context: calls.append("many") or [],
            max_batch_items=2,
        )

        self.assertEqual([result.proposal_id for result in results], ["p-0"])
        self.assertEqual(results[0].timing["mode"], "single")
        self.assertEqual(calls, ["p-0"])

    def test_large_batch_chunks_and_annotates_results(self) -> None:
        calls: list[list[str]] = []

        def verify_many(proposals: list[CandidateProposal], context: object) -> list[VerificationResult]:
            del context
            calls.append([proposal.proposal_id for proposal in proposals])
            return [_result(proposal, mode="many") for proposal in proposals]

        results = verify_batch_with_chunking(
            [_proposal(index) for index in range(5)],
            None,
            verify_single=lambda proposal, context: _result(proposal, mode="single"),
            verify_many=verify_many,
            max_batch_items=2,
        )

        self.assertEqual(calls, [["p-0", "p-1"], ["p-2", "p-3"]])
        self.assertEqual([result.proposal_id for result in results], ["p-0", "p-1", "p-2", "p-3", "p-4"])
        self.assertEqual([result.timing["mode"] for result in results], ["many", "many", "many", "many", "single"])
        self.assertEqual([result.timing["client_batch_chunk_index"] for result in results], [0, 0, 1, 1, 2])
        self.assertTrue(all(result.timing["client_batch_chunk_count"] == 3 for result in results))
        self.assertTrue(all(result.timing["client_batch_original_size"] == 5 for result in results))
        self.assertTrue(all(result.timing["client_batch_max_items"] == 2 for result in results))


if __name__ == "__main__":
    unittest.main()
