"""Verifier request builder tests."""

from __future__ import annotations

import unittest

from specplatform.core import CandidateNode, CandidateProposal, CandidateTree, RuntimeContext
from specplatform.verification import (
    build_linear_batch_verify_request,
    build_linear_verify_request,
    build_tree_batch_verify_request,
    build_tree_verify_request,
)


class VerificationRequestBuilderTest(unittest.TestCase):
    def test_linear_request_builder_merges_decoding_and_applies_metadata_transform(self) -> None:
        proposal = CandidateProposal(
            proposal_id="p-linear",
            request_id="req-1",
            worker_id="draft",
            shape="linear",
            tokens=[7, 8],
            metadata={
                "prefix_ids": [1, 2],
                "allow_bonus": False,
                "decoding": {"seed": 123},
                "draft_distribution_format": "sparse_nonzero",
                "draft_sample_trace": [{"token_id": 7}],
            },
        )
        context = RuntimeContext(
            run_config={
                "decoding": {"mode": "sampling", "temperature": 0.9},
                "top_k": 16,
                "eos_token_ids": [99],
            },
            method_config={
                "decoding": {"top_p": 0.8},
                "top_k": 4,
            },
        )

        request = build_linear_verify_request(
            proposal,
            context,
            metadata_transform=lambda metadata: {
                key: value
                for key, value in metadata.items()
                if key != "draft_sample_trace"
            },
        )

        self.assertEqual(request.request_id, "req-1")
        self.assertEqual(request.proposal_id, "p-linear")
        self.assertEqual(request.prefix_ids, [1, 2])
        self.assertEqual(request.draft_tokens, [7, 8])
        self.assertEqual(request.eos_token_ids, [99])
        self.assertFalse(request.allow_bonus)
        self.assertEqual(
            request.decoding,
            {
                "mode": "sampling",
                "temperature": 0.9,
                "top_p": 0.8,
                "seed": 123,
                "top_k": 4,
            },
        )
        self.assertEqual(request.metadata["draft_distribution_format"], "sparse_nonzero")
        self.assertNotIn("draft_sample_trace", request.metadata)

    def test_linear_batch_request_builder_uses_stable_batch_metadata(self) -> None:
        proposals = [
            CandidateProposal(
                proposal_id=f"p-{index}",
                request_id=f"req-{index}",
                worker_id="draft",
                shape="linear",
                tokens=[index],
                metadata={"prefix_ids": [1], "eos_token_ids": 2},
            )
            for index in range(2)
        ]

        batch = build_linear_batch_verify_request(proposals)

        self.assertEqual(batch.batch_id, "batch:p-0,p-1")
        self.assertEqual(batch.metadata["proposal_ids"], ["p-0", "p-1"])
        self.assertEqual([item.kind for item in batch.items], ["linear", "linear"])
        self.assertEqual([item.request.eos_token_ids for item in batch.items], [[2], [2]])

    def test_tree_request_builders_preserve_tree_and_batch_items(self) -> None:
        tree = CandidateTree(
            root_prefix_len=2,
            nodes=[
                CandidateNode(
                    node_id=1,
                    parent_id=None,
                    token_id=5,
                    depth=1,
                    draft_logprob=-0.1,
                    draft_worker_id="draft",
                )
            ],
        )
        proposal = CandidateProposal(
            proposal_id="p-tree",
            request_id="req-tree",
            worker_id="draft",
            shape="tree",
            tree=tree,
            metadata={"prefix_ids": [3, 4], "allow_bonus": True},
        )

        request = build_tree_verify_request(proposal)
        batch = build_tree_batch_verify_request([proposal], batch_id_prefix="tree-batch")

        self.assertIs(request.tree, tree)
        self.assertEqual(request.prefix_ids, [3, 4])
        self.assertTrue(request.allow_bonus)
        self.assertEqual(batch.batch_id, "tree-batch:p-tree")
        self.assertEqual(batch.items[0].kind, "tree")
        self.assertIs(batch.items[0].request.tree, tree)


if __name__ == "__main__":
    unittest.main()
