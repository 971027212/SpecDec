"""Linear verifier early-stop metadata helper tests."""

from __future__ import annotations

from types import SimpleNamespace
import unittest

from specplatform.core import DraftBudget, RuntimeContext
from specplatform.draft import DraftGeneration
from specplatform.methods import LinearCandidateStrategy
from specplatform.verification import (
    LINEAR_EARLY_MISMATCH_AT_KEY,
    LINEAR_EARLY_MISMATCH_RETURN_KEY,
    LINEAR_VERIFY_STOP_AFTER_FIRST_MISMATCH_KEY,
    linear_early_mismatch_metadata,
    linear_early_stop_request_metadata,
    linear_verify_stop_after_first_mismatch_enabled,
)


class LinearEarlyStopMetadataTest(unittest.TestCase):
    def test_linear_early_stop_request_metadata_normalizes_boolish_config(self) -> None:
        self.assertEqual(
            linear_early_stop_request_metadata({LINEAR_VERIFY_STOP_AFTER_FIRST_MISMATCH_KEY: "yes"}),
            {LINEAR_VERIFY_STOP_AFTER_FIRST_MISMATCH_KEY: True},
        )
        self.assertEqual(linear_early_stop_request_metadata({}), {})
        self.assertTrue(
            linear_verify_stop_after_first_mismatch_enabled(
                {LINEAR_VERIFY_STOP_AFTER_FIRST_MISMATCH_KEY: 1}
            )
        )

    def test_linear_early_mismatch_metadata_uses_standard_keys(self) -> None:
        self.assertEqual(
            linear_early_mismatch_metadata(0),
            {
                LINEAR_EARLY_MISMATCH_RETURN_KEY: True,
                LINEAR_EARLY_MISMATCH_AT_KEY: 0,
            },
        )
        self.assertEqual(
            linear_early_mismatch_metadata(None),
            {
                LINEAR_EARLY_MISMATCH_RETURN_KEY: False,
                LINEAR_EARLY_MISMATCH_AT_KEY: None,
            },
        )

    def test_linear_candidate_strategy_adds_early_stop_request_metadata(self) -> None:
        class DraftRunner:
            runner_id = "draft"

            def generate_tokens(self, **kwargs: object) -> DraftGeneration:
                self.kwargs = dict(kwargs)
                return DraftGeneration(tokens=[7, 8], metadata={"runner_id": "draft"})

        strategy = LinearCandidateStrategy(proposal_prefix="linear")
        proposal = strategy.propose(
            session=SimpleNamespace(
                request_id="req-1",
                step_idx=0,
                prefix_ids=[1, 2],
                remaining_tokens=4,
            ),
            draft_runner=DraftRunner(),
            budget=DraftBudget(max_tokens=2),
            context=RuntimeContext(
                method_config={LINEAR_VERIFY_STOP_AFTER_FIRST_MISMATCH_KEY: True},
            ),
        )

        self.assertTrue(proposal.metadata[LINEAR_VERIFY_STOP_AFTER_FIRST_MISMATCH_KEY])


if __name__ == "__main__":
    unittest.main()
