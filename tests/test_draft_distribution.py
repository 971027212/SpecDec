"""Reusable draft distribution metadata tests."""

from __future__ import annotations

import unittest

from specplatform.draft import (
    FULL_VOCAB_FORMAT,
    SPARSE_NONZERO_FORMAT,
    draft_distribution_is_sparse_smaller,
    draft_distribution_metadata,
    normalize_draft_distribution_transport,
    sparse_draft_distribution_payload,
)


class DraftDistributionMetadataTest(unittest.TestCase):
    def test_auto_transport_prefers_sparse_when_nonzero_payload_is_smaller(self) -> None:
        metadata = draft_distribution_metadata(
            [
                [0.0, 1.0, 0.0, 0.0],
                [0.5, 0.0, 0.5, 0.0],
            ],
            transport="auto",
            require_sparse_q=True,
            require_sparse_key="classic_spec_require_sparse_q",
            method_label="classic_spec",
        )

        self.assertEqual(metadata["draft_distribution_format"], SPARSE_NONZERO_FORMAT)
        self.assertEqual(metadata["draft_distribution_vocab_size"], 4)
        self.assertEqual(metadata["draft_token_distribution_indices"], [[1], [0, 2]])
        self.assertEqual(metadata["draft_token_distribution_values"], [[1.0], [0.5, 0.5]])
        self.assertTrue(metadata["classic_spec_require_sparse_q"])

    def test_full_transport_keeps_full_vocab_distribution_when_allowed(self) -> None:
        distributions = [[0.25, 0.75]]

        metadata = draft_distribution_metadata(
            distributions,
            transport="full",
            require_sparse_q=False,
            require_sparse_key="classic_spec_require_sparse_q",
            method_label="classic_spec",
        )

        self.assertEqual(metadata["draft_distribution_format"], FULL_VOCAB_FORMAT)
        self.assertIs(metadata["draft_token_distributions"], distributions)
        self.assertIs(metadata["draft_distributions"], distributions)
        self.assertFalse(metadata["classic_spec_require_sparse_q"])

    def test_require_sparse_rejects_full_vocab_transport(self) -> None:
        with self.assertRaisesRegex(ValueError, "classic_spec require_sparse_q is enabled"):
            draft_distribution_metadata(
                [[0.25, 0.75]],
                transport="full",
                require_sparse_q=True,
                require_sparse_key="classic_spec_require_sparse_q",
                method_label="classic_spec",
            )

    def test_transport_normalization_rejects_unknown_values_with_method_label(self) -> None:
        with self.assertRaisesRegex(ValueError, "Unsupported classic_spec draft distribution transport"):
            normalize_draft_distribution_transport("tensor-json", method_label="classic_spec")

    def test_sparse_payload_helper_returns_indices_and_values(self) -> None:
        indices, values = sparse_draft_distribution_payload([[0.0, 0.4, 0.0, 0.6]])

        self.assertEqual(indices, [[1, 3]])
        self.assertEqual(values, [[0.4, 0.6]])
        self.assertTrue(draft_distribution_is_sparse_smaller([[0.0, 1.0, 0.0, 0.0]]))
        self.assertFalse(draft_distribution_is_sparse_smaller([[0.5, 0.5]]))


if __name__ == "__main__":
    unittest.main()
