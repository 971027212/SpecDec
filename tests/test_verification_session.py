"""Target session metadata helper tests."""

from __future__ import annotations

import unittest

from specplatform.core import RuntimeContext
from specplatform.verification import (
    LINEAR_BATCH_SESSION_MAX_GROUP_SIZE_KEY,
    LINEAR_VERIFY_BACKEND_KEY,
    TARGET_SESSION_RUN_ID_KEY,
    linear_target_session_request_metadata,
    target_linear_batch_session_max_group_size,
    target_linear_verify_backend,
    target_session_run_id,
)


class VerificationSessionMetadataTest(unittest.TestCase):
    def test_session_metadata_prefers_run_config_over_method_and_fallback(self) -> None:
        context = RuntimeContext(
            run_config={
                "run_id": "run-a",
                "target_session_run_id": "session-a",
                "target_linear_verify_backend": "session_block",
                "target_linear_batch_session_max_group_size": 8,
            },
            method_config={
                "target_linear_verify_backend": "prefix",
                "target_linear_batch_session_max_group_size": 2,
            },
        )

        metadata = linear_target_session_request_metadata(
            context,
            fallback_metadata={
                "target_session_run_id": "fallback-session",
                "linear_verify_backend": "fallback-backend",
                "linear_batch_session_max_group_size": 1,
            },
        )

        self.assertEqual(target_session_run_id(context), "session-a")
        self.assertEqual(target_linear_verify_backend(context), "session_block")
        self.assertEqual(target_linear_batch_session_max_group_size(context), 8)
        self.assertEqual(
            metadata,
            {
                TARGET_SESSION_RUN_ID_KEY: "session-a",
                LINEAR_VERIFY_BACKEND_KEY: "session_block",
                LINEAR_BATCH_SESSION_MAX_GROUP_SIZE_KEY: 8,
            },
        )

    def test_session_metadata_uses_method_config_and_fallback_when_needed(self) -> None:
        method_context = RuntimeContext(
            run_config={"run_id": "run-b"},
            method_config={
                "target_linear_verify_backend": "prefix",
                "target_linear_batch_session_max_group_size": "3",
            },
        )
        fallback_context = RuntimeContext()

        self.assertEqual(
            linear_target_session_request_metadata(method_context),
            {
                TARGET_SESSION_RUN_ID_KEY: "run-b",
                LINEAR_VERIFY_BACKEND_KEY: "prefix",
                LINEAR_BATCH_SESSION_MAX_GROUP_SIZE_KEY: 3,
            },
        )
        self.assertEqual(
            linear_target_session_request_metadata(
                fallback_context,
                fallback_metadata={
                    "target_session_run_id": "parent-session",
                    "linear_verify_backend": "parent-backend",
                    "linear_batch_session_max_group_size": 4,
                },
            ),
            {
                TARGET_SESSION_RUN_ID_KEY: "parent-session",
                LINEAR_VERIFY_BACKEND_KEY: "parent-backend",
                LINEAR_BATCH_SESSION_MAX_GROUP_SIZE_KEY: 4,
            },
        )


if __name__ == "__main__":
    unittest.main()
