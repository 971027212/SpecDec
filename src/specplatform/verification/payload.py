from __future__ import annotations

"""Reusable verifier payload compaction helpers.

Cross-device methods should keep wire payloads and local result metadata small.
The verifier client can still expose the important facts directly on
VerificationResult while recording which large metadata/timing sections were
removed from nested payload dictionaries.
"""

from typing import Any

from specplatform.verification.schema import LinearVerifyResponse


LINEAR_VERIFY_TRANSPORT_METADATA_KEYS = frozenset(
    {
        "request_id",
        "proposal_id",
        "batch_id",
        "run_id",
        "session_id",
        "target_session_id",
        "target_session_run_id",
        "linear_verify_backend",
        "target_linear_verify_backend",
        "linear_forward_backend",
        "sampling_target_verify_backend",
        "sampling_verify_backend",
        "linear_batch_session_max_group_size",
        "target_linear_batch_session_max_group_size",
        "decoding",
        "decoding_mode",
        "temperature",
        "top_p",
        "top_k",
        "seed",
        "draft_distribution_format",
        "draft_distribution_original_format",
        "draft_distribution_vocab_size",
        "draft_distribution_nonzero_count",
        "draft_distribution_step_lengths",
        "draft_distribution_flat_indices",
        "draft_distribution_flat_values",
        "draft_distribution_binary",
        "draft_distribution_binary_transport",
        "draft_token_distribution_indices",
        "draft_token_distribution_values",
        "draft_token_distributions",
        "draft_distributions",
        "classic_spec_official",
        "classic_spec_require_sparse_q",
        "classic_spec_draft_distribution_transport",
        "draft_distribution_transport",
    }
)


def compact_linear_verify_transport_metadata(metadata: dict[str, Any]) -> dict[str, Any]:
    """Keep only fields the remote linear verifier needs to verify a proposal."""
    raw = dict(metadata or {})
    compacted = {
        key: value
        for key, value in raw.items()
        if key in LINEAR_VERIFY_TRANSPORT_METADATA_KEYS
    }
    compacted["linear_verify_transport_metadata_compacted"] = True
    compacted["linear_verify_transport_original_key_count"] = len(raw)
    compacted["linear_verify_transport_key_count"] = len(compacted)
    return compacted


def compact_linear_response_payload(response: LinearVerifyResponse) -> dict[str, Any]:
    """Keep linear VerificationResult.payload small; fields/metadata carry facts."""
    return {
        "request_id": response.request_id,
        "proposal_id": response.proposal_id,
        "accepted_prefix_len": int(response.accepted_prefix_len),
        "verified_tokens": [int(token_id) for token_id in response.verified_tokens],
        "correction_token": response.correction_token,
        "bonus_token": response.bonus_token,
        "decoding": dict(response.decoding),
        "linear_response_payload_compacted": True,
        "linear_response_payload_removed_keys": ["metadata", "timing"],
        "linear_response_payload_metadata_keys": sorted(dict(response.metadata)),
        "linear_response_payload_timing_keys": sorted(dict(response.timing)),
    }


def compact_linear_result_timing_metadata(timing: dict[str, Any]) -> dict[str, Any]:
    """Store timing key provenance without duplicating the timing tree in metadata."""
    return {
        "linear_result_metadata_timing_compacted": True,
        "linear_result_timing_keys": sorted(dict(timing)),
    }
