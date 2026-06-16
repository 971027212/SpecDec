from __future__ import annotations

"""Reusable adapters from verifier schema responses to core results."""

from typing import Any

from specplatform.core import CandidateProposal, VerificationResult
from specplatform.verification.payload import (
    compact_linear_response_payload,
    compact_linear_result_timing_metadata,
)
from specplatform.verification.schema import LinearVerifyResponse


def linear_verification_result_from_response(
    *,
    proposal: CandidateProposal,
    response: LinearVerifyResponse,
    backend_name: str,
    timing: dict[str, Any] | None = None,
    verifier_metadata: dict[str, Any] | None = None,
    compact_payload: bool = False,
    compact_timing_metadata: bool = False,
    include_response_decoding: bool = False,
    include_timing_in_metadata: bool = False,
) -> VerificationResult:
    """Adapt a linear verifier response into the runtime-facing result shape.

    Backends can opt into compact HTTP-style payloads or full local payloads
    without reimplementing the core field mapping.
    """
    result_timing = dict(response.timing) if timing is None else dict(timing)
    payload = compact_linear_response_payload(response) if compact_payload else response.to_dict()
    metadata = {
        "backend_name": backend_name,
        **dict(verifier_metadata or {}),
        **dict(response.metadata),
    }
    if include_response_decoding:
        metadata["decoding"] = dict(response.decoding)
    if compact_timing_metadata:
        metadata.update(compact_linear_result_timing_metadata(result_timing))
    elif include_timing_in_metadata:
        metadata["timing"] = dict(result_timing)
    return VerificationResult(
        request_id=proposal.request_id,
        proposal_id=proposal.proposal_id,
        shape=proposal.shape,
        accepted_prefix_len=response.accepted_prefix_len,
        verified_tokens=list(response.verified_tokens),
        correction_token=response.correction_token,
        bonus_token=response.bonus_token,
        timing=result_timing,
        payload=payload,
        metadata=metadata,
    )
