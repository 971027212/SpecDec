from __future__ import annotations

"""Reusable speculative verification metrics helpers."""

from dataclasses import dataclass
from typing import Any

from specplatform.core import CandidateProposal, VerificationResult


@dataclass(frozen=True)
class VerificationMetricsSummary:
    """Compact summary of verifier-side speculative decoding facts."""

    proposal_count: int = 0
    draft_token_count: int = 0
    accepted_draft_tokens: int = 0
    rejected_draft_tokens: int = 0
    correction_events: int = 0
    bonus_events: int = 0
    target_forward_call_count: int = 0
    request_bytes: int = 0
    response_bytes: int = 0
    http_total_ms: float = 0.0
    avg_verify_batch_size: float | None = None

    @property
    def draft_token_acceptance_rate(self) -> float | None:
        if self.draft_token_count <= 0:
            return None
        return self.accepted_draft_tokens / self.draft_token_count

    def to_dict(self) -> dict[str, Any]:
        return {
            "proposal_count": int(self.proposal_count),
            "draft_token_count": int(self.draft_token_count),
            "accepted_draft_tokens": int(self.accepted_draft_tokens),
            "rejected_draft_tokens": int(self.rejected_draft_tokens),
            "draft_token_acceptance_rate": self.draft_token_acceptance_rate,
            "correction_events": int(self.correction_events),
            "bonus_events": int(self.bonus_events),
            "target_forward_call_count": int(self.target_forward_call_count),
            "request_bytes": int(self.request_bytes),
            "response_bytes": int(self.response_bytes),
            "http_total_ms": float(self.http_total_ms),
            "avg_verify_batch_size": self.avg_verify_batch_size,
        }


def summarize_verification_metrics(
    proposals: list[CandidateProposal],
    results: list[VerificationResult],
) -> VerificationMetricsSummary:
    """Summarize reusable verifier metrics for linear/tree speculative methods."""
    proposal_by_id = {proposal.proposal_id: proposal for proposal in proposals}
    draft_token_count = 0
    accepted_draft_tokens = 0
    rejected_draft_tokens = 0
    correction_events = 0
    bonus_events = 0
    target_forward_call_count = 0
    request_bytes = 0
    response_bytes = 0
    http_total_ms = 0.0
    verify_batch_sizes: list[int] = []

    for result in results:
        proposal = proposal_by_id.get(result.proposal_id)
        draft_len = _proposal_draft_length(proposal)
        accepted = _accepted_draft_token_count(result, draft_len)
        draft_token_count += draft_len
        accepted_draft_tokens += accepted
        rejected_draft_tokens += max(0, draft_len - accepted)
        if result.correction_token is not None or bool(result.metadata.get("sampling_correction")):
            correction_events += 1
        if result.bonus_token is not None:
            bonus_events += 1
        target_forward_call_count += target_forward_calls_for_result(result)
        request_bytes += _int_metric(result.timing, "request_bytes")
        response_bytes += _int_metric(result.timing, "response_bytes")
        http_total_ms += verify_http_total_ms_for_result(result)
        batch_size = verify_batch_size_for_result(result)
        if batch_size is not None:
            verify_batch_sizes.append(batch_size)

    return VerificationMetricsSummary(
        proposal_count=len(results),
        draft_token_count=draft_token_count,
        accepted_draft_tokens=accepted_draft_tokens,
        rejected_draft_tokens=rejected_draft_tokens,
        correction_events=correction_events,
        bonus_events=bonus_events,
        target_forward_call_count=target_forward_call_count,
        request_bytes=request_bytes,
        response_bytes=response_bytes,
        http_total_ms=http_total_ms,
        avg_verify_batch_size=(
            sum(verify_batch_sizes) / len(verify_batch_sizes)
            if verify_batch_sizes
            else None
        ),
    )


def target_forward_calls_for_result(result: VerificationResult) -> int:
    """Estimate logical target forward calls from result metadata/timing."""
    for source in (result.metadata, result.timing, dict(result.timing.get("response_timing") or {}), result.payload):
        if source.get("target_forward_call_count") is not None:
            return max(0, int(source.get("target_forward_call_count") or 0))
    response_timing = dict(result.timing.get("response_timing") or {})
    linear_events = list(response_timing.get("target_forward_events") or [])
    if linear_events:
        return _forward_event_call_count(linear_events)
    tree_events = list(response_timing.get("target_tree_forward_events") or [])
    if tree_events:
        return _forward_event_call_count(tree_events)
    return 0


def verify_batch_size_for_result(result: VerificationResult) -> int | None:
    """Return the observed verifier batch size for a result when available."""
    response_timing = dict(result.timing.get("response_timing") or {})
    for source in (response_timing, result.timing, result.metadata):
        value = source.get("batch_size")
        if value is not None:
            return int(value)
    value = result.timing.get("target_pool_batch_size") or result.metadata.get("target_pool_batch_size")
    return None if value is None else int(value)


def verify_http_total_ms_for_result(result: VerificationResult) -> float:
    """Return client HTTP verify duration for a result when timing records it."""
    total = 0.0
    for event in result.timing.get("client_events", []):
        if event.get("phase") == "verify.http_total":
            total += float(event.get("duration_ms") or 0.0)
    if total:
        return total
    return float(result.timing.get("client_http_total_ms") or 0.0)


def _proposal_draft_length(proposal: CandidateProposal | None) -> int:
    if proposal is None:
        return 0
    if proposal.shape == "tree" and proposal.tree is not None:
        return len(proposal.tree.nodes)
    if proposal.tokens:
        return len(proposal.tokens)
    return max(0, int(proposal.draft_length or 0))


def _accepted_draft_token_count(result: VerificationResult, draft_len: int) -> int:
    accepted = int(result.accepted_prefix_len or 0)
    return max(0, min(accepted, draft_len))


def _forward_event_call_count(events: list[dict[str, Any]]) -> int:
    calls = 0
    seen_shared_ids: set[str] = set()
    for event in events:
        metadata = dict(event.get("metadata") or {})
        shared_id = (
            metadata.get("shared_forward_id")
            or event.get("shared_forward_id")
            or event.get("shared_batch_event_id")
        )
        if shared_id is not None:
            shared_id = str(shared_id)
            if shared_id in seen_shared_ids:
                continue
            seen_shared_ids.add(shared_id)
        calls += max(0, int(metadata.get("target_forward_call_count") or event.get("target_forward_call_count") or 1))
    return calls


def _int_metric(source: dict[str, Any], key: str) -> int:
    value = source.get(key)
    return 0 if value is None else int(value)
