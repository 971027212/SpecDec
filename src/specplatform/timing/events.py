from __future__ import annotations

"""TimingSpan 到 PhaseEvent 的转换。"""

from collections.abc import Callable, Sized
from typing import Any

from specplatform.core import PhaseEvent
from specplatform.timing.span import TimingSpan


_DRAFT_Q_PAYLOAD_KEYS = {
    "draft_token_distribution_indices",
    "draft_token_distribution_values",
    "draft_token_distributions",
    "draft_distributions",
    "draft_distribution_flat_indices",
    "draft_distribution_flat_values",
}


def phase_category(phase: str) -> str:
    """根据 phase 前缀推导粗粒度类别。"""
    prefix = phase.split(".", maxsplit=1)[0]
    known = {
        "runtime",
        "scheduler",
        "draft",
        "verify",
        "accept",
        "session",
        "request",
        "setup",
        "artifact",
        "plot",
    }
    return prefix if prefix in known else "runtime"


def compact_event_metadata(metadata: dict[str, Any] | None) -> dict[str, Any]:
    """Drop large classic-spec q payloads from timing events, keeping audit summaries."""
    compacted = dict(metadata or {})
    present_payload_keys = sorted(key for key in _DRAFT_Q_PAYLOAD_KEYS if key in compacted)
    if not present_payload_keys:
        return compacted

    summary = _draft_q_payload_summary(compacted)
    for key in present_payload_keys:
        compacted.pop(key, None)
    compacted.update(summary)
    compacted["draft_distribution_payload_compacted"] = True
    compacted["draft_distribution_payload_keys_removed"] = present_payload_keys
    return compacted


def _draft_q_payload_summary(metadata: dict[str, Any]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    raw_indices = metadata.get("draft_token_distribution_indices")
    raw_values = metadata.get("draft_token_distribution_values")
    if isinstance(raw_indices, list):
        step_count = len(raw_indices)
        nonzero_count = sum(len(list(step_indices)) for step_indices in raw_indices)
        summary["draft_distribution_step_count"] = int(step_count)
        summary["draft_distribution_nonzero_count"] = int(nonzero_count)
        summary["draft_distribution_max_step_nonzero_count"] = (
            max((len(list(step_indices)) for step_indices in raw_indices), default=0)
            if step_count
            else 0
        )
    elif isinstance(raw_values, list):
        step_count = len(raw_values)
        nonzero_count = sum(len(list(step_values)) for step_values in raw_values)
        summary["draft_distribution_step_count"] = int(step_count)
        summary["draft_distribution_nonzero_count"] = int(nonzero_count)
        summary["draft_distribution_max_step_nonzero_count"] = (
            max((len(list(step_values)) for step_values in raw_values), default=0)
            if step_count
            else 0
        )

    raw_full = metadata.get("draft_token_distributions") or metadata.get("draft_distributions")
    if isinstance(raw_full, list):
        summary.setdefault("draft_distribution_step_count", len(raw_full))
        if raw_full and isinstance(raw_full[0], list):
            summary.setdefault("draft_distribution_vocab_size", len(raw_full[0]))

    raw_step_lengths = metadata.get("draft_distribution_step_lengths")
    raw_flat_indices = metadata.get("draft_distribution_flat_indices")
    raw_flat_values = metadata.get("draft_distribution_flat_values")
    if isinstance(raw_step_lengths, list) and (_has_len(raw_flat_indices) or _has_len(raw_flat_values)):
        step_lengths = [int(length) for length in raw_step_lengths]
        summary["draft_distribution_step_count"] = len(step_lengths)
        summary["draft_distribution_nonzero_count"] = sum(step_lengths)
        summary["draft_distribution_max_step_nonzero_count"] = max(step_lengths, default=0)

    if "draft_distribution_vocab_size" in metadata:
        summary["draft_distribution_vocab_size"] = int(metadata.get("draft_distribution_vocab_size") or 0)
    if "draft_distribution_format" in metadata:
        summary["draft_distribution_format"] = metadata.get("draft_distribution_format")
    return summary


def _has_len(value: Any) -> bool:
    return isinstance(value, Sized) and not isinstance(value, (str, bytes, bytearray, memoryview, dict))


def event_from_span(
    span: TimingSpan,
    *,
    event_id_factory: Callable[[], str],
    span_kind: str = "leaf",
    attribution: str | None = None,
    tokens_in: int | None = None,
    tokens_out: int | None = None,
    metadata: dict | None = None,
) -> PhaseEvent:
    """把一个真实测量 span 转成 system 事件。"""
    measured = span.measured_duration_ms
    return PhaseEvent(
        event_id=event_id_factory(),
        span_id=span.span_id,
        parent_span_id=None,
        run_id=span.run_id or "",
        request_id=span.request_id or span.batch_id or "",
        session_id=span.session_id,
        method=span.method,
        plan_id=span.plan_id,
        phase=span.phase,
        phase_category=phase_category(span.phase),
        event_scope="system",
        span_kind=span_kind,
        duration_ms=measured,
        measured_duration_ms=measured,
        attributed_duration_ms=measured,
        worker_id=span.worker_id,
        batch_id=span.batch_id,
        proposal_id=span.proposal_id,
        shared=span.shared,
        attribution=attribution,
        round=span.round_id,
        tokens_in=tokens_in,
        tokens_out=tokens_out,
        start_ns=span.start_ns,
        end_ns=span.end_ns,
        metadata=compact_event_metadata({**dict(span.metadata), **dict(metadata or {})}),
    )


def attribution_event_from_span(
    span: TimingSpan,
    *,
    event_id_factory: Callable[[], str],
    request_id: str,
    proposal_id: str | None,
    attributed_duration_ms: float,
    tokens_in: int | None = None,
    tokens_out: int | None = None,
    metadata: dict | None = None,
) -> PhaseEvent:
    """基于 parent span 生成 request-level attribution 事件。"""
    measured = span.measured_duration_ms
    return PhaseEvent(
        event_id=event_id_factory(),
        span_id=span.span_id,
        parent_span_id=span.span_id,
        run_id=span.run_id or "",
        request_id=request_id,
        session_id=request_id,
        method=span.method,
        plan_id=span.plan_id,
        phase="verify.request_attributed",
        phase_category="verify",
        event_scope="request",
        span_kind="attribution",
        duration_ms=attributed_duration_ms,
        measured_duration_ms=measured,
        attributed_duration_ms=attributed_duration_ms,
        worker_id=span.worker_id,
        batch_id=span.batch_id,
        proposal_id=proposal_id,
        shared=False,
        attribution="request_average",
        round=span.round_id,
        tokens_in=tokens_in,
        tokens_out=tokens_out,
        start_ns=span.start_ns,
        end_ns=span.end_ns,
        metadata=compact_event_metadata({**dict(span.metadata), **dict(metadata or {})}),
    )
