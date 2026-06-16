from __future__ import annotations

"""Reusable verify-batch dispatch helpers."""

from collections.abc import Callable
from typing import TypeVar

from specplatform.core import CandidateProposal, RuntimeContext, VerificationResult


TResult = TypeVar("TResult", bound=VerificationResult)


def verify_batch_with_chunking(
    proposals: list[CandidateProposal],
    context: RuntimeContext | None,
    *,
    verify_single: Callable[[CandidateProposal, RuntimeContext | None], TResult],
    verify_many: Callable[[list[CandidateProposal], RuntimeContext | None], list[TResult]],
    max_batch_items: int | None = None,
) -> list[TResult]:
    """Dispatch proposals through single, whole-batch, or chunked verify paths."""
    if not proposals:
        return []
    normalized_max = None if max_batch_items is None else int(max_batch_items)
    if normalized_max is not None and normalized_max > 0 and len(proposals) > normalized_max:
        chunks = [
            proposals[index : index + normalized_max]
            for index in range(0, len(proposals), normalized_max)
        ]
        results: list[TResult] = []
        for chunk_index, chunk in enumerate(chunks):
            chunk_results = verify_batch_with_chunking(
                chunk,
                context,
                verify_single=verify_single,
                verify_many=verify_many,
                max_batch_items=normalized_max,
            )
            annotate_batch_chunk_results(
                chunk_results,
                chunk_index=chunk_index,
                chunk_count=len(chunks),
                original_size=len(proposals),
                max_batch_items=normalized_max,
            )
            results.extend(chunk_results)
        return results
    if len(proposals) <= 1:
        return [verify_single(proposal, context) for proposal in proposals]
    return verify_many(proposals, context)


def annotate_batch_chunk_results(
    results: list[TResult],
    *,
    chunk_index: int,
    chunk_count: int,
    original_size: int,
    max_batch_items: int,
) -> None:
    """Attach client-side chunk metadata to result timing dictionaries."""
    for result in results:
        result.timing["client_batch_chunk_index"] = int(chunk_index)
        result.timing["client_batch_chunk_count"] = int(chunk_count)
        result.timing["client_batch_original_size"] = int(original_size)
        result.timing["client_batch_max_items"] = int(max_batch_items)
