from __future__ import annotations

"""Reusable draft distribution metadata helpers.

Draft strategies produce tokens and optional q distributions.  This module owns
the shared metadata shape used by verifier transport, sampling verification,
timing compaction, and future sampling-style speculative methods.
"""

from typing import Any


SPARSE_NONZERO_FORMAT = "sparse_nonzero"
FULL_VOCAB_FORMAT = "full_vocab"
SUPPORTED_DRAFT_DISTRIBUTION_TRANSPORTS = frozenset(
    {"auto", "sparse", "sparse_nonzero", "full", "full_vocab"}
)


def normalize_draft_distribution_transport(value: Any | None, *, method_label: str | None = None) -> str:
    """Normalize a config value into a supported draft q transport name."""
    transport = str(value or "auto").strip().lower()
    if transport not in SUPPORTED_DRAFT_DISTRIBUTION_TRANSPORTS:
        if method_label:
            raise ValueError(f"Unsupported {method_label} draft distribution transport: {transport!r}")
        raise ValueError(f"Unsupported draft distribution transport: {transport!r}")
    return transport


def draft_distribution_metadata(
    distributions: list[list[float]],
    *,
    transport: Any | None = "auto",
    require_sparse_q: bool = False,
    require_sparse_key: str = "require_sparse_q",
    method_label: str = "method",
) -> dict[str, Any]:
    """Build verifier-facing metadata for draft token distributions.

    The algorithm decides whether it needs q.  This helper only standardizes how
    q is represented: sparse nonzero metadata when requested/beneficial, or
    full-vocab metadata when allowed.
    """
    normalized_transport = normalize_draft_distribution_transport(transport, method_label=method_label)
    require_sparse_q = bool(require_sparse_q)
    if normalized_transport in {"sparse", "sparse_nonzero"} or (
        normalized_transport == "auto" and draft_distribution_is_sparse_smaller(distributions)
    ):
        return sparse_draft_distribution_metadata(
            distributions,
            require_sparse_q=require_sparse_q,
            require_sparse_key=require_sparse_key,
        )
    if require_sparse_q:
        raise ValueError(
            f"{method_label} require_sparse_q is enabled, but the draft distribution is not sparse. "
            "Use a truncating sampler such as top_k/top_p or set draft_distribution_transport='sparse'."
        )
    return {
        "draft_distribution_format": FULL_VOCAB_FORMAT,
        "draft_token_distributions": distributions,
        "draft_distributions": distributions,
        require_sparse_key: False,
    }


def sparse_draft_distribution_metadata(
    distributions: list[list[float]],
    *,
    require_sparse_q: bool = False,
    require_sparse_key: str = "require_sparse_q",
) -> dict[str, Any]:
    """Build nested sparse-q metadata from dense per-step distributions."""
    indices, values = sparse_draft_distribution_payload(distributions)
    return {
        "draft_distribution_format": SPARSE_NONZERO_FORMAT,
        "draft_distribution_vocab_size": len(distributions[0]) if distributions else 0,
        "draft_token_distribution_indices": indices,
        "draft_token_distribution_values": values,
        require_sparse_key: bool(require_sparse_q),
    }


def sparse_draft_distribution_payload(
    distributions: list[list[float]],
) -> tuple[list[list[int]], list[list[float]]]:
    """Return sparse nonzero indices/values for dense q distributions."""
    indices: list[list[int]] = []
    values: list[list[float]] = []
    for distribution in distributions:
        nonzero_indices = [index for index, prob in enumerate(distribution) if float(prob) > 0.0]
        indices.append(nonzero_indices)
        values.append([float(distribution[index]) for index in nonzero_indices])
    return indices, values


def draft_distribution_is_sparse_smaller(distributions: list[list[float]]) -> bool:
    """Heuristic used by auto transport: sparse is smaller than dense JSON."""
    if not distributions:
        return False
    vocab_size = len(distributions[0])
    if vocab_size <= 0:
        return False
    nonzero_count = sum(1 for distribution in distributions for prob in distribution if float(prob) > 0.0)
    return nonzero_count * 2 < vocab_size * len(distributions)
