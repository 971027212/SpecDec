from __future__ import annotations

"""Reusable verifier request builders.

Methods and runtimes produce CandidateProposal objects.  Verifier backends use
this module to turn those proposals into schema-level requests without
duplicating prefix/eos/decoding/batch metadata rules.
"""

from collections.abc import Callable
from typing import Any

from specplatform.core import CandidateProposal, RuntimeContext
from specplatform.verification.schema import (
    BatchVerifyItem,
    BatchVerifyRequest,
    LinearVerifyRequest,
    TreeVerifyRequest,
)


MetadataTransform = Callable[[dict[str, Any]], dict[str, Any]]


def build_linear_verify_request(
    proposal: CandidateProposal,
    context: RuntimeContext | None = None,
    *,
    metadata_transform: MetadataTransform | None = None,
) -> LinearVerifyRequest:
    """Build a linear verifier request from a linear proposal."""
    if proposal.shape != "linear":
        raise ValueError("build_linear_verify_request requires a linear proposal.")
    return LinearVerifyRequest(
        request_id=proposal.request_id,
        proposal_id=proposal.proposal_id,
        prefix_ids=proposal_prefix_ids(proposal, shape_name="Linear"),
        draft_tokens=list(proposal.tokens),
        eos_token_ids=proposal_eos_token_ids(proposal, context),
        allow_bonus=bool(proposal.metadata.get("allow_bonus", True)),
        decoding=decoding_for_proposal(proposal, context),
        metadata=_metadata_for_proposal(proposal, metadata_transform),
    )


def build_linear_batch_verify_request(
    proposals: list[CandidateProposal],
    context: RuntimeContext | None = None,
    *,
    metadata_transform: MetadataTransform | None = None,
    batch_id_prefix: str = "batch",
) -> BatchVerifyRequest:
    """Build a batch verifier request containing linear proposal items."""
    requests = [
        build_linear_verify_request(
            proposal,
            context,
            metadata_transform=metadata_transform,
        )
        for proposal in proposals
    ]
    return BatchVerifyRequest(
        batch_id=batch_id_for_proposals(proposals, prefix=batch_id_prefix),
        items=[BatchVerifyItem(kind="linear", request=request) for request in requests],
        metadata={"proposal_ids": [proposal.proposal_id for proposal in proposals]},
    )


def build_tree_verify_request(
    proposal: CandidateProposal,
    context: RuntimeContext | None = None,
    *,
    metadata_transform: MetadataTransform | None = None,
) -> TreeVerifyRequest:
    """Build a tree verifier request from a tree proposal."""
    if proposal.shape != "tree" or proposal.tree is None:
        raise ValueError("build_tree_verify_request requires a tree proposal.")
    return TreeVerifyRequest(
        request_id=proposal.request_id,
        proposal_id=proposal.proposal_id,
        prefix_ids=proposal_prefix_ids(proposal, shape_name="Tree"),
        tree=proposal.tree,
        eos_token_ids=proposal_eos_token_ids(proposal, context),
        allow_bonus=bool(proposal.metadata.get("allow_bonus", True)),
        decoding=decoding_for_proposal(proposal, context),
        metadata=_metadata_for_proposal(proposal, metadata_transform),
    )


def build_tree_batch_verify_request(
    proposals: list[CandidateProposal],
    context: RuntimeContext | None = None,
    *,
    metadata_transform: MetadataTransform | None = None,
    batch_id_prefix: str = "batch",
) -> BatchVerifyRequest:
    """Build a batch verifier request containing tree proposal items."""
    requests = [
        build_tree_verify_request(
            proposal,
            context,
            metadata_transform=metadata_transform,
        )
        for proposal in proposals
    ]
    return BatchVerifyRequest(
        batch_id=batch_id_for_proposals(proposals, prefix=batch_id_prefix),
        items=[BatchVerifyItem(kind="tree", request=request) for request in requests],
        metadata={"proposal_ids": [proposal.proposal_id for proposal in proposals]},
    )


def proposal_prefix_ids(proposal: CandidateProposal, *, shape_name: str = "Verifier") -> list[int]:
    """Read the draft-before prefix from proposal metadata."""
    prefix_ids = proposal.metadata.get("prefix_ids")
    if prefix_ids is None:
        raise ValueError(f"{shape_name} proposal metadata must include prefix_ids.")
    return [int(token_id) for token_id in prefix_ids]


def proposal_eos_token_ids(proposal: CandidateProposal, context: RuntimeContext | None) -> list[int]:
    """Read EOS ids with proposal metadata taking precedence over context config."""
    raw = proposal.metadata.get("eos_token_ids")
    if raw is None and context is not None:
        raw = context.method_config.get("eos_token_ids") or context.run_config.get("eos_token_ids")
    if raw is None:
        return []
    if isinstance(raw, int):
        return [int(raw)]
    return [int(token_id) for token_id in raw]


def decoding_for_proposal(proposal: CandidateProposal, context: RuntimeContext | None) -> dict[str, Any]:
    """Merge decoding config from context and proposal metadata."""
    decoding = dict(proposal.metadata.get("decoding") or {})
    if context is not None:
        decoding = {
            **dict(context.run_config.get("decoding") or {}),
            **dict(context.method_config.get("decoding") or {}),
            **decoding,
        }
        for key in ("decoding_mode", "temperature", "top_p", "top_k", "seed"):
            target_key = "mode" if key == "decoding_mode" else key
            if target_key in decoding:
                continue
            if key in context.run_config:
                decoding[target_key] = context.run_config[key]
            if key in context.method_config:
                decoding[target_key] = context.method_config[key]
    return {key: value for key, value in decoding.items() if value is not None}


def batch_id_for_proposals(proposals: list[CandidateProposal], *, prefix: str = "batch") -> str:
    """Build the stable verifier batch id used by HTTP and local batch paths."""
    return f"{prefix}:" + ",".join(proposal.proposal_id for proposal in proposals)


def _metadata_for_proposal(
    proposal: CandidateProposal,
    metadata_transform: MetadataTransform | None,
) -> dict[str, Any]:
    raw = dict(proposal.metadata)
    if metadata_transform is None:
        return raw
    return metadata_transform(raw)
