from __future__ import annotations

"""SLED speculative-decoding method components.

SLED keeps the same platform shape as standard linear speculative decoding:
draft components emit a linear :class:`CandidateProposal`, verifier backends
consume that proposal, and the shared greedy acceptance policy commits the
verified prefix.  The SLED-specific pieces live in planning, confidence-gated
draft generation, proactive tail drafting, and tail reconciliation.
"""

from dataclasses import dataclass, field
from typing import Any

from specplatform.core import AcceptResult, CandidateProposal, DraftBudget, PlanHints, RuntimeContext, VerificationResult
from specplatform.draft import DraftGeneration
from specplatform.methods.base import (
    AcceptancePolicy,
    CandidateStrategy,
    PlanningPolicy,
    ProactiveDraftPolicy,
    ReconcilePolicy,
    ReconcileResult,
)
from specplatform.methods.linear import GreedyPrefixAcceptancePolicy
from specplatform.methods.planning_math import (
    _batch_size,
    _batches_by_ready_time,
    _clamp_depth,
    _resource_worker_ids,
    _resource_worker_metadata,
    _speed_profile,
    _worker_latency_ms,
    _worker_ms_per_token,
)


@dataclass(frozen=True)
class SLEDAsyncMethodComponents:
    """Composable SLED async method pieces consumed by the runtime boundary."""

    candidate_strategy: CandidateStrategy
    acceptance_policy: AcceptancePolicy
    proactive_policy: ProactiveDraftPolicy
    reconcile_policy: ReconcilePolicy
    planning_policy: PlanningPolicy
    default_budget: DraftBudget


@dataclass(frozen=True)
class SLEDLinearProposalBuilder:
    """Build the standard linear proposal contract for SLED draft outputs."""

    proposal_prefix: str
    method_name: str

    def build(
        self,
        *,
        session: Any,
        generation: DraftGeneration,
        context: RuntimeContext,
        prefix_ids: list[int],
        remaining_tokens: int,
        confidence_threshold: float,
        allow_bonus: bool,
        fallback_worker_id: str | None = None,
        proposal_id_suffix: str | None = None,
        fallback_metadata: dict[str, Any] | None = None,
        extra_metadata: dict[str, Any] | None = None,
    ) -> CandidateProposal:
        metadata = dict(generation.metadata)
        metadata.update(
            {
                "prefix_ids": [int(token_id) for token_id in prefix_ids],
                "remaining_tokens": int(remaining_tokens),
                "allow_bonus": bool(allow_bonus),
                "method": self.method_name,
                "confidence_threshold": float(confidence_threshold),
            }
        )
        if extra_metadata:
            metadata.update(dict(extra_metadata))
        metadata["edge_device_worker_id"] = metadata.get("runner_id") or fallback_worker_id
        _attach_decoding_metadata(metadata, context)
        _attach_target_verify_metadata(metadata, context, fallback_metadata=fallback_metadata)

        runner_id = str(metadata.get("runner_id") or fallback_worker_id or "draft")
        suffix = str(proposal_id_suffix or runner_id)
        proposal_id = f"{self.proposal_prefix}:{session.request_id}:{getattr(session, 'step_idx', 0)}:{suffix}"
        return CandidateProposal(
            proposal_id=proposal_id,
            request_id=session.request_id,
            worker_id=runner_id,
            shape="linear",
            tokens=[int(token_id) for token_id in generation.tokens],
            draft_length=len(generation.tokens),
            timing=dict(generation.timing),
            metadata=metadata,
        )


@dataclass
class SLEDDynamicCandidateStrategy(CandidateStrategy):
    """Generate one edge-device draft sequence with confidence-triggered stop."""

    proposal_prefix: str = "sled-linear"
    confidence_threshold: float = 0.5

    @property
    def proposal_builder(self) -> SLEDLinearProposalBuilder:
        return SLEDLinearProposalBuilder(
            proposal_prefix=self.proposal_prefix,
            method_name="sled_dynamic",
        )

    def propose(
        self,
        session: Any,
        draft_runner: Any,
        budget: DraftBudget,
        context: RuntimeContext,
    ) -> CandidateProposal:
        max_tokens = min(int(budget.max_tokens), int(session.remaining_tokens))
        threshold = _confidence_threshold(context, self.confidence_threshold)
        if not hasattr(draft_runner, "generate_tokens_until_confidence_drop"):
            raise TypeError("SLED requires a draft runner with confidence-triggered dynamic drafting.")
        generation: DraftGeneration = draft_runner.generate_tokens_until_confidence_drop(
            prefix_ids=session.prefix_ids,
            max_tokens=max_tokens,
            confidence_threshold=threshold,
            request_id=session.request_id,
            metadata={
                "draft_budget": {
                    "max_tokens": budget.max_tokens,
                    "max_branches": budget.max_branches,
                    "timeout_ms": budget.timeout_ms,
                }
            },
        )

        allow_bonus = (
            len(generation.tokens) < session.remaining_tokens
            and _config_bool(context, "sled_allow_bonus", True)
            and not _config_bool(context, "disable_bonus", False)
        )
        return self.proposal_builder.build(
            session=session,
            generation=generation,
            context=context,
            prefix_ids=list(session.prefix_ids),
            remaining_tokens=int(session.remaining_tokens),
            confidence_threshold=threshold,
            allow_bonus=allow_bonus,
        )


@dataclass
class SLEDAsyncDraftPolicy(ProactiveDraftPolicy):
    """Continue edge-device drafting while server verification is in flight."""

    proposal_prefix: str = "sled-proactive"
    default_max_tokens: int = 8
    confidence_threshold: float = 0.5

    @property
    def proposal_builder(self) -> SLEDLinearProposalBuilder:
        return SLEDLinearProposalBuilder(
            proposal_prefix=self.proposal_prefix,
            method_name="sled_async_proactive",
        )

    def propose_proactive(
        self,
        session: Any,
        proposal: CandidateProposal,
        draft_runner: Any,
        context: RuntimeContext,
    ) -> CandidateProposal | None:
        if proposal.shape != "linear":
            return None
        if not hasattr(draft_runner, "generate_tokens_until_confidence_drop"):
            raise TypeError("SLED async requires confidence-triggered draft runner support.")

        prefix_ids = [int(token_id) for token_id in proposal.metadata.get("prefix_ids", [])]
        if not prefix_ids:
            return None
        if (
            _config_bool(context, "sled_async_skip_proactive_after_confidence_stop", False)
            and str(proposal.metadata.get("dynamic_stop_reason") or "") == "confidence_below_threshold"
        ):
            return None
        proactive_prefix = [*prefix_ids, *[int(token_id) for token_id in proposal.tokens]]
        remaining_tokens = int(session.max_new_tokens) - (len(proactive_prefix) - len(session.prompt_ids))
        if remaining_tokens <= 0:
            return None

        max_tokens = min(
            _config_int(context, "sled_async_proactive_tokens", self.default_max_tokens),
            remaining_tokens,
        )
        if max_tokens <= 0:
            return None
        threshold = _confidence_threshold(context, self.confidence_threshold, proposal=proposal)
        generation: DraftGeneration = draft_runner.generate_tokens_until_confidence_drop(
            prefix_ids=proactive_prefix,
            max_tokens=max_tokens,
            confidence_threshold=threshold,
            request_id=session.request_id,
            metadata={
                "proactive": True,
                "parent_proposal_id": proposal.proposal_id,
                "draft_budget": {
                    "max_tokens": max_tokens,
                    "max_branches": 1,
                    "timeout_ms": None,
                },
            },
        )
        if not generation.tokens:
            return None

        return self.proposal_builder.build(
            session=session,
            generation=generation,
            context=context,
            prefix_ids=proactive_prefix,
            remaining_tokens=int(remaining_tokens),
            confidence_threshold=threshold,
            allow_bonus=False,
            fallback_worker_id=str(proposal.worker_id or "draft"),
            proposal_id_suffix=proposal.proposal_id,
            fallback_metadata=dict(proposal.metadata),
            extra_metadata={
                "parent_proposal_id": proposal.proposal_id,
            },
        )


@dataclass
class SLEDAsyncReconcilePolicy(ReconcilePolicy):
    """Reuse locally generated async draft tokens only when prefixes align."""

    def reconcile(
        self,
        session: Any,
        proposal: CandidateProposal,
        verification_result: VerificationResult,
        accept_result: AcceptResult,
        proactive_proposal: CandidateProposal | None,
        context: RuntimeContext,
    ) -> ReconcileResult:
        del verification_result, context
        if proactive_proposal is None:
            return ReconcileResult(metadata={"reason": "no_proactive_proposal"})
        proactive_prefix = [int(token_id) for token_id in proactive_proposal.metadata.get("prefix_ids", [])]
        committed_prefix = list(session.prefix_ids)
        accepted_all_parent = (
            len(accept_result.accepted_tokens) == len(proposal.tokens)
            and not accept_result.rejected_tokens
        )
        proactive_token_count = len(proactive_proposal.tokens)
        if proactive_prefix == committed_prefix and accepted_all_parent and accept_result.bonus_token is None:
            return ReconcileResult(
                reused_proposal=proactive_proposal,
                reused_token_count=proactive_token_count,
                aligned=True,
                metadata={
                    "reason": "prefix_aligned_after_full_parent_accept",
                    "accepted_output_tokens": list(accept_result.output_token_ids),
                    "proactive_prefix_len": len(proactive_prefix),
                    "sled_async_reuse": True,
                },
            )
        if (
            accepted_all_parent
            and accept_result.bonus_token is not None
            and len(proactive_proposal.tokens) > 0
            and proactive_prefix == committed_prefix[:-1]
            and int(proactive_proposal.tokens[0]) == int(accept_result.bonus_token)
        ):
            remaining_tokens = [int(token_id) for token_id in proactive_proposal.tokens[1:]]
            reused_proposal = None
            if remaining_tokens:
                reused_proposal = CandidateProposal(
                    proposal_id=f"{proactive_proposal.proposal_id}:after-bonus",
                    request_id=proactive_proposal.request_id,
                    worker_id=proactive_proposal.worker_id,
                    shape="linear",
                    tokens=remaining_tokens,
                    draft_length=len(remaining_tokens),
                    timing=dict(proactive_proposal.timing),
                    metadata={
                        **dict(proactive_proposal.metadata),
                        "prefix_ids": list(committed_prefix),
                        "parent_proposal_id": proactive_proposal.proposal_id,
                        "sled_async_bonus_aligned": True,
                    },
                )
            return ReconcileResult(
                reused_proposal=reused_proposal,
                reused_token_count=proactive_token_count,
                aligned=True,
                metadata={
                    "reason": "bonus_aligned_with_proactive_head",
                    "accepted_output_tokens": list(accept_result.output_token_ids),
                    "proactive_prefix_len": len(proactive_prefix),
                    "committed_prefix_len": len(committed_prefix),
                    "bonus_token": int(accept_result.bonus_token),
                    "trimmed_reused_token_count": len(remaining_tokens),
                    "sled_async_reuse": reused_proposal is not None,
                    "sled_async_bonus_aligned": True,
                },
            )
        return ReconcileResult(
            discarded_token_count=proactive_token_count,
            aligned=False,
            metadata={
                "reason": "prefix_mismatch_or_parent_rejected",
                "accepted_output_tokens": list(accept_result.output_token_ids),
                "parent_accepted_all": accepted_all_parent,
                "proactive_prefix_len": len(proactive_prefix),
                "committed_prefix_len": len(committed_prefix),
                "sled_async_reuse": False,
            },
        )


@dataclass
class SLEDPlanningPolicy(PlanningPolicy):
    """Assign each request to one edge device and batch server verification.

    The paper's heterogeneity comes from many edge devices, each with its own
    local draft model.  A request stays on one device; the server batches
    verification requests from many devices.  This policy therefore never emits
    candidate_worker_preferences for SLED.
    """

    min_depth: int = 1
    max_depth: int = 8
    max_speculation_tokens: int = 8
    target_batch_size: int | None = None
    confidence_threshold: float = 0.5
    default_draft_ms_per_token: float = 12.0
    _request_worker_map: dict[str, str] = field(default_factory=dict, init=False, repr=False)
    _assignment_cursor: int = field(default=0, init=False, repr=False)
    _initial_request_count: int | None = field(default=None, init=False, repr=False)

    def plan(
        self,
        active_sessions: list[Any],
        resources: Any,
        history: Any,
        context: RuntimeContext,
    ) -> PlanHints:
        del history
        request_ids = [str(session.request_id) for session in active_sessions]
        if self._initial_request_count is None or len(request_ids) > self._initial_request_count:
            self._initial_request_count = len(request_ids)
        planning_request_count = int(self._initial_request_count or len(request_ids))
        worker_ids = _resource_worker_ids(resources)
        worker_metadata = _resource_worker_metadata(resources)
        max_speculation_tokens, adaptive_metadata = _effective_max_speculation_tokens(
            context,
            configured_tokens=self.max_speculation_tokens,
            request_count=len(request_ids),
            worker_count=len(worker_ids),
        )
        assignment = self._edge_device_assignment(
            active_sessions,
            worker_ids,
            worker_metadata,
            max_speculation_tokens=max_speculation_tokens,
        )
        batch_size = _batch_size(
            context,
            "sled_batch_size",
            self.target_batch_size,
            request_count=len(request_ids),
            worker_count=len(worker_ids),
        )
        preferred_batches = _batches_by_ready_time(
            request_ids,
            batch_size=batch_size,
            ready_time_ms=assignment["ready_time_ms"],
        )
        configured_confidence_threshold = _confidence_threshold(context, self.confidence_threshold)
        threshold, threshold_metadata = _effective_confidence_threshold(
            context,
            configured_threshold=configured_confidence_threshold,
            request_count=planning_request_count,
            worker_count=len(worker_ids),
        )
        draft_job_metadata_by_request = {
            request_id: {
                "method_config_overrides": {
                    "sled_confidence_threshold": threshold,
                },
                "sled_effective_confidence_threshold": threshold,
                "sled_configured_confidence_threshold": configured_confidence_threshold,
            }
            for request_id in request_ids
        }
        return PlanHints(
            draft_lengths=assignment["draft_lengths"],
            worker_preferences=assignment["worker_preferences"],
            preferred_batches=preferred_batches,
            metadata={
                "method_family": "sled",
                "edge_device_worker_assignment": True,
                "heterogeneous_worker_assignment": True,
                "single_edge_device_per_request": True,
                "dynamic_drafting": True,
                "confidence_threshold": threshold,
                "configured_confidence_threshold": configured_confidence_threshold,
                "max_speculation_tokens": int(max_speculation_tokens),
                "configured_max_speculation_tokens": int(self.max_speculation_tokens),
                "shared_server_batch_verification": True,
                "static_batch_size": batch_size,
                "active_request_count": len(request_ids),
                "initial_request_count": planning_request_count,
                "worker_count": len(worker_ids),
                "estimated_worker_load_ms": dict(assignment["worker_load_ms"]),
                "estimated_ready_time_ms": dict(assignment["ready_time_ms"]),
                "request_worker_assignment": dict(assignment["worker_preferences"]),
                "assignment_trace": list(assignment["assignment_trace"]),
                "assignment_objective": "stable_edge_device_assignment_with_confidence_triggered_verification",
                "draft_job_metadata_by_request": draft_job_metadata_by_request,
                **adaptive_metadata,
                **threshold_metadata,
            },
        )

    def _edge_device_assignment(
        self,
        active_sessions: list[Any],
        worker_ids: list[str],
        worker_metadata: dict[str, dict[str, Any]],
        *,
        max_speculation_tokens: int | None = None,
    ) -> dict[str, Any]:
        effective_max_tokens = int(max_speculation_tokens or self.max_speculation_tokens)
        if not worker_ids:
            return {
                "worker_preferences": {},
                "draft_lengths": {
                    str(session.request_id): _clamp_depth(
                        effective_max_tokens,
                        min_depth=self.min_depth,
                        max_depth=self.max_depth,
                        remaining=getattr(session, "remaining_tokens", None),
                    )
                    for session in active_sessions
                },
                "worker_load_ms": {},
                "ready_time_ms": {str(session.request_id): 0.0 for session in active_sessions},
                "assignment_trace": [],
            }

        live_workers = set(worker_ids)
        worker_load_ms = {worker_id: 0.0 for worker_id in worker_ids}
        worker_preferences: dict[str, str] = {}
        draft_lengths: dict[str, int] = {}
        ready_time_ms: dict[str, float] = {}
        assignment_trace: list[dict[str, Any]] = []
        weighted_workers = _weighted_worker_cycle(worker_ids, worker_metadata)
        for session in active_sessions:
            request_id = str(session.request_id)
            assigned_worker = self._request_worker_map.get(request_id)
            reused_assignment = assigned_worker in live_workers
            if not reused_assignment:
                assigned_worker = self._next_edge_worker(weighted_workers)
                self._request_worker_map[request_id] = assigned_worker
            assert assigned_worker is not None
            depth_cap = _clamp_depth(
                effective_max_tokens,
                min_depth=self.min_depth,
                max_depth=self.max_depth,
                remaining=getattr(session, "remaining_tokens", None),
            )
            metadata = worker_metadata.get(assigned_worker, {})
            request_time_ms = _worker_latency_ms(metadata) + depth_cap * _worker_ms_per_token(
                metadata,
                default_ms=self.default_draft_ms_per_token,
            )
            worker_load_ms[assigned_worker] += request_time_ms
            worker_preferences[request_id] = assigned_worker
            draft_lengths[request_id] = depth_cap
            ready_time_ms[request_id] = worker_load_ms[assigned_worker]
            assignment_trace.append(
                {
                    "request_id": request_id,
                    "worker_id": assigned_worker,
                    "reused_assignment": bool(reused_assignment),
                    "max_speculation_tokens": depth_cap,
                    "estimated_ready_ms": ready_time_ms[request_id],
                }
            )
        return {
            "worker_preferences": worker_preferences,
            "draft_lengths": draft_lengths,
            "worker_load_ms": worker_load_ms,
            "ready_time_ms": ready_time_ms,
            "assignment_trace": assignment_trace,
        }

    def _next_edge_worker(self, weighted_workers: list[str]) -> str:
        if not weighted_workers:
            raise ValueError("SLEDPlanningPolicy requires at least one draft worker.")
        worker_id = weighted_workers[self._assignment_cursor % len(weighted_workers)]
        self._assignment_cursor += 1
        return worker_id


def build_sled_async_method_components(
    *,
    max_speculation_tokens: int,
    min_depth: int = 1,
    max_depth: int = 8,
    batch_size: int | None = None,
    confidence_threshold: float = 0.5,
    proactive_tokens: int = 8,
    acceptance_policy: AcceptancePolicy | None = None,
) -> SLEDAsyncMethodComponents:
    """Compose the SLED async method from platform strategy interfaces."""

    budget = DraftBudget(max_tokens=max(1, int(max_speculation_tokens)), max_branches=1)
    return SLEDAsyncMethodComponents(
        candidate_strategy=SLEDDynamicCandidateStrategy(
            proposal_prefix="sled-linear",
            confidence_threshold=float(confidence_threshold),
        ),
        acceptance_policy=acceptance_policy or GreedyPrefixAcceptancePolicy(),
        proactive_policy=SLEDAsyncDraftPolicy(
            proposal_prefix="sled-proactive",
            default_max_tokens=max(1, int(proactive_tokens)),
            confidence_threshold=float(confidence_threshold),
        ),
        reconcile_policy=SLEDAsyncReconcilePolicy(),
        planning_policy=SLEDPlanningPolicy(
            min_depth=int(min_depth),
            max_depth=int(max_depth),
            max_speculation_tokens=max(1, int(max_speculation_tokens)),
            target_batch_size=batch_size,
            confidence_threshold=float(confidence_threshold),
        ),
        default_budget=budget,
    )


def _confidence_threshold(
    context: RuntimeContext,
    default: float,
    *,
    proposal: CandidateProposal | None = None,
) -> float:
    raw = None
    if proposal is not None:
        raw = dict(proposal.metadata or {}).get("confidence_threshold")
    if raw is None:
        raw = context.method_config.get("sled_confidence_threshold")
    if raw is None:
        raw = context.method_config.get("confidence_threshold")
    threshold = float(default if raw is None else raw)
    if threshold < 0.0 or threshold > 1.0:
        raise ValueError("SLED confidence_threshold must be in [0, 1].")
    return threshold


def _target_session_run_id(context: RuntimeContext) -> Any:
    """Return the A100 target-session namespace for this invocation."""
    return context.run_config.get("target_session_run_id") or context.run_config.get("run_id")


def _target_linear_batch_session_max_group_size(context: RuntimeContext) -> Any:
    """Return an optional target-backend diagnostic batch-session group size."""
    raw = context.run_config.get("target_linear_batch_session_max_group_size")
    if raw is None:
        raw = context.method_config.get("target_linear_batch_session_max_group_size")
    return raw


def _attach_decoding_metadata(metadata: dict[str, Any], context: RuntimeContext) -> None:
    decoding = _decoding_from_context(context, metadata)
    if not decoding:
        return
    metadata["decoding"] = decoding
    if decoding.get("mode") is not None:
        metadata["decoding_mode"] = decoding["mode"]


def _attach_target_verify_metadata(
    metadata: dict[str, Any],
    context: RuntimeContext,
    *,
    fallback_metadata: dict[str, Any] | None = None,
) -> None:
    fallback = dict(fallback_metadata or {})
    run_id = _target_session_run_id(context) or fallback.get("target_session_run_id")
    if run_id is not None:
        metadata["target_session_run_id"] = str(run_id)
    verify_backend = _target_linear_verify_backend(context) or fallback.get("linear_verify_backend")
    if verify_backend:
        metadata["linear_verify_backend"] = str(verify_backend)
    max_group_size = _target_linear_batch_session_max_group_size(context)
    if max_group_size is None:
        max_group_size = fallback.get("linear_batch_session_max_group_size")
    if max_group_size is not None:
        metadata["linear_batch_session_max_group_size"] = int(max_group_size)


def _target_linear_verify_backend(context: RuntimeContext) -> Any:
    """Return an optional target-backend linear verify mode."""
    raw = context.run_config.get("target_linear_verify_backend")
    if raw is None:
        raw = context.method_config.get("target_linear_verify_backend")
    return raw


def _decoding_from_context(context: RuntimeContext, metadata: dict[str, Any]) -> dict[str, Any]:
    decoding = {
        **dict(context.run_config.get("decoding") or {}),
        **dict(context.method_config.get("decoding") or {}),
        **dict(metadata.get("decoding") or {}),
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


def _effective_max_speculation_tokens(
    context: RuntimeContext,
    *,
    configured_tokens: int,
    request_count: int,
    worker_count: int,
) -> tuple[int, dict[str, Any]]:
    configured = max(1, int(configured_tokens))
    enabled = _config_bool(context, "sled_adaptive_max_speculation_enabled", False)
    target_tokens = int(context.method_config.get("sled_adaptive_max_speculation_tokens", configured) or configured)
    min_requests = int(context.method_config.get("sled_adaptive_min_request_count", 2) or 2)
    min_workers = int(context.method_config.get("sled_adaptive_min_worker_count", 2) or 2)
    eligible = bool(enabled and request_count >= min_requests and worker_count >= min_workers)
    effective = max(configured, target_tokens) if eligible else configured
    return effective, {
        "adaptive_max_speculation_enabled": bool(enabled),
        "adaptive_max_speculation_applied": bool(eligible and effective != configured),
        "adaptive_max_speculation_tokens": int(effective),
        "adaptive_max_speculation_target_tokens": int(target_tokens),
        "adaptive_max_speculation_min_request_count": int(min_requests),
        "adaptive_max_speculation_min_worker_count": int(min_workers),
    }


def _effective_confidence_threshold(
    context: RuntimeContext,
    *,
    configured_threshold: float,
    request_count: int,
    worker_count: int,
) -> tuple[float, dict[str, Any]]:
    configured = float(configured_threshold)
    enabled = _config_bool(context, "sled_adaptive_confidence_threshold_enabled", False)
    target_threshold = float(
        context.method_config.get("sled_adaptive_confidence_threshold", configured) or configured
    )
    max_requests = int(context.method_config.get("sled_adaptive_confidence_max_request_count", 0) or 0)
    min_workers = int(context.method_config.get("sled_adaptive_confidence_min_worker_count", 2) or 2)
    include_single_request = _config_bool(
        context,
        "sled_adaptive_confidence_include_single_request",
        True,
    )
    request_eligible = max_requests <= 0 or request_count <= max_requests
    worker_eligible = worker_count >= min_workers or (include_single_request and request_count <= 1)
    eligible = bool(enabled and request_eligible and worker_eligible)
    effective = target_threshold if eligible else configured
    if effective < 0.0 or effective > 1.0:
        raise ValueError("SLED adaptive confidence_threshold must be in [0, 1].")
    return effective, {
        "adaptive_confidence_threshold_enabled": bool(enabled),
        "adaptive_confidence_threshold_applied": bool(eligible and effective != configured),
        "adaptive_confidence_threshold": float(effective),
        "adaptive_confidence_threshold_target": float(target_threshold),
        "adaptive_confidence_threshold_max_request_count": int(max_requests),
        "adaptive_confidence_threshold_min_worker_count": int(min_workers),
        "adaptive_confidence_threshold_include_single_request": bool(include_single_request),
    }


def _config_bool(context: RuntimeContext, key: str, default: bool) -> bool:
    raw = context.method_config.get(key)
    if raw is None:
        return bool(default)
    if isinstance(raw, str):
        return raw.strip().lower() in {"1", "true", "yes", "on"}
    return bool(raw)


def _config_int(context: RuntimeContext, key: str, default: int) -> int:
    raw = context.method_config.get(key)
    return int(default if raw is None else raw)


def _weighted_worker_cycle(worker_ids: list[str], worker_metadata: dict[str, dict[str, Any]]) -> list[str]:
    cycle: list[str] = []
    for worker_id in worker_ids:
        metadata = worker_metadata.get(worker_id, {})
        speed = _relative_speed(metadata)
        repeats = max(1, int(round(speed)))
        cycle.extend([worker_id] * repeats)
    return cycle or list(worker_ids)


def _relative_speed(metadata: dict[str, Any]) -> float:
    profile = _speed_profile(metadata)
    if profile:
        return float(profile.get("relative_speed") or 1.0)
    return 1.0
