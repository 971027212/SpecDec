from __future__ import annotations

"""Speculative-sampling verifier and correction utilities.

This module implements the distribution-preserving accept/reject/correction
primitive.  Method runtimes still own queueing, pipelining, and session writes;
the verifier only returns facts that an acceptance policy can commit.
"""

from dataclasses import dataclass, field
import hashlib
import math
import random
from time import perf_counter_ns
from typing import Any, Callable

from specplatform.core import CandidateProposal, RuntimeContext, VerificationResult
from specplatform.model import CausalLMRunner, ModelForwardInput
from specplatform.verification.base import VerifierBackend
from specplatform.verification.binary_q import (
    decode_sparse_binary_distribution_metadata,
    decode_sparse_flat_distribution_metadata,
)
from specplatform.verification.linear import _eos_token_ids, _proposal_prefix_ids, _validate_response_for_request
from specplatform.verification.schema import LinearVerifyRequest, LinearVerifyResponse


@dataclass(frozen=True)
class SamplingConfig:
    """Sampling parameters shared by target-only and speculative verification."""

    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int | None = None
    seed: int | None = None
    mode: str = "sampling"

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "temperature": float(self.temperature),
            "top_p": float(self.top_p),
            "top_k": self.top_k,
            "seed": self.seed,
        }


@dataclass(frozen=True)
class _TargetSamplingPath:
    step_distributions: list[list[float]]
    bonus_distribution: list[float] | None
    metadata: dict[str, Any]
    commit: Callable[..., dict[str, Any] | None] | None = None


@dataclass
class SamplingLinearVerifier(VerifierBackend):
    """Local linear verifier implementing speculative sampling correction."""

    model: CausalLMRunner
    backend_name: str = "linear_sampling_local"
    metadata: dict[str, Any] = field(default_factory=dict)

    def verify_proposal(
        self,
        proposal: CandidateProposal,
        context: RuntimeContext | None = None,
    ) -> VerificationResult:
        if proposal.shape != "linear":
            raise ValueError("SamplingLinearVerifier only supports linear proposals.")
        request = LinearVerifyRequest(
            request_id=proposal.request_id,
            proposal_id=proposal.proposal_id,
            prefix_ids=_proposal_prefix_ids(proposal),
            draft_tokens=list(proposal.tokens),
            eos_token_ids=_eos_token_ids(proposal, context),
            allow_bonus=bool(proposal.metadata.get("allow_bonus", True)),
            decoding=_decoding_from_metadata(proposal.metadata, context),
            metadata=dict(proposal.metadata),
        )
        response = self.verify_request(request, context)
        _validate_response_for_request(response, request)
        return _verification_result_from_response(
            proposal=proposal,
            response=response,
            backend_name=self.backend_name,
            verifier_metadata=self.metadata,
        )

    def verify_batch(
        self,
        proposals: list[CandidateProposal],
        context: RuntimeContext | None = None,
    ) -> list[VerificationResult]:
        requests = [
            LinearVerifyRequest(
                request_id=proposal.request_id,
                proposal_id=proposal.proposal_id,
                prefix_ids=_proposal_prefix_ids(proposal),
                draft_tokens=list(proposal.tokens),
                eos_token_ids=_eos_token_ids(proposal, context),
                allow_bonus=bool(proposal.metadata.get("allow_bonus", True)),
                decoding=_decoding_from_metadata(proposal.metadata, context),
                metadata=dict(proposal.metadata),
            )
            for proposal in proposals
        ]
        responses = self.verify_requests_batch(requests, context)
        return [
            _verification_result_from_response(
                proposal=proposal,
                response=response,
                backend_name=self.backend_name,
                verifier_metadata=self.metadata,
            )
            for proposal, response in zip(proposals, responses)
        ]

    def verify_requests_batch(
        self,
        requests: list[LinearVerifyRequest],
        context: RuntimeContext | None = None,
        *,
        batch_id: str | None = None,
    ) -> list[LinearVerifyResponse]:
        del context
        responses = speculative_sampling_verify_requests_batch(self.model, requests, batch_id=batch_id)
        for response, request in zip(responses, requests):
            _validate_response_for_request(response, request)
        return responses

    def verify_request(
        self,
        request: LinearVerifyRequest,
        context: RuntimeContext | None = None,
    ) -> LinearVerifyResponse:
        del context
        response = speculative_sampling_verify_request(self.model, request)
        _validate_response_for_request(response, request)
        return response


def _target_sampling_path_distributions(
    model: CausalLMRunner,
    request: LinearVerifyRequest,
    config: SamplingConfig,
) -> _TargetSamplingPath:
    backend = str(
        request.metadata.get("sampling_target_verify_backend")
        or request.metadata.get("sampling_verify_backend")
        or ""
    ).strip().lower()
    if backend in {"sequential", "sequential_next_token", "next_token"}:
        return _sequential_target_sampling_path_distributions(model, request, config)
    if backend not in {"full", "full_prefill", "parallel_full_forward", "single_full_prefill"}:
        session_path = getattr(model, "sampling_target_session_logits", None)
        if callable(session_path):
            result = session_path(
                prefix_ids=list(request.prefix_ids),
                draft_tokens=[int(token_id) for token_id in request.draft_tokens],
                allow_bonus=bool(request.allow_bonus),
                request_id=request.request_id,
                proposal_id=request.proposal_id,
                decoding=config.to_dict(),
                metadata=dict(request.metadata),
            )
            if result is not None:
                step_logits = [list(logits) for logits in list(result.get("step_logits") or [])]
                if len(step_logits) < len(request.draft_tokens):
                    raise ValueError("target session sampling path returned too few draft logits.")
                bonus_logits = result.get("bonus_logits")
                if request.allow_bonus and bonus_logits is None:
                    raise ValueError("target session sampling path did not provide bonus logits.")
                return _TargetSamplingPath(
                    step_distributions=[
                        sampling_distribution_from_logits(logits, config)
                        for logits in step_logits
                    ],
                    bonus_distribution=(
                        sampling_distribution_from_logits(list(bonus_logits), config)
                        if bonus_logits is not None
                        else None
                    ),
                    metadata={
                        "sampling_target_verify_backend": "target_session",
                        "sampling_target_session_verify": True,
                        **dict(result.get("metadata") or {}),
                    },
                    commit=result.get("commit") if callable(result.get("commit")) else None,
                )
    forward = getattr(model, "forward", None)
    if not callable(forward):
        return _sequential_target_sampling_path_distributions(model, request, config)

    draft_tokens = [int(token_id) for token_id in request.draft_tokens]
    input_ids = [int(token_id) for token_id in request.prefix_ids] + draft_tokens
    try:
        output = forward(
            ModelForwardInput(
                input_ids=input_ids,
                metadata={
                    "linear_verify_kind": "sampling_parallel_full_forward",
                    "request_id": request.request_id,
                    "proposal_id": request.proposal_id,
                    "prefix_ids": list(request.prefix_ids),
                    "draft_tokens": list(draft_tokens),
                    "draft_token_count": len(draft_tokens),
                    "allow_bonus": bool(request.allow_bonus),
                },
            )
        )
    except NotImplementedError:
        return _sequential_target_sampling_path_distributions(model, request, config)

    output_metadata = dict(getattr(output, "metadata", {}) or {})
    logits_by_position = _coerce_logits_by_position(getattr(output, "logits", []))
    logit_position_offset = int(output_metadata.get("logit_position_offset") or 0)
    first_position = len(request.prefix_ids) - 1 - logit_position_offset
    if first_position < 0:
        raise ValueError("sampling parallel target forward returned logits after the required first position.")
    required_count = len(draft_tokens) + (1 if request.allow_bonus else 0)
    if len(logits_by_position) < first_position + required_count:
        raise ValueError("sampling parallel target forward returned too few logits.")
    step_distributions = [
        sampling_distribution_from_logits(logits_by_position[first_position + step_index], config)
        for step_index in range(len(draft_tokens))
    ]
    bonus_distribution = (
        sampling_distribution_from_logits(logits_by_position[first_position + len(draft_tokens)], config)
        if request.allow_bonus
        else None
    )
    metadata = {
        "sampling_target_verify_backend": "parallel_full_forward",
        "sampling_parallel_target_forward": True,
        "sampling_target_forward_input_token_count": len(input_ids),
        "sampling_target_forward_logit_position_offset": logit_position_offset,
        "sampling_target_forward_logit_position_count": len(logits_by_position),
        "target_forward_call_count": 1,
        "target_forward_model_metadata": output_metadata,
    }
    if getattr(output, "timing_ms", 0.0):
        metadata["target_forward_model_timing_ms"] = float(output.timing_ms)
    return _TargetSamplingPath(
        step_distributions=step_distributions,
        bonus_distribution=bonus_distribution,
        metadata=metadata,
    )


def _sequential_target_sampling_path_distributions(
    model: CausalLMRunner,
    request: LinearVerifyRequest,
    config: SamplingConfig,
) -> _TargetSamplingPath:
    draft_tokens = [int(token_id) for token_id in request.draft_tokens]
    working_prefix = [int(token_id) for token_id in request.prefix_ids]
    step_distributions: list[list[float]] = []
    for draft_token in draft_tokens:
        step_distributions.append(_distribution_from_logits(model.next_token_logits(working_prefix), config))
        working_prefix.append(int(draft_token))
    bonus_distribution = (
        _distribution_from_logits(model.next_token_logits(working_prefix), config)
        if request.allow_bonus
        else None
    )
    return _TargetSamplingPath(
        step_distributions=step_distributions,
        bonus_distribution=bonus_distribution,
        metadata={
            "sampling_target_verify_backend": "sequential_next_token_fallback",
            "sampling_parallel_target_forward": False,
            "target_forward_call_count": len(step_distributions) + (1 if bonus_distribution is not None else 0),
        },
    )


def _target_sampling_path_distributions_batch(
    model: CausalLMRunner,
    requests: list[LinearVerifyRequest],
    configs: list[SamplingConfig],
    *,
    batch_id: str | None,
) -> list[_TargetSamplingPath] | None:
    if not requests:
        return []
    if any(
        str(
            request.metadata.get("sampling_target_verify_backend")
            or request.metadata.get("sampling_verify_backend")
            or ""
        ).strip().lower()
        in {"sequential", "sequential_next_token", "next_token", "full", "full_prefill", "parallel_full_forward"}
        for request in requests
    ):
        return None
    batch_path = getattr(model, "sampling_target_session_logits_batch", None)
    if not callable(batch_path):
        return None
    results = batch_path(
        [
            {
                "prefix_ids": list(request.prefix_ids),
                "draft_tokens": [int(token_id) for token_id in request.draft_tokens],
                "allow_bonus": bool(request.allow_bonus),
                "request_id": request.request_id,
                "proposal_id": request.proposal_id,
                "decoding": config.to_dict(),
                "metadata": dict(request.metadata),
            }
            for request, config in zip(requests, configs)
        ],
        batch_id=batch_id,
    )
    if results is None:
        return None
    if len(results) != len(requests):
        raise ValueError("target session sampling batch path returned a different batch size.")
    paths: list[_TargetSamplingPath] = []
    for request, config, result in zip(requests, configs, results):
        step_logits = [list(logits) for logits in list(result.get("step_logits") or [])]
        if len(step_logits) < len(request.draft_tokens):
            raise ValueError("target session sampling batch path returned too few draft logits.")
        bonus_logits = result.get("bonus_logits")
        if request.allow_bonus and bonus_logits is None:
            raise ValueError("target session sampling batch path did not provide bonus logits.")
        paths.append(
            _TargetSamplingPath(
                step_distributions=[
                    sampling_distribution_from_logits(logits, config)
                    for logits in step_logits
                ],
                bonus_distribution=(
                    sampling_distribution_from_logits(list(bonus_logits), config)
                    if bonus_logits is not None
                    else None
                ),
                metadata={
                    "sampling_target_verify_backend": "target_session_batch",
                    "sampling_target_session_verify": True,
                    "sampling_target_session_batch_verify": True,
                    **dict(result.get("metadata") or {}),
                },
                commit=result.get("commit") if callable(result.get("commit")) else None,
            )
        )
    return paths


def _target_sampling_commit_metadata(
    target_path: _TargetSamplingPath,
    *,
    accepted_tokens: list[int],
    correction_token: int | None,
    bonus_token: int | None,
    stop_reason: str,
) -> dict[str, Any]:
    """Commit the real sampled output path into an optional target KV session."""
    if target_path.commit is None:
        return {}
    commit_metadata = dict(
        target_path.commit(
            accepted_tokens=[int(token_id) for token_id in accepted_tokens],
            correction_token=None if correction_token is None else int(correction_token),
            bonus_token=None if bonus_token is None else int(bonus_token),
            stop_reason=str(stop_reason),
        )
        or {}
    )
    return {
        "sampling_target_session_commit": True,
        "sampling_target_session_commit_metadata": commit_metadata,
        **commit_metadata,
    }


def speculative_sampling_verify_request(
    model: CausalLMRunner,
    request: LinearVerifyRequest,
) -> LinearVerifyResponse:
    """Verify one linear draft using speculative sampling correction.

    The draft distribution defaults to a delta distribution over the supplied
    draft token.  That keeps deterministic draft paths mathematically valid
    while allowing future draft runners to pass full per-step distributions in
    request metadata.
    """

    if not request.prefix_ids:
        raise ValueError("sampling linear verification requires a non-empty prefix.")
    config = sampling_config_from_request(request)
    backend_response = _target_sampling_verify_response(model, request, config)
    if backend_response is not None:
        return backend_response
    target_path = _target_sampling_path_distributions(model, request, config)
    return _speculative_sampling_verify_with_target_path(request, config, target_path)


def speculative_sampling_verify_requests_batch(
    model: CausalLMRunner,
    requests: list[LinearVerifyRequest],
    *,
    batch_id: str | None = None,
) -> list[LinearVerifyResponse]:
    """Verify multiple classic sampling requests, using model batch hooks when available."""
    if not requests:
        return []
    for request in requests:
        if not request.prefix_ids:
            raise ValueError("sampling linear verification requires a non-empty prefix.")
    configs = [sampling_config_from_request(request) for request in requests]
    backend_responses = _target_sampling_verify_responses_batch(
        model,
        requests,
        configs,
        batch_id=batch_id,
    )
    if backend_responses is not None:
        return backend_responses
    target_paths = _target_sampling_path_distributions_batch(
        model,
        requests,
        configs,
        batch_id=batch_id,
    )
    if target_paths is None:
        return [speculative_sampling_verify_request(model, request) for request in requests]
    return [
        _speculative_sampling_verify_with_target_path(request, config, target_path)
        for request, config, target_path in zip(requests, configs, target_paths)
    ]


def _target_sampling_verify_response(
    model: CausalLMRunner,
    request: LinearVerifyRequest,
    config: SamplingConfig,
) -> LinearVerifyResponse | None:
    responses = _target_sampling_verify_responses_batch(
        model,
        [request],
        [config],
        batch_id=None,
    )
    if responses is None:
        return None
    if len(responses) != 1:
        raise ValueError("target session sampling verify hook returned a different single-request batch size.")
    return responses[0]


def _target_sampling_verify_responses_batch(
    model: CausalLMRunner,
    requests: list[LinearVerifyRequest],
    configs: list[SamplingConfig],
    *,
    batch_id: str | None,
) -> list[LinearVerifyResponse] | None:
    if not requests:
        return []
    if any(
        str(
            request.metadata.get("sampling_target_verify_backend")
            or request.metadata.get("sampling_verify_backend")
            or ""
        ).strip().lower()
        in {"sequential", "sequential_next_token", "next_token", "full", "full_prefill", "parallel_full_forward"}
        for request in requests
    ):
        return None
    verify_batch = getattr(model, "sampling_target_session_verify_batch", None)
    if not callable(verify_batch):
        return None
    raw_results = verify_batch(
        [
            {
                "prefix_ids": list(request.prefix_ids),
                "draft_tokens": [int(token_id) for token_id in request.draft_tokens],
                "eos_token_ids": [int(token_id) for token_id in request.eos_token_ids],
                "allow_bonus": bool(request.allow_bonus),
                "request_id": request.request_id,
                "proposal_id": request.proposal_id,
                "decoding": config.to_dict(),
                "metadata": dict(request.metadata),
            }
            for request, config in zip(requests, configs)
        ],
        batch_id=batch_id,
    )
    if raw_results is None:
        return None
    results = list(raw_results)
    if len(results) != len(requests):
        raise ValueError("target session sampling verify batch hook returned a different batch size.")
    responses = [
        result if isinstance(result, LinearVerifyResponse) else LinearVerifyResponse.from_dict(dict(result))
        for result in results
    ]
    for response, request in zip(responses, requests):
        _validate_response_for_request(response, request)
    return responses


def _speculative_sampling_verify_with_target_path(
    request: LinearVerifyRequest,
    config: SamplingConfig,
    target_path: _TargetSamplingPath,
) -> LinearVerifyResponse:
    rng = _rng_for_request(config, request)
    start_ns = perf_counter_ns()
    draft_tokens = [int(token_id) for token_id in request.draft_tokens]
    eos_token_ids = {int(token_id) for token_id in request.eos_token_ids}
    accepted_prefix_len = 0
    verified_tokens: list[int] = []
    trace: list[dict[str, Any]] = []

    for step_index, draft_token in enumerate(draft_tokens):
        target_probs = target_path.step_distributions[step_index]
        draft_probs = _draft_distribution_for_step(
            request,
            step_index=step_index,
            vocab_size=len(target_probs),
            draft_token=draft_token,
        )
        if draft_token < 0 or draft_token >= len(target_probs):
            raise ValueError("draft token is outside target vocabulary range.")
        q_token = float(draft_probs[draft_token])
        if q_token <= 0.0:
            raise ValueError("draft distribution assigns zero probability to its emitted token.")
        p_token = float(target_probs[draft_token])
        accept_probability = min(1.0, p_token / q_token)
        uniform = rng.random()
        accepted = uniform <= accept_probability
        trace.append(
            {
                "step": step_index,
                "draft_token": draft_token,
                "target_prob": p_token,
                "draft_prob": q_token,
                "accept_probability": accept_probability,
                "uniform": uniform,
                "accepted": accepted,
            }
        )
        if accepted:
            accepted_prefix_len += 1
            verified_tokens.append(draft_token)
            if draft_token in eos_token_ids:
                return _sampling_response(
                    request,
                    accepted_prefix_len=accepted_prefix_len,
                    verified_tokens=verified_tokens,
                    bonus_token=None,
                    config=config,
                    start_ns=start_ns,
                    trace=trace,
                    stop_reason="matched_eos",
                    extra_metadata={
                        **target_path.metadata,
                        **_target_sampling_commit_metadata(
                            target_path,
                            accepted_tokens=verified_tokens,
                            correction_token=None,
                            bonus_token=None,
                            stop_reason="matched_eos",
                        ),
                    },
                )
            continue

        correction_probs = _residual_distribution(target_probs, draft_probs)
        correction_token = _sample_index(correction_probs, rng)
        verified_tokens.append(int(correction_token))
        return _sampling_response(
            request,
            accepted_prefix_len=accepted_prefix_len,
            verified_tokens=verified_tokens,
            correction_token=int(correction_token),
            bonus_token=None,
            config=config,
            start_ns=start_ns,
            trace=trace,
            stop_reason="sampling_rejected",
            extra_metadata={
                **target_path.metadata,
                **_target_sampling_commit_metadata(
                    target_path,
                    accepted_tokens=verified_tokens[:-1],
                    correction_token=int(correction_token),
                    bonus_token=None,
                    stop_reason="sampling_rejected",
                ),
                "sampling_rejected_at": step_index,
                "sampling_correction_token": int(correction_token),
            },
        )

    if not request.allow_bonus:
        return _sampling_response(
            request,
            accepted_prefix_len=accepted_prefix_len,
            verified_tokens=verified_tokens,
            bonus_token=None,
            config=config,
            start_ns=start_ns,
            trace=trace,
            stop_reason="bonus_skipped",
            extra_metadata={
                **target_path.metadata,
                **_target_sampling_commit_metadata(
                    target_path,
                    accepted_tokens=verified_tokens,
                    correction_token=None,
                    bonus_token=None,
                    stop_reason="bonus_skipped",
                ),
            },
        )

    bonus_probs = target_path.bonus_distribution
    if bonus_probs is None:
        raise ValueError("sampling full-target path did not provide bonus logits.")
    bonus_token = _sample_index(bonus_probs, rng)
    return _sampling_response(
        request,
        accepted_prefix_len=accepted_prefix_len,
        verified_tokens=verified_tokens,
        bonus_token=int(bonus_token),
        config=config,
        start_ns=start_ns,
        trace=trace,
        stop_reason="all_accepted_bonus_sampled",
        extra_metadata={
            **target_path.metadata,
            **_target_sampling_commit_metadata(
                target_path,
                accepted_tokens=verified_tokens,
                correction_token=None,
                bonus_token=int(bonus_token),
                stop_reason="all_accepted_bonus_sampled",
            ),
            "sampling_bonus_token": int(bonus_token),
        },
    )


def sampling_config_from_request(request: LinearVerifyRequest) -> SamplingConfig:
    decoding = {**dict(request.metadata.get("decoding") or {}), **dict(request.decoding or {})}
    metadata = {**dict(request.metadata), "decoding": decoding}
    return sampling_config_from_metadata(metadata)


def sampling_config_from_metadata(metadata: dict[str, Any]) -> SamplingConfig:
    """Build shared sampling config from metadata/decoding fields."""
    decoding = dict(metadata.get("decoding") or {})
    mode = str(decoding.get("mode") or metadata.get("decoding_mode") or "sampling")
    temperature = float(decoding.get("temperature", metadata.get("temperature", 1.0)) or 1.0)
    top_p = float(decoding.get("top_p", metadata.get("top_p", 1.0)) or 1.0)
    raw_top_k = decoding.get("top_k", metadata.get("top_k"))
    seed = decoding.get("seed", metadata.get("seed"))
    return SamplingConfig(
        mode=mode,
        temperature=temperature,
        top_p=top_p,
        top_k=None if raw_top_k is None or str(raw_top_k) == "" else int(raw_top_k),
        seed=None if seed is None or str(seed) == "" else int(seed),
    )


def _decoding_from_metadata(metadata: dict[str, Any], context: RuntimeContext | None) -> dict[str, Any]:
    decoding = dict(metadata.get("decoding") or {})
    if context is not None:
        decoding = {
            **dict(context.run_config.get("decoding") or {}),
            **dict(context.method_config.get("decoding") or {}),
            **decoding,
        }
        for key in ("decoding_mode", "temperature", "top_p", "top_k", "seed"):
            if key in context.run_config and key not in decoding:
                decoding[key.removeprefix("decoding_")] = context.run_config[key]
            if key in context.method_config and key not in decoding:
                decoding[key.removeprefix("decoding_")] = context.method_config[key]
    if "mode" not in decoding:
        decoding["mode"] = metadata.get("decoding_mode", "sampling")
    return decoding


def _sampling_response(
    request: LinearVerifyRequest,
    *,
    accepted_prefix_len: int,
    verified_tokens: list[int],
    bonus_token: int | None,
    config: SamplingConfig,
    start_ns: int,
    trace: list[dict[str, Any]],
    stop_reason: str,
    correction_token: int | None = None,
    extra_metadata: dict[str, Any] | None = None,
) -> LinearVerifyResponse:
    end_ns = perf_counter_ns()
    decoding = config.to_dict()
    metadata = {
        "decoding_mode": "sampling",
        "sampling_verifier": True,
        "sampling_correction": stop_reason == "sampling_rejected",
        "sampling_stop_reason": stop_reason,
        "single_run_token_match_required": False,
        "fixed_seed_reproducible": config.seed is not None,
        "target_forward_call_count": len(trace) + (1 if stop_reason == "all_accepted_bonus_sampled" else 0),
        "sampling_trace": trace,
        **dict(extra_metadata or {}),
    }
    timing = {
        "target_forward_total_ms": (end_ns - start_ns) / 1_000_000,
        "target_forward_events": [
            {
                "kind": "linear_sampling_verify",
                "start_ns": start_ns,
                "end_ns": end_ns,
                "duration_ms": (end_ns - start_ns) / 1_000_000,
                "metadata": metadata,
            }
        ],
    }
    return LinearVerifyResponse(
        request_id=request.request_id,
        proposal_id=request.proposal_id,
        accepted_prefix_len=int(accepted_prefix_len),
        verified_tokens=[int(token_id) for token_id in verified_tokens],
        correction_token=None if correction_token is None else int(correction_token),
        bonus_token=None if bonus_token is None else int(bonus_token),
        decoding=decoding,
        metadata=metadata,
        timing=timing,
    )


def _verification_result_from_response(
    *,
    proposal: CandidateProposal,
    response: LinearVerifyResponse,
    backend_name: str,
    verifier_metadata: dict[str, Any],
) -> VerificationResult:
    return VerificationResult(
        request_id=proposal.request_id,
        proposal_id=proposal.proposal_id,
        shape=proposal.shape,
        accepted_prefix_len=response.accepted_prefix_len,
        verified_tokens=list(response.verified_tokens),
        correction_token=response.correction_token,
        bonus_token=response.bonus_token,
        timing=dict(response.timing),
        payload=response.to_dict(),
        metadata={
            "backend_name": backend_name,
            **dict(verifier_metadata),
            **dict(response.metadata),
            "decoding": dict(response.decoding),
            "timing": dict(response.timing),
        },
    )


def _distribution_from_logits(logits: list[float], config: SamplingConfig) -> list[float]:
    return sampling_distribution_from_logits(logits, config)


def sampling_distribution_from_logits(logits: list[float], config: SamplingConfig) -> list[float]:
    """Convert logits into the normalized distribution used by sampling verifiers."""
    if not logits:
        raise ValueError("sampling requires non-empty logits.")
    if config.temperature <= 0.0:
        raise ValueError("sampling temperature must be positive.")
    scaled = [float(value) / float(config.temperature) for value in logits]
    probs = _softmax(scaled)
    probs = _apply_top_k(probs, config.top_k)
    probs = _apply_top_p(probs, config.top_p)
    return _normalize(probs)


def _coerce_logits_by_position(raw_logits: Any) -> list[list[float]]:
    logits = list(raw_logits or [])
    if not logits:
        return []
    first = logits[0]
    if isinstance(first, (list, tuple)) and first and isinstance(first[0], (list, tuple)):
        if len(logits) != 1:
            raise ValueError("sampling parallel target forward expected a single batch of logits.")
        return [list(position_logits) for position_logits in first]
    return [list(position_logits) for position_logits in logits]


def _draft_distribution_for_step(
    request: LinearVerifyRequest,
    *,
    step_index: int,
    vocab_size: int,
    draft_token: int,
) -> list[float]:
    sparse_metadata = (
        decode_sparse_binary_distribution_metadata(request.metadata)
        or decode_sparse_flat_distribution_metadata(request.metadata)
    )
    if sparse_metadata is not None:
        indices_by_step, values_by_step = sparse_metadata
        metadata_vocab_size = int(request.metadata.get("draft_distribution_vocab_size") or vocab_size)
        if metadata_vocab_size != vocab_size:
            raise ValueError("sparse draft distribution vocabulary size differs from target.")
        if step_index >= len(indices_by_step) or step_index >= len(values_by_step):
            raise ValueError("sparse draft distribution metadata is shorter than draft tokens.")
        distribution = [0.0] * vocab_size
        step_indices = [int(index) for index in list(indices_by_step[step_index])]
        step_values = [float(value) for value in list(values_by_step[step_index])]
        if len(step_indices) != len(step_values):
            raise ValueError("sparse draft distribution indices/values length mismatch.")
        for index, value in zip(step_indices, step_values):
            if index < 0 or index >= vocab_size:
                raise ValueError("sparse draft distribution index outside target vocabulary range.")
            distribution[index] = float(value)
        return _normalize(distribution)
    raw_distributions = request.metadata.get("draft_token_distributions") or request.metadata.get("draft_distributions")
    if raw_distributions is not None:
        distributions = list(raw_distributions)
        if step_index >= len(distributions):
            raise ValueError("draft distribution metadata is shorter than draft tokens.")
        distribution = [float(value) for value in list(distributions[step_index])]
        if len(distribution) != vocab_size:
            raise ValueError("draft distribution vocabulary size differs from target.")
        return _normalize(distribution)
    raw_indices = request.metadata.get("draft_token_distribution_indices")
    raw_values = request.metadata.get("draft_token_distribution_values")
    if raw_indices is not None or raw_values is not None:
        if raw_indices is None or raw_values is None:
            raise ValueError("sparse draft distribution requires both indices and values.")
        metadata_vocab_size = int(request.metadata.get("draft_distribution_vocab_size") or vocab_size)
        if metadata_vocab_size != vocab_size:
            raise ValueError("sparse draft distribution vocabulary size differs from target.")
        indices_by_step = list(raw_indices)
        values_by_step = list(raw_values)
        if step_index >= len(indices_by_step) or step_index >= len(values_by_step):
            raise ValueError("sparse draft distribution metadata is shorter than draft tokens.")
        distribution = [0.0] * vocab_size
        step_indices = [int(index) for index in list(indices_by_step[step_index])]
        step_values = [float(value) for value in list(values_by_step[step_index])]
        if len(step_indices) != len(step_values):
            raise ValueError("sparse draft distribution indices/values length mismatch.")
        for index, value in zip(step_indices, step_values):
            if index < 0 or index >= vocab_size:
                raise ValueError("sparse draft distribution index outside target vocabulary range.")
            distribution[index] = float(value)
        return _normalize(distribution)
    distribution = [0.0] * vocab_size
    if draft_token < 0 or draft_token >= vocab_size:
        raise ValueError("draft token is outside target vocabulary range.")
    distribution[draft_token] = 1.0
    return distribution


def _residual_distribution(target_probs: list[float], draft_probs: list[float]) -> list[float]:
    residual = [max(0.0, float(p) - float(q)) for p, q in zip(target_probs, draft_probs)]
    if sum(residual) <= 0.0:
        return list(target_probs)
    return _normalize(residual)


def _softmax(values: list[float]) -> list[float]:
    max_value = max(values)
    exps = [math.exp(value - max_value) for value in values]
    total = sum(exps)
    return [value / total for value in exps]


def _apply_top_k(probs: list[float], top_k: int | None) -> list[float]:
    if top_k is None or top_k <= 0 or top_k >= len(probs):
        return list(probs)
    ranked = sorted(range(len(probs)), key=lambda index: (-probs[index], index))[: int(top_k)]
    allowed = set(ranked)
    return [prob if index in allowed else 0.0 for index, prob in enumerate(probs)]


def _apply_top_p(probs: list[float], top_p: float) -> list[float]:
    if top_p >= 1.0:
        return list(probs)
    if top_p <= 0.0:
        raise ValueError("top_p must be positive.")
    ranked = sorted(range(len(probs)), key=lambda index: (-probs[index], index))
    total = 0.0
    allowed: set[int] = set()
    for index in ranked:
        allowed.add(index)
        total += float(probs[index])
        if total >= top_p:
            break
    return [prob if index in allowed else 0.0 for index, prob in enumerate(probs)]


def _normalize(values: list[float]) -> list[float]:
    total = sum(float(value) for value in values)
    if total <= 0.0:
        raise ValueError("cannot normalize an empty probability distribution.")
    return [float(value) / total for value in values]


def _sample_index(probs: list[float], rng: random.Random) -> int:
    return sample_index_from_distribution(probs, rng)


def sample_index_from_distribution(probs: list[float], rng: random.Random) -> int:
    """Sample one token index from a normalized distribution."""
    threshold = rng.random()
    cumulative = 0.0
    for index, prob in enumerate(probs):
        cumulative += float(prob)
        if threshold <= cumulative:
            return index
    return len(probs) - 1


def _rng_for_request(config: SamplingConfig, request: LinearVerifyRequest) -> random.Random:
    return sampling_rng_for_key(config, request.request_id, request.proposal_id)


def sampling_rng_for_key(config: SamplingConfig, *parts: Any) -> random.Random:
    """Create a deterministic RNG stream when config.seed is set."""
    if config.seed is None:
        return random.Random()
    material = ":".join([str(config.seed), *[str(part) for part in parts]]).encode("utf-8")
    digest = hashlib.sha256(material).digest()
    seed = int.from_bytes(digest[:8], "big", signed=False)
    return random.Random(seed)
