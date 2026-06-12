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
from typing import Any

from specplatform.core import CandidateProposal, RuntimeContext, VerificationResult
from specplatform.model import CausalLMRunner
from specplatform.verification.base import VerifierBackend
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
        return [self.verify_proposal(proposal, context) for proposal in proposals]

    def verify_request(
        self,
        request: LinearVerifyRequest,
        context: RuntimeContext | None = None,
    ) -> LinearVerifyResponse:
        del context
        response = speculative_sampling_verify_request(self.model, request)
        _validate_response_for_request(response, request)
        return response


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
    rng = _rng_for_request(config, request)
    start_ns = perf_counter_ns()
    working_prefix = [int(token_id) for token_id in request.prefix_ids]
    eos_token_ids = {int(token_id) for token_id in request.eos_token_ids}
    accepted_prefix_len = 0
    verified_tokens: list[int] = []
    trace: list[dict[str, Any]] = []

    for step_index, draft_token in enumerate([int(token_id) for token_id in request.draft_tokens]):
        target_probs = _distribution_from_logits(model.next_token_logits(working_prefix), config)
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
            working_prefix.append(draft_token)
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
                )
            continue

        correction_probs = _residual_distribution(target_probs, draft_probs)
        correction_token = _sample_index(correction_probs, rng)
        verified_tokens.append(int(correction_token))
        return _sampling_response(
            request,
            accepted_prefix_len=accepted_prefix_len,
            verified_tokens=verified_tokens,
            bonus_token=int(correction_token),
            config=config,
            start_ns=start_ns,
            trace=trace,
            stop_reason="sampling_rejected",
            extra_metadata={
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
        )

    bonus_probs = _distribution_from_logits(model.next_token_logits(working_prefix), config)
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
        extra_metadata={"sampling_bonus_token": int(bonus_token)},
    )


def sampling_config_from_request(request: LinearVerifyRequest) -> SamplingConfig:
    decoding = {**dict(request.metadata.get("decoding") or {}), **dict(request.decoding or {})}
    mode = str(decoding.get("mode") or request.metadata.get("decoding_mode") or "sampling")
    temperature = float(decoding.get("temperature", request.metadata.get("temperature", 1.0)) or 1.0)
    top_p = float(decoding.get("top_p", request.metadata.get("top_p", 1.0)) or 1.0)
    raw_top_k = decoding.get("top_k", request.metadata.get("top_k"))
    seed = decoding.get("seed", request.metadata.get("seed"))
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
    if not logits:
        raise ValueError("sampling requires non-empty logits.")
    if config.temperature <= 0.0:
        raise ValueError("sampling temperature must be positive.")
    scaled = [float(value) / float(config.temperature) for value in logits]
    probs = _softmax(scaled)
    probs = _apply_top_k(probs, config.top_k)
    probs = _apply_top_p(probs, config.top_p)
    return _normalize(probs)


def _draft_distribution_for_step(
    request: LinearVerifyRequest,
    *,
    step_index: int,
    vocab_size: int,
    draft_token: int,
) -> list[float]:
    raw_distributions = request.metadata.get("draft_token_distributions") or request.metadata.get("draft_distributions")
    if raw_distributions is not None:
        distributions = list(raw_distributions)
        if step_index >= len(distributions):
            raise ValueError("draft distribution metadata is shorter than draft tokens.")
        distribution = [float(value) for value in list(distributions[step_index])]
        if len(distribution) != vocab_size:
            raise ValueError("draft distribution vocabulary size differs from target.")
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
    threshold = rng.random()
    cumulative = 0.0
    for index, prob in enumerate(probs):
        cumulative += float(prob)
        if threshold <= cumulative:
            return index
    return len(probs) - 1


def _rng_for_request(config: SamplingConfig, request: LinearVerifyRequest) -> random.Random:
    if config.seed is None:
        return random.Random()
    material = f"{config.seed}:{request.request_id}:{request.proposal_id}".encode("utf-8")
    digest = hashlib.sha256(material).digest()
    seed = int.from_bytes(digest[:8], "big", signed=False)
    return random.Random(seed)
