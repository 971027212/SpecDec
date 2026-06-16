from __future__ import annotations

"""最小 linear speculative decoding 策略。

methods 层只描述“如何把 draft 结果包装成候选”和“如何根据 verifier 事实做接受决策”。
它不拥有 request loop，不直接调用 verifier，也不写 GenerationSession。
"""

import hashlib
import math
import random
from dataclasses import dataclass, replace
from time import perf_counter_ns
from typing import Any

from specplatform.core import AcceptResult, CandidateProposal, DraftBudget, RuntimeContext, VerificationResult
from specplatform.draft import DraftGeneration
from specplatform.draft.distribution import (
    draft_distribution_is_sparse_smaller,
    draft_distribution_metadata,
)
from specplatform.methods.base import AcceptancePolicy, CandidateStrategy
from specplatform.verification.early_stop import linear_early_stop_request_metadata
from specplatform.verification.session import linear_target_session_request_metadata


@dataclass
class LinearCandidateStrategy(CandidateStrategy):
    """把线性 draft tokens 包装成 CandidateProposal。

    draft runner 只返回 DraftGeneration；真正跨模块传递给 verifier 的契约是 CandidateProposal。
    这层转换放在 methods 中，是为了后续可以替换成 tree、Medusa、EAGLE 等不同候选策略，
    而 runtime 仍然只看到统一的 CandidateStrategy 接口。
    """

    proposal_prefix: str = "linear"

    def propose(
        self,
        session: Any,
        draft_runner: Any,
        budget: DraftBudget,
        context: RuntimeContext,
    ) -> CandidateProposal:
        """生成一个 linear proposal；不调用 verifier，不写 session。"""
        max_tokens = min(int(budget.max_tokens), int(session.remaining_tokens))
        generation: DraftGeneration = draft_runner.generate_tokens(
            prefix_ids=session.prefix_ids,
            max_tokens=max_tokens,
            request_id=session.request_id,
            metadata={
                "draft_budget": {
                    "max_tokens": budget.max_tokens,
                    "max_branches": budget.max_branches,
                    "timeout_ms": budget.timeout_ms,
                }
            },
        )
        metadata = dict(generation.metadata)
        # verifier 需要用 draft 前的 prefix 做逐 token 验证；放在 proposal metadata 中保持 core 字段稳定。
        metadata["prefix_ids"] = list(session.prefix_ids)
        metadata["remaining_tokens"] = session.remaining_tokens
        # 如果 draft 已经填满本轮剩余生成空间，verifier 不应该额外生成 bonus token。
        # 这样避免 target 多跑一次 forward，也避免 bonus 被 session 静默截断。
        metadata["allow_bonus"] = (
            len(generation.tokens) < session.remaining_tokens
            and not bool(context.method_config.get("disable_bonus", False))
        )
        decoding = _decoding_from_context(context, metadata)
        if decoding:
            metadata["decoding"] = decoding
            if decoding.get("mode") is not None:
                metadata["decoding_mode"] = decoding["mode"]
        fallback_finish_max_tokens = int(context.method_config.get("target_fallback_finish_max_tokens", 1) or 1)
        if max_tokens == 0 and fallback_finish_max_tokens > 1 and session.remaining_tokens > 0:
            metadata["target_fallback_max_tokens"] = min(
                int(session.remaining_tokens),
                fallback_finish_max_tokens,
            )
            metadata["target_fallback_finish_requested"] = True
        metadata.update(linear_early_stop_request_metadata(context.method_config))
        metadata.update(linear_target_session_request_metadata(context))
        metadata["method"] = "linear"
        runner_id = str(metadata.get("runner_id") or "draft")
        proposal_id = f"{self.proposal_prefix}:{session.request_id}:{session.step_idx}:{runner_id}"

        return CandidateProposal(
            proposal_id=proposal_id,
            request_id=session.request_id,
            worker_id=metadata.get("runner_id"),
            shape="linear",
            tokens=list(generation.tokens),
            draft_length=len(generation.tokens),
            timing=dict(generation.timing),
            metadata=metadata,
        )


@dataclass
class ClassicSpecCandidateStrategy(CandidateStrategy):
    """Classic speculative-decoding draft proposal with sampled draft distributions."""

    proposal_prefix: str = "classic-spec"
    dynamic_state: dict[str, int] | None = None

    def propose(
        self,
        session: Any,
        draft_runner: Any,
        budget: DraftBudget,
        context: RuntimeContext,
    ) -> CandidateProposal:
        """Sample draft tokens from q and carry q distributions for official acceptance."""
        model = getattr(draft_runner, "model", None)
        next_token_logits = getattr(model, "next_token_logits", None)
        sampled_generator = getattr(draft_runner, "generate_sampled_tokens", None)
        if not callable(sampled_generator) and not callable(next_token_logits):
            raise TypeError(
                "classic_spec requires draft_runner.generate_sampled_tokens() "
                "or a draft runner model with next_token_logits()."
            )

        configured_max_tokens = _classic_spec_max_draft_tokens(context, int(budget.max_tokens))
        dynamic_settings = _classic_spec_dynamic_lookahead_settings(context, configured_max_tokens)
        if dynamic_settings["enabled"]:
            state = self.dynamic_state if self.dynamic_state is not None else {}
            current_tokens = int(state.get(str(session.request_id), dynamic_settings["initial_tokens"]))
            current_tokens = max(
                int(dynamic_settings["min_tokens"]),
                min(int(current_tokens), int(dynamic_settings["max_tokens"])),
            )
            if self.dynamic_state is not None:
                self.dynamic_state[str(session.request_id)] = current_tokens
        else:
            current_tokens = configured_max_tokens
        max_tokens = min(int(current_tokens), int(session.remaining_tokens))
        runner_id = str(getattr(draft_runner, "runner_id", None) or getattr(model, "runner_id", None) or "draft")
        proposal_id = f"{self.proposal_prefix}:{session.request_id}:{session.step_idx}:{runner_id}"
        base_metadata = {
            "request_id": session.request_id,
            "runner_id": runner_id,
            "prefix_ids": list(session.prefix_ids),
            "remaining_tokens": session.remaining_tokens,
            "max_tokens": max_tokens,
            "method": "classic_spec",
            "classic_spec_official": True,
            "classic_spec_open_source_reference": "huggingface_transformers_assisted_decoding",
            "classic_spec_dynamic_lookahead": bool(dynamic_settings["enabled"]),
            "classic_spec_dynamic_lookahead_current": int(current_tokens),
            "classic_spec_dynamic_lookahead_min": int(dynamic_settings["min_tokens"]),
            "classic_spec_dynamic_lookahead_max": int(dynamic_settings["max_tokens"]),
            "classic_spec_dynamic_lookahead_increase": int(dynamic_settings["increase"]),
            "classic_spec_dynamic_lookahead_decrease": int(dynamic_settings["decrease"]),
            "classic_spec_require_sparse_q": _classic_spec_require_sparse_q(context),
            "classic_spec_draft_distribution_transport": _classic_spec_draft_distribution_transport(context),
            "draft_distribution_transport": _classic_spec_draft_distribution_transport(context),
            "draft_budget": {
                "max_tokens": budget.max_tokens,
                "max_branches": budget.max_branches,
                "timeout_ms": budget.timeout_ms,
            },
        }
        decoding = _classic_spec_decoding_from_context(context, base_metadata)
        rng = _classic_spec_rng(decoding, request_id=session.request_id, proposal_id=proposal_id)
        eos_token_ids = _eos_token_ids(context)

        if callable(sampled_generator):
            start_ns = perf_counter_ns()
            generation: DraftGeneration = sampled_generator(
                prefix_ids=list(session.prefix_ids),
                max_tokens=max_tokens,
                request_id=session.request_id,
                proposal_id=proposal_id,
                decoding=decoding,
                eos_token_ids=eos_token_ids,
                metadata=base_metadata,
            )
            end_ns = perf_counter_ns()
            tokens = [int(token_id) for token_id in list(generation.tokens)]
            metadata = {
                **base_metadata,
                **dict(generation.metadata),
                "allow_bonus": len(tokens) < int(session.remaining_tokens)
                and not bool(context.method_config.get("disable_bonus", False)),
                "decoding": decoding,
                "decoding_mode": "sampling",
            }
            metadata.update(linear_target_session_request_metadata(context))
            timing = {"draft_sample_total_ms": (end_ns - start_ns) / 1_000_000}
            timing.update(dict(generation.timing))
            return CandidateProposal(
                proposal_id=proposal_id,
                request_id=session.request_id,
                worker_id=runner_id,
                shape="linear",
                tokens=tokens,
                draft_length=len(tokens),
                timing=timing,
                metadata=metadata,
            )

        tokens: list[int] = []
        distributions: list[list[float]] = []
        token_probs: list[float] = []
        token_logprobs: list[float] = []
        sample_trace: list[dict[str, Any]] = []
        working_prefix = [int(token_id) for token_id in session.prefix_ids]
        start_ns = perf_counter_ns()
        stop_reason = "max_tokens"
        for step_index in range(max_tokens):
            logits = next_token_logits(working_prefix)
            distribution = _classic_spec_distribution_from_logits(logits, decoding)
            token_id, uniform = _sample_index_with_uniform(distribution, rng)
            token_prob = float(distribution[token_id])
            if token_prob <= 0.0:
                raise ValueError("classic_spec sampled a token with zero draft probability.")
            tokens.append(int(token_id))
            distributions.append(distribution)
            token_probs.append(token_prob)
            token_logprobs.append(math.log(token_prob))
            sample_trace.append(
                {
                    "step": step_index,
                    "prefix_len": len(working_prefix),
                    "token_id": int(token_id),
                    "draft_prob": token_prob,
                    "draft_logprob": math.log(token_prob),
                    "uniform": uniform,
                }
            )
            working_prefix.append(int(token_id))
            if int(token_id) in eos_token_ids:
                stop_reason = "draft_eos"
                break
        end_ns = perf_counter_ns()

        distribution_metadata = _classic_spec_distribution_metadata(distributions, context)
        metadata = {
            **base_metadata,
            "allow_bonus": len(tokens) < int(session.remaining_tokens)
            and not bool(context.method_config.get("disable_bonus", False)),
            "decoding": decoding,
            "decoding_mode": "sampling",
            "draft_token_probs": token_probs,
            "draft_token_logprobs": token_logprobs,
            "draft_sample_trace": sample_trace,
            "draft_sampling_stop_reason": stop_reason,
            **distribution_metadata,
        }
        metadata.update(linear_target_session_request_metadata(context))

        return CandidateProposal(
            proposal_id=proposal_id,
            request_id=session.request_id,
            worker_id=runner_id,
            shape="linear",
            tokens=tokens,
            draft_length=len(tokens),
            timing={"draft_sample_total_ms": (end_ns - start_ns) / 1_000_000},
            metadata=metadata,
        )


@dataclass
class GreedyPrefixAcceptancePolicy(AcceptancePolicy):
    """最小 greedy prefix acceptance。

    verifier 已经给出 accepted_prefix_len、verified_tokens、correction_token 和 bonus_token。
    acceptance policy 只消费这些事实：
    - accepted_tokens 来自 proposal.tokens 的前 accepted_prefix_len 个；
    - rejected_tokens 来自 proposal.tokens 的剩余部分；
    - correction_token 表示 sampling reject 时 target residual 分布给出的修正 token；
    - bonus_token 表示全接受后 target 给出的下一个 token。
    """

    def accept(
        self,
        proposal: CandidateProposal,
        verification_result: VerificationResult,
        context: RuntimeContext,
    ) -> AcceptResult:
        """根据 verifier result 产出写回用 token 序列；不调用 verifier，不写 session。"""
        if proposal.proposal_id != verification_result.proposal_id:
            raise ValueError("VerificationResult does not belong to the given proposal.")
        if proposal.request_id != verification_result.request_id:
            raise ValueError("VerificationResult request_id does not match proposal.")

        accepted_prefix_len = int(verification_result.accepted_prefix_len or 0)
        if accepted_prefix_len < 0 or accepted_prefix_len > len(proposal.tokens):
            raise ValueError("accepted_prefix_len is outside proposal token range.")

        accepted_tokens = list(proposal.tokens[:accepted_prefix_len])
        rejected_tokens = list(proposal.tokens[accepted_prefix_len:])
        correction_token = verification_result.correction_token
        bonus_token = verification_result.bonus_token
        output_tokens = [*accepted_tokens]
        if correction_token is not None:
            output_tokens.append(int(correction_token))
        elif bonus_token is not None:
            output_tokens.append(int(bonus_token))

        eos_token_ids = _eos_token_ids(context)
        stop_reason = None
        if output_tokens and output_tokens[-1] in eos_token_ids:
            stop_reason = "eos"
        elif rejected_tokens:
            stop_reason = "rejected"
        elif accepted_tokens or bonus_token is not None:
            stop_reason = "accepted"

        return AcceptResult(
            request_id=proposal.request_id,
            proposal_id=proposal.proposal_id,
            accepted_tokens=accepted_tokens,
            rejected_tokens=rejected_tokens,
            correction_token=correction_token,
            bonus_token=bonus_token,
            stop_reason=stop_reason,
            timing=dict(verification_result.timing),
            metadata={
                "accepted_prefix_len": accepted_prefix_len,
                "verified_tokens": list(verification_result.verified_tokens or []),
                "accepted_count": len(accepted_tokens),
                "rejected_count": len(rejected_tokens),
                "has_correction": correction_token is not None,
                "has_bonus": bonus_token is not None,
            },
        )

    def commit_acceptance(
        self,
        proposal: CandidateProposal,
        verification_result: VerificationResult,
        accept_result: AcceptResult,
        context: RuntimeContext,
        *,
        draft_runners: dict[str, Any] | None = None,
    ) -> AcceptResult:
        """Commit accepted linear draft state back to graph/KV draft runners."""
        del verification_result
        if proposal.shape != "linear":
            return accept_result
        if context.method_config.get("disable_greedy_draft_cache_commit"):
            return accept_result
        runner = _draft_runner_for_proposal(proposal, draft_runners)
        model = getattr(runner, "model", None)
        commit = getattr(model, "commit_greedy_draft_acceptance", None)
        if not callable(commit):
            return accept_result
        prefix_ids = proposal.metadata.get("prefix_ids")
        if prefix_ids is None:
            metadata = {
                **dict(accept_result.metadata),
                "greedy_draft_model_commit": {
                    "greedy_draft_accept_cache_commit": False,
                    "reason": "missing_proposal_prefix",
                },
            }
            return replace(accept_result, metadata=metadata)
        commit_metadata = commit(
            request_id=proposal.request_id,
            runner_id=str(proposal.worker_id or proposal.metadata.get("runner_id") or ""),
            prefix_ids=[int(token_id) for token_id in prefix_ids],
            draft_tokens=[int(token_id) for token_id in proposal.tokens],
            accepted_tokens=[int(token_id) for token_id in accept_result.accepted_tokens],
            bonus_token=None if accept_result.bonus_token is None else int(accept_result.bonus_token),
        )
        metadata = {
            **dict(accept_result.metadata),
            "greedy_draft_model_commit": dict(commit_metadata or {}),
        }
        return replace(accept_result, metadata=metadata)


@dataclass
@dataclass
class SamplingPrefixAcceptancePolicy(GreedyPrefixAcceptancePolicy):
    """Accept speculative-sampling verifier facts.

    The write-back shape is still an accepted draft prefix plus one optional
    target token.  In sampling mode that optional token is either a rejection
    correction sample or the all-accepted bonus sample.
    """

    dynamic_state: dict[str, int] | None = None

    def accept(
        self,
        proposal: CandidateProposal,
        verification_result: VerificationResult,
        context: RuntimeContext,
    ) -> AcceptResult:
        result = super().accept(proposal, verification_result, context)
        dynamic_metadata = self._update_dynamic_lookahead(proposal, verification_result)
        sampling_stop_reason = verification_result.metadata.get("sampling_stop_reason")
        sampling_correction = bool(verification_result.metadata.get("sampling_correction"))
        target_sample_role = None
        target_sample_token = None
        if result.correction_token is not None:
            target_sample_role = "rejection_correction"
            target_sample_token = int(result.correction_token)
        elif result.bonus_token is not None:
            target_sample_token = int(result.bonus_token)
            if sampling_correction:
                target_sample_role = "rejection_correction"
            elif sampling_stop_reason == "all_accepted_bonus_sampled":
                target_sample_role = "all_accepted_bonus"
            else:
                target_sample_role = "target_sample"
        output_token_roles = ["accepted_draft"] * len(result.accepted_tokens)
        if target_sample_role is not None:
            output_token_roles.append(target_sample_role)
        return replace(
            result,
            metadata={
                **dict(result.metadata),
                "decoding_mode": "sampling",
                "sampling_verifier": bool(verification_result.metadata.get("sampling_verifier", True)),
                "sampling_correction": sampling_correction,
                "sampling_stop_reason": sampling_stop_reason,
                "sampling_rejected_at": verification_result.metadata.get("sampling_rejected_at"),
                "sampling_correction_token": (
                    result.correction_token
                    if result.correction_token is not None
                    else verification_result.metadata.get("sampling_correction_token")
                ),
                "sampling_bonus_token": verification_result.metadata.get("sampling_bonus_token"),
                "sampling_target_sample_role": target_sample_role,
                "sampling_target_sample_token": target_sample_token,
                "output_token_roles": output_token_roles,
                "single_run_token_match_required": False,
                "fixed_seed_reproducible": bool(verification_result.metadata.get("fixed_seed_reproducible")),
                "classic_spec_official_acceptance": True,
                **dynamic_metadata,
            },
        )

    def _update_dynamic_lookahead(
        self,
        proposal: CandidateProposal,
        verification_result: VerificationResult,
    ) -> dict[str, Any]:
        if not bool(proposal.metadata.get("classic_spec_dynamic_lookahead")):
            return {}
        current = int(proposal.metadata.get("classic_spec_dynamic_lookahead_current") or len(proposal.tokens) or 1)
        min_tokens = int(proposal.metadata.get("classic_spec_dynamic_lookahead_min") or 1)
        max_tokens = int(proposal.metadata.get("classic_spec_dynamic_lookahead_max") or current)
        increase = int(proposal.metadata.get("classic_spec_dynamic_lookahead_increase") or 2)
        decrease = int(proposal.metadata.get("classic_spec_dynamic_lookahead_decrease") or 1)
        accepted_prefix_len = int(verification_result.accepted_prefix_len or 0)
        proposed_len = len(proposal.tokens)
        matched_all = proposed_len > 0 and accepted_prefix_len >= proposed_len and verification_result.correction_token is None
        if matched_all:
            next_tokens = min(max_tokens, current + max(1, increase))
            reason = "hf_heuristic_all_candidates_accepted"
        else:
            next_tokens = max(min_tokens, current - max(1, decrease))
            reason = "hf_heuristic_candidate_rejected"
        if self.dynamic_state is not None:
            self.dynamic_state[str(proposal.request_id)] = int(next_tokens)
        return {
            "classic_spec_dynamic_lookahead": True,
            "classic_spec_dynamic_lookahead_current": int(current),
            "classic_spec_dynamic_lookahead_next": int(next_tokens),
            "classic_spec_dynamic_lookahead_update_reason": reason,
            "classic_spec_dynamic_lookahead_matched_all": bool(matched_all),
        }

    def commit_acceptance(
        self,
        proposal: CandidateProposal,
        verification_result: VerificationResult,
        accept_result: AcceptResult,
        context: RuntimeContext,
        *,
        draft_runners: dict[str, Any] | None = None,
    ) -> AcceptResult:
        """Retarget sampled draft KV cache to the actual accepted output path."""
        del verification_result
        if proposal.shape != "linear":
            return accept_result
        if context.method_config.get("disable_sampling_draft_cache_commit") or context.method_config.get(
            "disable_greedy_draft_cache_commit"
        ):
            return replace(
                accept_result,
                metadata={
                    **dict(accept_result.metadata),
                    "sampling_draft_cache_commit": {
                        "sampling_draft_cache_commit": False,
                        "reason": "configured_disabled",
                    },
                },
            )
        runner = _draft_runner_for_proposal(proposal, draft_runners)
        model = getattr(runner, "model", None)
        commit = getattr(model, "commit_greedy_draft_acceptance", None)
        if not callable(commit):
            return replace(
                accept_result,
                metadata={
                    **dict(accept_result.metadata),
                    "sampling_draft_cache_commit": {
                        "sampling_draft_cache_commit": False,
                        "reason": "draft_model_commit_unsupported",
                    },
                },
            )
        prefix_ids = proposal.metadata.get("prefix_ids")
        if prefix_ids is None:
            return replace(
                accept_result,
                metadata={
                    **dict(accept_result.metadata),
                    "sampling_draft_cache_commit": {
                        "sampling_draft_cache_commit": False,
                        "reason": "missing_proposal_prefix",
                    },
                },
            )
        target_token = accept_result.correction_token
        if target_token is None:
            target_token = accept_result.bonus_token
        commit_metadata = dict(
            commit(
                request_id=proposal.request_id,
                runner_id=str(proposal.worker_id or proposal.metadata.get("runner_id") or ""),
                prefix_ids=[int(token_id) for token_id in prefix_ids],
                draft_tokens=[int(token_id) for token_id in proposal.tokens],
                accepted_tokens=[int(token_id) for token_id in accept_result.accepted_tokens],
                bonus_token=None if target_token is None else int(target_token),
            )
            or {}
        )
        sampling_commit_metadata = {
            "sampling_draft_cache_commit": bool(commit_metadata.get("greedy_draft_accept_cache_commit")),
            "sampling_target_sample_role": accept_result.metadata.get("sampling_target_sample_role"),
            "sampling_target_sample_token": target_token,
            **commit_metadata,
        }
        return replace(
            accept_result,
            metadata={
                **dict(accept_result.metadata),
                "sampling_draft_cache_commit": sampling_commit_metadata,
            },
        )


def _eos_token_ids(context: RuntimeContext) -> set[int]:
    """从运行配置中读取 EOS token；没有配置时返回空集合。"""
    raw = (
        context.method_config.get("eos_token_ids")
        or context.run_config.get("eos_token_ids")
        or []
    )
    if isinstance(raw, int):
        return {int(raw)}
    return {int(token_id) for token_id in raw}


def _draft_runner_for_proposal(proposal: CandidateProposal, draft_runners: dict[str, Any] | None) -> Any | None:
    if not draft_runners:
        return None
    if proposal.worker_id is not None:
        runner = draft_runners.get(str(proposal.worker_id))
        if runner is not None:
            return runner
    runner_id = proposal.metadata.get("runner_id")
    if runner_id is not None:
        runner = draft_runners.get(str(runner_id))
        if runner is not None:
            return runner
    if len(draft_runners) == 1:
        return next(iter(draft_runners.values()))
    return None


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


def _classic_spec_decoding_from_context(context: RuntimeContext, metadata: dict[str, Any]) -> dict[str, Any]:
    decoding = _decoding_from_context(context, metadata)
    decoding["mode"] = "sampling"
    decoding["temperature"] = float(decoding.get("temperature", 1.0) or 1.0)
    decoding["top_p"] = float(decoding.get("top_p", 1.0) or 1.0)
    raw_top_k = decoding.get("top_k")
    decoding["top_k"] = None if raw_top_k is None or str(raw_top_k) == "" else int(raw_top_k)
    raw_seed = decoding.get("seed")
    decoding["seed"] = None if raw_seed is None or str(raw_seed) == "" else int(raw_seed)
    return decoding


def _classic_spec_max_draft_tokens(context: RuntimeContext, fallback: int) -> int:
    raw = (
        context.method_config.get("classic_spec_max_draft_tokens")
        or context.method_config.get("max_budget")
        or context.run_config.get("classic_spec_max_draft_tokens")
        or fallback
    )
    return max(1, int(raw))


def _classic_spec_dynamic_lookahead_settings(context: RuntimeContext, max_tokens: int) -> dict[str, Any]:
    raw_enabled = (
        context.method_config.get("classic_spec_dynamic_lookahead_enabled")
        if "classic_spec_dynamic_lookahead_enabled" in context.method_config
        else context.method_config.get("dynamic_lookahead_enabled", False)
    )
    max_tokens = max(1, int(max_tokens))
    min_tokens = max(
        1,
        int(
            context.method_config.get("classic_spec_dynamic_lookahead_min_tokens")
            or context.method_config.get("dynamic_lookahead_min_tokens")
            or 1
        ),
    )
    initial_tokens = int(
        context.method_config.get("classic_spec_dynamic_lookahead_initial_tokens")
        or context.method_config.get("dynamic_lookahead_initial_tokens")
        or max_tokens
    )
    configured_max = int(
        context.method_config.get("classic_spec_dynamic_lookahead_max_tokens")
        or context.method_config.get("dynamic_lookahead_max_tokens")
        or max_tokens
    )
    configured_max = max(min_tokens, min(configured_max, max_tokens))
    initial_tokens = max(min_tokens, min(initial_tokens, configured_max))
    return {
        "enabled": _boolish(raw_enabled),
        "min_tokens": min_tokens,
        "initial_tokens": initial_tokens,
        "max_tokens": configured_max,
        "increase": max(
            1,
            int(
                context.method_config.get("classic_spec_dynamic_lookahead_increase")
                or context.method_config.get("dynamic_lookahead_increase")
                or 2
            ),
        ),
        "decrease": max(
            1,
            int(
                context.method_config.get("classic_spec_dynamic_lookahead_decrease")
                or context.method_config.get("dynamic_lookahead_decrease")
                or 1
            ),
        ),
    }


def _boolish(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    if isinstance(value, (int, float)):
        return bool(value)
    return str(value).strip().lower() in {"1", "true", "yes", "on", "enabled"}


def _classic_spec_require_sparse_q(context: RuntimeContext) -> bool:
    return _boolish(
        context.method_config.get("classic_spec_require_sparse_q")
        if "classic_spec_require_sparse_q" in context.method_config
        else context.method_config.get("require_sparse_q", False)
    )


def _classic_spec_draft_distribution_transport(context: RuntimeContext) -> str:
    return str(
        context.method_config.get("draft_distribution_transport")
        or context.method_config.get("classic_spec_draft_distribution_transport")
        or "auto"
    ).strip().lower()


def _classic_spec_distribution_from_logits(logits: list[float], decoding: dict[str, Any]) -> list[float]:
    if not logits:
        raise ValueError("classic_spec sampling requires non-empty draft logits.")
    temperature = float(decoding.get("temperature", 1.0) or 1.0)
    if temperature <= 0.0:
        raise ValueError("classic_spec sampling temperature must be positive.")
    scaled = [float(value) / temperature for value in logits]
    probs = _softmax(scaled)
    probs = _apply_top_k(probs, decoding.get("top_k"))
    probs = _apply_top_p(probs, float(decoding.get("top_p", 1.0) or 1.0))
    return _normalize(probs)


def _classic_spec_distribution_metadata(
    distributions: list[list[float]],
    context: RuntimeContext,
) -> dict[str, Any]:
    return draft_distribution_metadata(
        distributions,
        transport=_classic_spec_draft_distribution_transport(context),
        require_sparse_q=_classic_spec_require_sparse_q(context),
        require_sparse_key="classic_spec_require_sparse_q",
        method_label="classic_spec",
    )


def _classic_spec_sparse_is_smaller(distributions: list[list[float]]) -> bool:
    return draft_distribution_is_sparse_smaller(distributions)


def _classic_spec_rng(decoding: dict[str, Any], *, request_id: str, proposal_id: str) -> random.Random:
    seed = decoding.get("seed")
    if seed is None:
        return random.Random()
    material = f"{int(seed)}:{request_id}:{proposal_id}".encode("utf-8")
    digest = hashlib.sha256(material).digest()
    return random.Random(int.from_bytes(digest[:8], "big", signed=False))


def _sample_index_with_uniform(probs: list[float], rng: random.Random) -> tuple[int, float]:
    threshold = rng.random()
    cumulative = 0.0
    for index, prob in enumerate(probs):
        cumulative += float(prob)
        if threshold <= cumulative:
            return index, threshold
    return len(probs) - 1, threshold


def _softmax(values: list[float]) -> list[float]:
    max_value = max(values)
    exps = [math.exp(float(value) - max_value) for value in values]
    total = sum(exps)
    return [value / total for value in exps]


def _apply_top_k(probs: list[float], top_k: Any) -> list[float]:
    if top_k is None or int(top_k) <= 0 or int(top_k) >= len(probs):
        return list(probs)
    ranked = sorted(range(len(probs)), key=lambda index: (-probs[index], index))[: int(top_k)]
    allowed = set(ranked)
    return [prob if index in allowed else 0.0 for index, prob in enumerate(probs)]


def _apply_top_p(probs: list[float], top_p: float) -> list[float]:
    if top_p >= 1.0:
        return list(probs)
    if top_p <= 0.0:
        raise ValueError("classic_spec top_p must be positive.")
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
