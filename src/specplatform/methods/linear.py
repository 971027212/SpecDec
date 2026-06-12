from __future__ import annotations

"""最小 linear speculative decoding 策略。

methods 层只描述“如何把 draft 结果包装成候选”和“如何根据 verifier 事实做接受决策”。
它不拥有 request loop，不直接调用 verifier，也不写 GenerationSession。
"""

from dataclasses import dataclass, replace
from typing import Any

from specplatform.core import AcceptResult, CandidateProposal, DraftBudget, RuntimeContext, VerificationResult
from specplatform.draft import DraftGeneration
from specplatform.methods.base import AcceptancePolicy, CandidateStrategy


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
        metadata["allow_bonus"] = len(generation.tokens) < session.remaining_tokens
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
        if context.method_config.get("linear_verify_stop_after_first_mismatch"):
            metadata["linear_verify_stop_after_first_mismatch"] = True
        run_id = _target_session_run_id(context)
        if run_id is not None:
            metadata["target_session_run_id"] = str(run_id)
        verify_backend = _target_linear_verify_backend(context)
        if verify_backend:
            metadata["linear_verify_backend"] = str(verify_backend)
        max_group_size = _target_linear_batch_session_max_group_size(context)
        if max_group_size is not None:
            metadata["linear_batch_session_max_group_size"] = int(max_group_size)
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
class GreedyPrefixAcceptancePolicy(AcceptancePolicy):
    """最小 greedy prefix acceptance。

    verifier 已经给出 accepted_prefix_len、verified_tokens 和 bonus_token。
    acceptance policy 只消费这些事实：
    - accepted_tokens 来自 proposal.tokens 的前 accepted_prefix_len 个；
    - rejected_tokens 来自 proposal.tokens 的剩余部分；
    - bonus_token 原样来自 verifier，表示 target 在拒绝点或全接受后给出的 token。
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
        bonus_token = verification_result.bonus_token
        output_tokens = [*accepted_tokens]
        if bonus_token is not None:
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
            bonus_token=bonus_token,
            stop_reason=stop_reason,
            timing=dict(verification_result.timing),
            metadata={
                "accepted_prefix_len": accepted_prefix_len,
                "verified_tokens": list(verification_result.verified_tokens or []),
                "accepted_count": len(accepted_tokens),
                "rejected_count": len(rejected_tokens),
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
class SamplingPrefixAcceptancePolicy(GreedyPrefixAcceptancePolicy):
    """Accept speculative-sampling verifier facts.

    The write-back shape is still an accepted draft prefix plus one optional
    target token.  In sampling mode that optional token is either a rejection
    correction sample or the all-accepted bonus sample.
    """

    def accept(
        self,
        proposal: CandidateProposal,
        verification_result: VerificationResult,
        context: RuntimeContext,
    ) -> AcceptResult:
        result = super().accept(proposal, verification_result, context)
        return replace(
            result,
            metadata={
                **dict(result.metadata),
                "decoding_mode": "sampling",
                "sampling_verifier": bool(verification_result.metadata.get("sampling_verifier", True)),
                "sampling_correction": bool(verification_result.metadata.get("sampling_correction")),
                "sampling_stop_reason": verification_result.metadata.get("sampling_stop_reason"),
                "single_run_token_match_required": False,
                "fixed_seed_reproducible": bool(verification_result.metadata.get("fixed_seed_reproducible")),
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


def _target_session_run_id(context: RuntimeContext) -> Any:
    return context.run_config.get("target_session_run_id") or context.run_config.get("run_id")


def _target_linear_verify_backend(context: RuntimeContext) -> Any:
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


def _target_linear_batch_session_max_group_size(context: RuntimeContext) -> Any:
    raw = context.run_config.get("target_linear_batch_session_max_group_size")
    if raw is None:
        raw = context.method_config.get("target_linear_batch_session_max_group_size")
    return raw
