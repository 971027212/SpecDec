from __future__ import annotations

"""draft runner 的最小真实实现。

draft 层只负责运行 draft model，并把连续生成出的 token 作为原始结果返回。
它不创建 CandidateProposal、不调用 verifier，也不修改 GenerationSession；这些动作分别属于
methods、verification 和 runtime/session 边界。
"""

from dataclasses import dataclass, field
import math
from time import perf_counter_ns
from typing import Any

from specplatform.core import CandidateNode, CandidateTree
from specplatform.draft.distribution import (
    draft_distribution_is_sparse_smaller,
    draft_distribution_metadata,
)
from specplatform.model import CausalLMRunner
from specplatform.verification.sampling import (
    SamplingConfig,
    sampling_distribution_from_logits,
    sampling_rng_for_key,
)


@dataclass(frozen=True)
class DraftGeneration:
    """一次 draft model 生成的原始 token 结果。

    tokens 是 draft runner 真正产出的候选 token 序列。
    timing 预留给后续 Step 11 接 timing/metrics；当前 Step 2 不在算法里使用它。
    metadata 用来携带 request_id、runner_id、原始 prefix 等调试信息，避免污染 core 数据模型。
    """

    tokens: list[int] = field(default_factory=list)
    timing: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class TreeDraftGeneration:
    """一次 tree draft model 生成的原始候选树结果。"""

    tree: CandidateTree
    timing: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


def _try_graph_greedy_generation(
    model: CausalLMRunner,
    *,
    prefix_ids: list[int],
    max_tokens: int,
    request_id: str | None,
    runner_id: str,
    metadata: dict[str, Any],
    confidence_threshold: float | None = None,
) -> tuple[list[int], dict[str, Any]] | None:
    """Use a graph/KV greedy draft backend when the model exposes one."""
    if bool(metadata.get("disable_graph_greedy_draft", False)):
        return None
    generator = getattr(model, "generate_greedy_tokens_graph", None)
    if not callable(generator):
        return None
    result = generator(
        prefix_ids=list(prefix_ids),
        max_tokens=int(max_tokens),
        request_id=request_id,
        runner_id=str(runner_id),
        confidence_threshold=confidence_threshold,
        metadata=dict(metadata),
    )
    if result is None:
        return None
    result_metadata = dict(result.get("metadata") or {})
    tokens = [int(token_id) for token_id in list(result.get("tokens") or [])]
    return tokens, result_metadata


def _try_graph_sampled_generation(
    model: CausalLMRunner,
    *,
    prefix_ids: list[int],
    max_tokens: int,
    request_id: str | None,
    proposal_id: str | None,
    runner_id: str,
    decoding: dict[str, Any],
    eos_token_ids: list[int],
    metadata: dict[str, Any],
) -> tuple[list[int], dict[str, Any]] | None:
    """Use a graph/KV classic-sampling draft backend when available."""
    if bool(metadata.get("disable_graph_sampled_draft", False)):
        return None
    generator = getattr(model, "generate_sampled_tokens_graph", None)
    if not callable(generator):
        return None
    config = _sampling_config_from_decoding(decoding)
    rng = sampling_rng_for_key(config, request_id, proposal_id)
    result = generator(
        prefix_ids=list(prefix_ids),
        max_tokens=int(max_tokens),
        request_id=request_id,
        proposal_id=proposal_id,
        runner_id=str(runner_id),
        decoding=dict(decoding),
        eos_token_ids=list(eos_token_ids),
        rng=rng,
        metadata=dict(metadata),
    )
    if result is None:
        return None
    result_metadata = dict(result.get("metadata") or {})
    tokens = [int(token_id) for token_id in list(result.get("tokens") or [])]
    return tokens, result_metadata


def _normalize_sampling_decoding(decoding: dict[str, Any]) -> dict[str, Any]:
    normalized = dict(decoding)
    normalized["mode"] = "sampling"
    normalized["temperature"] = float(normalized.get("temperature", 1.0) or 1.0)
    normalized["top_p"] = float(normalized.get("top_p", 1.0) or 1.0)
    raw_top_k = normalized.get("top_k")
    normalized["top_k"] = None if raw_top_k is None or str(raw_top_k) == "" else int(raw_top_k)
    raw_seed = normalized.get("seed")
    normalized["seed"] = None if raw_seed is None or str(raw_seed) == "" else int(raw_seed)
    return normalized


def _sampling_config_from_decoding(decoding: dict[str, Any]) -> SamplingConfig:
    normalized = _normalize_sampling_decoding(decoding)
    return SamplingConfig(
        mode="sampling",
        temperature=float(normalized["temperature"]),
        top_p=float(normalized["top_p"]),
        top_k=normalized["top_k"],
        seed=normalized["seed"],
    )


def _sampled_distribution_metadata(
    distributions: list[list[float]],
    *,
    metadata: dict[str, Any],
) -> dict[str, Any]:
    transport = str(
        metadata.get("draft_distribution_transport")
        or metadata.get("classic_spec_draft_distribution_transport")
        or "auto"
    ).strip().lower()
    require_sparse_q = _boolish(
        metadata.get("classic_spec_require_sparse_q")
        if "classic_spec_require_sparse_q" in metadata
        else metadata.get("require_sparse_q", False)
    )
    return draft_distribution_metadata(
        distributions,
        transport=transport,
        require_sparse_q=require_sparse_q,
        require_sparse_key="classic_spec_require_sparse_q",
        method_label="classic_spec",
    )


def _sparse_is_smaller(distributions: list[list[float]]) -> bool:
    return draft_distribution_is_sparse_smaller(distributions)


def _boolish(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    if isinstance(value, (int, float)):
        return bool(value)
    return str(value).strip().lower() in {"1", "true", "yes", "on", "enabled"}


def _sample_index_with_uniform(probs: list[float], rng: Any) -> tuple[int, float]:
    threshold = rng.random()
    cumulative = 0.0
    for index, prob in enumerate(probs):
        cumulative += float(prob)
        if threshold <= cumulative:
            return index, threshold
    return len(probs) - 1, threshold


@dataclass
class GreedyDraftRunner:
    """基于 CausalLMRunner 的线性 greedy draft runner。

    这里的职责非常窄：从当前 prefix 出发，连续调用 draft model 的 greedy_next_token，
    最多生成 max_tokens 个 token。它不知道 scheduler 如何给 budget，也不知道 method 后续
    如何包装 proposal，更不会判断 token 是否被 target 接受。
    """

    model: CausalLMRunner
    runner_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def generate_tokens(
        self,
        *,
        prefix_ids: list[int],
        max_tokens: int,
        request_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> DraftGeneration:
        """从 prefix 之后连续生成 draft tokens。

        prefix_ids 必须非空，因为 causal LM 的下一 token 预测需要上下文。
        max_tokens 小于等于 0 时直接返回空结果，表示 scheduler 给了零预算。
        """

        if not prefix_ids:
            raise ValueError("GreedyDraftRunner.generate_tokens requires a non-empty prefix.")

        base_metadata = {**dict(self.metadata), **dict(metadata or {})}
        base_metadata.update(
            {
                "request_id": request_id,
                # runner_id 优先使用 draft runner 自己的标识；没有时回退到模型标识。
                "runner_id": self.runner_id or self.model.runner_id,
                "device": getattr(self.model, "device", None),
                "backend_capabilities": self.model.backend_capabilities().to_dict(),
                "prefix_ids": list(prefix_ids),
                "max_tokens": max_tokens,
            }
        )

        if max_tokens <= 0:
            return DraftGeneration(tokens=[], metadata=base_metadata)

        graph_generation = _try_graph_greedy_generation(
            self.model,
            prefix_ids=prefix_ids,
            max_tokens=max_tokens,
            request_id=request_id,
            runner_id=str(base_metadata["runner_id"]),
            metadata=base_metadata,
        )
        if graph_generation is not None:
            tokens, graph_metadata = graph_generation
            return DraftGeneration(tokens=tokens, metadata={**base_metadata, **graph_metadata})

        generated_tokens: list[int] = []
        token_forward_events: list[dict[str, Any]] = []
        # 使用副本推进局部 prefix，保证调用者传入的 GenerationSession.prefix_ids 不被修改。
        working_prefix = list(prefix_ids)
        for index in range(max_tokens):
            start_ns = perf_counter_ns()
            next_token = self.model.greedy_next_token(working_prefix)
            end_ns = perf_counter_ns()
            generated_tokens.append(next_token)
            token_forward_events.append(
                {
                    "index": index,
                    "prefix_len": len(working_prefix),
                    "token_id": int(next_token),
                    "start_ns": start_ns,
                    "end_ns": end_ns,
                    "duration_ms": (end_ns - start_ns) / 1_000_000,
                }
            )
            working_prefix.append(next_token)

        base_metadata["draft_token_forward_events"] = token_forward_events
        return DraftGeneration(tokens=generated_tokens, metadata=base_metadata)

    def generate_sampled_tokens(
        self,
        *,
        prefix_ids: list[int],
        max_tokens: int,
        request_id: str | None = None,
        proposal_id: str | None = None,
        decoding: dict[str, Any] | None = None,
        eos_token_ids: list[int] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> DraftGeneration:
        """Generate official classic-spec draft tokens from q.

        The method returns sampled draft tokens plus the per-step q
        distributions needed by the target verifier for min(1, p / q) and
        residual correction.  Backends may override the inner loop with
        prefill+KV decode without changing the classic speculative-decoding
        semantics.
        """

        if not prefix_ids:
            raise ValueError("GreedyDraftRunner.generate_sampled_tokens requires a non-empty prefix.")

        decoding = _normalize_sampling_decoding(decoding or {})
        eos_token_ids = [int(token_id) for token_id in list(eos_token_ids or [])]
        base_metadata = {**dict(self.metadata), **dict(metadata or {})}
        runner_id = str(base_metadata.get("runner_id") or self.runner_id or self.model.runner_id)
        base_metadata.update(
            {
                "request_id": request_id,
                "proposal_id": proposal_id,
                "runner_id": runner_id,
                "device": getattr(self.model, "device", None),
                "backend_capabilities": self.model.backend_capabilities().to_dict(),
                "prefix_ids": list(prefix_ids),
                "max_tokens": int(max_tokens),
                "decoding": dict(decoding),
                "decoding_mode": "sampling",
                "classic_spec_official": True,
                "classic_spec_draft_backend": "draft_runner_sampled",
            }
        )

        if max_tokens <= 0:
            base_metadata.update(
                {
                    "draft_sampling_stop_reason": "zero_budget",
                    "draft_token_probs": [],
                    "draft_token_logprobs": [],
                    "draft_sample_trace": [],
                    "draft_distribution_format": "sparse_nonzero",
                    "draft_distribution_vocab_size": 0,
                    "draft_token_distribution_indices": [],
                    "draft_token_distribution_values": [],
                    "classic_spec_require_sparse_q": _boolish(
                        base_metadata.get("classic_spec_require_sparse_q")
                    ),
                }
            )
            return DraftGeneration(tokens=[], metadata=base_metadata)

        graph_generation = _try_graph_sampled_generation(
            self.model,
            prefix_ids=prefix_ids,
            max_tokens=max_tokens,
            request_id=request_id,
            proposal_id=proposal_id,
            runner_id=runner_id,
            decoding=decoding,
            eos_token_ids=eos_token_ids,
            metadata=base_metadata,
        )
        if graph_generation is not None:
            tokens, graph_metadata = graph_generation
            return DraftGeneration(tokens=tokens, metadata={**base_metadata, **graph_metadata})

        config = _sampling_config_from_decoding(decoding)
        rng = sampling_rng_for_key(config, request_id, proposal_id)
        generated_tokens: list[int] = []
        token_forward_events: list[dict[str, Any]] = []
        distributions: list[list[float]] = []
        token_probs: list[float] = []
        token_logprobs: list[float] = []
        sample_trace: list[dict[str, Any]] = []
        working_prefix = [int(token_id) for token_id in prefix_ids]
        stop_reason = "max_tokens"

        for index in range(int(max_tokens)):
            start_ns = perf_counter_ns()
            logits = self.model.next_token_logits(working_prefix)
            end_ns = perf_counter_ns()
            distribution = sampling_distribution_from_logits(logits, config)
            token_id, uniform = _sample_index_with_uniform(distribution, rng)
            token_prob = float(distribution[token_id])
            if token_prob <= 0.0:
                raise ValueError("classic_spec sampled a token with zero draft probability.")
            generated_tokens.append(int(token_id))
            distributions.append(distribution)
            token_probs.append(token_prob)
            token_logprobs.append(math.log(token_prob))
            token_forward_events.append(
                {
                    "index": index,
                    "prefix_len": len(working_prefix),
                    "token_id": int(token_id),
                    "start_ns": start_ns,
                    "end_ns": end_ns,
                    "duration_ms": (end_ns - start_ns) / 1_000_000,
                    "classic_spec_sampled_draft": True,
                    "sampled_forward_kind": "sequential_next_token_fallback",
                }
            )
            sample_trace.append(
                {
                    "step": index,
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

        base_metadata.update(
            {
                "classic_spec_draft_backend": "sequential_next_token_fallback",
                "draft_token_forward_events": token_forward_events,
                "draft_token_probs": token_probs,
                "draft_token_logprobs": token_logprobs,
                "draft_sample_trace": sample_trace,
                "draft_sampling_stop_reason": stop_reason,
                **_sampled_distribution_metadata(distributions, metadata=base_metadata),
            }
        )
        return DraftGeneration(tokens=generated_tokens, metadata=base_metadata)

    def generate_tokens_until_confidence_drop(
        self,
        *,
        prefix_ids: list[int],
        max_tokens: int,
        confidence_threshold: float,
        request_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> DraftGeneration:
        """Generate SLED-style draft tokens until the greedy confidence drops.

        SLED's edge-side dynamic drafting decides when to request server
        verification from the draft model's token confidence.  The token that
        triggers the low-confidence stop is included in the verification
        request, matching the accumulated draft-token queue semantics.
        """

        if not prefix_ids:
            raise ValueError("GreedyDraftRunner.generate_tokens_until_confidence_drop requires a non-empty prefix.")

        base_metadata = {**dict(self.metadata), **dict(metadata or {})}
        base_metadata.update(
            {
                "request_id": request_id,
                "runner_id": self.runner_id or self.model.runner_id,
                "device": getattr(self.model, "device", None),
                "backend_capabilities": self.model.backend_capabilities().to_dict(),
                "prefix_ids": list(prefix_ids),
                "max_tokens": max_tokens,
                "dynamic_drafting": True,
                "confidence_threshold": float(confidence_threshold),
            }
        )

        if float(confidence_threshold) <= 0.0:
            generation = self.generate_tokens(
                prefix_ids=prefix_ids,
                max_tokens=max_tokens,
                request_id=request_id,
                metadata={**base_metadata, "confidence_threshold": None},
            )
            metadata_out = {
                **dict(generation.metadata),
                "dynamic_drafting": True,
                "confidence_threshold": float(confidence_threshold),
                "draft_confidences": [],
                "dynamic_stop_reason": "max_tokens" if max_tokens > 0 else "zero_budget",
                "confidence_fast_path": "threshold_non_positive",
            }
            return DraftGeneration(tokens=list(generation.tokens), timing=dict(generation.timing), metadata=metadata_out)

        if max_tokens <= 0:
            base_metadata["dynamic_stop_reason"] = "zero_budget"
            base_metadata["draft_confidences"] = []
            return DraftGeneration(tokens=[], metadata=base_metadata)

        graph_generation = _try_graph_greedy_generation(
            self.model,
            prefix_ids=prefix_ids,
            max_tokens=max_tokens,
            request_id=request_id,
            runner_id=str(base_metadata["runner_id"]),
            metadata=base_metadata,
            confidence_threshold=float(confidence_threshold),
        )
        if graph_generation is not None:
            tokens, graph_metadata = graph_generation
            return DraftGeneration(tokens=tokens, metadata={**base_metadata, **graph_metadata})

        generated_tokens: list[int] = []
        token_forward_events: list[dict[str, Any]] = []
        confidences: list[float] = []
        working_prefix = list(prefix_ids)
        stop_reason = "max_tokens"
        for index in range(max_tokens):
            start_ns = perf_counter_ns()
            topk = self.model.next_token_topk(working_prefix, 1)
            end_ns = perf_counter_ns()
            if not topk:
                raise ValueError("CausalLMRunner.next_token_topk returned no candidates.")
            candidate = topk[0]
            confidence = math.exp(float(candidate.logprob))
            next_token = int(candidate.token_id)
            generated_tokens.append(next_token)
            confidences.append(confidence)
            token_forward_events.append(
                {
                    "index": index,
                    "prefix_len": len(working_prefix),
                    "token_id": next_token,
                    "draft_logprob": float(candidate.logprob),
                    "draft_confidence": confidence,
                    "confidence_threshold": float(confidence_threshold),
                    "start_ns": start_ns,
                    "end_ns": end_ns,
                    "duration_ms": (end_ns - start_ns) / 1_000_000,
                    "dynamic_stop_triggered": confidence < float(confidence_threshold),
                }
            )
            working_prefix.append(next_token)
            if confidence < float(confidence_threshold):
                stop_reason = "confidence_below_threshold"
                break

        base_metadata["draft_token_forward_events"] = token_forward_events
        base_metadata["draft_confidences"] = confidences
        base_metadata["dynamic_stop_reason"] = stop_reason
        return DraftGeneration(tokens=generated_tokens, metadata=base_metadata)


@dataclass
class TopKTreeDraftRunner:
    """基于 next-token top-k 的确定性 tree draft runner。

    这是 SpecEdge tree 方法的可测试 eager 路径：按深度扩展 frontier，
    同一 depth 的父节点通过模型层 `next_token_topk_batch` 批量取 top-k 子节点，
    按累计 logprob 保存在 CandidateTree 中。后续 graph/cached backend 可以覆盖
    这个模型边界，runner 语义不变。
    """

    model: CausalLMRunner
    runner_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def generate_tree(
        self,
        *,
        prefix_ids: list[int],
        max_depth: int,
        max_branches: int,
        max_nodes: int,
        request_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> TreeDraftGeneration:
        """从 prefix 之后扩展确定性 top-k 候选树。"""
        if not prefix_ids:
            raise ValueError("TopKTreeDraftRunner.generate_tree requires a non-empty prefix.")

        base_metadata = {**dict(self.metadata), **dict(metadata or {})}
        runner_id = str(base_metadata.get("runner_id") or self.runner_id or self.model.runner_id)
        base_metadata.update(
            {
                "request_id": request_id,
                "runner_id": runner_id,
                "device": getattr(self.model, "device", None),
                "backend_capabilities": self.model.backend_capabilities().to_dict(),
                "prefix_ids": list(prefix_ids),
                "max_depth": int(max_depth),
                "max_branches": int(max_branches),
                "max_nodes": int(max_nodes),
            }
        )

        if max_depth <= 0 or max_branches <= 0 or max_nodes <= 0:
            tree = CandidateTree(root_prefix_len=len(prefix_ids), nodes=[])
            return TreeDraftGeneration(tree=tree, metadata=base_metadata)

        graph_tree_generator = getattr(self.model, "generate_tree_topk_graph", None)
        if callable(graph_tree_generator) and not bool(base_metadata.get("disable_graph_tree_draft", False)):
            graph_result = graph_tree_generator(
                prefix_ids=list(prefix_ids),
                max_depth=int(max_depth),
                max_branches=int(max_branches),
                max_nodes=int(max_nodes),
                request_id=request_id,
                runner_id=str(runner_id),
                metadata=dict(base_metadata),
            )
            tree = graph_result["tree"]
            tree.validate()
            graph_metadata = {**base_metadata, **dict(graph_result.get("metadata") or {})}
            graph_metadata["tree_snapshot"] = tree.to_dict()
            return TreeDraftGeneration(
                tree=tree,
                metadata=graph_metadata,
            )

        nodes: list[CandidateNode] = []
        detail_events: list[dict[str, Any]] = []
        next_node_id = 0
        # frontier entries: parent node id, path tokens from root, cumulative logprob.
        frontier: list[tuple[int | None, list[int], float]] = [(None, [], 0.0)]

        for depth in range(1, max_depth + 1):
            next_frontier: list[tuple[int | None, list[int], float]] = []
            local_prefixes = [[*prefix_ids, *path_tokens] for _parent_id, path_tokens, _score in frontier]
            start_ns = perf_counter_ns()
            topk_batch = self.model.next_token_topk_batch(local_prefixes, max_branches)
            end_ns = perf_counter_ns()
            shared_batch_event_id = f"draft_topk_batch:{start_ns}:{depth}:{len(local_prefixes)}"
            if len(topk_batch) != len(frontier):
                raise ValueError("CausalLMRunner.next_token_topk_batch returned a different batch size.")
            duration_ms = (end_ns - start_ns) / 1_000_000
            attributed_duration_ms = duration_ms / max(1, len(frontier))
            for batch_index, ((parent_id, path_tokens, cumulative_logprob), local_prefix, topk_tokens) in enumerate(
                zip(frontier, local_prefixes, topk_batch)
            ):
                if len(nodes) >= max_nodes:
                    break
                detail_events.append(
                    {
                        "phase": "draft.topk",
                        "start_ns": start_ns,
                        "end_ns": end_ns,
                        "duration_ms": attributed_duration_ms,
                        "shared_duration_ms": duration_ms,
                        "batch_size": len(frontier),
                        "batch_index": batch_index,
                        "shared_batch_event_id": shared_batch_event_id,
                        "topk_batch_kind": "batched_topk"
                        if self.model.backend_capabilities().supports_batched_topk
                        else "fallback_or_cached_topk",
                        "depth": depth,
                        "parent_node_id": parent_id,
                        "prefix_len": len(local_prefix),
                        "topk": [
                            {
                                "token_id": candidate.token_id,
                                "rank": candidate.rank,
                                "logprob": candidate.logprob,
                            }
                            for candidate in topk_tokens
                        ],
                    }
                )
                for candidate in topk_tokens:
                    if len(nodes) >= max_nodes:
                        break
                    node_logprob = cumulative_logprob + float(candidate.logprob)
                    node = CandidateNode(
                        node_id=next_node_id,
                        parent_id=parent_id,
                        token_id=int(candidate.token_id),
                        depth=depth,
                        draft_logprob=node_logprob,
                        draft_worker_id=str(runner_id),
                    )
                    nodes.append(node)
                    next_frontier.append((node.node_id, [*path_tokens, node.token_id], node_logprob))
                    next_node_id += 1
            frontier = next_frontier
            if not frontier or len(nodes) >= max_nodes:
                break

        tree = CandidateTree(root_prefix_len=len(prefix_ids), nodes=nodes)
        tree.validate()
        base_metadata["draft_token_forward_events"] = detail_events
        base_metadata["tree_snapshot"] = tree.to_dict()
        return TreeDraftGeneration(tree=tree, metadata=base_metadata)

    def generate_tree_batch(self, requests: list[dict[str, Any]]) -> list[TreeDraftGeneration]:
        """Generate a batch of top-k trees, using a graph batch backend when available."""
        if not requests:
            return []

        graph_batch_generator = getattr(self.model, "generate_tree_topk_batch_graph", None)
        if callable(graph_batch_generator) and not any(
            bool(dict(request.get("metadata") or {}).get("disable_graph_tree_draft", False))
            for request in requests
        ):
            graph_requests: list[dict[str, Any]] = []
            for index, request in enumerate(requests):
                prefix_ids = [int(token_id) for token_id in request["prefix_ids"]]
                if not prefix_ids:
                    raise ValueError("TopKTreeDraftRunner.generate_tree_batch requires non-empty prefixes.")
                runner_id = str(request.get("runner_id") or self.runner_id or self.model.runner_id)
                metadata = {**dict(self.metadata), **dict(request.get("metadata") or {})}
                metadata.update(
                    {
                        "request_id": request.get("request_id"),
                        "runner_id": runner_id,
                        "device": getattr(self.model, "device", None),
                        "backend_capabilities": self.model.backend_capabilities().to_dict(),
                        "prefix_ids": list(prefix_ids),
                        "max_depth": int(request.get("max_depth", 0)),
                        "max_branches": int(request.get("max_branches", 0)),
                        "max_nodes": int(request.get("max_nodes", 0)),
                        "batch_index": index,
                        "batch_size": len(requests),
                    }
                )
                if request.get("draft_batch_index") is not None:
                    metadata["official_draft_batch_index"] = int(request["draft_batch_index"])
                graph_requests.append(
                    {
                        "prefix_ids": prefix_ids,
                        "max_depth": int(request.get("max_depth", 0)),
                        "max_branches": int(request.get("max_branches", 0)),
                        "max_nodes": int(request.get("max_nodes", 0)),
                        "draft_batch_index": request.get("draft_batch_index"),
                        "request_id": request.get("request_id"),
                        "runner_id": runner_id,
                        "metadata": metadata,
                    }
                )
            graph_results = graph_batch_generator(graph_requests)
            if len(graph_results) != len(graph_requests):
                raise ValueError("CausalLMRunner.generate_tree_topk_batch_graph returned a different batch size.")
            generations: list[TreeDraftGeneration] = []
            for graph_request, graph_result in zip(graph_requests, graph_results):
                tree = graph_result["tree"]
                tree.validate()
                graph_metadata = {**dict(graph_request["metadata"]), **dict(graph_result.get("metadata") or {})}
                graph_metadata["tree_snapshot"] = tree.to_dict()
                generations.append(TreeDraftGeneration(tree=tree, metadata=graph_metadata))
            return generations

        return [
            self.generate_tree(
                prefix_ids=[int(token_id) for token_id in request["prefix_ids"]],
                max_depth=int(request.get("max_depth", 0)),
                max_branches=int(request.get("max_branches", 0)),
                max_nodes=int(request.get("max_nodes", 0)),
                request_id=request.get("request_id"),
                metadata=dict(request.get("metadata") or {}),
            )
            for request in requests
        ]

    def grow_official_tree_batch(self, requests: list[dict[str, Any]]) -> list[TreeDraftGeneration]:
        """Grow existing official SpecEdge state trees through a model backend."""
        if not requests:
            return []

        graph_grower = getattr(self.model, "grow_official_tree_batch_graph", None)
        if callable(graph_grower) and not any(
            bool(dict(request.get("metadata") or {}).get("disable_graph_tree_draft", False))
            for request in requests
        ):
            graph_requests: list[dict[str, Any]] = []
            for index, request in enumerate(requests):
                prefix_ids = [int(token_id) for token_id in request["prefix_ids"]]
                if not prefix_ids:
                    raise ValueError("TopKTreeDraftRunner.grow_official_tree_batch requires non-empty prefixes.")
                runner_id = str(request.get("runner_id") or self.runner_id or self.model.runner_id)
                metadata = {**dict(self.metadata), **dict(request.get("metadata") or {})}
                metadata.update(
                    {
                        "request_id": request.get("request_id"),
                        "runner_id": runner_id,
                        "device": getattr(self.model, "device", None),
                        "backend_capabilities": self.model.backend_capabilities().to_dict(),
                        "prefix_ids": list(prefix_ids),
                        "max_depth": int(request.get("max_depth", 0)),
                        "max_branches": int(request.get("max_branches", 0)),
                        "max_nodes": int(request.get("max_nodes", 0)),
                        "batch_index": index,
                        "batch_size": len(requests),
                        "official_state_grow": True,
                    }
                )
                graph_requests.append(
                    {
                        "prefix_ids": prefix_ids,
                        "tree": request.get("tree"),
                        "tree_node_statuses": dict(request.get("tree_node_statuses") or {}),
                        "needs_prefix_tail_forward": bool(request.get("needs_prefix_tail_forward", False)),
                        "draft_batch_index": request.get("draft_batch_index"),
                        "max_depth": int(request.get("max_depth", 0)),
                        "max_branches": int(request.get("max_branches", 0)),
                        "max_nodes": int(request.get("max_nodes", 0)),
                        "request_id": request.get("request_id"),
                        "runner_id": runner_id,
                        "metadata": metadata,
                    }
                )
            graph_results = graph_grower(graph_requests)
            if len(graph_results) != len(graph_requests):
                raise ValueError("CausalLMRunner.grow_official_tree_batch_graph returned a different batch size.")
            generations: list[TreeDraftGeneration] = []
            for graph_request, graph_result in zip(graph_requests, graph_results):
                tree = graph_result["tree"]
                tree.validate()
                graph_metadata = {**dict(graph_request["metadata"]), **dict(graph_result.get("metadata") or {})}
                graph_metadata["tree_snapshot"] = tree.to_dict()
                generations.append(TreeDraftGeneration(tree=tree, metadata=graph_metadata))
            return generations

        return self.generate_tree_batch(
            [
                {
                    "prefix_ids": [int(token_id) for token_id in request["prefix_ids"]],
                    "max_depth": int(request.get("max_depth", 0)),
                    "max_branches": int(request.get("max_branches", 0)),
                    "max_nodes": int(request.get("max_nodes", 0)),
                    "request_id": request.get("request_id"),
                    "runner_id": request.get("runner_id"),
                    "metadata": {
                        **dict(request.get("metadata") or {}),
                        "official_state_grow_fallback": True,
                    },
                }
                for request in requests
            ]
        )

    def generate_official_proactive(self, request: dict[str, Any]) -> dict[str, Any] | None:
        """Generate official SpecEdge proactive POST_* nodes via a model backend."""
        metadata = dict(request.get("metadata") or {})
        graph_generator = getattr(self.model, "generate_official_proactive_graph", None)
        if callable(graph_generator) and not bool(metadata.get("disable_graph_tree_draft", False)):
            runner_id = str(request.get("runner_id") or self.runner_id or self.model.runner_id)
            enriched = {
                **dict(request),
                "runner_id": runner_id,
                "metadata": {
                    **dict(self.metadata),
                    **metadata,
                    "request_id": request.get("request_id"),
                    "runner_id": runner_id,
                    "device": getattr(self.model, "device", None),
                    "backend_capabilities": self.model.backend_capabilities().to_dict(),
                    "official_proactive_graph_requested": True,
                },
            }
            return graph_generator(enriched)
        return None
