from __future__ import annotations

"""Qwen3 explicit-KV CUDA graph backend selection boundary.

The real SpecEdge graph backend needs custom Qwen3 attention, KV cache indexing,
and CUDA graph capture. This module provides the platform-facing loader and an
honest fallback path: experiments can request `qwen3_graph` by default, while
artifacts explicitly say whether graph execution was actually enabled.
"""

from array import array
from dataclasses import dataclass, field, replace
import math
import os
import random
import threading
from time import perf_counter_ns
from typing import Any

from specplatform.core import CandidateNode, CandidateTree
from specplatform.model.base import (
    CausalLMRunner,
    LinearForwardInput,
    LinearForwardOutput,
    ModelBackendCapabilities,
    ModelForwardInput,
    ModelForwardOutput,
    TopKToken,
    TreeForwardChoice,
    TreeForwardInput,
    TreeForwardNode,
    TreeForwardOutput,
)
from specplatform.model.qwen3_graph_backend.cache import KVCache
from specplatform.model.qwen3_graph_backend.graph import BatchGraphEngine, GraphEngine
from specplatform.model.qwen3_graph_backend.qwen3 import Qwen3ForCausalLM
from specplatform.model.transformers import CachedTransformersCausalLMRunner, TransformersCausalLMRunner


class Qwen3GraphBackendUnavailable(RuntimeError):
    """Raised when qwen3_graph is requested without allowed fallback."""


@dataclass
class Qwen3GraphCausalLMRunner(CausalLMRunner):
    """Official SpecEdge-style Qwen3 runner with explicit KV cache and CUDA graphs.

    Linear verification uses a single-request graph engine. SpecEdge tree
    verification uses a separate batched graph engine so the target server can
    verify many request trees with official-style explicit KV indices.
    """

    runner_id: str
    tokenizer: Any
    model: Any
    engine: GraphEngine
    max_len: int
    max_graph_tokens: int
    device: str
    batch_engine: BatchGraphEngine | None = None
    max_graph_batch_size: int = 1
    backend_name: str = "qwen3_graph"
    backend_fallback: bool = False
    fallback_reason: str | None = None
    _official_draft_batch_indices: dict[str, int] = None  # type: ignore[assignment]
    _greedy_draft_cache: dict[str, Any] | None = field(default=None, init=False, repr=False)
    _target_linear_session_cache: dict[str, Any] | None = field(default=None, init=False, repr=False)
    _target_linear_batch_session_cache: dict[str, Any] | None = field(default=None, init=False, repr=False)
    _target_session_cache: dict[str, Any] | None = field(default=None, init=False, repr=False)
    _target_tree_forward_cache: dict[str, Any] | None = field(default=None, init=False, repr=False)
    _single_decode_scratch: dict[str, Any] | None = field(default=None, init=False, repr=False)
    _graph_lock: Any = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        if self._official_draft_batch_indices is None:
            self._official_draft_batch_indices = {}
        if self._graph_lock is None:
            self._graph_lock = getattr(self.engine, "_lock", None) or threading.RLock()

    @classmethod
    def from_pretrained(
        cls,
        model_path: str,
        *,
        runner_id: str,
        device: str | None = "cuda",
        torch_dtype: str | None = "auto",
        device_map: str | None = None,
        trust_remote_code: bool = True,
        max_graph_len: int | None = None,
        max_graph_tokens: int | None = None,
        max_graph_batch_size: int | None = None,
    ) -> "Qwen3GraphCausalLMRunner":
        """Load the custom Qwen3 graph model and capture fixed-shape graphs."""
        import torch
        from transformers import AutoTokenizer

        if device is None:
            device = "cuda"
        if not torch.cuda.is_available():
            raise Qwen3GraphBackendUnavailable("CUDA is not available for qwen3_graph backend")
        if "qwen3" not in str(model_path).lower():
            raise Qwen3GraphBackendUnavailable("qwen3_graph backend only supports Qwen3 model paths")

        dtype = _resolve_torch_dtype(torch, torch_dtype)
        tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=trust_remote_code)
        model_kwargs: dict[str, Any] = {}
        if dtype is not None:
            model_kwargs["torch_dtype"] = dtype
        if device_map is not None:
            model_kwargs["device_map"] = device_map
        model = Qwen3ForCausalLM.from_pretrained(model_path, **model_kwargs)
        if device_map is None:
            model = model.to(device)
        model.eval()

        model_max_len = int(
            getattr(model.config, "max_position_embeddings", None)
            or getattr(model.config, "seq_length", None)
            or 32768
        )
        configured_max_len = max_graph_len or os.environ.get("SPECPLATFORM_QWEN3_GRAPH_MAX_LEN")
        max_len = min(model_max_len, int(configured_max_len)) if configured_max_len else model_max_len
        if max_len <= 0:
            raise Qwen3GraphBackendUnavailable("SPECPLATFORM_QWEN3_GRAPH_MAX_LEN must be positive")
        graph_tokens = int(max_graph_tokens or os.environ.get("SPECPLATFORM_QWEN3_GRAPH_MAX_TOKENS", "32"))
        if graph_tokens <= 0:
            raise Qwen3GraphBackendUnavailable("SPECPLATFORM_QWEN3_GRAPH_MAX_TOKENS must be positive")
        graph_batch_size = int(
            max_graph_batch_size or os.environ.get("SPECPLATFORM_QWEN3_GRAPH_MAX_BATCH_SIZE", "8")
        )
        if graph_batch_size <= 0:
            raise Qwen3GraphBackendUnavailable("SPECPLATFORM_QWEN3_GRAPH_MAX_BATCH_SIZE must be positive")
        input_device = str(next(model.parameters()).device)
        engine = GraphEngine(model=model, max_len=max_len, max_n_beams=graph_tokens)
        batch_engine = BatchGraphEngine(
            model=model,
            max_len=max_len,
            max_batch_size=graph_batch_size,
            max_n_beams=graph_tokens,
            use_cuda_graph=_env_flag("SPECPLATFORM_QWEN3_GRAPH_BATCH_CUDA_GRAPH", True),
        )
        return cls(
            runner_id=runner_id,
            tokenizer=tokenizer,
            model=model,
            engine=engine,
            batch_engine=batch_engine,
            max_len=max_len,
            max_graph_tokens=graph_tokens,
            max_graph_batch_size=graph_batch_size,
            device=input_device,
        )

    def encode(self, text: str) -> list[int]:
        return list(self.tokenizer.encode(text, add_special_tokens=False))

    def decode(self, token_ids: list[int]) -> str:
        return str(self.tokenizer.decode(token_ids, skip_special_tokens=False))

    def forward(self, request: ModelForwardInput) -> ModelForwardOutput:
        """Use the graph path for a plain full-sequence forward."""
        if not request.input_ids:
            raise ValueError("Qwen3GraphCausalLMRunner.forward requires input_ids.")
        metadata = dict(request.metadata or {})
        if metadata.get("prefix_ids") is not None:
            prefix_ids = [int(token_id) for token_id in list(metadata["prefix_ids"])]
            draft_tokens = [int(token_id) for token_id in list(metadata.get("draft_tokens") or [])]
            logits = self._verify_path_logits(prefix_ids=prefix_ids, draft_tokens=draft_tokens)
            return ModelForwardOutput(
                logits=logits[0].detach().float().cpu().tolist(),
                metadata={
                    "runner_id": self.runner_id,
                    "forward_logits_layout": "path_from_prefix",
                    "logit_position_offset": max(0, len(prefix_ids) - 1),
                    "draft_token_count": len(draft_tokens),
                },
            )
        logits = self._verify_path_logits(prefix_ids=[int(request.input_ids[0])], draft_tokens=list(request.input_ids[1:]))
        return ModelForwardOutput(
            logits=logits[0].detach().float().cpu().tolist(),
            metadata={
                "runner_id": self.runner_id,
                "forward_logits_layout": "full_sequence_from_graph_path",
                "logit_position_offset": 0,
            },
        )

    def next_token_logits(self, prefix_ids: list[int]) -> list[float]:
        if not prefix_ids:
            raise ValueError("Qwen3GraphCausalLMRunner.next_token_logits requires a non-empty prefix.")
        logits = self._verify_path_logits(prefix_ids=[int(token_id) for token_id in prefix_ids], draft_tokens=[])
        return logits[0, -1].detach().float().cpu().tolist()

    def next_token_topk(self, prefix_ids: list[int], k: int) -> list[TopKToken]:
        import torch

        if k <= 0:
            return []
        logits = self._verify_path_logits(prefix_ids=[int(token_id) for token_id in prefix_ids], draft_tokens=[])[0, -1]
        k = min(int(k), int(logits.numel()))
        values, indices = torch.topk(torch.log_softmax(logits.detach().float(), dim=-1), k=k, largest=True, sorted=True)
        return [
            TopKToken(token_id=int(token_id), logprob=float(logprob), rank=rank)
            for rank, (token_id, logprob) in enumerate(zip(indices.cpu().tolist(), values.cpu().tolist()))
        ]

    def sampling_target_session_logits(
        self,
        *,
        prefix_ids: list[int],
        draft_tokens: list[int],
        allow_bonus: bool,
        request_id: str | None = None,
        proposal_id: str | None = None,
        decoding: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        """Return target logits for classic sampling using a reusable KV session."""
        del decoding
        import torch

        metadata = dict(metadata or {})
        backend_mode = str(
            metadata.get("sampling_target_verify_backend")
            or metadata.get("linear_verify_backend")
            or metadata.get("target_linear_verify_backend")
            or "auto"
        ).strip().lower()
        if backend_mode in {"sequential", "next_token", "full", "full_prefill", "parallel_full_forward"}:
            return None
        if not prefix_ids:
            raise ValueError("qwen3_graph sampling target session requires a non-empty prefix.")
        draft_tokens = [int(token_id) for token_id in draft_tokens]
        if len(draft_tokens) > int(self.max_graph_tokens):
            raise Qwen3GraphBackendUnavailable(
                f"qwen3_graph sampling verify token count {len(draft_tokens)} exceeds captured max {self.max_graph_tokens}"
            )
        if len(prefix_ids) + len(draft_tokens) + (1 if allow_bonus else 0) > int(self.max_len):
            raise Qwen3GraphBackendUnavailable("qwen3_graph sampling target session length exceeds cache max")

        with self._graph_lock:
            self._clear_greedy_draft_cache()
            cache_key = _linear_target_session_cache_key(
                request_id=request_id or metadata.get("request_id"),
                metadata=metadata,
            )
            prefix_ids = [int(token_id) for token_id in prefix_ids]
            prefix_tuple = tuple(prefix_ids)
            cached = self._target_linear_session_cache
            cache_reused = (
                cached is not None
                and str(cached.get("cache_key")) == cache_key
                and tuple(int(token_id) for token_id in cached.get("tokens") or ()) == prefix_tuple
                and cached.get("next_logits") is not None
            )
            forward_events: list[dict[str, Any]] = []
            if cache_reused:
                next_logits = cached["next_logits"].detach().clone()
                prefill_forwarded_token_count = 0
                cache_reset_reason = None
            else:
                cache_reset_reason = "empty_cache"
                if cached is not None and str(cached.get("cache_key")) != cache_key:
                    cache_reset_reason = "cache_key_mismatch"
                elif cached is not None:
                    cache_reset_reason = "prefix_tokens_not_exact"
                self._clear_target_linear_session_cache()
                self.engine.reset()
                input_ids = torch.tensor([prefix_ids], dtype=torch.long, device=self.device)
                position_ids = torch.arange(len(prefix_ids), dtype=torch.long, device=self.device).unsqueeze(0)
                cache_seq_indices = torch.arange(len(prefix_ids), dtype=torch.long, device=self.device)
                attention_mask = _causal_allow_mask(
                    torch,
                    query_seq_indices=cache_seq_indices,
                    max_len=self.max_len,
                    dtype=self.model.dtype,
                    device=self.device,
                )
                prefill_start_ns = perf_counter_ns()
                prefix_logits = self.engine.prefill(
                    input_ids=input_ids,
                    position_ids=position_ids,
                    batch_idx=0,
                    cache_seq_indices=cache_seq_indices,
                    attention_mask=attention_mask,
                )
                prefill_end_ns = perf_counter_ns()
                next_logits = prefix_logits[0, -1].detach().clone()
                prefill_forwarded_token_count = len(prefix_ids)
                forward_events.append(
                    {
                        "kind": "sampling_target_session_prefill",
                        "greedy_forward_kind": "qwen3_graph_sampling_target_session_prefill",
                        "target_session_cache_key": cache_key,
                        "prefix_len": len(prefix_ids),
                        "token_id": int(prefix_ids[-1]),
                        "start_ns": prefill_start_ns,
                        "end_ns": prefill_end_ns,
                        "duration_ms": _duration_ms(prefill_start_ns, prefill_end_ns),
                        "sampling_target_session_verify": True,
                        "explicit_kv_cache": True,
                        "cuda_graph": False,
                    }
                )

            speculative_tokens = list(prefix_ids)
            step_logits: list[list[float]] = []
            for index, draft_token in enumerate(draft_tokens):
                step_logits.append(next_logits.detach().float().cpu().tolist())
                next_logits, event = self._forward_greedy_cache_token(
                    torch,
                    token_id=int(draft_token),
                    seq_index=len(speculative_tokens),
                    event_index=len(forward_events),
                    prefix_len=len(speculative_tokens),
                )
                event.update(
                    {
                        "kind": "sampling_target_session_draft_decode",
                        "greedy_forward_kind": "qwen3_graph_sampling_target_session_draft_decode",
                        "target_session_cache_key": cache_key,
                        "sampling_target_session_verify": True,
                        "graph_greedy_draft": False,
                    }
                )
                forward_events.append(event)
                speculative_tokens.append(int(draft_token))
            bonus_logits = next_logits.detach().float().cpu().tolist() if allow_bonus else None
            self._target_linear_session_cache = {
                "cache_key": cache_key,
                "tokens": tuple(speculative_tokens),
                "next_logits": next_logits.detach().clone(),
                "request_id": request_id or metadata.get("request_id"),
            }

            def commit(
                *,
                accepted_tokens: list[int],
                correction_token: int | None,
                bonus_token: int | None,
                stop_reason: str,
            ) -> dict[str, Any]:
                target_tokens = [
                    *prefix_ids,
                    *[int(token_id) for token_id in accepted_tokens],
                ]
                if correction_token is not None:
                    target_tokens.append(int(correction_token))
                if bonus_token is not None:
                    target_tokens.append(int(bonus_token))
                return self._commit_sampling_target_session_tokens(
                    torch,
                    cache_key=cache_key,
                    request_id=request_id or metadata.get("request_id"),
                    proposal_id=proposal_id,
                    target_tokens=target_tokens,
                    stop_reason=stop_reason,
                )

            return {
                "step_logits": step_logits,
                "bonus_logits": bonus_logits,
                "commit": commit,
                "metadata": {
                    "sampling_target_verify_backend": "target_session_qwen3_graph",
                    "sampling_target_session_verify": True,
                    "sampling_parallel_target_forward": False,
                    "target_session_cache_key": cache_key,
                    "target_session_cache_reused": cache_reused,
                    "target_session_cache_token_count": len(speculative_tokens),
                    "target_session_cache_reset_reason": cache_reset_reason,
                    "graph_prefill_token_count": len(prefix_ids),
                    "graph_prefill_forwarded_token_count": prefill_forwarded_token_count,
                    "graph_verify_token_count": len(draft_tokens),
                    "graph_output_token_count": len(step_logits) + (1 if bonus_logits is not None else 0),
                    "target_forward_call_count": len(forward_events),
                    "target_forward_events": forward_events,
                    "linear_session_verify": True,
                    "sampling_target_session_speculative_token_count": len(speculative_tokens),
                    "explicit_kv_cache": True,
                    "cuda_graph": True,
                    "max_graph_tokens": self.max_graph_tokens,
                },
            }

    def sampling_target_session_logits_batch(
        self,
        requests: list[dict[str, Any]],
        *,
        batch_id: str | None = None,
        return_tensor_logits: bool = False,
    ) -> list[dict[str, Any]] | None:
        """Return target logits for multiple classic-sampling requests in one batch path."""
        import torch

        if not requests:
            return []
        if self.batch_engine is None:
            return None
        if len(requests) > int(self.max_graph_batch_size):
            raise Qwen3GraphBackendUnavailable(
                f"qwen3_graph sampling batch size {len(requests)} exceeds captured batch size {self.max_graph_batch_size}"
            )
        for raw_request in requests:
            metadata = dict(raw_request.get("metadata") or {})
            backend_mode = str(
                metadata.get("sampling_target_verify_backend")
                or metadata.get("linear_verify_backend")
                or metadata.get("target_linear_verify_backend")
                or "auto"
            ).strip().lower()
            if backend_mode in {"sequential", "next_token", "full", "full_prefill", "parallel_full_forward"}:
                return None

        seen_cache_keys: set[str] = set()
        for raw_request in requests:
            prefix_ids = [int(token_id) for token_id in list(raw_request.get("prefix_ids") or [])]
            draft_tokens = [int(token_id) for token_id in list(raw_request.get("draft_tokens") or [])]
            metadata = dict(raw_request.get("metadata") or {})
            if not prefix_ids:
                raise ValueError("qwen3_graph sampling batch session requires non-empty prefixes.")
            if len(draft_tokens) > int(self.max_graph_tokens):
                raise Qwen3GraphBackendUnavailable(
                    f"qwen3_graph sampling verify token count {len(draft_tokens)} exceeds captured max {self.max_graph_tokens}"
                )
            if len(prefix_ids) + len(draft_tokens) + (1 if bool(raw_request.get("allow_bonus", True)) else 0) > int(
                self.max_len
            ):
                raise Qwen3GraphBackendUnavailable("qwen3_graph sampling batch session length exceeds cache max")
            cache_key = _linear_target_session_cache_key(
                request_id=raw_request.get("request_id") or metadata.get("request_id"),
                metadata=metadata,
            )
            if cache_key in seen_cache_keys:
                raise Qwen3GraphBackendUnavailable(
                    "qwen3_graph sampling batch session requires at most one proposal per target session"
                )
            seen_cache_keys.add(cache_key)

        max_group_size, max_group_size_source = _linear_batch_session_max_group_size(
            [
                LinearForwardInput(
                    prefix_ids=[int(token_id) for token_id in list(raw_request.get("prefix_ids") or [])],
                    draft_tokens=[int(token_id) for token_id in list(raw_request.get("draft_tokens") or [])],
                    allow_bonus=bool(raw_request.get("allow_bonus", True)),
                    metadata=dict(raw_request.get("metadata") or {}),
                )
                for raw_request in requests
            ]
        )

        with self._graph_lock:
            self._clear_greedy_draft_cache()
            cache = self._target_linear_batch_session_cache
            if cache is None:
                cache = {"sessions": {}, "row_keys": {}, "next_use": 0}
                self._target_linear_batch_session_cache = cache
            sessions: dict[str, dict[str, Any]] = cache.setdefault("sessions", {})
            row_keys: dict[int, str] = cache.setdefault("row_keys", {})
            active_keys = set(seen_cache_keys)
            dtype = self.model.dtype
            device = self.device
            pad_token_id = _pad_token_id(self.tokenizer, self.model)
            shared_forward_id = f"sampling_target_batch_session_qwen3_graph:{perf_counter_ns()}:{len(requests)}"
            states: list[dict[str, Any]] = []
            decode_group_sizes: list[int] = []
            decode_group_seq_indices: list[int] = []
            decode_group_durations_ms: list[float] = []

            for index, raw_request in enumerate(requests):
                prefix_ids = [int(token_id) for token_id in list(raw_request.get("prefix_ids") or [])]
                draft_tokens = [int(token_id) for token_id in list(raw_request.get("draft_tokens") or [])]
                metadata = dict(raw_request.get("metadata") or {})
                request_id = raw_request.get("request_id") or metadata.get("request_id")
                cache_key = _linear_target_session_cache_key(
                    request_id=request_id,
                    metadata=metadata,
                )
                prefix_tuple = tuple(prefix_ids)
                cached = sessions.get(cache_key)
                cache_reused = (
                    cached is not None
                    and tuple(int(token_id) for token_id in cached.get("tokens") or ()) == prefix_tuple
                    and cached.get("next_logits") is not None
                    and cached.get("row_index") is not None
                )
                forward_events: list[dict[str, Any]] = []
                if cache_reused:
                    row_index = int(cached["row_index"])
                    next_logits = cached["next_logits"].detach().clone()
                    prefill_forwarded_token_count = 0
                    cache_reset_reason = None
                else:
                    cache_reset_reason = "empty_cache"
                    if cached is not None:
                        cache_reset_reason = "prefix_tokens_not_exact"
                        row_index = int(cached["row_index"])
                    else:
                        row_index = self._allocate_target_linear_batch_row(
                            torch,
                            sessions=sessions,
                            row_keys=row_keys,
                            active_keys=active_keys,
                        )
                    self._clear_target_linear_batch_row(torch, row_index)
                    input_ids = torch.tensor([prefix_ids], dtype=torch.long, device=device)
                    position_ids = torch.arange(len(prefix_ids), dtype=torch.long, device=device).unsqueeze(0)
                    cache_seq_indices = torch.arange(len(prefix_ids), dtype=torch.long, device=device)
                    attention_mask = _causal_allow_mask(
                        torch,
                        query_seq_indices=cache_seq_indices,
                        max_len=self.max_len,
                        dtype=dtype,
                        device=device,
                    )
                    prefill_start_ns = perf_counter_ns()
                    prefix_logits = self.batch_engine.prefill(
                        input_ids=input_ids,
                        position_ids=position_ids,
                        batch_idx=row_index,
                        cache_seq_indices=cache_seq_indices,
                        attention_mask=attention_mask,
                    )
                    prefill_end_ns = perf_counter_ns()
                    next_logits = prefix_logits[0, -1].detach().clone()
                    prefill_forwarded_token_count = len(prefix_ids)
                    sessions[cache_key] = {
                        "cache_key": cache_key,
                        "row_index": row_index,
                        "tokens": prefix_tuple,
                        "next_logits": next_logits.detach().clone(),
                        "request_id": request_id,
                        "last_use": int(cache.get("next_use", 0)),
                    }
                    row_keys[int(row_index)] = cache_key
                    forward_events.append(
                        {
                            "kind": "sampling_target_batch_session_prefill",
                            "greedy_forward_kind": "qwen3_graph_sampling_target_batch_session_prefill",
                            "target_session_cache_key": cache_key,
                            "target_session_row_index": int(row_index),
                            "prefix_len": len(prefix_ids),
                            "token_id": int(prefix_ids[-1]),
                            "start_ns": prefill_start_ns,
                            "end_ns": prefill_end_ns,
                            "duration_ms": _duration_ms(prefill_start_ns, prefill_end_ns),
                            "sampling_target_session_verify": True,
                            "sampling_target_session_batch_verify": True,
                            "explicit_kv_cache": True,
                            "cuda_graph": False,
                        }
                    )
                states.append(
                    {
                        "request_index": index,
                        "request_id": request_id,
                        "proposal_id": raw_request.get("proposal_id") or metadata.get("proposal_id"),
                        "cache_key": cache_key,
                        "row_index": int(row_index),
                        "prefix_ids": prefix_ids,
                        "draft_tokens": draft_tokens,
                        "allow_bonus": bool(raw_request.get("allow_bonus", True)),
                        "speculative_tokens": list(prefix_ids),
                        "next_logits": next_logits.detach().clone(),
                        "step_logits": [],
                        "bonus_logits": None,
                        "cache_reused": bool(cache_reused),
                        "cache_reset_reason": cache_reset_reason,
                        "prefill_forwarded_token_count": prefill_forwarded_token_count,
                        "forward_events": forward_events,
                    }
                )

            def run_session_decode(feed_specs: list[dict[str, Any]]) -> None:
                if not feed_specs:
                    return
                grouped_specs: dict[int, list[dict[str, Any]]] = {}
                for spec in feed_specs:
                    grouped_specs.setdefault(int(spec["seq_index"]), []).append(spec)
                for seq_index in sorted(grouped_specs):
                    seq_specs = grouped_specs[seq_index]
                    if max_group_size <= 0:
                        run_session_decode_group(seq_specs)
                        continue
                    for chunk_start in range(0, len(seq_specs), max_group_size):
                        run_session_decode_group(seq_specs[chunk_start : chunk_start + max_group_size])

            def run_session_decode_group(feed_specs: list[dict[str, Any]]) -> None:
                forward_batch_size = len(feed_specs)
                input_ids = torch.full((forward_batch_size, 1), pad_token_id, dtype=torch.long, device=device)
                position_ids = torch.zeros((forward_batch_size, 1), dtype=torch.long, device=device)
                cache_seq_indices = torch.zeros((forward_batch_size, 1), dtype=torch.long, device=device)
                row_indices = torch.empty((forward_batch_size,), dtype=torch.long, device=device)
                attention_mask = torch.zeros((forward_batch_size, 1, 1, self.max_len), dtype=dtype, device=device)
                for local_index, spec in enumerate(feed_specs):
                    row_index = int(spec["row_index"])
                    seq_index = int(spec["seq_index"])
                    if seq_index >= int(self.max_len):
                        raise Qwen3GraphBackendUnavailable("qwen3_graph sampling batch session exceeded cache max")
                    row_indices[local_index] = row_index
                    input_ids[local_index, 0] = int(spec["token_id"])
                    position_ids[local_index, 0] = seq_index
                    cache_seq_indices[local_index, 0] = seq_index
                    attention_mask[local_index, 0, 0, : seq_index + 1] = 1
                start_ns = perf_counter_ns()
                logits = self.batch_engine.forward_rows(
                    input_ids=input_ids,
                    position_ids=position_ids,
                    row_indices=row_indices,
                    cache_seq_indices=cache_seq_indices,
                    attention_mask=attention_mask,
                )
                end_ns = perf_counter_ns()
                decode_group_sizes.append(int(forward_batch_size))
                decode_group_seq_indices.append(int(feed_specs[0]["seq_index"]))
                decode_group_durations_ms.append(_duration_ms(start_ns, end_ns))
                step_forward_id = f"{shared_forward_id}:{start_ns}:{len(feed_specs)}"
                for local_index, spec in enumerate(feed_specs):
                    state = states[int(spec["state_index"])]
                    row_index = int(spec["row_index"])
                    token_id = int(spec["token_id"])
                    state["next_logits"] = logits[local_index, 0].detach().clone()
                    state["speculative_tokens"].append(token_id)
                    cache["next_use"] = int(cache.get("next_use", 0)) + 1
                    sessions[state["cache_key"]] = {
                        "cache_key": state["cache_key"],
                        "row_index": row_index,
                        "tokens": tuple(int(token) for token in state["speculative_tokens"]),
                        "next_logits": state["next_logits"].detach().clone(),
                        "request_id": state["request_id"],
                        "last_use": int(cache["next_use"]),
                    }
                    row_keys[int(row_index)] = state["cache_key"]
                    state["forward_events"].append(
                        {
                            "kind": str(spec["kind"]),
                            "greedy_forward_kind": str(spec["greedy_forward_kind"]),
                            "target_session_cache_key": state["cache_key"],
                            "target_session_row_index": row_index,
                            "prefix_len": int(spec["seq_index"]),
                            "token_id": token_id,
                            "start_ns": start_ns,
                            "end_ns": end_ns,
                            "duration_ms": _duration_ms(start_ns, end_ns),
                            "shared_forward_id": step_forward_id,
                            "active_batch_size": len(feed_specs),
                            "graph_batch_size": forward_batch_size,
                            "compact_batch_index": local_index,
                            "length_group_seq_index": int(spec["seq_index"]),
                            "sampling_target_session_verify": True,
                            "sampling_target_session_batch_verify": True,
                            "sampling_target_session_batch_group_size": int(forward_batch_size),
                            "linear_batch_session_max_group_size": int(max_group_size),
                            "linear_batch_session_max_group_size_source": max_group_size_source,
                            "graph_greedy_draft": False,
                            "explicit_kv_cache": True,
                            "cuda_graph": False,
                        }
                    )

            max_draft_len = max(len(state["draft_tokens"]) for state in states)
            for step_index in range(max_draft_len):
                feed_specs: list[dict[str, Any]] = []
                for state_index, state in enumerate(states):
                    if step_index >= len(state["draft_tokens"]):
                        continue
                    step_logits = state["next_logits"].detach().float()
                    state["step_logits"].append(
                        step_logits.clone() if return_tensor_logits else step_logits.cpu().tolist()
                    )
                    draft_token = int(state["draft_tokens"][step_index])
                    feed_specs.append(
                        {
                            "state_index": state_index,
                            "row_index": state["row_index"],
                            "seq_index": len(state["speculative_tokens"]),
                            "token_id": draft_token,
                            "kind": "sampling_target_batch_session_draft_decode",
                            "greedy_forward_kind": "qwen3_graph_sampling_target_batch_session_draft_decode",
                        }
                    )
                run_session_decode(feed_specs)

            for state in states:
                if state["allow_bonus"]:
                    bonus_logits = state["next_logits"].detach().float()
                    state["bonus_logits"] = (
                        bonus_logits.clone() if return_tensor_logits else bonus_logits.cpu().tolist()
                    )

            results: list[dict[str, Any]] = []
            for state in states:
                effective_decode_group_max = max(decode_group_sizes) if decode_group_sizes else 0
                decode_group_count = len(decode_group_sizes)

                def commit(
                    *,
                    accepted_tokens: list[int],
                    correction_token: int | None,
                    bonus_token: int | None,
                    stop_reason: str,
                    _cache_key: str = state["cache_key"],
                    _row_index: int = int(state["row_index"]),
                    _request_id: Any = state["request_id"],
                    _proposal_id: Any = state["proposal_id"],
                    _prefix_ids: list[int] = list(state["prefix_ids"]),
                ) -> dict[str, Any]:
                    target_tokens = [
                        *_prefix_ids,
                        *[int(token_id) for token_id in accepted_tokens],
                    ]
                    if correction_token is not None:
                        target_tokens.append(int(correction_token))
                    if bonus_token is not None:
                        target_tokens.append(int(bonus_token))
                    return self._commit_sampling_target_batch_session_tokens(
                        torch,
                        cache_key=_cache_key,
                        row_index=_row_index,
                        request_id=_request_id,
                        proposal_id=_proposal_id,
                        target_tokens=target_tokens,
                        stop_reason=stop_reason,
                    )

                results.append(
                    {
                        "step_logits": list(state["step_logits"]),
                        "bonus_logits": state["bonus_logits"],
                        "commit": commit,
                        "metadata": {
                            "sampling_target_verify_backend": "target_session_batch_qwen3_graph",
                            "sampling_target_session_verify": True,
                            "sampling_target_session_batch_verify": True,
                            "batch_index": int(state["request_index"]),
                            "batch_size": len(requests),
                            "active_batch_size": len(requests),
                            "batch_id": batch_id,
                            "shared_forward_id": shared_forward_id,
                            "target_session_cache_key": state["cache_key"],
                            "target_session_cache_reused": bool(state["cache_reused"]),
                            "target_session_cache_row_index": int(state["row_index"]),
                            "target_session_cache_token_count": len(state["speculative_tokens"]),
                            "target_session_cache_reset_reason": state["cache_reset_reason"],
                            "graph_prefill_token_count": len(state["prefix_ids"]),
                            "graph_prefill_forwarded_token_count": int(state["prefill_forwarded_token_count"]),
                            "graph_verify_token_count": len(state["draft_tokens"]),
                            "graph_output_token_count": len(state["step_logits"])
                            + (1 if state["bonus_logits"] is not None else 0),
                            "target_forward_call_count": len(state["forward_events"]),
                            "target_forward_events": [dict(event) for event in state["forward_events"]],
                            "linear_batch_session_max_group_size": int(max_group_size),
                            "linear_batch_session_max_group_size_source": max_group_size_source,
                            "linear_batch_session_decode_group_count": int(decode_group_count),
                            "linear_batch_session_decode_group_sizes": list(decode_group_sizes),
                            "linear_batch_session_decode_group_seq_indices": list(decode_group_seq_indices),
                            "linear_batch_session_decode_group_durations_ms": list(decode_group_durations_ms),
                            "linear_batch_session_effective_decode_group_max_size": int(effective_decode_group_max),
                            "linear_batch_session_decode_group_split_count": int(
                                max(0, decode_group_count - len({int(value) for value in decode_group_seq_indices}))
                            ),
                            "explicit_kv_cache": True,
                            "cuda_graph": False,
                            "max_graph_tokens": self.max_graph_tokens,
                            "max_graph_batch_size": self.max_graph_batch_size,
                        },
                    }
                )
            return results

    def sampling_target_session_verify_batch(
        self,
        requests: list[dict[str, Any]],
        *,
        batch_id: str | None = None,
    ) -> list[dict[str, Any]] | None:
        """Verify classic sampling requests in the graph backend tensor path.

        This keeps the official speculative-sampling formula unchanged.  The
        optimization is only representation: target p stays as torch tensors,
        sparse q stays sparse, and only scalar decisions/tokens cross back to
        Python.
        """
        import torch

        from specplatform.verification.sampling import sampling_config_from_metadata, sampling_rng_for_key

        if not requests:
            return []
        prepared: list[dict[str, Any]] = []
        configs: list[Any] = []
        for raw_request in requests:
            metadata = dict(raw_request.get("metadata") or {})
            if not _qwen3_sampling_has_sparse_q(metadata):
                return None
            decoding = {**dict(metadata.get("decoding") or {}), **dict(raw_request.get("decoding") or {})}
            config = sampling_config_from_metadata({**metadata, "decoding": decoding})
            prepared.append({**dict(raw_request), "metadata": metadata, "decoding": config.to_dict()})
            configs.append(config)

        lazy_results = self._sampling_target_session_verify_batch_lazy(
            prepared,
            configs,
            batch_id=batch_id,
        )
        if lazy_results is not None:
            return lazy_results

        target_results = self.sampling_target_session_logits_batch(
            prepared,
            batch_id=batch_id,
            return_tensor_logits=True,
        )
        if target_results is None:
            return None
        if len(target_results) != len(prepared):
            raise ValueError("qwen3_graph tensor-native sampling verify returned a different batch size.")

        responses: list[dict[str, Any]] = []
        for raw_request, config, target_result in zip(prepared, configs, target_results):
            rng = sampling_rng_for_key(config, raw_request.get("request_id"), raw_request.get("proposal_id"))
            responses.append(
                _qwen3_sampling_verify_tensor_result(
                    torch,
                    raw_request=raw_request,
                    config=config,
                    target_result=target_result,
                    rng=rng,
                )
            )
        return responses

    def _sampling_target_session_verify_batch_lazy(
        self,
        requests: list[dict[str, Any]],
        configs: list[Any],
        *,
        batch_id: str | None = None,
    ) -> list[dict[str, Any]] | None:
        """Exact classic sampling verify that stops forwarding a request after rejection."""
        import torch

        from specplatform.verification.sampling import sampling_rng_for_key

        if not requests:
            return []
        if self.batch_engine is None:
            return None
        if len(requests) > int(self.max_graph_batch_size):
            raise Qwen3GraphBackendUnavailable(
                f"qwen3_graph sampling batch size {len(requests)} exceeds captured batch size {self.max_graph_batch_size}"
            )
        if len(requests) != len(configs):
            raise ValueError("sampling lazy verify requires one config per request.")

        linear_inputs: list[LinearForwardInput] = []
        seen_cache_keys: set[str] = set()
        for raw_request in requests:
            metadata = dict(raw_request.get("metadata") or {})
            backend_mode = str(
                metadata.get("sampling_target_verify_backend")
                or metadata.get("linear_verify_backend")
                or metadata.get("target_linear_verify_backend")
                or "auto"
            ).strip().lower()
            if backend_mode in {"sequential", "next_token", "full", "full_prefill", "parallel_full_forward"}:
                return None
            prefix_ids = [int(token_id) for token_id in list(raw_request.get("prefix_ids") or [])]
            draft_tokens = [int(token_id) for token_id in list(raw_request.get("draft_tokens") or [])]
            if not prefix_ids:
                raise ValueError("qwen3_graph sampling lazy batch session requires non-empty prefixes.")
            if len(draft_tokens) > int(self.max_graph_tokens):
                raise Qwen3GraphBackendUnavailable(
                    f"qwen3_graph sampling verify token count {len(draft_tokens)} exceeds captured max {self.max_graph_tokens}"
                )
            if len(prefix_ids) + len(draft_tokens) + (1 if bool(raw_request.get("allow_bonus", True)) else 0) > int(
                self.max_len
            ):
                raise Qwen3GraphBackendUnavailable("qwen3_graph sampling lazy batch session length exceeds cache max")
            cache_key = _linear_target_session_cache_key(
                request_id=raw_request.get("request_id") or metadata.get("request_id"),
                metadata=metadata,
            )
            if cache_key in seen_cache_keys:
                raise Qwen3GraphBackendUnavailable(
                    "qwen3_graph sampling lazy batch session requires at most one proposal per target session"
                )
            seen_cache_keys.add(cache_key)
            linear_inputs.append(
                LinearForwardInput(
                    prefix_ids=prefix_ids,
                    draft_tokens=draft_tokens,
                    allow_bonus=bool(raw_request.get("allow_bonus", True)),
                    metadata=metadata,
                )
            )

        max_group_size, max_group_size_source = _linear_batch_session_max_group_size(linear_inputs)
        start_ns = perf_counter_ns()
        with self._graph_lock:
            self._clear_greedy_draft_cache()
            cache = self._target_linear_batch_session_cache
            if cache is None:
                cache = {"sessions": {}, "row_keys": {}, "next_use": 0}
                self._target_linear_batch_session_cache = cache
            sessions: dict[str, dict[str, Any]] = cache.setdefault("sessions", {})
            row_keys: dict[int, str] = cache.setdefault("row_keys", {})
            active_keys = set(seen_cache_keys)
            dtype = self.model.dtype
            device = self.device
            pad_token_id = _pad_token_id(self.tokenizer, self.model)
            shared_forward_id = f"sampling_target_lazy_batch_session_qwen3_graph:{perf_counter_ns()}:{len(requests)}"
            states: list[dict[str, Any]] = []
            decode_group_sizes: list[int] = []
            decode_group_seq_indices: list[int] = []
            decode_group_durations_ms: list[float] = []

            for index, (raw_request, config) in enumerate(zip(requests, configs)):
                prefix_ids = [int(token_id) for token_id in list(raw_request.get("prefix_ids") or [])]
                draft_tokens = [int(token_id) for token_id in list(raw_request.get("draft_tokens") or [])]
                metadata = dict(raw_request.get("metadata") or {})
                request_id = raw_request.get("request_id") or metadata.get("request_id")
                proposal_id = raw_request.get("proposal_id") or metadata.get("proposal_id")
                cache_key = _linear_target_session_cache_key(request_id=request_id, metadata=metadata)
                prefix_tuple = tuple(prefix_ids)
                cached = sessions.get(cache_key)
                cache_reused = (
                    cached is not None
                    and tuple(int(token_id) for token_id in cached.get("tokens") or ()) == prefix_tuple
                    and cached.get("next_logits") is not None
                    and cached.get("row_index") is not None
                )
                forward_events: list[dict[str, Any]] = []
                if cache_reused:
                    row_index = int(cached["row_index"])
                    next_logits = cached["next_logits"].detach().clone()
                    prefill_forwarded_token_count = 0
                    cache_reset_reason = None
                else:
                    cache_reset_reason = "empty_cache"
                    if cached is not None:
                        cache_reset_reason = "prefix_tokens_not_exact"
                        row_index = int(cached["row_index"])
                    else:
                        row_index = self._allocate_target_linear_batch_row(
                            torch,
                            sessions=sessions,
                            row_keys=row_keys,
                            active_keys=active_keys,
                        )
                    self._clear_target_linear_batch_row(torch, row_index)
                    input_ids = torch.tensor([prefix_ids], dtype=torch.long, device=device)
                    position_ids = torch.arange(len(prefix_ids), dtype=torch.long, device=device).unsqueeze(0)
                    cache_seq_indices = torch.arange(len(prefix_ids), dtype=torch.long, device=device)
                    attention_mask = _causal_allow_mask(
                        torch,
                        query_seq_indices=cache_seq_indices,
                        max_len=self.max_len,
                        dtype=dtype,
                        device=device,
                    )
                    prefill_start_ns = perf_counter_ns()
                    prefix_logits = self.batch_engine.prefill(
                        input_ids=input_ids,
                        position_ids=position_ids,
                        batch_idx=row_index,
                        cache_seq_indices=cache_seq_indices,
                        attention_mask=attention_mask,
                    )
                    prefill_end_ns = perf_counter_ns()
                    next_logits = prefix_logits[0, -1].detach().clone()
                    prefill_forwarded_token_count = len(prefix_ids)
                    sessions[cache_key] = {
                        "cache_key": cache_key,
                        "row_index": row_index,
                        "tokens": prefix_tuple,
                        "next_logits": next_logits.detach().clone(),
                        "request_id": request_id,
                        "last_use": int(cache.get("next_use", 0)),
                    }
                    row_keys[int(row_index)] = cache_key
                    forward_events.append(
                        {
                            "kind": "sampling_target_lazy_batch_session_prefill",
                            "greedy_forward_kind": "qwen3_graph_sampling_target_lazy_batch_session_prefill",
                            "target_session_cache_key": cache_key,
                            "target_session_row_index": int(row_index),
                            "prefix_len": len(prefix_ids),
                            "token_id": int(prefix_ids[-1]),
                            "start_ns": prefill_start_ns,
                            "end_ns": prefill_end_ns,
                            "duration_ms": _duration_ms(prefill_start_ns, prefill_end_ns),
                            "sampling_target_session_verify": True,
                            "sampling_target_session_batch_verify": True,
                            "sampling_target_lazy_exact_verify": True,
                            "explicit_kv_cache": True,
                            "cuda_graph": False,
                        }
                    )

                q_step_tensors = _qwen3_sparse_q_step_tensor_cache(
                    torch,
                    metadata=metadata,
                    step_count=len(draft_tokens),
                    vocab_size=int(next_logits.numel()),
                    device=next_logits.device,
                )

                states.append(
                    {
                        "request_index": index,
                        "request_id": request_id,
                        "proposal_id": proposal_id,
                        "cache_key": cache_key,
                        "row_index": int(row_index),
                        "prefix_ids": prefix_ids,
                        "draft_tokens": draft_tokens,
                        "eos_token_ids": {int(token_id) for token_id in list(raw_request.get("eos_token_ids") or [])},
                        "allow_bonus": bool(raw_request.get("allow_bonus", True)),
                        "metadata": metadata,
                        "config": config,
                        "q_step_tensors_source": str(q_step_tensors.get("source") or "unknown"),
                        "q_step_tensors": q_step_tensors,
                        "speculative_tokens": list(prefix_ids),
                        "next_logits": next_logits.detach().clone(),
                        "accepted_tokens": [],
                        "verified_tokens": [],
                        "accepted_prefix_len": 0,
                        "trace": [],
                        "done": False,
                        "response": None,
                        "cache_reused": bool(cache_reused),
                        "cache_reset_reason": cache_reset_reason,
                        "prefill_forwarded_token_count": prefill_forwarded_token_count,
                        "forward_events": forward_events,
                    }
                )

            def run_session_decode(feed_specs: list[dict[str, Any]]) -> None:
                if not feed_specs:
                    return
                grouped_specs: dict[int, list[dict[str, Any]]] = {}
                for spec in feed_specs:
                    grouped_specs.setdefault(int(spec["seq_index"]), []).append(spec)
                for seq_index in sorted(grouped_specs):
                    seq_specs = grouped_specs[seq_index]
                    if max_group_size <= 0:
                        run_session_decode_group(seq_specs)
                        continue
                    for chunk_start in range(0, len(seq_specs), max_group_size):
                        run_session_decode_group(seq_specs[chunk_start : chunk_start + max_group_size])

            def run_session_decode_group(feed_specs: list[dict[str, Any]]) -> None:
                forward_batch_size = len(feed_specs)
                input_ids = torch.full((forward_batch_size, 1), pad_token_id, dtype=torch.long, device=device)
                position_ids = torch.zeros((forward_batch_size, 1), dtype=torch.long, device=device)
                cache_seq_indices = torch.zeros((forward_batch_size, 1), dtype=torch.long, device=device)
                row_indices = torch.empty((forward_batch_size,), dtype=torch.long, device=device)
                attention_mask = torch.zeros((forward_batch_size, 1, 1, self.max_len), dtype=dtype, device=device)
                for local_index, spec in enumerate(feed_specs):
                    row_index = int(spec["row_index"])
                    seq_index = int(spec["seq_index"])
                    if seq_index >= int(self.max_len):
                        raise Qwen3GraphBackendUnavailable("qwen3_graph sampling lazy batch session exceeded cache max")
                    row_indices[local_index] = row_index
                    input_ids[local_index, 0] = int(spec["token_id"])
                    position_ids[local_index, 0] = seq_index
                    cache_seq_indices[local_index, 0] = seq_index
                    attention_mask[local_index, 0, 0, : seq_index + 1] = 1
                decode_start_ns = perf_counter_ns()
                logits = self.batch_engine.forward_rows(
                    input_ids=input_ids,
                    position_ids=position_ids,
                    row_indices=row_indices,
                    cache_seq_indices=cache_seq_indices,
                    attention_mask=attention_mask,
                )
                decode_end_ns = perf_counter_ns()
                decode_group_sizes.append(int(forward_batch_size))
                decode_group_seq_indices.append(int(feed_specs[0]["seq_index"]))
                decode_group_durations_ms.append(_duration_ms(decode_start_ns, decode_end_ns))
                step_forward_id = f"{shared_forward_id}:{decode_start_ns}:{len(feed_specs)}"
                for local_index, spec in enumerate(feed_specs):
                    state = states[int(spec["state_index"])]
                    row_index = int(spec["row_index"])
                    token_id = int(spec["token_id"])
                    state["next_logits"] = logits[local_index, 0].detach().clone()
                    state["speculative_tokens"].append(token_id)
                    cache["next_use"] = int(cache.get("next_use", 0)) + 1
                    sessions[state["cache_key"]] = {
                        "cache_key": state["cache_key"],
                        "row_index": row_index,
                        "tokens": tuple(int(token) for token in state["speculative_tokens"]),
                        "next_logits": state["next_logits"].detach().clone(),
                        "request_id": state["request_id"],
                        "last_use": int(cache["next_use"]),
                    }
                    row_keys[int(row_index)] = state["cache_key"]
                    state["forward_events"].append(
                        {
                            "kind": str(spec["kind"]),
                            "greedy_forward_kind": str(spec["greedy_forward_kind"]),
                            "target_session_cache_key": state["cache_key"],
                            "target_session_row_index": row_index,
                            "prefix_len": int(spec["seq_index"]),
                            "token_id": token_id,
                            "start_ns": decode_start_ns,
                            "end_ns": decode_end_ns,
                            "duration_ms": _duration_ms(decode_start_ns, decode_end_ns),
                            "shared_forward_id": step_forward_id,
                            "active_batch_size": len(feed_specs),
                            "graph_batch_size": forward_batch_size,
                            "compact_batch_index": local_index,
                            "length_group_seq_index": int(spec["seq_index"]),
                            "sampling_target_session_verify": True,
                            "sampling_target_session_batch_verify": True,
                            "sampling_target_lazy_exact_verify": True,
                            "sampling_target_session_batch_group_size": int(forward_batch_size),
                            "linear_batch_session_max_group_size": int(max_group_size),
                            "linear_batch_session_max_group_size_source": max_group_size_source,
                            "graph_greedy_draft": False,
                            "explicit_kv_cache": True,
                            "cuda_graph": False,
                        }
                    )

            def finish_state(
                state: dict[str, Any],
                *,
                stop_reason: str,
                correction_token: int | None = None,
                bonus_token: int | None = None,
                extra_metadata: dict[str, Any] | None = None,
            ) -> None:
                q_materialized_steps = [
                    int(step_index)
                    for step_index in list(state["q_step_tensors"].get("materialized_steps") or [])
                ]
                target_tokens = [
                    *[int(token_id) for token_id in state["prefix_ids"]],
                    *[int(token_id) for token_id in state["accepted_tokens"]],
                ]
                if correction_token is not None:
                    target_tokens.append(int(correction_token))
                if bonus_token is not None:
                    target_tokens.append(int(bonus_token))
                commit_metadata = dict(
                    self._commit_sampling_target_batch_session_tokens(
                        torch,
                        cache_key=state["cache_key"],
                        row_index=int(state["row_index"]),
                        request_id=state["request_id"],
                        proposal_id=state["proposal_id"],
                        target_tokens=target_tokens,
                        stop_reason=stop_reason,
                    )
                    or {}
                )
                commit_events = list(commit_metadata.get("sampling_target_session_commit_events") or [])
                commit_forward_count = int(commit_metadata.get("sampling_target_session_commit_forward_count") or 0)
                end_ns = perf_counter_ns()
                response_metadata = {
                    "decoding_mode": "sampling",
                    "sampling_verifier": True,
                    "sampling_correction": stop_reason == "sampling_rejected",
                    "sampling_stop_reason": stop_reason,
                    "single_run_token_match_required": False,
                    "fixed_seed_reproducible": getattr(state["config"], "seed", None) is not None,
                    "sampling_trace": [dict(item) for item in state["trace"]],
                    "sampling_target_verify_backend": "target_session_batch_qwen3_graph",
                    "sampling_target_session_verify": True,
                    "sampling_target_session_batch_verify": True,
                    "sampling_target_tensor_native_verify": True,
                    "sampling_target_sparse_q_tensor_verify": True,
                    "sampling_target_sparse_q_tensor_cached": True,
                    "sampling_target_sparse_q_tensor_source": str(state.get("q_step_tensors_source") or "unknown"),
                    "sampling_target_sparse_q_tensor_lazy_materialization": True,
                    "sampling_target_sparse_q_tensor_materialized_steps": q_materialized_steps,
                    "sampling_target_sparse_q_tensor_materialized_step_count": len(q_materialized_steps),
                    "sampling_target_accept_scalar_sync_reduced": True,
                    "sampling_target_accept_trace_scalar_probs_compacted": True,
                    "sampling_target_sparse_residual_vectorized": True,
                    "sampling_target_lazy_exact_verify": True,
                    "sampling_target_sparse_p_tensor_verify": (
                        getattr(state["config"], "top_k", None) is not None
                        and int(getattr(state["config"], "top_k") or 0) > 0
                    ),
                    "sampling_target_lazy_skipped_draft_forwards": max(
                        0,
                        len(state["draft_tokens"]) - int(state["accepted_prefix_len"]),
                    ),
                    "batch_index": int(state["request_index"]),
                    "batch_size": len(requests),
                    "active_batch_size": len(requests),
                    "batch_id": batch_id,
                    "shared_forward_id": shared_forward_id,
                    "target_session_cache_key": state["cache_key"],
                    "target_session_cache_reused": bool(state["cache_reused"]),
                    "target_session_cache_row_index": int(state["row_index"]),
                    "target_session_cache_token_count": len(state["speculative_tokens"]),
                    "target_session_cache_reset_reason": state["cache_reset_reason"],
                    "graph_prefill_token_count": len(state["prefix_ids"]),
                    "graph_prefill_forwarded_token_count": int(state["prefill_forwarded_token_count"]),
                    "graph_verify_token_count": len(state["draft_tokens"]),
                    "graph_output_token_count": int(state["accepted_prefix_len"])
                    + (1 if correction_token is not None else 0)
                    + (1 if bonus_token is not None else 0),
                    "target_forward_call_count": len(state["forward_events"]) + commit_forward_count,
                    "target_forward_events": [dict(event) for event in state["forward_events"]] + [
                        dict(event) for event in commit_events
                    ],
                    "linear_batch_session_max_group_size": int(max_group_size),
                    "linear_batch_session_max_group_size_source": max_group_size_source,
                    "linear_batch_session_decode_group_count": len(decode_group_sizes),
                    "linear_batch_session_decode_group_sizes": list(decode_group_sizes),
                    "linear_batch_session_decode_group_seq_indices": list(decode_group_seq_indices),
                    "linear_batch_session_decode_group_durations_ms": list(decode_group_durations_ms),
                    "linear_batch_session_effective_decode_group_max_size": max(decode_group_sizes)
                    if decode_group_sizes
                    else 0,
                    "linear_batch_session_decode_group_split_count": int(
                        max(0, len(decode_group_sizes) - len({int(value) for value in decode_group_seq_indices}))
                    ),
                    "explicit_kv_cache": True,
                    "cuda_graph": False,
                    "max_graph_tokens": self.max_graph_tokens,
                    "max_graph_batch_size": self.max_graph_batch_size,
                    "sampling_target_session_commit": True,
                    "sampling_target_session_commit_metadata": commit_metadata,
                    **commit_metadata,
                    **dict(extra_metadata or {}),
                }
                verified_tokens = [int(token_id) for token_id in state["verified_tokens"]]
                timing_event_metadata = {
                    key: response_metadata[key]
                    for key in (
                        "sampling_target_verify_backend",
                        "sampling_target_session_verify",
                        "sampling_target_session_batch_verify",
                        "sampling_target_tensor_native_verify",
                        "sampling_target_sparse_q_tensor_verify",
                        "sampling_target_sparse_q_tensor_cached",
                        "sampling_target_sparse_q_tensor_source",
                        "sampling_target_sparse_q_tensor_lazy_materialization",
                        "sampling_target_sparse_q_tensor_materialized_step_count",
                        "sampling_target_sparse_q_tensor_materialized_steps",
                        "sampling_target_accept_scalar_sync_reduced",
                        "sampling_target_accept_trace_scalar_probs_compacted",
                        "sampling_target_sparse_residual_vectorized",
                        "sampling_target_lazy_exact_verify",
                        "sampling_target_sparse_p_tensor_verify",
                        "sampling_target_lazy_skipped_draft_forwards",
                        "sampling_stop_reason",
                        "sampling_correction",
                        "sampling_rejected_at",
                        "target_forward_call_count",
                        "graph_prefill_forwarded_token_count",
                        "graph_verify_token_count",
                        "graph_output_token_count",
                        "linear_batch_session_decode_group_count",
                        "linear_batch_session_decode_group_sizes",
                        "linear_batch_session_decode_group_seq_indices",
                        "linear_batch_session_effective_decode_group_max_size",
                        "linear_batch_session_decode_group_split_count",
                        "linear_batch_session_max_group_size",
                        "linear_batch_session_max_group_size_source",
                        "shared_forward_id",
                        "batch_id",
                        "target_session_cache_reused",
                        "target_session_cache_commit_kind",
                        "sampling_target_session_commit_forward_count",
                    )
                    if key in response_metadata
                }
                timing_event_metadata["response_metadata_compacted"] = True
                response_metadata = _qwen3_compact_sampling_response_metadata(response_metadata)
                state["response"] = {
                    "request_id": str(state["request_id"]),
                    "proposal_id": str(state["proposal_id"]),
                    "accepted_prefix_len": int(state["accepted_prefix_len"]),
                    "verified_tokens": verified_tokens,
                    "correction_token": None if correction_token is None else int(correction_token),
                    "bonus_token": None if bonus_token is None else int(bonus_token),
                    "decoding": state["config"].to_dict(),
                    "metadata": response_metadata,
                    "timing": {
                        "target_forward_total_ms": _duration_ms(start_ns, end_ns),
                        "target_forward_events": [
                            {
                                "kind": "linear_sampling_lazy_tensor_verify",
                                "start_ns": start_ns,
                                "end_ns": end_ns,
                                "duration_ms": _duration_ms(start_ns, end_ns),
                                "metadata": timing_event_metadata,
                            }
                        ],
                    },
                }
                state["done"] = True

            max_draft_len = max((len(state["draft_tokens"]) for state in states), default=0)
            for step_index in range(max_draft_len):
                feed_specs: list[dict[str, Any]] = []
                for state_index, state in enumerate(states):
                    if bool(state["done"]) or step_index >= len(state["draft_tokens"]):
                        continue
                    draft_token = int(state["draft_tokens"][step_index])
                    sparse_target = _qwen3_sparse_target_distribution_from_logits(
                        torch,
                        state["next_logits"],
                        state["config"],
                    )
                    if sparse_target is None:
                        target_probs = _qwen3_sampling_distribution_from_logits(
                            torch,
                            state["next_logits"],
                            state["config"],
                        )
                        target_indices = None
                        target_values = None
                        vocab_size = int(target_probs.numel())
                    else:
                        target_indices, target_values, vocab_size = sparse_target
                        target_probs = None
                    if draft_token < 0 or draft_token >= vocab_size:
                        raise ValueError("draft token is outside target vocabulary range.")
                    q_indices, q_values = _qwen3_sparse_q_tensors_for_step(
                        torch,
                        state["q_step_tensors"],
                        step_index,
                    )
                    if int(vocab_size) != int(state["next_logits"].numel()):
                        raise ValueError("target vocabulary size changed during sampling verification.")
                    if target_indices is None or target_values is None:
                        p_token_tensor = target_probs[draft_token].detach().float()
                    else:
                        p_token_tensor = _qwen3_sparse_token_prob_tensor(
                            torch,
                            target_indices,
                            target_values,
                            draft_token,
                        )
                    q_token_tensor = _qwen3_sparse_token_prob_tensor(torch, q_indices, q_values, draft_token)
                    accept_probability_tensor = torch.clamp(
                        p_token_tensor / torch.clamp(q_token_tensor, min=1.0e-45),
                        max=1.0,
                    )
                    rng = state.setdefault("_sampling_rng", random.Random())
                    if not state.get("_sampling_rng_initialized"):
                        rng = sampling_rng_for_key(state["config"], state["request_id"], state["proposal_id"])
                        state["_sampling_rng"] = rng
                        state["_sampling_rng_initialized"] = True
                    uniform = rng.random()
                    accept_threshold = torch.tensor(
                        float(uniform),
                        dtype=accept_probability_tensor.dtype,
                        device=accept_probability_tensor.device,
                    )
                    q_valid_tensor = q_token_tensor > 0.0
                    accepted_tensor = accept_threshold <= accept_probability_tensor
                    q_valid, accepted = [
                        bool(value)
                        for value in torch.stack([q_valid_tensor, accepted_tensor]).detach().cpu().tolist()
                    ]
                    if not q_valid:
                        raise ValueError("draft distribution assigns zero probability to its emitted token.")
                    state["trace"].append(
                        {
                            "step": step_index,
                            "draft_token": int(draft_token),
                            "uniform": float(uniform),
                            "accepted": bool(accepted),
                            "trace_scalar_probs_compacted": True,
                        }
                    )
                    if not accepted:
                        if target_indices is None or target_values is None:
                            correction_probs = _qwen3_residual_distribution(torch, target_probs, q_indices, q_values)
                            correction_token = _qwen3_sample_index_from_probs(torch, correction_probs, rng)
                        else:
                            residual_indices, residual_values = _qwen3_sparse_residual_distribution(
                                torch,
                                target_indices,
                                target_values,
                                q_indices,
                                q_values,
                            )
                            correction_token = _qwen3_sample_index_from_sparse_probs(
                                torch,
                                residual_indices,
                                residual_values,
                                rng,
                            )
                        state["verified_tokens"].append(int(correction_token))
                        finish_state(
                            state,
                            stop_reason="sampling_rejected",
                            correction_token=int(correction_token),
                            extra_metadata={
                                "sampling_rejected_at": int(step_index),
                                "sampling_correction_token": int(correction_token),
                            },
                        )
                        continue

                    state["accepted_prefix_len"] = int(state["accepted_prefix_len"]) + 1
                    state["accepted_tokens"].append(int(draft_token))
                    state["verified_tokens"].append(int(draft_token))
                    if draft_token in state["eos_token_ids"]:
                        finish_state(state, stop_reason="matched_eos")
                        continue
                    should_decode = step_index + 1 < len(state["draft_tokens"]) or bool(state["allow_bonus"])
                    if not should_decode:
                        finish_state(state, stop_reason="bonus_skipped")
                        continue
                    feed_specs.append(
                        {
                            "state_index": state_index,
                            "row_index": state["row_index"],
                            "seq_index": len(state["speculative_tokens"]),
                            "token_id": draft_token,
                            "kind": "sampling_target_lazy_batch_session_draft_decode",
                            "greedy_forward_kind": "qwen3_graph_sampling_target_lazy_batch_session_draft_decode",
                        }
                    )
                run_session_decode(feed_specs)

            for state in states:
                if bool(state["done"]):
                    continue
                if not bool(state["allow_bonus"]):
                    finish_state(state, stop_reason="bonus_skipped")
                    continue
                rng = state.get("_sampling_rng")
                if rng is None:
                    rng = sampling_rng_for_key(state["config"], state["request_id"], state["proposal_id"])
                    state["_sampling_rng"] = rng
                sparse_bonus = _qwen3_sparse_target_distribution_from_logits(
                    torch,
                    state["next_logits"],
                    state["config"],
                )
                if sparse_bonus is None:
                    bonus_probs = _qwen3_sampling_distribution_from_logits(torch, state["next_logits"], state["config"])
                    bonus_token = _qwen3_sample_index_from_probs(torch, bonus_probs, rng)
                else:
                    bonus_indices, bonus_values, _bonus_vocab_size = sparse_bonus
                    bonus_token = _qwen3_sample_index_from_sparse_probs(torch, bonus_indices, bonus_values, rng)
                state["verified_tokens"].append(int(bonus_token))
                finish_state(
                    state,
                    stop_reason="all_accepted_bonus_sampled",
                    bonus_token=int(bonus_token),
                    extra_metadata={"sampling_bonus_token": int(bonus_token)},
                )

            responses = [state.get("response") for state in states]
            if any(response is None for response in responses):
                raise ValueError("qwen3_graph sampling lazy verify did not finish every request.")
            return [dict(response) for response in responses]

    def generate_greedy_tokens_graph(
        self,
        *,
        prefix_ids: list[int],
        max_tokens: int,
        request_id: str | None = None,
        runner_id: str | None = None,
        confidence_threshold: float | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Generate greedy draft tokens with one prefix prefill and KV decode steps.

        This is the linear-draft counterpart of the official tree draft path:
        the prefix is prefetched once into the explicit KV cache, then each
        accepted local draft token is forwarded as a single decode step.
        """
        import torch

        with self._graph_lock:
            if not prefix_ids:
                raise ValueError("qwen3_graph greedy drafting requires a non-empty prefix.")
            max_tokens = int(max_tokens)
            if max_tokens <= 0:
                result_metadata = {
                    **dict(metadata or {}),
                    "request_id": request_id,
                    "runner_id": str(runner_id or self.runner_id),
                    "graph_greedy_draft": True,
                    "greedy_forward_kind": "qwen3_graph_persistent_greedy",
                    "draft_token_forward_events": [],
                }
                if confidence_threshold is not None:
                    result_metadata["dynamic_drafting"] = True
                    result_metadata["confidence_threshold"] = float(confidence_threshold)
                    result_metadata["draft_confidences"] = []
                    result_metadata["dynamic_stop_reason"] = "zero_budget"
                return {"tokens": [], "metadata": result_metadata}
            if len(prefix_ids) + max_tokens > int(self.max_len):
                raise Qwen3GraphBackendUnavailable(
                    f"qwen3_graph greedy draft length {len(prefix_ids) + max_tokens} exceeds cache max {self.max_len}"
                )

            runner_id = str(runner_id or self.runner_id)
            base_metadata = dict(metadata or {})
            cache_key = _greedy_draft_cache_key(request_id=request_id, runner_id=runner_id)
            cache_reuse_enabled = not bool(base_metadata.get("disable_graph_greedy_kv_reuse", False))
            cached = self._greedy_draft_cache if cache_reuse_enabled else None
            cache_reused = (
                cached is not None
                and str(cached.get("cache_key")) == cache_key
                and tuple(int(token_id) for token_id in prefix_ids) == tuple(cached.get("tokens") or ())
                and cached.get("next_logits") is not None
            )
            prefill_tokens = [int(token_id) for token_id in prefix_ids]
            prefill_len = len(prefill_tokens)
            if cache_reused:
                forward_start_ns = perf_counter_ns()
                forward_end_ns = forward_start_ns
                next_logits = cached["next_logits"]
            else:
                self._clear_greedy_draft_cache()
                self.engine.reset()
                input_ids = torch.tensor([prefill_tokens], dtype=torch.long, device=self.device)
                position_ids = torch.arange(prefill_len, dtype=torch.long, device=self.device).unsqueeze(0)
                cache_seq_indices = torch.arange(prefill_len, dtype=torch.long, device=self.device)
                attention_mask = _causal_allow_mask(
                    torch,
                    query_seq_indices=cache_seq_indices,
                    max_len=self.max_len,
                    dtype=self.model.dtype,
                    device=self.device,
                )
                forward_start_ns = perf_counter_ns()
                prefix_logits = self.engine.prefill(
                    input_ids=input_ids,
                    position_ids=position_ids,
                    batch_idx=0,
                    cache_seq_indices=cache_seq_indices,
                    attention_mask=attention_mask,
                )
                forward_end_ns = perf_counter_ns()
                next_logits = prefix_logits[0, -1]

            tokens: list[int] = []
            token_tensors: list[Any] = []
            confidences: list[float] = []
            token_forward_events: list[dict[str, Any]] = []
            cache_forward_events: list[dict[str, Any]] = []
            stop_reason = "max_tokens"
            need_confidence = confidence_threshold is not None
            threshold = None if confidence_threshold is None else float(confidence_threshold)
            cache_seeded = False

            for index in range(max_tokens):
                if need_confidence:
                    token_id, logprob, confidence = _greedy_token_from_logits(
                        torch,
                        next_logits,
                        include_confidence=True,
                    )
                    decode_token: Any = int(token_id)
                    tokens.append(int(token_id))
                else:
                    token_tensor = _greedy_token_tensor_from_logits(torch, next_logits)
                    token_tensors.append(token_tensor.detach())
                    token_id = None
                    logprob = None
                    confidence = None
                    decode_token = token_tensor
                event = {
                    "index": index,
                    "prefix_len": prefill_len + index,
                    "start_ns": forward_start_ns,
                    "end_ns": forward_end_ns,
                    "duration_ms": _duration_ms(forward_start_ns, forward_end_ns),
                    "greedy_forward_kind": "qwen3_graph_persistent_greedy",
                    "graph_greedy_draft": True,
                    "prefill_once": index == 0 and not cache_reused,
                    "greedy_kv_cache_reused": bool(cache_reused and index == 0),
                    "explicit_kv_cache": True,
                    "cuda_graph": True,
                }
                if need_confidence:
                    event["token_id"] = int(token_id)
                if need_confidence:
                    event.update(
                        {
                            "draft_logprob": float(logprob),
                            "draft_confidence": float(confidence),
                            "confidence_threshold": threshold,
                            "dynamic_stop_triggered": float(confidence) < float(threshold),
                        }
                    )
                    confidences.append(float(confidence))
                token_forward_events.append(event)
                should_stop = bool(need_confidence and float(confidence) < float(threshold))
                if should_stop:
                    stop_reason = "confidence_below_threshold"
                if should_stop or index + 1 >= max_tokens:
                    if cache_reuse_enabled:
                        next_logits, cache_event = self._forward_greedy_cache_token(
                            torch,
                            token_id=decode_token,
                            seq_index=prefill_len + index,
                            event_index=index,
                            prefix_len=prefill_len + index,
                        )
                        cache_forward_events.append(cache_event)
                        cache_seeded = True
                    break

                decode_seq_index = prefill_len + index
                (
                    input_ids,
                    position_ids,
                    cache_batch_indices,
                    cache_seq_indices,
                    attention_mask,
                ) = self._single_decode_tensors(
                    torch,
                    token_id=decode_token,
                    seq_index=decode_seq_index,
                )
                forward_start_ns = perf_counter_ns()
                decode_logits = self.engine.forward(
                    input_ids=input_ids,
                    position_ids=position_ids,
                    cache_batch_indices=cache_batch_indices,
                    cache_seq_indices=cache_seq_indices,
                    attention_mask=attention_mask,
                )
                forward_end_ns = perf_counter_ns()
                next_logits = decode_logits[0, -1]

            if not need_confidence:
                tokens = _token_tensors_to_ints(torch, token_tensors)
                for event, token_id in zip(token_forward_events, tokens):
                    event["token_id"] = int(token_id)
                for cache_event in cache_forward_events:
                    index = int(cache_event.get("index") or 0)
                    if 0 <= index < len(tokens):
                        cache_event["token_id"] = int(tokens[index])

            result_metadata = {
                **base_metadata,
                "request_id": request_id,
                "runner_id": runner_id,
                "graph_greedy_draft": True,
                "greedy_forward_kind": "qwen3_graph_persistent_greedy",
                "draft_token_forward_events": token_forward_events,
                "draft_cache_forward_events": cache_forward_events,
                "prefix_ids": list(prefix_ids),
                "max_tokens": max_tokens,
                "prefill_once": not cache_reused,
                "greedy_kv_cache_reused": bool(cache_reused),
                "greedy_kv_cache_seeded": bool(cache_seeded),
                "greedy_kv_cache_key": cache_key,
                "explicit_kv_cache": True,
                "cuda_graph": True,
            }
            if confidence_threshold is not None:
                result_metadata["dynamic_drafting"] = True
                result_metadata["confidence_threshold"] = float(confidence_threshold)
                result_metadata["draft_confidences"] = confidences
                result_metadata["dynamic_stop_reason"] = stop_reason
            if cache_reuse_enabled and cache_seeded:
                self._greedy_draft_cache = {
                    "cache_key": cache_key,
                    "tokens": tuple([*prefill_tokens, *tokens]),
                    "next_logits": next_logits.detach(),
                    "request_id": request_id,
                    "runner_id": runner_id,
                }
            else:
                self._clear_greedy_draft_cache()
            return {"tokens": tokens, "metadata": result_metadata}

    def generate_sampled_tokens_graph(
        self,
        *,
        prefix_ids: list[int],
        max_tokens: int,
        request_id: str | None = None,
        proposal_id: str | None = None,
        runner_id: str | None = None,
        decoding: dict[str, Any] | None = None,
        eos_token_ids: list[int] | None = None,
        rng: Any | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        """Generate classic-spec sampled draft tokens with persistent KV decode.

        This is still standard classic speculative decoding: each draft token is
        sampled from q, and the sparse q support is returned for target-side
        min(1, p / q) plus residual correction.  The optimization is only the
        backend path: prefill the prefix once, then decode sampled draft tokens
        through the explicit KV cache.
        """
        import torch

        decoding = _normalize_sampling_decoding(decoding or {})
        top_k = decoding.get("top_k")
        if top_k is None or int(top_k) <= 0:
            return None
        with self._graph_lock:
            if not prefix_ids:
                raise ValueError("qwen3_graph sampled drafting requires a non-empty prefix.")
            max_tokens = int(max_tokens)
            runner_id = str(runner_id or self.runner_id)
            base_metadata = dict(metadata or {})
            if max_tokens <= 0:
                return {
                    "tokens": [],
                    "metadata": {
                        **base_metadata,
                        "request_id": request_id,
                        "proposal_id": proposal_id,
                        "runner_id": runner_id,
                        "graph_sampled_draft": True,
                        "sampled_forward_kind": "qwen3_graph_persistent_sampling",
                        "draft_sampling_stop_reason": "zero_budget",
                        "draft_token_forward_events": [],
                        "draft_token_probs": [],
                        "draft_token_logprobs": [],
                        "draft_sample_trace": [],
                        "draft_distribution_format": "sparse_nonzero",
                        "draft_distribution_vocab_size": 0,
                        "draft_token_distribution_indices": [],
                        "draft_token_distribution_values": [],
                    },
                }
            if len(prefix_ids) + max_tokens > int(self.max_len):
                raise Qwen3GraphBackendUnavailable(
                    f"qwen3_graph sampled draft length {len(prefix_ids) + max_tokens} exceeds cache max {self.max_len}"
                )

            rng = rng or random.Random()
            eos_set = {int(token_id) for token_id in list(eos_token_ids or [])}
            cache_key = _greedy_draft_cache_key(request_id=request_id, runner_id=runner_id)
            keep_debug_metadata = bool(base_metadata.get("keep_graph_sampled_draft_debug_metadata", False))
            cache_reuse_enabled = not bool(base_metadata.get("disable_graph_sampled_kv_reuse", False))
            eager_cache_seed = bool(base_metadata.get("eager_graph_sampled_cache_seed", False))
            cached = self._greedy_draft_cache if cache_reuse_enabled else None
            cache_reused = (
                cached is not None
                and str(cached.get("cache_key")) == cache_key
                and tuple(int(token_id) for token_id in prefix_ids) == tuple(cached.get("tokens") or ())
                and cached.get("next_logits") is not None
            )
            prefill_tokens = [int(token_id) for token_id in prefix_ids]
            prefill_len = len(prefill_tokens)
            if cache_reused:
                forward_start_ns = perf_counter_ns()
                forward_end_ns = forward_start_ns
                next_logits = cached["next_logits"]
            else:
                self._clear_greedy_draft_cache()
                self.engine.reset()
                input_ids = torch.tensor([prefill_tokens], dtype=torch.long, device=self.device)
                position_ids = torch.arange(prefill_len, dtype=torch.long, device=self.device).unsqueeze(0)
                cache_seq_indices = torch.arange(prefill_len, dtype=torch.long, device=self.device)
                attention_mask = _causal_allow_mask(
                    torch,
                    query_seq_indices=cache_seq_indices,
                    max_len=self.max_len,
                    dtype=self.model.dtype,
                    device=self.device,
                )
                forward_start_ns = perf_counter_ns()
                prefix_logits = self.engine.prefill(
                    input_ids=input_ids,
                    position_ids=position_ids,
                    batch_idx=0,
                    cache_seq_indices=cache_seq_indices,
                    attention_mask=attention_mask,
                )
                forward_end_ns = perf_counter_ns()
                next_logits = prefix_logits[0, -1]

            tokens: list[int] = []
            token_probs: list[float] | None = [] if keep_debug_metadata else None
            token_logprobs: list[float] | None = [] if keep_debug_metadata else None
            sample_trace: list[dict[str, Any]] | None = [] if keep_debug_metadata else None
            sample_trace_token_ids: list[int] = []
            distribution_step_lengths: list[int] = []
            distribution_flat_indices = array("i")
            distribution_flat_values = array("f")
            token_forward_events: list[dict[str, Any]] = []
            cache_forward_events: list[dict[str, Any]] = []
            stop_reason = "max_tokens"
            cache_seeded = False
            vocab_size = int(next_logits.numel())

            for index in range(max_tokens):
                sample = _sample_sparse_topk_from_logits(
                    torch,
                    next_logits,
                    decoding=decoding,
                    rng=rng,
                    include_debug=keep_debug_metadata,
                )
                token_id = int(sample["token_id"])
                tokens.append(token_id)
                distribution_step_lengths.append(len(sample["indices"]))
                distribution_flat_indices.extend(sample["indices"])
                distribution_flat_values.extend(sample["values"])
                sample_trace_token_ids.append(token_id)
                if keep_debug_metadata:
                    assert token_probs is not None
                    assert token_logprobs is not None
                    assert sample_trace is not None
                    token_prob = float(sample["token_prob"])
                    token_probs.append(token_prob)
                    token_logprobs.append(float(sample["token_logprob"]))
                    sample_trace.append(
                        {
                            "step": index,
                            "prefix_len": prefill_len + index,
                            "token_id": token_id,
                            "draft_prob": token_prob,
                            "draft_logprob": float(sample["token_logprob"]),
                            "uniform": float(sample["uniform"]),
                        }
                    )
                token_forward_events.append(
                    {
                        "index": index,
                        "prefix_len": prefill_len + index,
                        "token_id": token_id,
                        "start_ns": forward_start_ns,
                        "end_ns": forward_end_ns,
                        "duration_ms": _duration_ms(forward_start_ns, forward_end_ns),
                        "sampled_forward_kind": "qwen3_graph_persistent_sampling",
                        "graph_sampled_draft": True,
                        "prefill_once": index == 0 and not cache_reused,
                        "sampled_kv_cache_reused": bool(cache_reused and index == 0),
                        "explicit_kv_cache": True,
                        "cuda_graph": True,
                    }
                )
                if token_id in eos_set:
                    stop_reason = "draft_eos"
                    break
                if index + 1 >= max_tokens:
                    if cache_reuse_enabled and eager_cache_seed:
                        next_logits, cache_event = self._forward_greedy_cache_token(
                            torch,
                            token_id=token_id,
                            seq_index=prefill_len + index,
                            event_index=index,
                            prefix_len=prefill_len + index,
                        )
                        cache_event.update(
                            {
                                "phase": "draft.graph_sampling_cache_seed",
                                "sampled_forward_kind": "qwen3_graph_persistent_sampling_cache_seed",
                                "graph_greedy_draft": False,
                                "graph_sampled_draft": True,
                            }
                        )
                        cache_forward_events.append(cache_event)
                        cache_seeded = True
                    break

                (
                    input_ids,
                    position_ids,
                    cache_batch_indices,
                    cache_seq_indices,
                    attention_mask,
                ) = self._single_decode_tensors(
                    torch,
                    token_id=token_id,
                    seq_index=prefill_len + index,
                )
                forward_start_ns = perf_counter_ns()
                decode_logits = self.engine.forward(
                    input_ids=input_ids,
                    position_ids=position_ids,
                    cache_batch_indices=cache_batch_indices,
                    cache_seq_indices=cache_seq_indices,
                    attention_mask=attention_mask,
                )
                forward_end_ns = perf_counter_ns()
                next_logits = decode_logits[0, -1]

            result_metadata = {
                **base_metadata,
                "request_id": request_id,
                "proposal_id": proposal_id,
                "runner_id": runner_id,
                "graph_sampled_draft": True,
                "sampled_forward_kind": "qwen3_graph_persistent_sampling",
                "draft_token_forward_events": token_forward_events,
                "draft_cache_forward_events": cache_forward_events,
                "prefix_ids": list(prefix_ids),
                "max_tokens": max_tokens,
                "prefill_once": not cache_reused,
                "sampled_kv_cache_reused": bool(cache_reused),
                "sampled_kv_cache_seeded": bool(cache_seeded),
                "sampled_kv_cache_key": cache_key,
                "explicit_kv_cache": True,
                "cuda_graph": True,
                "decoding": dict(decoding),
                "decoding_mode": "sampling",
                "draft_sampling_stop_reason": stop_reason,
                "draft_distribution_format": "sparse_flat_v1",
                "draft_distribution_vocab_size": vocab_size,
                "draft_distribution_step_lengths": distribution_step_lengths,
                "draft_distribution_flat_indices": distribution_flat_indices,
                "draft_distribution_flat_values": distribution_flat_values,
                "draft_distribution_nonzero_count": len(distribution_flat_indices),
                "classic_spec_draft_backend": "qwen3_graph_sampled_kv",
                "classic_spec_draft_q_flat_metadata": True,
            }
            if keep_debug_metadata:
                result_metadata.update(
                    {
                        "draft_token_probs": list(token_probs or []),
                        "draft_token_logprobs": list(token_logprobs or []),
                        "draft_sample_trace": list(sample_trace or []),
                    }
                )
            else:
                result_metadata.update(
                    {
                        "graph_sampled_draft_debug_metadata_compacted": True,
                        "graph_sampled_draft_debug_avoided_debug_array_build": True,
                        "graph_sampled_draft_debug_removed_keys": [
                            "draft_sample_trace",
                            "draft_token_probs",
                            "draft_token_logprobs",
                        ],
                        "draft_sample_trace_compacted": True,
                        "draft_sample_trace_count": len(sample_trace_token_ids),
                        "draft_sample_trace_token_ids": sample_trace_token_ids,
                        "draft_token_probs_compacted": True,
                        "draft_token_prob_count": len(sample_trace_token_ids),
                        "draft_token_logprobs_compacted": True,
                        "draft_token_logprob_count": len(sample_trace_token_ids),
                    }
                )
            cache_tokens = [*prefill_tokens, *tokens]
            if cache_reuse_enabled and not cache_seeded:
                cache_tokens = [*prefill_tokens, *tokens[:-1]]
                result_metadata.update(
                    {
                        "sampled_kv_cache_lazy_seeded": True,
                        "sampled_kv_cache_eager_seed_disabled": True,
                        "sampled_kv_cache_token_count": len(cache_tokens),
                    }
                )
            elif cache_reuse_enabled:
                result_metadata["sampled_kv_cache_token_count"] = len(cache_tokens)
            if cache_reuse_enabled:
                self._greedy_draft_cache = {
                    "cache_key": cache_key,
                    "tokens": tuple(cache_tokens),
                    "next_logits": next_logits.detach(),
                    "request_id": request_id,
                    "runner_id": runner_id,
                }
            else:
                self._clear_greedy_draft_cache()
            return {"tokens": tokens, "metadata": result_metadata}

    def generate_tree_topk_graph(
        self,
        *,
        prefix_ids: list[int],
        max_depth: int,
        max_branches: int,
        max_nodes: int,
        request_id: str | None = None,
        runner_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Draft a top-k tree with persistent explicit KV and graph frontier steps.

        This is the draft-side counterpart of the target tree verifier: the
        prefix is prefetched once, then each frontier depth is expanded with a
        graph-captured forward over the frontier nodes and an explicit tree
        attention mask.
        """
        import torch

        if not prefix_ids:
            raise ValueError("qwen3_graph tree drafting requires a non-empty prefix.")
        max_depth = int(max_depth)
        max_branches = int(max_branches)
        max_nodes = int(max_nodes)
        if max_depth <= 0 or max_branches <= 0 or max_nodes <= 0:
            return {
                "tree": CandidateTree(root_prefix_len=len(prefix_ids), nodes=[]),
                "metadata": {"graph_tree_draft": True, "draft_token_forward_events": []},
            }
        if len(prefix_ids) + max_nodes > int(self.max_len):
            raise Qwen3GraphBackendUnavailable(
                f"qwen3_graph draft tree length {len(prefix_ids) + max_nodes} exceeds cache max {self.max_len}"
            )
        if max_branches > int(self.max_graph_tokens):
            raise Qwen3GraphBackendUnavailable(
                f"qwen3_graph max_branches {max_branches} exceeds captured max {self.max_graph_tokens}"
            )

        runner_id = str(runner_id or self.runner_id)
        base_metadata = dict(metadata or {})
        self._clear_greedy_draft_cache()
        self.engine.reset()
        prefill_tokens = [int(token_id) for token_id in prefix_ids]
        prefill_len = len(prefill_tokens)
        input_ids = torch.tensor([prefill_tokens], dtype=torch.long, device=self.device)
        position_ids = torch.arange(prefill_len, dtype=torch.long, device=self.device).unsqueeze(0)
        cache_seq_indices = torch.arange(prefill_len, dtype=torch.long, device=self.device)
        attention_mask = _causal_allow_mask(
            torch,
            query_seq_indices=cache_seq_indices,
            max_len=self.max_len,
            dtype=self.model.dtype,
            device=self.device,
        )
        prefill_start_ns = perf_counter_ns()
        prefix_logits = self.engine.prefill(
            input_ids=input_ids,
            position_ids=position_ids,
            batch_idx=0,
            cache_seq_indices=cache_seq_indices,
            attention_mask=attention_mask,
        )
        prefill_end_ns = perf_counter_ns()

        nodes: list[CandidateNode] = []
        detail_events: list[dict[str, Any]] = []
        next_node_id = 0
        candidate_ids: list[int] = []

        root_topk = _topk_tokens(torch, prefix_logits[0, -1], min(max_branches, max_nodes))
        detail_events.append(
            {
                "phase": "draft.graph_prefill_topk",
                "start_ns": prefill_start_ns,
                "end_ns": prefill_end_ns,
                "duration_ms": _duration_ms(prefill_start_ns, prefill_end_ns),
                "prefix_len": prefill_len,
                "depth": 0,
                "batch_size": 1,
                "topk_batch_kind": "qwen3_graph_prefill_topk",
                "request_id": request_id,
                "topk": [candidate.__dict__ for candidate in root_topk],
            }
        )
        for candidate in root_topk:
            node = CandidateNode(
                node_id=next_node_id,
                parent_id=None,
                token_id=int(candidate.token_id),
                depth=1,
                draft_logprob=float(candidate.logprob),
                draft_worker_id=runner_id,
            )
            nodes.append(node)
            candidate_ids.append(node.node_id)
            next_node_id += 1
            if len(nodes) >= max_nodes:
                break

        for depth in range(1, max_depth):
            if not candidate_ids:
                break
            selected_candidate_ids = _top_candidate_ids(nodes, candidate_ids, max_count=int(self.max_graph_tokens))
            if not selected_candidate_ids:
                break
            selected_candidate_set = set(selected_candidate_ids)
            candidate_ids = [node_id for node_id in candidate_ids if node_id not in selected_candidate_set]
            incoming_children: list[dict[str, Any]] = []
            for chunk_start in range(0, len(selected_candidate_ids), int(self.max_graph_tokens)):
                candidate_chunk_ids = selected_candidate_ids[chunk_start : chunk_start + int(self.max_graph_tokens)]
                candidate_nodes = [_node_by_id(nodes, node_id) for node_id in candidate_chunk_ids]
                chunk_size = len(candidate_nodes)
                input_ids = torch.tensor(
                    [[int(node.token_id) for node in candidate_nodes]],
                    dtype=torch.long,
                    device=self.device,
                )
                position_ids = torch.tensor(
                    [[prefill_len + int(node.depth) - 1 for node in candidate_nodes]],
                    dtype=torch.long,
                    device=self.device,
                )
                cache_batch_indices = torch.zeros((chunk_size,), dtype=torch.long, device=self.device)
                cache_seq_indices = torch.tensor(
                    [prefill_len + _node_index(nodes, int(node.node_id)) for node in candidate_nodes],
                    dtype=torch.long,
                    device=self.device,
                )
                attention_mask = torch.zeros((1, 1, chunk_size, self.max_len), dtype=self.model.dtype, device=self.device)
                tree_forward_nodes = [
                    TreeForwardNode(
                        node_id=int(tree_node.node_id),
                        parent_id=None if tree_node.parent_id is None else int(tree_node.parent_id),
                        token_id=int(tree_node.token_id),
                        depth=int(tree_node.depth),
                    )
                    for tree_node in nodes
                ]
                for row_index, node in enumerate(candidate_nodes):
                    _fill_tree_node_allow_mask(
                        attention_mask[0, 0, row_index],
                        prefix_len=prefill_len,
                        node=TreeForwardNode(
                            node_id=int(node.node_id),
                            parent_id=None if node.parent_id is None else int(node.parent_id),
                            token_id=int(node.token_id),
                            depth=int(node.depth),
                        ),
                        node_index=_node_index(nodes, int(node.node_id)),
                        nodes=tree_forward_nodes,
                    )
                forward_start_ns = perf_counter_ns()
                logits = self.engine.forward(
                    input_ids=input_ids,
                    position_ids=position_ids,
                    cache_batch_indices=cache_batch_indices,
                    cache_seq_indices=cache_seq_indices,
                    attention_mask=attention_mask,
                )
                forward_end_ns = perf_counter_ns()
                shared_batch_event_id = f"draft_graph_topk_batch:{forward_start_ns}:{depth}:{chunk_size}"
                for batch_index, parent_node in enumerate(candidate_nodes):
                    topk = _topk_tokens(torch, logits[0, batch_index], max_branches)
                    detail_events.append(
                        {
                            "phase": "draft.graph_topk",
                            "start_ns": forward_start_ns,
                            "end_ns": forward_end_ns,
                            "duration_ms": _duration_ms(forward_start_ns, forward_end_ns) / max(1, chunk_size),
                            "shared_duration_ms": _duration_ms(forward_start_ns, forward_end_ns),
                            "batch_size": chunk_size,
                            "batch_index": batch_index,
                            "shared_batch_event_id": shared_batch_event_id,
                            "topk_batch_kind": "qwen3_graph_frontier_topk",
                            "depth": depth,
                            "parent_node_id": int(parent_node.node_id),
                            "prefix_len": prefill_len + int(parent_node.depth),
                            "explicit_kv_cache": True,
                            "cuda_graph": True,
                            "topk": [candidate.__dict__ for candidate in topk],
                        }
                    )
                    for candidate in topk:
                        incoming_children.append(
                            {
                                "parent_id": int(parent_node.node_id),
                                "token_id": int(candidate.token_id),
                                "depth": int(parent_node.depth) + 1,
                                "draft_logprob": float(parent_node.draft_logprob or 0.0) + float(candidate.logprob),
                                "draft_worker_id": runner_id,
                            }
                        )
            kept_children = _official_budget_children(nodes, incoming_children, max_nodes=max_nodes)
            for child in kept_children:
                node = CandidateNode(
                    node_id=next_node_id,
                    parent_id=int(child["parent_id"]),
                    token_id=int(child["token_id"]),
                    depth=int(child["depth"]),
                    draft_logprob=float(child["draft_logprob"]),
                    draft_worker_id=str(child["draft_worker_id"]),
                )
                nodes.append(node)
                candidate_ids.append(node.node_id)
                next_node_id += 1
            if len(nodes) > max_nodes:
                nodes = _trim_nodes_with_ancestors(nodes, max_nodes=max_nodes)
                active_ids = {int(node.node_id) for node in nodes}
                candidate_ids = [node_id for node_id in candidate_ids if node_id in active_ids]

        tree = CandidateTree(root_prefix_len=prefill_len, nodes=nodes)
        tree.validate()
        graph_metadata = {
            **base_metadata,
            "graph_tree_draft": True,
            "tree_draft_backend": "qwen3_graph_frontier",
            "draft_token_forward_events": detail_events,
            "max_graph_tokens": self.max_graph_tokens,
            "official_budget_pruning": True,
            "explicit_kv_cache": True,
            "cuda_graph": True,
        }
        return {"tree": tree, "metadata": graph_metadata}

    def generate_tree_topk_batch_graph(self, requests: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Draft top-k trees for multiple requests with official-style BatchGraphEngine.

        This path mirrors the official edge draft loop more closely than the
        single-request helper: request slots are prefetched into one batched KV
        cache, candidate beams are selected per slot, and each growth step uses
        one fixed-shape BatchGraphEngine forward.
        """
        import torch

        if not requests:
            return []
        if self.batch_engine is None:
            raise Qwen3GraphBackendUnavailable("qwen3_graph batch tree drafting requires BatchGraphEngine")
        if len(requests) > int(self.max_graph_batch_size):
            raise Qwen3GraphBackendUnavailable(
                f"qwen3_graph draft batch size {len(requests)} exceeds captured max {self.max_graph_batch_size}"
            )

        normalized: list[dict[str, Any]] = []
        used_batch_indices: set[int] = set()
        for index, raw_request in enumerate(requests):
            prefix_ids = [int(token_id) for token_id in raw_request.get("prefix_ids", [])]
            if not prefix_ids:
                raise ValueError("qwen3_graph batch tree drafting requires non-empty prefixes.")
            max_depth = int(raw_request.get("max_depth", 0))
            max_branches = int(raw_request.get("max_branches", 0))
            max_nodes = int(raw_request.get("max_nodes", 0))
            if len(prefix_ids) + max(max_nodes, 0) > int(self.max_len):
                raise Qwen3GraphBackendUnavailable(
                    f"qwen3_graph draft tree length {len(prefix_ids) + max_nodes} exceeds cache max {self.max_len}"
                )
            if max_branches > int(self.max_graph_tokens):
                raise Qwen3GraphBackendUnavailable(
                    f"qwen3_graph max_branches {max_branches} exceeds captured max {self.max_graph_tokens}"
                )
            if max_nodes > int(self.max_graph_tokens):
                raise Qwen3GraphBackendUnavailable(
                    f"qwen3_graph max_nodes {max_nodes} exceeds captured max {self.max_graph_tokens}"
                )
            metadata = dict(raw_request.get("metadata") or {})
            batch_index = raw_request.get("draft_batch_index")
            if batch_index is None:
                batch_index = metadata.get("official_draft_batch_index", metadata.get("batch_index", index))
            batch_idx = int(batch_index)
            if batch_idx < 0 or batch_idx >= int(self.max_graph_batch_size):
                raise Qwen3GraphBackendUnavailable(
                    f"qwen3_graph batch tree draft index {batch_idx} exceeds captured batch size {self.max_graph_batch_size}"
                )
            if batch_idx in used_batch_indices:
                raise ValueError(f"Duplicate qwen3_graph batch tree draft index: {batch_idx}")
            used_batch_indices.add(batch_idx)
            normalized.append(
                {
                    "prefix_ids": prefix_ids,
                    "prefix_len": len(prefix_ids),
                    "max_depth": max_depth,
                    "max_branches": max_branches,
                    "max_nodes": max_nodes,
                    "request_id": raw_request.get("request_id"),
                    "runner_id": str(raw_request.get("runner_id") or self.runner_id),
                    "metadata": metadata,
                    "batch_index": batch_idx,
                    "request_order_index": index,
                }
            )
            if raw_request.get("request_id") is not None:
                self._official_draft_batch_indices[str(raw_request["request_id"])] = batch_idx

        pad_token_id = _pad_token_id(self.tokenizer, self.model)
        max_batch = int(self.max_graph_batch_size)
        max_beams = int(self.max_graph_tokens)
        dtype = self.model.dtype
        device = self.device
        score_floor = float(normalized[0]["metadata"].get("official_score_floor", -10.0))
        decay_factor = float(normalized[0]["metadata"].get("official_decay_factor", math.log(0.9)))

        if hasattr(self.batch_engine, "remove_requests"):
            self.batch_engine.remove_requests(
                torch.tensor(sorted(used_batch_indices), dtype=torch.long, device=device)
            )
        else:
            self.batch_engine.reset()
        prefix_last_logits: list[Any | None] = [None for _ in normalized]
        detail_events_by_row: list[list[dict[str, Any]]] = [[] for _ in normalized]
        nodes_by_row: list[list[CandidateNode]] = [[] for _ in normalized]
        statuses_by_row: list[dict[int, int]] = [{} for _ in normalized]
        candidate_ids_by_row: list[list[int]] = [[] for _ in normalized]
        next_node_ids = [0 for _ in normalized]

        for row_index, request in enumerate(normalized):
            batch_idx = int(request["batch_index"])
            prefix_ids = request["prefix_ids"]
            prefix_len = int(request["prefix_len"])
            input_ids = torch.tensor([prefix_ids], dtype=torch.long, device=device)
            position_ids = torch.arange(prefix_len, dtype=torch.long, device=device).unsqueeze(0)
            cache_seq_indices = torch.arange(prefix_len, dtype=torch.long, device=device)
            attention_mask = _causal_allow_mask(
                torch,
                query_seq_indices=cache_seq_indices,
                max_len=self.max_len,
                dtype=dtype,
                device=device,
            )
            prefill_start_ns = perf_counter_ns()
            logits = self.batch_engine.prefill(
                input_ids=input_ids,
                position_ids=position_ids,
                batch_idx=batch_idx,
                cache_seq_indices=cache_seq_indices,
                attention_mask=attention_mask,
            )
            prefill_end_ns = perf_counter_ns()
            prefix_last_logits[row_index] = logits[0, -1].detach()
            detail_events_by_row[row_index].append(
                {
                    "phase": "draft.batch_graph_prefill",
                    "start_ns": prefill_start_ns,
                    "end_ns": prefill_end_ns,
                    "duration_ms": _duration_ms(prefill_start_ns, prefill_end_ns),
                    "prefix_len": prefix_len,
                    "batch_size": len(normalized),
                    "batch_index": batch_idx,
                    "request_order_index": row_index,
                    "topk_batch_kind": "qwen3_batch_graph_prefill",
                    "request_id": request["request_id"],
                    "explicit_kv_cache": True,
                    "cuda_graph": True,
                }
            )

        for row_index, request in enumerate(normalized):
            max_depth = int(request["max_depth"])
            max_nodes = int(request["max_nodes"])
            max_branches = int(request["max_branches"])
            if max_depth <= 0 or max_nodes <= 0 or max_branches <= 0:
                continue
            logits = prefix_last_logits[row_index]
            if logits is None:
                continue
            root_topk = _topk_tokens(torch, logits, min(max_branches, max_nodes))
            incoming_roots = [
                {
                    "parent_id": None,
                    "token_id": int(candidate.token_id),
                    "depth": 1,
                    "draft_logprob": float(decay_factor) + float(candidate.logprob),
                    "draft_worker_id": request["runner_id"],
                }
                for candidate in root_topk
            ]
            kept_roots = _official_budget_children(
                nodes_by_row[row_index],
                incoming_roots,
                max_nodes=max_nodes,
                score_floor=score_floor,
            )
            detail_events_by_row[row_index].append(
                {
                    "phase": "draft.batch_graph_root_topk",
                    "start_ns": detail_events_by_row[row_index][-1]["start_ns"],
                    "end_ns": detail_events_by_row[row_index][-1]["end_ns"],
                    "duration_ms": detail_events_by_row[row_index][-1]["duration_ms"],
                    "prefix_len": int(request["prefix_len"]),
                    "depth": 0,
                    "batch_size": len(normalized),
                    "batch_index": int(request["batch_index"]),
                    "request_order_index": row_index,
                    "topk_batch_kind": "qwen3_batch_graph_root_topk",
                    "official_decay_factor": decay_factor,
                    "official_score_floor": score_floor,
                    "topk": [candidate.__dict__ for candidate in root_topk],
                }
            )
            for child in kept_roots:
                node = CandidateNode(
                    node_id=next_node_ids[row_index],
                    parent_id=None,
                    token_id=int(child["token_id"]),
                    depth=1,
                    draft_logprob=float(child["draft_logprob"]),
                    draft_worker_id=str(child["draft_worker_id"]),
                )
                nodes_by_row[row_index].append(node)
                statuses_by_row[row_index][int(node.node_id)] = 15
                candidate_ids_by_row[row_index].append(int(node.node_id))
                next_node_ids[row_index] += 1

        max_depth_all = max(int(request["max_depth"]) for request in normalized)
        for depth in range(1, max_depth_all):
            selected_by_row: list[list[CandidateNode]] = [[] for _ in normalized]
            for row_index, request in enumerate(normalized):
                if depth >= int(request["max_depth"]):
                    continue
                selected_ids = _top_candidate_ids(
                    nodes_by_row[row_index],
                    candidate_ids_by_row[row_index],
                    max_count=max_beams,
                )
                if not selected_ids:
                    continue
                selected_set = set(selected_ids)
                candidate_ids_by_row[row_index] = [
                    node_id
                    for node_id in candidate_ids_by_row[row_index]
                    if node_id not in selected_set
                ]
                selected_nodes = [_node_by_id(nodes_by_row[row_index], node_id) for node_id in selected_ids]
                selected_by_row[row_index] = selected_nodes
                for node in selected_nodes:
                    statuses_by_row[row_index][int(node.node_id)] = 10
            if not any(selected_by_row):
                break

            input_ids = torch.full((max_batch, max_beams), pad_token_id, dtype=torch.long, device=device)
            position_ids = torch.full((max_batch, max_beams), self.max_len - 1, dtype=torch.long, device=device)
            cache_seq_indices = torch.full((max_batch, max_beams), self.max_len - 1, dtype=torch.long, device=device)
            attention_mask = torch.zeros((max_batch, 1, max_beams, self.max_len), dtype=dtype, device=device)

            for row_index, selected_nodes in enumerate(selected_by_row):
                request = normalized[row_index]
                batch_idx = int(request["batch_index"])
                prefix_len = int(request["prefix_len"])
                tree_forward_nodes = [
                    TreeForwardNode(
                        node_id=int(tree_node.node_id),
                        parent_id=None if tree_node.parent_id is None else int(tree_node.parent_id),
                        token_id=int(tree_node.token_id),
                        depth=int(tree_node.depth),
                    )
                    for tree_node in nodes_by_row[row_index]
                ]
                for beam_index, node in enumerate(selected_nodes):
                    input_ids[batch_idx, beam_index] = int(node.token_id)
                    position_ids[batch_idx, beam_index] = prefix_len + int(node.depth) - 1
                    cache_seq_indices[batch_idx, beam_index] = prefix_len + _node_index(
                        nodes_by_row[row_index],
                        int(node.node_id),
                    )
                    _fill_tree_node_allow_mask(
                        attention_mask[batch_idx, 0, beam_index],
                        prefix_len=prefix_len,
                        node=TreeForwardNode(
                            node_id=int(node.node_id),
                            parent_id=None if node.parent_id is None else int(node.parent_id),
                            token_id=int(node.token_id),
                            depth=int(node.depth),
                        ),
                        node_index=_node_index(nodes_by_row[row_index], int(node.node_id)),
                        nodes=tree_forward_nodes,
                    )

            cache_batch_indices = torch.arange(max_batch, dtype=torch.long, device=device).repeat_interleave(max_beams)
            forward_start_ns = perf_counter_ns()
            logits = self.batch_engine.forward(
                input_ids=input_ids,
                position_ids=position_ids,
                cache_batch_indices=cache_batch_indices,
                cache_seq_indices=cache_seq_indices.flatten(),
                attention_mask=attention_mask,
            )
            forward_end_ns = perf_counter_ns()
            shared_batch_event_id = f"draft_batch_graph_topk_batch:{forward_start_ns}:{depth}:{len(normalized)}"

            for row_index, selected_nodes in enumerate(selected_by_row):
                if not selected_nodes:
                    continue
                request = normalized[row_index]
                batch_idx = int(request["batch_index"])
                max_nodes = int(request["max_nodes"])
                max_branches = int(request["max_branches"])
                incoming_children: list[dict[str, Any]] = []
                for beam_index, parent_node in enumerate(selected_nodes):
                    topk = _topk_tokens(torch, logits[batch_idx, beam_index], max_branches)
                    detail_events_by_row[row_index].append(
                        {
                            "phase": "draft.batch_graph_topk",
                            "start_ns": forward_start_ns,
                            "end_ns": forward_end_ns,
                            "duration_ms": _duration_ms(forward_start_ns, forward_end_ns) / max(1, len(normalized)),
                            "shared_duration_ms": _duration_ms(forward_start_ns, forward_end_ns),
                            "batch_size": len(normalized),
                            "batch_index": batch_idx,
                            "request_order_index": row_index,
                            "beam_index": beam_index,
                            "shared_batch_event_id": shared_batch_event_id,
                            "topk_batch_kind": "qwen3_batch_graph_frontier_topk",
                            "depth": depth,
                            "parent_node_id": int(parent_node.node_id),
                            "prefix_len": int(request["prefix_len"]) + int(parent_node.depth),
                            "official_decay_factor": decay_factor,
                            "official_score_floor": score_floor,
                            "explicit_kv_cache": True,
                            "cuda_graph": True,
                            "topk": [candidate.__dict__ for candidate in topk],
                        }
                    )
                    for candidate in topk:
                        incoming_children.append(
                            {
                                "parent_id": int(parent_node.node_id),
                                "token_id": int(candidate.token_id),
                                "depth": int(parent_node.depth) + 1,
                                "draft_logprob": float(parent_node.draft_logprob or 0.0)
                                + float(decay_factor)
                                + float(candidate.logprob),
                                "draft_worker_id": request["runner_id"],
                            }
                        )
                kept_children = _official_budget_children(
                    nodes_by_row[row_index],
                    incoming_children,
                    max_nodes=max_nodes,
                    score_floor=score_floor,
                )
                for child in kept_children:
                    if int(request["prefix_len"]) + len(nodes_by_row[row_index]) >= int(self.max_len):
                        break
                    node = CandidateNode(
                        node_id=next_node_ids[row_index],
                        parent_id=int(child["parent_id"]),
                        token_id=int(child["token_id"]),
                        depth=int(child["depth"]),
                        draft_logprob=float(child["draft_logprob"]),
                        draft_worker_id=str(child["draft_worker_id"]),
                    )
                    nodes_by_row[row_index].append(node)
                    statuses_by_row[row_index][int(node.node_id)] = 15
                    candidate_ids_by_row[row_index].append(int(node.node_id))
                    next_node_ids[row_index] += 1

        outputs: list[dict[str, Any]] = []
        for row_index, request in enumerate(normalized):
            batch_idx = int(request["batch_index"])
            max_nodes = int(request["max_nodes"])
            old_nodes = list(nodes_by_row[row_index])
            nodes = _trim_nodes_with_ancestors(nodes_by_row[row_index], max_nodes=max_nodes)
            budget_gathered = _gather_batch_tree_after_trim(
                torch,
                batch_engine=self.batch_engine,
                batch_idx=batch_idx,
                prefix_len=int(request["prefix_len"]),
                old_nodes=old_nodes,
                new_nodes=nodes,
                device=device,
                detail_events=detail_events_by_row[row_index],
                phase="draft.batch_graph_budget_gather",
            )
            kept_ids = {int(node.node_id) for node in nodes}
            statuses = {
                int(node_id): int(status)
                for node_id, status in statuses_by_row[row_index].items()
                if int(node_id) in kept_ids
            }
            tree = CandidateTree(root_prefix_len=int(request["prefix_len"]), nodes=nodes)
            tree.validate()
            outputs.append(
                {
                    "tree": tree,
                    "metadata": {
                        **dict(request["metadata"]),
                        "graph_tree_draft": True,
                        "official_batch_tree_draft": True,
                        "tree_draft_backend": "qwen3_batch_graph_official",
                        "draft_token_forward_events": detail_events_by_row[row_index],
                        "tree_node_statuses": {str(node_id): status for node_id, status in statuses.items()},
                        "max_graph_tokens": self.max_graph_tokens,
                        "max_graph_batch_size": self.max_graph_batch_size,
                        "official_budget_pruning": True,
                        "official_decay_factor": decay_factor,
                        "official_score_floor": score_floor,
                        "official_budget_kv_gather": bool(budget_gathered),
                        "explicit_kv_cache": True,
                        "cuda_graph": True,
                        "batch_index": batch_idx,
                        "official_draft_batch_index": batch_idx,
                        "request_order_index": row_index,
                        "official_draft_request_id": request["request_id"],
                        "batch_size": len(normalized),
                    },
                }
            )
        return outputs

    def grow_official_tree_batch_graph(self, requests: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Grow persistent official SpecEdge draft trees without full prefix prefill."""
        import torch

        if not requests:
            return []
        if self.batch_engine is None:
            raise Qwen3GraphBackendUnavailable("qwen3_graph official state grow requires BatchGraphEngine")
        if len(requests) > int(self.max_graph_batch_size):
            raise Qwen3GraphBackendUnavailable(
                f"qwen3_graph state grow batch size {len(requests)} exceeds captured max {self.max_graph_batch_size}"
            )

        normalized: list[dict[str, Any]] = []
        missing_persistent_row = False
        used_batch_indices: set[int] = set()
        for request_order_index, raw_request in enumerate(requests):
            prefix_ids = [int(token_id) for token_id in raw_request.get("prefix_ids", [])]
            if not prefix_ids:
                raise ValueError("qwen3_graph official state grow requires non-empty prefixes.")
            metadata = dict(raw_request.get("metadata") or {})
            max_depth = int(raw_request.get("max_depth", 0))
            max_branches = int(raw_request.get("max_branches", 0))
            max_nodes = int(raw_request.get("max_nodes", 0))
            if len(prefix_ids) + max(max_nodes, 0) > int(self.max_len):
                raise Qwen3GraphBackendUnavailable(
                    f"qwen3_graph official state grow length {len(prefix_ids) + max_nodes} exceeds cache max {self.max_len}"
                )
            if max_branches > int(self.max_graph_tokens):
                raise Qwen3GraphBackendUnavailable(
                    f"qwen3_graph max_branches {max_branches} exceeds captured max {self.max_graph_tokens}"
                )
            if max_nodes > int(self.max_graph_tokens):
                raise Qwen3GraphBackendUnavailable(
                    f"qwen3_graph max_nodes {max_nodes} exceeds captured max {self.max_graph_tokens}"
                )

            tree_payload = raw_request.get("tree")
            if isinstance(tree_payload, CandidateTree):
                tree = tree_payload
            elif tree_payload:
                tree = CandidateTree.from_dict(dict(tree_payload))
            else:
                tree = CandidateTree(root_prefix_len=len(prefix_ids), nodes=[])
            if tree.root_prefix_len != len(prefix_ids):
                raise ValueError("official state grow tree root_prefix_len must match prefix_ids length.")
            tree.validate()
            nodes = [
                CandidateNode(
                    node_id=int(node.node_id),
                    parent_id=None if node.parent_id is None else int(node.parent_id),
                    token_id=int(node.token_id),
                    depth=int(node.depth),
                    draft_logprob=node.draft_logprob,
                    draft_worker_id=str(node.draft_worker_id or raw_request.get("runner_id") or self.runner_id),
                )
                for node in tree.nodes
            ]
            statuses = _official_status_map(
                raw_request.get("tree_node_statuses") or metadata.get("tree_node_statuses") or {},
                nodes=nodes,
            )

            batch_index = raw_request.get("draft_batch_index")
            if batch_index is None:
                batch_index = metadata.get("official_draft_batch_index", metadata.get("batch_index"))
            if batch_index is None and raw_request.get("request_id") is not None:
                batch_index = self._official_draft_batch_indices.get(str(raw_request["request_id"]))
            if batch_index is None:
                missing_persistent_row = True
                batch_idx: int | None = None
            else:
                batch_idx = int(batch_index)
                if batch_idx < 0 or batch_idx >= int(self.max_graph_batch_size):
                    raise Qwen3GraphBackendUnavailable(
                        f"qwen3_graph official state grow batch index {batch_idx} exceeds captured batch size {self.max_graph_batch_size}"
                    )
                if batch_idx in used_batch_indices:
                    raise ValueError(f"Duplicate official draft batch index in grow batch: {batch_idx}")
                used_batch_indices.add(batch_idx)
                if raw_request.get("request_id") is not None:
                    self._official_draft_batch_indices[str(raw_request["request_id"])] = batch_idx

            normalized.append(
                {
                    "prefix_ids": prefix_ids,
                    "prefix_len": len(prefix_ids),
                    "nodes": nodes,
                    "statuses": statuses,
                    "needs_prefix_tail_forward": bool(raw_request.get("needs_prefix_tail_forward", False)),
                    "max_depth": max_depth,
                    "max_branches": max_branches,
                    "max_nodes": max_nodes,
                    "request_id": raw_request.get("request_id"),
                    "runner_id": str(raw_request.get("runner_id") or self.runner_id),
                    "metadata": metadata,
                    "batch_index": batch_idx,
                    "request_order_index": request_order_index,
                    "next_node_id": (max((int(node.node_id) for node in nodes), default=-1) + 1),
                }
            )

        if missing_persistent_row:
            fallback_results = self.generate_tree_topk_batch_graph(
                [
                    {
                        "prefix_ids": list(request["prefix_ids"]),
                        "max_depth": int(request["max_depth"]),
                        "max_branches": int(request["max_branches"]),
                        "max_nodes": int(request["max_nodes"]),
                        "request_id": request["request_id"],
                        "runner_id": request["runner_id"],
                        "metadata": {
                            **dict(request["metadata"]),
                            "official_state_grow_fallback": True,
                            "official_persistent_kv_reused": False,
                            "official_persistent_kv_reuse_reason": "missing_draft_batch_index",
                        },
                    }
                    for request in normalized
                ]
            )
            for result in fallback_results:
                result["metadata"] = {
                    **dict(result.get("metadata") or {}),
                    "official_state_grow": True,
                    "official_state_grow_fallback": True,
                    "official_persistent_kv_reused": False,
                    "official_persistent_kv_reuse_reason": "missing_draft_batch_index",
                    "official_needs_prefix_tail_forward": False,
                }
            return fallback_results

        pad_token_id = _pad_token_id(self.tokenizer, self.model)
        max_batch = int(self.max_graph_batch_size)
        max_beams = int(self.max_graph_tokens)
        dtype = self.model.dtype
        device = self.device
        score_floor = float(normalized[0]["metadata"].get("official_score_floor", -10.0))
        decay_factor = float(normalized[0]["metadata"].get("official_decay_factor", math.log(0.9)))
        detail_events_by_request: list[list[dict[str, Any]]] = [[] for _ in normalized]

        max_depth_all = max(int(request["max_depth"]) for request in normalized)
        for grow_step in range(max(0, max_depth_all)):
            selected_by_request: list[list[dict[str, Any]]] = [[] for _ in normalized]
            for request_index, request in enumerate(normalized):
                max_depth = int(request["max_depth"])
                if max_depth <= 0:
                    continue
                sources: list[dict[str, Any]] = []
                if bool(request["needs_prefix_tail_forward"]):
                    sources.append(
                        {
                            "kind": "prefix_tail",
                            "token_id": int(request["prefix_ids"][-1]),
                            "score": 0.0,
                            "node_id": -1,
                            "depth": 0,
                        }
                    )
                for node in request["nodes"]:
                    if int(request["statuses"].get(int(node.node_id), 15)) != 15:
                        continue
                    if int(node.depth) >= max_depth:
                        continue
                    sources.append(
                        {
                            "kind": "node",
                            "node": node,
                            "token_id": int(node.token_id),
                            "score": float("-inf") if node.draft_logprob is None else float(node.draft_logprob),
                            "node_id": int(node.node_id),
                            "depth": int(node.depth),
                        }
                    )
                sources.sort(key=lambda item: (float(item["score"]), -int(item["node_id"])), reverse=True)
                selected = sources[:max_beams]
                if not selected:
                    continue
                for source in selected:
                    if source["kind"] == "prefix_tail":
                        request["needs_prefix_tail_forward"] = False
                    else:
                        request["statuses"][int(source["node"].node_id)] = 10
                selected_by_request[request_index] = selected
            if not any(selected_by_request):
                break

            input_ids = torch.full((max_batch, max_beams), pad_token_id, dtype=torch.long, device=device)
            position_ids = torch.full((max_batch, max_beams), self.max_len - 1, dtype=torch.long, device=device)
            cache_seq_indices = torch.full((max_batch, max_beams), self.max_len - 1, dtype=torch.long, device=device)
            attention_mask = torch.zeros((max_batch, 1, max_beams, self.max_len), dtype=dtype, device=device)

            for request_index, selected_sources in enumerate(selected_by_request):
                if not selected_sources:
                    continue
                request = normalized[request_index]
                batch_idx = int(request["batch_index"])
                prefix_len = int(request["prefix_len"])
                tree_forward_nodes = [
                    TreeForwardNode(
                        node_id=int(tree_node.node_id),
                        parent_id=None if tree_node.parent_id is None else int(tree_node.parent_id),
                        token_id=int(tree_node.token_id),
                        depth=int(tree_node.depth),
                    )
                    for tree_node in request["nodes"]
                ]
                for beam_index, source in enumerate(selected_sources):
                    input_ids[batch_idx, beam_index] = int(source["token_id"])
                    if source["kind"] == "prefix_tail":
                        position_ids[batch_idx, beam_index] = prefix_len - 1
                        cache_seq_indices[batch_idx, beam_index] = prefix_len - 1
                        attention_mask[batch_idx, 0, beam_index, :prefix_len] = 1
                    else:
                        node = source["node"]
                        node_index = _node_index(request["nodes"], int(node.node_id))
                        position_ids[batch_idx, beam_index] = prefix_len + int(node.depth) - 1
                        cache_seq_indices[batch_idx, beam_index] = prefix_len + node_index
                        _fill_tree_node_allow_mask(
                            attention_mask[batch_idx, 0, beam_index],
                            prefix_len=prefix_len,
                            node=TreeForwardNode(
                                node_id=int(node.node_id),
                                parent_id=None if node.parent_id is None else int(node.parent_id),
                                token_id=int(node.token_id),
                                depth=int(node.depth),
                            ),
                            node_index=node_index,
                            nodes=tree_forward_nodes,
                        )

            cache_batch_indices = torch.arange(max_batch, dtype=torch.long, device=device).repeat_interleave(max_beams)
            forward_start_ns = perf_counter_ns()
            logits = self.batch_engine.forward(
                input_ids=input_ids,
                position_ids=position_ids,
                cache_batch_indices=cache_batch_indices,
                cache_seq_indices=cache_seq_indices.flatten(),
                attention_mask=attention_mask,
            )
            forward_end_ns = perf_counter_ns()
            shared_batch_event_id = f"draft_batch_graph_official_grow:{forward_start_ns}:{grow_step}:{len(normalized)}"

            for request_index, selected_sources in enumerate(selected_by_request):
                if not selected_sources:
                    continue
                request = normalized[request_index]
                batch_idx = int(request["batch_index"])
                max_nodes = int(request["max_nodes"])
                max_branches = int(request["max_branches"])
                incoming_children: list[dict[str, Any]] = []
                for beam_index, source in enumerate(selected_sources):
                    topk = _topk_tokens(torch, logits[batch_idx, beam_index], max_branches)
                    parent_node = source.get("node")
                    parent_node_id = None if parent_node is None else int(parent_node.node_id)
                    parent_depth = 0 if parent_node is None else int(parent_node.depth)
                    parent_logprob = 0.0 if parent_node is None else float(parent_node.draft_logprob or 0.0)
                    detail_events_by_request[request_index].append(
                        {
                            "phase": "draft.batch_graph_official_grow",
                            "start_ns": forward_start_ns,
                            "end_ns": forward_end_ns,
                            "duration_ms": _duration_ms(forward_start_ns, forward_end_ns) / max(1, len(normalized)),
                            "shared_duration_ms": _duration_ms(forward_start_ns, forward_end_ns),
                            "batch_size": len(normalized),
                            "batch_index": batch_idx,
                            "request_order_index": int(request["request_order_index"]),
                            "beam_index": beam_index,
                            "shared_batch_event_id": shared_batch_event_id,
                            "topk_batch_kind": "qwen3_batch_graph_official_grow",
                            "grow_step": grow_step,
                            "source_kind": str(source["kind"]),
                            "parent_node_id": parent_node_id,
                            "prefix_len": int(request["prefix_len"]) + parent_depth,
                            "official_decay_factor": decay_factor,
                            "official_score_floor": score_floor,
                            "official_persistent_kv_reused": True,
                            "explicit_kv_cache": True,
                            "cuda_graph": True,
                            "topk": [candidate.__dict__ for candidate in topk],
                        }
                    )
                    for candidate in topk:
                        incoming_children.append(
                            {
                                "parent_id": parent_node_id,
                                "token_id": int(candidate.token_id),
                                "depth": parent_depth + 1,
                                "draft_logprob": parent_logprob + float(decay_factor) + float(candidate.logprob),
                                "draft_worker_id": request["runner_id"],
                            }
                        )
                kept_children = _official_budget_children(
                    request["nodes"],
                    incoming_children,
                    max_nodes=max_nodes,
                    score_floor=score_floor,
                )
                for child in kept_children:
                    if int(request["prefix_len"]) + len(request["nodes"]) >= int(self.max_len):
                        break
                    node = CandidateNode(
                        node_id=int(request["next_node_id"]),
                        parent_id=None if child["parent_id"] is None else int(child["parent_id"]),
                        token_id=int(child["token_id"]),
                        depth=int(child["depth"]),
                        draft_logprob=float(child["draft_logprob"]),
                        draft_worker_id=str(child["draft_worker_id"]),
                    )
                    request["nodes"].append(node)
                    request["statuses"][int(node.node_id)] = 15
                    request["next_node_id"] = int(request["next_node_id"]) + 1

                if len(request["nodes"]) > max_nodes:
                    old_nodes = list(request["nodes"])
                    trimmed = _trim_nodes_with_ancestors(request["nodes"], max_nodes=max_nodes)
                    request_index_for_events = int(request["request_order_index"])
                    _gather_batch_tree_after_trim(
                        torch,
                        batch_engine=self.batch_engine,
                        batch_idx=int(request["batch_index"]),
                        prefix_len=int(request["prefix_len"]),
                        old_nodes=old_nodes,
                        new_nodes=trimmed,
                        device=device,
                        detail_events=detail_events_by_request[request_index_for_events],
                        phase="draft.batch_graph_official_grow_budget_gather",
                    )
                    kept_ids = {int(node.node_id) for node in trimmed}
                    request["nodes"] = trimmed
                    request["statuses"] = {
                        int(node_id): int(status)
                        for node_id, status in request["statuses"].items()
                        if int(node_id) in kept_ids
                    }

        outputs: list[dict[str, Any]] = []
        for request in normalized:
            max_nodes = int(request["max_nodes"])
            old_nodes = list(request["nodes"])
            nodes = _trim_nodes_with_ancestors(request["nodes"], max_nodes=max_nodes)
            request_index = int(request["request_order_index"])
            budget_gathered = _gather_batch_tree_after_trim(
                torch,
                batch_engine=self.batch_engine,
                batch_idx=int(request["batch_index"]),
                prefix_len=int(request["prefix_len"]),
                old_nodes=old_nodes,
                new_nodes=nodes,
                device=device,
                detail_events=detail_events_by_request[request_index],
                phase="draft.batch_graph_official_grow_budget_gather",
            )
            kept_ids = {int(node.node_id) for node in nodes}
            statuses = {
                int(node_id): int(status)
                for node_id, status in request["statuses"].items()
                if int(node_id) in kept_ids
            }
            tree = CandidateTree(root_prefix_len=int(request["prefix_len"]), nodes=nodes)
            tree.validate()
            outputs.append(
                {
                    "tree": tree,
                    "metadata": {
                        **dict(request["metadata"]),
                        "graph_tree_draft": True,
                        "official_batch_tree_draft": True,
                        "official_state_grow": True,
                        "official_state_grow_fallback": False,
                        "official_persistent_kv_reused": True,
                        "official_needs_prefix_tail_forward": bool(request["needs_prefix_tail_forward"]),
                        "tree_draft_backend": "qwen3_batch_graph_official_grow",
                        "draft_token_forward_events": detail_events_by_request[request_index],
                        "tree_node_statuses": {str(node_id): status for node_id, status in statuses.items()},
                        "max_graph_tokens": self.max_graph_tokens,
                        "max_graph_batch_size": self.max_graph_batch_size,
                        "official_budget_pruning": True,
                        "official_decay_factor": decay_factor,
                        "official_score_floor": score_floor,
                        "official_budget_kv_gather": bool(budget_gathered),
                        "explicit_kv_cache": True,
                        "cuda_graph": True,
                        "batch_index": int(request["batch_index"]),
                        "official_draft_batch_index": int(request["batch_index"]),
                        "official_draft_request_id": request["request_id"],
                        "batch_size": len(normalized),
                    },
                }
            )
        return outputs

    def generate_official_proactive_graph(self, request: dict[str, Any]) -> dict[str, Any] | None:
        """Generate official proactive POST_* nodes in-place on the draft batch KV row."""
        import torch

        if self.batch_engine is None:
            return None
        prefix_ids = [int(token_id) for token_id in request.get("prefix_ids", [])]
        if not prefix_ids:
            raise ValueError("qwen3_graph official proactive requires a non-empty prefix.")
        tree_payload = request.get("tree")
        if isinstance(tree_payload, CandidateTree):
            tree = tree_payload
        elif tree_payload:
            tree = CandidateTree.from_dict(dict(tree_payload))
        else:
            return None
        if tree.root_prefix_len != len(prefix_ids):
            raise ValueError("official proactive tree root_prefix_len must match prefix_ids length.")
        tree.validate()
        if not tree.nodes:
            return None

        metadata = dict(request.get("metadata") or {})
        batch_index = request.get("draft_batch_index")
        if batch_index is None:
            batch_index = metadata.get("official_draft_batch_index", metadata.get("batch_index"))
        if batch_index is None and request.get("request_id") is not None:
            batch_index = self._official_draft_batch_indices.get(str(request["request_id"]))
        if batch_index is None:
            return {
                "metadata": {
                    **metadata,
                    "official_proactive_graph": False,
                    "official_persistent_kv_reused": False,
                    "official_persistent_kv_reuse_reason": "missing_draft_batch_index",
                }
            }
        batch_idx = int(batch_index)
        if batch_idx < 0 or batch_idx >= int(self.max_graph_batch_size):
            raise Qwen3GraphBackendUnavailable(
                f"qwen3_graph official proactive batch index {batch_idx} exceeds captured batch size {self.max_graph_batch_size}"
            )
        if request.get("request_id") is not None:
            self._official_draft_batch_indices[str(request["request_id"])] = batch_idx

        max_depth = int(request.get("max_depth", 0))
        max_branches = int(request.get("max_branches", 0))
        max_nodes = int(request.get("max_nodes", 0))
        max_leaf_beams = int(request.get("max_leaf_beams", self.max_graph_tokens))
        root_top_k = int(request.get("root_top_k", 1))
        decay_factor = float(request.get("decay_factor", metadata.get("official_proactive_decay_factor", math.log(0.95))))
        runner_id = str(request.get("runner_id") or self.runner_id)
        if max_nodes <= 0 or max_leaf_beams <= 0 or root_top_k <= 0:
            return None
        if max_branches > int(self.max_graph_tokens):
            raise Qwen3GraphBackendUnavailable(
                f"qwen3_graph proactive max_branches {max_branches} exceeds captured max {self.max_graph_tokens}"
            )
        if len(prefix_ids) + len(tree.nodes) + max_nodes > int(self.max_len):
            raise Qwen3GraphBackendUnavailable(
                f"qwen3_graph proactive tree length {len(prefix_ids) + len(tree.nodes) + max_nodes} exceeds cache max {self.max_len}"
            )

        nodes = [
            CandidateNode(
                node_id=int(node.node_id),
                parent_id=None if node.parent_id is None else int(node.parent_id),
                token_id=int(node.token_id),
                depth=int(node.depth),
                draft_logprob=node.draft_logprob,
                draft_worker_id=str(node.draft_worker_id or runner_id),
            )
            for node in tree.nodes
        ]
        statuses = _official_status_map(
            request.get("tree_node_statuses") or metadata.get("tree_node_statuses") or {},
            nodes=nodes,
        )
        children_by_parent = tree.children_by_parent()
        leaves = [node for node in nodes if int(node.node_id) not in children_by_parent]
        if not leaves:
            return None
        leaves.sort(
            key=lambda node: (
                float("-inf") if node.draft_logprob is None else float(node.draft_logprob),
                -int(node.node_id),
            ),
            reverse=True,
        )
        selected_leaves = leaves[: min(max_leaf_beams, int(self.max_graph_tokens))]

        pad_token_id = _pad_token_id(self.tokenizer, self.model)
        max_batch = int(self.max_graph_batch_size)
        max_beams = int(self.max_graph_tokens)
        dtype = self.model.dtype
        device = self.device
        detail_events: list[dict[str, Any]] = []

        input_ids = torch.full((max_batch, max_beams), pad_token_id, dtype=torch.long, device=device)
        position_ids = torch.full((max_batch, max_beams), self.max_len - 1, dtype=torch.long, device=device)
        cache_seq_indices = torch.full((max_batch, max_beams), self.max_len - 1, dtype=torch.long, device=device)
        prefix_len = len(prefix_ids)
        attention_mask = torch.zeros((max_batch, 1, max_beams, self.max_len), dtype=dtype, device=device)
        tree_forward_nodes = [
            TreeForwardNode(
                node_id=int(node.node_id),
                parent_id=None if node.parent_id is None else int(node.parent_id),
                token_id=int(node.token_id),
                depth=int(node.depth),
            )
            for node in nodes
        ]
        for beam_index, node in enumerate(selected_leaves):
            node_index = _node_index(nodes, int(node.node_id))
            input_ids[batch_idx, beam_index] = int(node.token_id)
            position_ids[batch_idx, beam_index] = prefix_len + int(node.depth) - 1
            cache_seq_indices[batch_idx, beam_index] = prefix_len + node_index
            _fill_tree_node_allow_mask(
                attention_mask[batch_idx, 0, beam_index],
                prefix_len=prefix_len,
                node=TreeForwardNode(
                    node_id=int(node.node_id),
                    parent_id=None if node.parent_id is None else int(node.parent_id),
                    token_id=int(node.token_id),
                    depth=int(node.depth),
                ),
                node_index=node_index,
                nodes=tree_forward_nodes,
            )

        cache_batch_indices = torch.arange(max_batch, dtype=torch.long, device=device).repeat_interleave(max_beams)
        select_start_ns = perf_counter_ns()
        logits = self.batch_engine.forward(
            input_ids=input_ids,
            position_ids=position_ids,
            cache_batch_indices=cache_batch_indices,
            cache_seq_indices=cache_seq_indices.flatten(),
            attention_mask=attention_mask,
        )
        select_end_ns = perf_counter_ns()
        best: tuple[float, int, int, CandidateNode, int, list[int]] | None = None
        nodes_by_id = {int(node.node_id): node for node in nodes}
        for leaf_order, leaf in enumerate(selected_leaves):
            leaf_score = float(leaf.draft_logprob or 0.0)
            leaf_path = _candidate_path_tokens(leaf, nodes_by_id)
            topk = _topk_tokens(torch, logits[batch_idx, leaf_order], root_top_k)
            detail_events.append(
                {
                    "phase": "draft.official_proactive_root",
                    "start_ns": select_start_ns,
                    "end_ns": select_end_ns,
                    "duration_ms": _duration_ms(select_start_ns, select_end_ns) / max(1, len(selected_leaves)),
                    "shared_duration_ms": _duration_ms(select_start_ns, select_end_ns),
                    "batch_index": batch_idx,
                    "leaf_node_id": int(leaf.node_id),
                    "leaf_path": list(leaf_path),
                    "topk_batch_kind": "qwen3_batch_graph_official_proactive_root",
                    "official_persistent_kv_reused": True,
                    "explicit_kv_cache": True,
                    "cuda_graph": True,
                    "topk": [candidate.__dict__ for candidate in topk],
                }
            )
            for candidate in topk:
                score = leaf_score + float(decay_factor) + float(candidate.logprob)
                key = (score, -leaf_order, -int(candidate.rank), leaf, int(candidate.token_id), leaf_path)
                if best is None or key[:3] > best[:3]:
                    best = key
        if best is None:
            return None

        root_logprob, _leaf_order, _rank_order, parent_node, root_token_id, leaf_path = best
        prompt_len = int(request.get("prompt_len", len(prefix_ids)))
        max_new_tokens = int(request.get("max_new_tokens", 10**9))
        prospective_new_tokens = (len(prefix_ids) + len(leaf_path) + 1) - prompt_len
        max_depth = min(max_depth, max(0, max_new_tokens - int(prospective_new_tokens)))
        next_node_id = max((int(node.node_id) for node in nodes), default=-1) + 1
        root_node = CandidateNode(
            node_id=next_node_id,
            parent_id=int(parent_node.node_id),
            token_id=int(root_token_id),
            depth=int(parent_node.depth) + 1,
            draft_logprob=float(root_logprob),
            draft_worker_id=runner_id,
        )
        nodes.append(root_node)
        statuses[int(root_node.node_id)] = 20
        proactive_ids: list[int] = [int(root_node.node_id)]
        next_node_id += 1

        for grow_step in range(max(0, max_depth)):
            if max_branches <= 0:
                break
            candidates = [
                node
                for node in nodes
                if int(node.node_id) in proactive_ids and int(statuses.get(int(node.node_id), 15)) == 20
            ]
            candidates.sort(
                key=lambda node: (
                    float("-inf") if node.draft_logprob is None else float(node.draft_logprob),
                    -int(node.node_id),
                ),
                reverse=True,
            )
            selected = candidates[:max_beams]
            if not selected:
                break

            input_ids = torch.full((max_batch, max_beams), pad_token_id, dtype=torch.long, device=device)
            position_ids = torch.full((max_batch, max_beams), self.max_len - 1, dtype=torch.long, device=device)
            cache_seq_indices = torch.full((max_batch, max_beams), self.max_len - 1, dtype=torch.long, device=device)
            attention_mask = torch.zeros((max_batch, 1, max_beams, self.max_len), dtype=dtype, device=device)
            tree_forward_nodes = [
                TreeForwardNode(
                    node_id=int(node.node_id),
                    parent_id=None if node.parent_id is None else int(node.parent_id),
                    token_id=int(node.token_id),
                    depth=int(node.depth),
                )
                for node in nodes
            ]
            for beam_index, node in enumerate(selected):
                node_index = _node_index(nodes, int(node.node_id))
                input_ids[batch_idx, beam_index] = int(node.token_id)
                position_ids[batch_idx, beam_index] = prefix_len + int(node.depth) - 1
                cache_seq_indices[batch_idx, beam_index] = prefix_len + node_index
                _fill_tree_node_allow_mask(
                    attention_mask[batch_idx, 0, beam_index],
                    prefix_len=prefix_len,
                    node=TreeForwardNode(
                        node_id=int(node.node_id),
                        parent_id=None if node.parent_id is None else int(node.parent_id),
                        token_id=int(node.token_id),
                        depth=int(node.depth),
                    ),
                    node_index=node_index,
                    nodes=tree_forward_nodes,
                )

            forward_start_ns = perf_counter_ns()
            logits = self.batch_engine.forward(
                input_ids=input_ids,
                position_ids=position_ids,
                cache_batch_indices=cache_batch_indices,
                cache_seq_indices=cache_seq_indices.flatten(),
                attention_mask=attention_mask,
            )
            forward_end_ns = perf_counter_ns()
            incoming_children: list[dict[str, Any]] = []
            for beam_index, parent in enumerate(selected):
                statuses[int(parent.node_id)] = 25
                topk = _topk_tokens(torch, logits[batch_idx, beam_index], max_branches)
                detail_events.append(
                    {
                        "phase": "draft.official_proactive_grow",
                        "start_ns": forward_start_ns,
                        "end_ns": forward_end_ns,
                        "duration_ms": _duration_ms(forward_start_ns, forward_end_ns) / max(1, len(selected)),
                        "shared_duration_ms": _duration_ms(forward_start_ns, forward_end_ns),
                        "batch_index": batch_idx,
                        "beam_index": beam_index,
                        "grow_step": grow_step,
                        "parent_node_id": int(parent.node_id),
                        "topk_batch_kind": "qwen3_batch_graph_official_proactive_grow",
                        "official_persistent_kv_reused": True,
                        "explicit_kv_cache": True,
                        "cuda_graph": True,
                        "topk": [candidate.__dict__ for candidate in topk],
                    }
                )
                for candidate in topk:
                    incoming_children.append(
                        {
                            "parent_id": int(parent.node_id),
                            "token_id": int(candidate.token_id),
                            "depth": int(parent.depth) + 1,
                            "draft_logprob": float(parent.draft_logprob or 0.0)
                            + float(decay_factor)
                            + float(candidate.logprob),
                            "draft_worker_id": runner_id,
                        }
                    )
            existing_proactive_nodes = [node for node in nodes if int(node.node_id) in proactive_ids]
            kept_children = _official_budget_children(
                existing_proactive_nodes,
                incoming_children,
                max_nodes=max_nodes,
                score_floor=float("-inf"),
            )
            for child_spec in kept_children:
                if len(prefix_ids) + len(nodes) >= int(self.max_len):
                    raise Qwen3GraphBackendUnavailable(
                        f"qwen3_graph proactive tree length exceeds cache max {self.max_len}"
                    )
                child = CandidateNode(
                    node_id=next_node_id,
                    parent_id=int(child_spec["parent_id"]),
                    token_id=int(child_spec["token_id"]),
                    depth=int(child_spec["depth"]),
                    draft_logprob=float(child_spec["draft_logprob"]),
                    draft_worker_id=str(child_spec["draft_worker_id"]),
                )
                nodes.append(child)
                statuses[int(child.node_id)] = 20
                proactive_ids.append(int(child.node_id))
                next_node_id += 1

        descendants = [
            node
            for node in nodes
            if int(node.node_id) in proactive_ids and int(node.node_id) != int(root_node.node_id)
        ]
        id_map = {int(node.node_id): index for index, node in enumerate(descendants)}
        subtree_nodes = [
            CandidateNode(
                node_id=id_map[int(node.node_id)],
                parent_id=None if int(node.parent_id) == int(root_node.node_id) else id_map[int(node.parent_id)],
                token_id=int(node.token_id),
                depth=max(1, int(node.depth) - int(root_node.depth)),
                draft_logprob=node.draft_logprob,
                draft_worker_id=str(node.draft_worker_id),
            )
            for node in descendants
        ]
        subtree = CandidateTree(root_prefix_len=len(prefix_ids) + len(leaf_path) + 1, nodes=subtree_nodes)
        subtree.validate()
        subtree_statuses = {
            str(id_map[int(node.node_id)]): _normal_official_status_int(int(statuses.get(int(node.node_id), 20)))
            for node in descendants
        }
        return {
            "parent_node_id": int(parent_node.node_id),
            "root_token_id": int(root_token_id),
            "root_logprob": float(root_logprob),
            "root_status": int(statuses.get(int(root_node.node_id), 20)),
            "leaf_path": list(leaf_path),
            "subtree": subtree,
            "subtree_statuses": subtree_statuses,
            "metadata": {
                **metadata,
                "official_proactive_graph": True,
                "official_persistent_kv_reused": True,
                "official_proactive_parent_node_id": int(parent_node.node_id),
                "official_proactive_root_token_id": int(root_token_id),
                "official_proactive_root_status": int(statuses.get(int(root_node.node_id), 20)),
                "official_proactive_leaf_path": list(leaf_path),
                "official_proactive_budget_pruning": True,
                "draft_token_forward_events": detail_events,
                "tree_draft_backend": "qwen3_batch_graph_official_proactive",
                "official_draft_batch_index": batch_idx,
                "explicit_kv_cache": True,
                "cuda_graph": True,
            },
        }

    def official_specedge_commit_acceptance(
        self,
        *,
        request_id: str,
        batch_index: int | None,
        source_seq_indices: list[int],
        dest_seq_indices: list[int],
        prefix_ids: list[int],
        retained_tree: dict[str, Any] | None = None,
        reused_proactive_tree: bool = False,
    ) -> dict[str, Any]:
        """Apply official accept gather to the draft BatchGraphEngine KV cache."""
        if self.batch_engine is None:
            return {"official_draft_kv_gather": False, "reason": "no_batch_engine"}
        if batch_index is None:
            batch_index = self._official_draft_batch_indices.get(str(request_id))
        if batch_index is None:
            return {"official_draft_kv_gather": False, "reason": "unknown_batch_index"}
        if not source_seq_indices:
            return {"official_draft_kv_gather": False, "reason": "empty_source_indices"}
        if len(source_seq_indices) != len(dest_seq_indices):
            raise ValueError("official_specedge_commit_acceptance requires matching source/dest index lengths.")
        import torch

        src = torch.tensor([int(index) for index in source_seq_indices], dtype=torch.long, device=self.device)
        dst = torch.tensor([int(index) for index in dest_seq_indices], dtype=torch.long, device=self.device)
        self.batch_engine.gather(int(batch_index), src, dst)
        self._official_draft_batch_indices[str(request_id)] = int(batch_index)
        return {
            "official_draft_kv_gather": True,
            "request_id": str(request_id),
            "batch_index": int(batch_index),
            "source_seq_indices": [int(index) for index in source_seq_indices],
            "dest_seq_indices": [int(index) for index in dest_seq_indices],
            "prefix_len": len(prefix_ids),
            "retained_tree_node_count": 0 if retained_tree is None else len(retained_tree.get("nodes", [])),
            "reused_proactive_tree": bool(reused_proactive_tree),
        }

    def commit_greedy_draft_acceptance(
        self,
        *,
        request_id: str,
        runner_id: str | None,
        prefix_ids: list[int],
        draft_tokens: list[int],
        accepted_tokens: list[int],
        bonus_token: int | None,
    ) -> dict[str, Any]:
        """Retarget the linear greedy draft KV cache to the accepted prefix."""
        import torch

        with self._graph_lock:
            runner_id = str(runner_id or self.runner_id)
            cache_key = _greedy_draft_cache_key(request_id=request_id, runner_id=runner_id)
            cached = self._greedy_draft_cache
            if cached is None:
                return {"greedy_draft_accept_cache_commit": False, "reason": "no_greedy_cache"}
            cached_tokens = tuple(int(token_id) for token_id in cached.get("tokens") or ())
            proposal_tokens = tuple(
                [*[int(token_id) for token_id in prefix_ids], *[int(token_id) for token_id in draft_tokens]]
            )
            if str(cached.get("cache_key")) != cache_key:
                return {"greedy_draft_accept_cache_commit": False, "reason": "cache_key_mismatch"}
            if tuple(cached_tokens[: len(prefix_ids)]) != tuple(int(token_id) for token_id in prefix_ids):
                self._clear_greedy_draft_cache()
                return {"greedy_draft_accept_cache_commit": False, "reason": "prefix_tokens_mismatch"}
            shared_proposal_cache_len = min(len(cached_tokens), len(proposal_tokens))
            if tuple(cached_tokens[:shared_proposal_cache_len]) != tuple(
                proposal_tokens[:shared_proposal_cache_len]
            ):
                return {
                    "greedy_draft_accept_cache_commit": False,
                    "reason": "proposal_tokens_mismatch",
                    "cached_token_count": len(cached_tokens),
                    "proposal_token_count": len(proposal_tokens),
                }

            accepted = [int(token_id) for token_id in accepted_tokens]
            draft_prefix = [int(token_id) for token_id in draft_tokens[: len(accepted)]]
            if accepted != draft_prefix:
                self._clear_greedy_draft_cache()
                return {"greedy_draft_accept_cache_commit": False, "reason": "accepted_tokens_mismatch"}

            committed_tokens = [*[int(token_id) for token_id in prefix_ids], *accepted]
            if bonus_token is not None:
                committed_tokens.append(int(bonus_token))
            elif len(accepted) != len(draft_tokens):
                self._clear_greedy_draft_cache()
                return {"greedy_draft_accept_cache_commit": False, "reason": "partial_accept_without_bonus"}
            if len(committed_tokens) >= int(self.max_len):
                self._clear_greedy_draft_cache()
                return {"greedy_draft_accept_cache_commit": False, "reason": "max_len_exceeded"}

            common_prefix_len = _common_prefix_len(cached_tokens, committed_tokens)
            if common_prefix_len < len(prefix_ids):
                self._clear_greedy_draft_cache()
                return {
                    "greedy_draft_accept_cache_commit": False,
                    "reason": "committed_prefix_mismatch",
                    "common_prefix_len": common_prefix_len,
                }
            cache_events: list[dict[str, Any]] = []
            if tuple(committed_tokens) == cached_tokens:
                next_logits = cached.get("next_logits")
                if next_logits is None:
                    self._clear_greedy_draft_cache()
                    return {"greedy_draft_accept_cache_commit": False, "reason": "missing_next_logits"}
            else:
                replay_start = common_prefix_len
                replay_tokens = committed_tokens[replay_start:]
                if replay_tokens:
                    next_logits = None
                    for offset, token_id in enumerate(replay_tokens):
                        seq_index = replay_start + offset
                        next_logits, cache_event = self._forward_greedy_cache_token(
                            torch,
                            token_id=int(token_id),
                            seq_index=seq_index,
                            event_index=max(0, seq_index - len(prefix_ids)),
                            prefix_len=seq_index,
                        )
                        cache_events.append(cache_event)
                elif committed_tokens:
                    seq_index = len(committed_tokens) - 1
                    next_logits, cache_event = self._forward_greedy_cache_token(
                        torch,
                        token_id=int(committed_tokens[-1]),
                        seq_index=seq_index,
                        event_index=max(0, seq_index - len(prefix_ids)),
                        prefix_len=seq_index,
                    )
                    cache_events.append(cache_event)
                else:
                    self._clear_greedy_draft_cache()
                    return {"greedy_draft_accept_cache_commit": False, "reason": "empty_committed_prefix"}

            self._greedy_draft_cache = {
                "cache_key": cache_key,
                "tokens": tuple(committed_tokens),
                "next_logits": next_logits.detach(),
                "request_id": request_id,
                "runner_id": runner_id,
            }
            return {
                "greedy_draft_accept_cache_commit": True,
                "request_id": str(request_id),
                "runner_id": runner_id,
                "accepted_token_count": len(accepted),
                "bonus_token": None if bonus_token is None else int(bonus_token),
                "cache_token_count": len(committed_tokens),
                "cached_token_count_before": len(cached_tokens),
                "common_prefix_len": common_prefix_len,
                "retargeted_greedy_cache": tuple(committed_tokens) != cached_tokens,
                "cache_seed_event": cache_events[-1] if cache_events else None,
                "cache_seed_events": cache_events,
            }

    def commit_target_tree_acceptance(
        self,
        *,
        request_id: str,
        proposal_id: str | None,
        prefix_ids: list[int],
        accepted_tokens: list[int],
        bonus_token: int | None,
        accepted_node_ids: list[int] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Advance the target verifier KV session after tree acceptance is known."""
        import torch

        with self._graph_lock:
            metadata = {**dict(metadata or {}), "request_id": str(request_id)}
            if proposal_id is not None:
                metadata["proposal_id"] = str(proposal_id)
            cache_key = _tree_target_session_cache_key(request_id=request_id, metadata=metadata)
            prefix_tuple = tuple(int(token_id) for token_id in prefix_ids)
            cached = self._target_session_cache
            if cached is None:
                return {"target_session_cache_commit": False, "reason": "no_target_session_cache"}
            if str(cached.get("cache_key")) != cache_key:
                return {
                    "target_session_cache_commit": False,
                    "reason": "cache_key_mismatch",
                    "target_session_cache_key": cache_key,
                    "cached_key": str(cached.get("cache_key")),
                }
            cached_tokens = tuple(int(token_id) for token_id in cached.get("tokens") or ())
            if cached_tokens != prefix_tuple:
                self._clear_target_session_cache()
                return {
                    "target_session_cache_commit": False,
                    "reason": "prefix_tokens_not_exact",
                    "cached_token_count": len(cached_tokens),
                    "prefix_token_count": len(prefix_tuple),
                }

            committed_tokens = [
                *[int(token_id) for token_id in prefix_ids],
                *[int(token_id) for token_id in accepted_tokens],
            ]
            if bonus_token is not None:
                committed_tokens.append(int(bonus_token))
            if len(committed_tokens) >= int(self.max_len):
                self._clear_target_session_cache()
                return {"target_session_cache_commit": False, "reason": "max_len_exceeded"}

            next_logits = cached.get("next_logits")
            cache_events: list[dict[str, Any]] = []
            accepted_count = len([int(token_id) for token_id in accepted_tokens])
            accepted_node_id_list = [int(node_id) for node_id in list(accepted_node_ids or [])]
            exact_path_metadata = self._try_use_exact_path_target_session(
                cache_key=cache_key,
                prefix_tuple=prefix_tuple,
                accepted_node_ids=accepted_node_id_list,
                accepted_count=accepted_count,
            )
            exact_path_accepted = bool(exact_path_metadata.get("target_session_exact_path_reused"))
            gather_metadata: dict[str, Any] = {"target_tree_accepted_kv_gather": False, "reason": "exact_path_reused" if exact_path_accepted else "not_attempted"}
            if not exact_path_accepted:
                gather_metadata = self._try_gather_target_tree_accepted_path(
                    cache_key=cache_key,
                    prefix_tuple=prefix_tuple,
                    accepted_node_ids=accepted_node_id_list,
                    accepted_count=accepted_count,
                )
            gathered_accepted = bool(gather_metadata.get("target_tree_accepted_kv_gather"))
            replay_start = len(prefix_tuple) + (accepted_count if (exact_path_accepted or gathered_accepted) else 0)
            replay_tokens = committed_tokens[replay_start:]
            for offset, token_id in enumerate(replay_tokens):
                seq_index = replay_start + offset
                next_logits, cache_event = self._forward_greedy_cache_token(
                    torch,
                    token_id=int(token_id),
                    seq_index=seq_index,
                    event_index=offset,
                    prefix_len=seq_index,
                )
                cache_event.update(
                    {
                        "kind": "tree_target_session_cache_commit",
                        "greedy_forward_kind": "qwen3_graph_target_session_cache_commit",
                        "graph_greedy_draft": False,
                        "target_session_cache_commit": True,
                        "target_session_cache_key": cache_key,
                    }
                )
                cache_events.append(cache_event)
            if gathered_accepted and bonus_token is None and accepted_node_ids:
                node_logits = dict((self._target_tree_forward_cache or {}).get("node_logits") or {})
                next_logits = node_logits.get(int(list(accepted_node_ids)[-1]), next_logits)
            if exact_path_accepted and bonus_token is None:
                next_logits = (self._target_tree_forward_cache or {}).get("exact_path_next_logits", next_logits)
            if next_logits is None:
                self._clear_target_session_cache()
                return {"target_session_cache_commit": False, "reason": "missing_next_logits"}

            self._target_session_cache = {
                "cache_key": cache_key,
                "tokens": tuple(committed_tokens),
                "next_logits": next_logits.detach().clone(),
                "request_id": str(request_id),
            }
            return {
                "target_session_cache_commit": True,
                "target_session_cache_key": cache_key,
                "accepted_token_count": len(accepted_tokens),
                "bonus_token": None if bonus_token is None else int(bonus_token),
                "cache_token_count": len(committed_tokens),
                "replay_token_count": len(replay_tokens),
                **exact_path_metadata,
                **gather_metadata,
                "cache_seed_events": cache_events,
            }

    def _try_use_exact_path_target_session(
        self,
        *,
        cache_key: str,
        prefix_tuple: tuple[int, ...],
        accepted_node_ids: list[int],
        accepted_count: int,
    ) -> dict[str, Any]:
        cached = self._target_tree_forward_cache
        if accepted_count <= 0:
            return {"target_session_exact_path_reused": True, "exact_path_reused_count": 0}
        if cached is None:
            return {"target_session_exact_path_reused": False, "reason": "missing_tree_forward_cache"}
        if str(cached.get("cache_key")) != str(cache_key):
            return {"target_session_exact_path_reused": False, "reason": "tree_forward_cache_key_mismatch"}
        if tuple(int(token_id) for token_id in cached.get("prefix_tokens") or ()) != tuple(prefix_tuple):
            return {"target_session_exact_path_reused": False, "reason": "tree_forward_prefix_mismatch"}
        exact_node_ids = tuple(int(node_id) for node_id in cached.get("exact_path_node_ids") or ())
        accepted_tuple = tuple(int(node_id) for node_id in accepted_node_ids)
        if exact_node_ids[:accepted_count] != accepted_tuple:
            return {
                "target_session_exact_path_reused": False,
                "reason": "exact_path_node_mismatch",
                "exact_path_node_ids": list(exact_node_ids),
                "accepted_node_ids": list(accepted_tuple),
            }
        if int(cached.get("exact_path_forward_count") or 0) < int(accepted_count):
            return {
                "target_session_exact_path_reused": False,
                "reason": "exact_path_forward_count_too_small",
                "exact_path_forward_count": int(cached.get("exact_path_forward_count") or 0),
                "accepted_count": int(accepted_count),
            }
        return {
            "target_session_exact_path_reused": True,
            "exact_path_reused_count": int(accepted_count),
            "exact_path_node_ids": list(accepted_tuple),
        }

    def _try_gather_target_tree_accepted_path(
        self,
        *,
        cache_key: str,
        prefix_tuple: tuple[int, ...],
        accepted_node_ids: list[int],
        accepted_count: int,
    ) -> dict[str, Any]:
        """Move accepted tree-node KV entries into the contiguous target session prefix."""
        if not _env_flag("SPECPLATFORM_QWEN3_GRAPH_TREE_COMMIT_GATHER", False):
            return {"target_tree_accepted_kv_gather": False, "reason": "disabled"}
        if accepted_count <= 0:
            return {"target_tree_accepted_kv_gather": True, "accepted_kv_gather_count": 0}
        if len(accepted_node_ids) != int(accepted_count):
            return {
                "target_tree_accepted_kv_gather": False,
                "reason": "accepted_node_count_mismatch",
                "accepted_node_id_count": len(accepted_node_ids),
                "accepted_token_count": int(accepted_count),
            }
        cached = self._target_tree_forward_cache
        if cached is None:
            return {"target_tree_accepted_kv_gather": False, "reason": "missing_tree_forward_cache"}
        if str(cached.get("cache_key")) != str(cache_key):
            return {
                "target_tree_accepted_kv_gather": False,
                "reason": "tree_forward_cache_key_mismatch",
            }
        if tuple(int(token_id) for token_id in cached.get("prefix_tokens") or ()) != tuple(prefix_tuple):
            return {
                "target_tree_accepted_kv_gather": False,
                "reason": "tree_forward_prefix_mismatch",
            }
        node_positions = dict(cached.get("node_positions") or {})
        source_positions: list[int] = []
        for node_id in accepted_node_ids:
            raw_position = node_positions.get(int(node_id))
            if raw_position is None:
                return {
                    "target_tree_accepted_kv_gather": False,
                    "reason": "accepted_node_missing_from_tree_forward_cache",
                    "missing_node_id": int(node_id),
                }
            source_positions.append(int(raw_position))
        destination_positions = [len(prefix_tuple) + index for index in range(len(source_positions))]
        _copy_kv_cache_positions(
            self.engine._past_key_values,
            batch_index=0,
            source_positions=source_positions,
            destination_positions=destination_positions,
        )
        return {
            "target_tree_accepted_kv_gather": True,
            "accepted_kv_gather_count": len(source_positions),
            "accepted_kv_gather_source_positions": source_positions,
            "accepted_kv_gather_destination_positions": destination_positions,
            "tree_forward_kind_for_gather": cached.get("tree_forward_kind"),
        }

    def linear_verify_batch(self, requests: list[LinearForwardInput]) -> list[LinearForwardOutput]:
        """Verify linear drafts with the packed tree-attention graph path when possible."""
        if not requests:
            return []
        if any(len(request.draft_tokens) > int(self.max_graph_tokens) for request in requests):
            raise Qwen3GraphBackendUnavailable(
                f"qwen3_graph verify token count exceeds captured max {self.max_graph_tokens}"
            )
        backend_mode, _backend_mode_source = _linear_verify_backend_mode(requests)
        if backend_mode in {"full_prefill", "single_full_prefill", "single_pass", "full"}:
            return [
                self._linear_verify_graph(
                    request,
                    batch_index=index,
                    batch_size=len(requests),
                    force_full_prefill=True,
                )
                for index, request in enumerate(requests)
            ]
        if backend_mode in {"session_block", "target_session_block", "block_session"}:
            if len(requests) == 1:
                return [
                    self._linear_verify_graph_target_session_block(
                        requests[0],
                        batch_index=0,
                        batch_size=1,
                    )
                ]
            return [
                self._linear_verify_graph(
                    request,
                    batch_index=index,
                    batch_size=len(requests),
                    force_full_prefill=True,
                )
                for index, request in enumerate(requests)
            ]
        if self.batch_engine is not None:
            batch_session_verify = _env_flag("SPECPLATFORM_QWEN3_GRAPH_LINEAR_BATCH_SESSION_VERIFY", True)
            session_verify = _env_flag("SPECPLATFORM_QWEN3_GRAPH_LINEAR_SESSION_VERIFY", True)
            has_request_ids = all(dict(request.metadata or {}).get("request_id") is not None for request in requests)
            if (
                backend_mode in {"auto", "session", "target_session", "batch_session", "exact_session"}
                and batch_session_verify
                and session_verify
                and has_request_ids
            ):
                return self._linear_verify_batch_target_sessions(requests)
            if backend_mode in {"tree", "chain_tree", "linear_tree_attention", "linear_tree_attention_batch"}:
                return self._linear_verify_batch_tree_attention(requests)
            if backend_mode in {"prefix", "linear_prefix", "linear_prefix_batch"}:
                return self._linear_verify_batch_prefix_attention(requests)
        if (
            len(requests) == 1
            and self.batch_engine is not None
            and _env_flag("SPECPLATFORM_QWEN3_GRAPH_LINEAR_SINGLE_REQUEST_BATCH_PATH", False)
        ):
            return self._linear_verify_batch_grouped_by_draft_length(requests)
        if len(requests) == 1:
            return [self._linear_verify_graph(requests[0], batch_index=0, batch_size=1)]
        if self.batch_engine is not None:
            return self._linear_verify_batch_grouped_by_draft_length(requests)
        return [
            self._linear_verify_graph(request, batch_index=index, batch_size=len(requests))
            for index, request in enumerate(requests)
        ]

    def reset(self, request_id: str | None = None) -> None:
        del request_id
        self._clear_greedy_draft_cache()
        self._clear_target_linear_session_cache()
        self._clear_target_linear_batch_session_cache()
        self._clear_target_session_cache()
        self._clear_target_tree_forward_cache()
        self.engine.reset()
        if self.batch_engine is not None:
            self.batch_engine.reset()

    def backend_capabilities(self) -> ModelBackendCapabilities:
        return ModelBackendCapabilities(
            backend_name=self.backend_name,
            backend_fallback=self.backend_fallback,
            fallback_reason=self.fallback_reason,
            supports_topk=True,
            supports_batched_topk=False,
            supports_batched_next_token=False,
            supports_linear_verify_batch=self.batch_engine is not None,
            supports_tree_attention=self.batch_engine is not None,
            supports_tree_forward_batch=self.batch_engine is not None,
            supports_kv_cache=True,
            supports_cuda_graph=True,
        )

    def tree_forward(self, request: TreeForwardInput) -> TreeForwardOutput:
        """Verify one tree with the same batched graph path used by server batches."""
        return self.tree_forward_batch([request])[0]

    def tree_forward_batch(self, requests: list[TreeForwardInput]) -> list[TreeForwardOutput]:
        """Run official-style tree attention verification with BatchGraphEngine.

        The prefix for each request is prefetched into the explicit KV cache.
        Then all tree nodes are packed into a fixed-shape graph batch. Root
        choices come from the prefill logits; non-root choices come from the
        corresponding parent node's graph output.
        """
        if not requests:
            return []
        if len(requests) > int(self.max_graph_batch_size):
            raise Qwen3GraphBackendUnavailable(
                f"qwen3_graph tree batch size {len(requests)} exceeds captured max {self.max_graph_batch_size}"
            )
        if self.batch_engine is None:
            raise Qwen3GraphBackendUnavailable("qwen3_graph tree verification requires BatchGraphEngine")
        for request in requests:
            if not request.prefix_ids:
                raise ValueError("qwen3_graph tree_forward_batch requires non-empty prefixes.")
            _validate_tree_forward_nodes(request.nodes)
            if len(request.prefix_ids) + len(request.nodes) > int(self.max_len):
                raise Qwen3GraphBackendUnavailable(
                    f"qwen3_graph tree length {len(request.prefix_ids) + len(request.nodes)} exceeds cache max {self.max_len}"
                )
            if len(request.nodes) > int(self.max_graph_tokens):
                raise Qwen3GraphBackendUnavailable(
                    f"qwen3_graph tree node count {len(request.nodes)} exceeds captured max {self.max_graph_tokens}"
                )
        verify_mode, _verify_mode_source = _tree_forward_verify_mode(requests)
        with self._graph_lock:
            if verify_mode in {"batch", "tree_batch", "tree_attention_batch", "packed_batch", "default"}:
                return self._tree_forward_batch_graph(requests)
            if verify_mode in {"full_prefill", "tree_full_prefill", "packed_prefill"}:
                if len(requests) > 1 and _env_flag("SPECPLATFORM_QWEN3_GRAPH_TREE_FULL_PREFILL_BATCH", False):
                    return self._tree_forward_batch_graph_full_prefill(requests)
                return [
                    self._tree_forward_graph_full_prefill(
                        request,
                        batch_index=index,
                        batch_size=len(requests),
                    )
                    for index, request in enumerate(requests)
                ]
            if verify_mode in {"session_single_pass", "single_pass_session", "session_tree_attention"}:
                if len(requests) != 1:
                    raise Qwen3GraphBackendUnavailable(
                        "qwen3_graph session single-pass tree verify currently supports one request per target session"
                    )
                return [self._tree_forward_graph_session_single_pass(requests[0])]
            if verify_mode in {"depth", "depth_staged", "staged"}:
                if len(requests) == 1:
                    return [self._tree_forward_graph_depth_staged(requests[0])]
                return self._tree_forward_batch_graph_depth_staged(requests)
            return self._tree_forward_batch_graph(requests)

    def _linear_verify_graph(
        self,
        request: LinearForwardInput,
        *,
        batch_index: int,
        batch_size: int,
        force_full_prefill: bool = False,
    ) -> LinearForwardOutput:
        if not request.prefix_ids:
            raise ValueError("qwen3_graph linear verification requires a non-empty prefix.")
        draft_tokens = [int(token_id) for token_id in request.draft_tokens]
        if len(draft_tokens) > int(self.max_graph_tokens):
            raise Qwen3GraphBackendUnavailable(
                f"qwen3_graph verify token count {len(draft_tokens)} exceeds captured max {self.max_graph_tokens}"
            )
        if not force_full_prefill:
            backend_mode, _backend_mode_source = _linear_verify_backend_mode([request])
            if backend_mode in {"session_block", "target_session_block", "block_session"}:
                return self._linear_verify_graph_target_session_block(
                    request,
                    batch_index=batch_index,
                    batch_size=batch_size,
                )
            if (
                backend_mode in {"auto", "session", "target_session", "batch_session", "exact_session"}
                and _env_flag("SPECPLATFORM_QWEN3_GRAPH_LINEAR_SESSION_VERIFY", True)
                and dict(request.metadata or {}).get("request_id") is not None
            ):
                return self._linear_verify_graph_target_session(
                    request,
                    batch_index=batch_index,
                    batch_size=batch_size,
                )
        logits = self._verify_path_logits(prefix_ids=list(request.prefix_ids), draft_tokens=draft_tokens)
        import torch

        predictions = [int(token_id) for token_id in torch.argmax(logits.detach().float(), dim=-1)[0].cpu().tolist()]
        draft_target_tokens = predictions[: len(draft_tokens)]
        matched_all = all(int(target) == int(draft) for target, draft in zip(draft_target_tokens, draft_tokens))
        bonus_token = predictions[len(draft_tokens)] if request.allow_bonus and matched_all else None
        target_forward_call_count = 1
        return LinearForwardOutput(
            draft_target_tokens=draft_target_tokens,
            bonus_token=bonus_token,
            metadata={
                "linear_forward_kind": "linear_full_prefill_qwen3_graph",
                "linear_forward_batch_kind": "linear_full_prefill_qwen3_graph",
                "batch_index": batch_index,
                "batch_size": batch_size,
                "draft_token_count": len(draft_tokens),
                "graph_verify_token_count": len(draft_target_tokens),
                "graph_output_token_count": len(draft_target_tokens) + (1 if bonus_token is not None else 0),
                "graph_prefill_token_count": len(request.prefix_ids),
                "graph_sequence_token_count": len(request.prefix_ids) + len(draft_tokens),
                "target_forward_call_count": target_forward_call_count,
                "single_pass_linear_verify": True,
                "full_prefill_linear_verify": True,
                "causal_safe_prefix_batch": True,
                "explicit_kv_cache": True,
                "cuda_graph": False,
                "max_graph_tokens": self.max_graph_tokens,
            },
        )

    def _linear_verify_graph_target_session_block(
        self,
        request: LinearForwardInput,
        *,
        batch_index: int,
        batch_size: int,
    ) -> LinearForwardOutput:
        """Verify a draft block against a reusable target KV session.

        The cached prefix logits verify the first draft token.  When that token
        matches, one tail forward over the draft block verifies the remaining
        draft tokens and produces the optional bonus token.  On a later
        mismatch the current response is still causal-correct, but the session
        cache is dropped because the tail forward also wrote rejected draft
        tokens past the accepted prefix.
        """
        if not request.prefix_ids:
            raise ValueError("qwen3_graph linear session-block verification requires a non-empty prefix.")
        draft_tokens = [int(token_id) for token_id in request.draft_tokens]
        if len(draft_tokens) > int(self.max_graph_tokens):
            raise Qwen3GraphBackendUnavailable(
                f"qwen3_graph verify token count {len(draft_tokens)} exceeds captured max {self.max_graph_tokens}"
            )
        if len(request.prefix_ids) + len(draft_tokens) + (1 if request.allow_bonus else 0) > int(self.max_len):
            raise Qwen3GraphBackendUnavailable("qwen3_graph linear session-block length exceeds cache max")

        import torch

        with self._graph_lock:
            self._clear_greedy_draft_cache()
            prefix_ids = [int(token_id) for token_id in request.prefix_ids]
            metadata = dict(request.metadata or {})
            cache_key = _linear_target_session_cache_key(
                request_id=metadata.get("request_id"),
                metadata=metadata,
            )
            prefix_tuple = tuple(prefix_ids)
            cached = self._target_linear_session_cache
            cache_reused = (
                cached is not None
                and str(cached.get("cache_key")) == cache_key
                and tuple(int(token_id) for token_id in cached.get("tokens") or ()) == prefix_tuple
                and cached.get("next_logits") is not None
            )
            forward_events: list[dict[str, Any]] = []
            if cache_reused:
                next_logits = cached["next_logits"].detach()
                prefill_forwarded_token_count = 0
                cache_reset_reason = None
            else:
                cache_reset_reason = "empty_cache"
                if cached is not None and str(cached.get("cache_key")) != cache_key:
                    cache_reset_reason = "cache_key_mismatch"
                elif cached is not None:
                    cache_reset_reason = "prefix_tokens_not_exact"
                self._clear_target_linear_session_cache()
                self.engine.reset()
                input_ids = torch.tensor([prefix_ids], dtype=torch.long, device=self.device)
                position_ids = torch.arange(len(prefix_ids), dtype=torch.long, device=self.device).unsqueeze(0)
                cache_seq_indices = torch.arange(len(prefix_ids), dtype=torch.long, device=self.device)
                attention_mask = _causal_allow_mask(
                    torch,
                    query_seq_indices=cache_seq_indices,
                    max_len=self.max_len,
                    dtype=self.model.dtype,
                    device=self.device,
                )
                prefill_start_ns = perf_counter_ns()
                prefix_logits = self.engine.prefill(
                    input_ids=input_ids,
                    position_ids=position_ids,
                    batch_idx=0,
                    cache_seq_indices=cache_seq_indices,
                    attention_mask=attention_mask,
                )
                prefill_end_ns = perf_counter_ns()
                next_logits = prefix_logits[0, -1].detach().clone()
                prefill_forwarded_token_count = len(prefix_ids)
                forward_events.append(
                    {
                        "kind": "linear_target_session_block_prefill",
                        "greedy_forward_kind": "qwen3_graph_linear_target_session_block_prefill",
                        "target_session_cache_key": cache_key,
                        "prefix_len": len(prefix_ids),
                        "token_id": int(prefix_ids[-1]),
                        "start_ns": prefill_start_ns,
                        "end_ns": prefill_end_ns,
                        "duration_ms": _duration_ms(prefill_start_ns, prefill_end_ns),
                        "linear_session_verify": True,
                        "linear_session_block_verify": True,
                        "explicit_kv_cache": True,
                        "cuda_graph": False,
                    }
                )

            committed_tokens = list(prefix_ids)
            draft_target_tokens: list[int] = []
            accepted_count = 0
            mismatch_at: int | None = None
            bonus_token: int | None = None
            next_logits_for_cache = next_logits
            cache_valid = True

            if not draft_tokens:
                if request.allow_bonus:
                    bonus_token = int(torch.argmax(next_logits.detach().float()).item())
                    next_logits_for_cache, event = self._forward_greedy_cache_token(
                        torch,
                        token_id=bonus_token,
                        seq_index=len(committed_tokens),
                        event_index=len(forward_events),
                        prefix_len=len(committed_tokens),
                    )
                    event.update(
                        {
                            "kind": "linear_target_session_block_bonus_commit",
                            "greedy_forward_kind": "qwen3_graph_linear_target_session_block_commit",
                            "target_session_cache_key": cache_key,
                            "linear_session_verify": True,
                            "linear_session_block_verify": True,
                            "graph_greedy_draft": False,
                        }
                    )
                    forward_events.append(event)
                    committed_tokens.append(bonus_token)
                self._target_linear_session_cache = {
                    "cache_key": cache_key,
                    "tokens": tuple(committed_tokens),
                    "next_logits": next_logits_for_cache.detach().clone(),
                    "request_id": metadata.get("request_id"),
                }
                return LinearForwardOutput(
                    draft_target_tokens=[],
                    bonus_token=bonus_token if request.allow_bonus else None,
                    metadata=self._linear_session_block_metadata(
                        batch_index=batch_index,
                        batch_size=batch_size,
                        draft_token_count=0,
                        graph_verify_token_count=0,
                        graph_output_token_count=1 if bonus_token is not None else 0,
                        graph_prefill_token_count=len(prefix_ids),
                        graph_prefill_forwarded_token_count=prefill_forwarded_token_count,
                        graph_sequence_token_count=len(committed_tokens),
                        logical_target_forward_call_count=1,
                        maintenance_forward_call_count=len(forward_events),
                        cache_key=cache_key,
                        cache_reused=cache_reused,
                        cache_valid=True,
                        cache_token_count=len(committed_tokens),
                        cache_reset_reason=cache_reset_reason,
                        mismatch_at=None,
                        forward_events=forward_events,
                    ),
                )

            first_target = int(torch.argmax(next_logits.detach().float()).item())
            draft_target_tokens.append(first_target)
            if first_target != int(draft_tokens[0]):
                mismatch_at = 0
                bonus_token = first_target
                next_logits_for_cache, event = self._forward_greedy_cache_token(
                    torch,
                    token_id=first_target,
                    seq_index=len(committed_tokens),
                    event_index=len(forward_events),
                    prefix_len=len(committed_tokens),
                )
                event.update(
                    {
                        "kind": "linear_target_session_block_mismatch_commit",
                        "greedy_forward_kind": "qwen3_graph_linear_target_session_block_commit",
                        "target_session_cache_key": cache_key,
                        "linear_session_verify": True,
                        "linear_session_block_verify": True,
                        "graph_greedy_draft": False,
                    }
                )
                forward_events.append(event)
                committed_tokens.append(first_target)
            else:
                accepted_count = 1
                tail_logits = self._linear_session_block_tail_forward(
                    torch,
                    draft_tokens=draft_tokens,
                    prefix_len=len(prefix_ids),
                    forward_events=forward_events,
                    cache_key=cache_key,
                )
                tail_predictions = [
                    int(token_id)
                    for token_id in torch.argmax(tail_logits.detach().float(), dim=-1)[0].cpu().tolist()
                ]
                for draft_index in range(1, len(draft_tokens)):
                    target_token = int(tail_predictions[draft_index - 1])
                    draft_target_tokens.append(target_token)
                    if target_token != int(draft_tokens[draft_index]):
                        mismatch_at = int(draft_index)
                        bonus_token = target_token
                        committed_tokens.extend(int(token_id) for token_id in draft_tokens[:draft_index])
                        committed_tokens.append(target_token)
                        cache_valid = False
                        self._clear_target_linear_session_cache()
                        break
                    accepted_count += 1
                if mismatch_at is None:
                    committed_tokens.extend(draft_tokens)
                    next_logits_for_cache = tail_logits[0, len(draft_tokens) - 1].detach().clone()
                    if request.allow_bonus:
                        bonus_token = int(tail_predictions[len(draft_tokens) - 1])
                        next_logits_for_cache, event = self._forward_greedy_cache_token(
                            torch,
                            token_id=bonus_token,
                            seq_index=len(committed_tokens),
                            event_index=len(forward_events),
                            prefix_len=len(committed_tokens),
                        )
                        event.update(
                            {
                                "kind": "linear_target_session_block_bonus_commit",
                                "greedy_forward_kind": "qwen3_graph_linear_target_session_block_commit",
                                "target_session_cache_key": cache_key,
                                "linear_session_verify": True,
                                "linear_session_block_verify": True,
                                "graph_greedy_draft": False,
                            }
                        )
                        forward_events.append(event)
                        committed_tokens.append(bonus_token)

            matched_all = mismatch_at is None and accepted_count == len(draft_tokens)
            if cache_valid:
                self._target_linear_session_cache = {
                    "cache_key": cache_key,
                    "tokens": tuple(committed_tokens),
                    "next_logits": next_logits_for_cache.detach().clone(),
                    "request_id": metadata.get("request_id"),
                }
            else:
                self._clear_target_linear_session_cache()
            return LinearForwardOutput(
                draft_target_tokens=draft_target_tokens,
                bonus_token=bonus_token if matched_all and request.allow_bonus else None,
                metadata=self._linear_session_block_metadata(
                    batch_index=batch_index,
                    batch_size=batch_size,
                    draft_token_count=len(draft_tokens),
                    graph_verify_token_count=len(draft_target_tokens),
                    graph_output_token_count=len(draft_target_tokens)
                    + (1 if matched_all and request.allow_bonus and bonus_token is not None else 0),
                    graph_prefill_token_count=len(prefix_ids),
                    graph_prefill_forwarded_token_count=prefill_forwarded_token_count,
                    graph_sequence_token_count=len(committed_tokens),
                    logical_target_forward_call_count=1,
                    maintenance_forward_call_count=len(forward_events),
                    cache_key=cache_key,
                    cache_reused=cache_reused,
                    cache_valid=cache_valid,
                    cache_token_count=len(committed_tokens) if cache_valid else 0,
                    cache_reset_reason=cache_reset_reason,
                    mismatch_at=mismatch_at,
                    forward_events=forward_events,
                ),
            )

    def _linear_session_block_tail_forward(
        self,
        torch: Any,
        *,
        draft_tokens: list[int],
        prefix_len: int,
        forward_events: list[dict[str, Any]],
        cache_key: str,
    ) -> Any:
        input_ids = torch.tensor([draft_tokens], dtype=torch.long, device=self.device)
        position_ids = torch.arange(
            int(prefix_len),
            int(prefix_len) + len(draft_tokens),
            dtype=torch.long,
            device=self.device,
        ).unsqueeze(0)
        cache_batch_indices = torch.zeros((len(draft_tokens),), dtype=torch.long, device=self.device)
        cache_seq_indices = torch.arange(
            int(prefix_len),
            int(prefix_len) + len(draft_tokens),
            dtype=torch.long,
            device=self.device,
        )
        attention_mask = _causal_allow_mask(
            torch,
            query_seq_indices=cache_seq_indices,
            max_len=self.max_len,
            dtype=self.model.dtype,
            device=self.device,
        )
        start_ns = perf_counter_ns()
        logits = self.engine.forward(
            input_ids=input_ids,
            position_ids=position_ids,
            cache_batch_indices=cache_batch_indices,
            cache_seq_indices=cache_seq_indices,
            attention_mask=attention_mask,
        )
        end_ns = perf_counter_ns()
        forward_events.append(
            {
                "kind": "linear_target_session_block_tail",
                "greedy_forward_kind": "qwen3_graph_linear_target_session_block_tail",
                "target_session_cache_key": cache_key,
                "prefix_len": int(prefix_len),
                "draft_token_count": len(draft_tokens),
                "start_ns": start_ns,
                "end_ns": end_ns,
                "duration_ms": _duration_ms(start_ns, end_ns),
                "linear_session_verify": True,
                "linear_session_block_verify": True,
                "graph_greedy_draft": False,
                "explicit_kv_cache": True,
                "cuda_graph": True,
            }
        )
        return logits

    def _linear_session_block_metadata(
        self,
        *,
        batch_index: int,
        batch_size: int,
        draft_token_count: int,
        graph_verify_token_count: int,
        graph_output_token_count: int,
        graph_prefill_token_count: int,
        graph_prefill_forwarded_token_count: int,
        graph_sequence_token_count: int,
        logical_target_forward_call_count: int,
        maintenance_forward_call_count: int,
        cache_key: str,
        cache_reused: bool,
        cache_valid: bool,
        cache_token_count: int,
        cache_reset_reason: str | None,
        mismatch_at: int | None,
        forward_events: list[dict[str, Any]],
    ) -> dict[str, Any]:
        return {
            "linear_forward_kind": "linear_target_session_block_qwen3_graph",
            "linear_forward_batch_kind": "linear_target_session_block_qwen3_graph",
            "batch_index": batch_index,
            "batch_size": batch_size,
            "draft_token_count": draft_token_count,
            "graph_verify_token_count": graph_verify_token_count,
            "graph_output_token_count": graph_output_token_count,
            "graph_prefill_token_count": graph_prefill_token_count,
            "graph_prefill_forwarded_token_count": graph_prefill_forwarded_token_count,
            "graph_sequence_token_count": graph_sequence_token_count,
            "target_forward_call_count": logical_target_forward_call_count,
            "target_session_maintenance_forward_call_count": maintenance_forward_call_count,
            "target_session_cache_key": cache_key,
            "target_session_cache_reused": cache_reused,
            "target_session_cache_valid": cache_valid,
            "target_session_cache_token_count": cache_token_count,
            "target_session_cache_reset_reason": cache_reset_reason,
            "linear_session_verify": True,
            "linear_session_block_verify": True,
            "linear_early_mismatch_return": mismatch_at is not None,
            "linear_early_mismatch_at": mismatch_at,
            "single_pass_linear_verify": True,
            "full_prefill_linear_verify": False,
            "causal_safe_prefix_batch": True,
            "explicit_kv_cache": True,
            "cuda_graph": True,
            "max_graph_tokens": self.max_graph_tokens,
            "target_forward_events": forward_events,
        }

    def _linear_verify_graph_target_session(
        self,
        request: LinearForwardInput,
        *,
        batch_index: int,
        batch_size: int,
    ) -> LinearForwardOutput:
        """Verify a linear draft on the same continuous target KV track as target-only."""
        import torch

        with self._graph_lock:
            self._clear_greedy_draft_cache()
            prefix_ids = [int(token_id) for token_id in request.prefix_ids]
            draft_tokens = [int(token_id) for token_id in request.draft_tokens]
            metadata = dict(request.metadata or {})
            cache_key = _linear_target_session_cache_key(
                request_id=metadata.get("request_id"),
                metadata=metadata,
            )
            prefix_tuple = tuple(prefix_ids)
            cached = self._target_linear_session_cache
            cache_reused = (
                cached is not None
                and str(cached.get("cache_key")) == cache_key
                and tuple(int(token_id) for token_id in cached.get("tokens") or ()) == prefix_tuple
                and cached.get("next_logits") is not None
            )
            forward_events: list[dict[str, Any]] = []
            if cache_reused:
                next_logits = cached["next_logits"].detach()
                prefill_forwarded_token_count = 0
                cache_reset_reason = None
            else:
                cache_reset_reason = "empty_cache"
                if cached is not None and str(cached.get("cache_key")) != cache_key:
                    cache_reset_reason = "cache_key_mismatch"
                elif cached is not None:
                    cache_reset_reason = "prefix_tokens_not_exact"
                self._clear_target_linear_session_cache()
                self.engine.reset()
                input_ids = torch.tensor([prefix_ids], dtype=torch.long, device=self.device)
                position_ids = torch.arange(len(prefix_ids), dtype=torch.long, device=self.device).unsqueeze(0)
                cache_seq_indices = torch.arange(len(prefix_ids), dtype=torch.long, device=self.device)
                attention_mask = _causal_allow_mask(
                    torch,
                    query_seq_indices=cache_seq_indices,
                    max_len=self.max_len,
                    dtype=self.model.dtype,
                    device=self.device,
                )
                prefill_start_ns = perf_counter_ns()
                prefix_logits = self.engine.prefill(
                    input_ids=input_ids,
                    position_ids=position_ids,
                    batch_idx=0,
                    cache_seq_indices=cache_seq_indices,
                    attention_mask=attention_mask,
                )
                prefill_end_ns = perf_counter_ns()
                next_logits = prefix_logits[0, -1].detach().clone()
                prefill_forwarded_token_count = len(prefix_ids)
                forward_events.append(
                    {
                        "kind": "linear_target_session_prefill",
                        "greedy_forward_kind": "qwen3_graph_linear_target_session_prefill",
                        "target_session_cache_key": cache_key,
                        "prefix_len": len(prefix_ids),
                        "token_id": int(prefix_ids[-1]),
                        "start_ns": prefill_start_ns,
                        "end_ns": prefill_end_ns,
                        "duration_ms": _duration_ms(prefill_start_ns, prefill_end_ns),
                        "linear_session_verify": True,
                        "explicit_kv_cache": True,
                        "cuda_graph": False,
                    }
                )

            committed_tokens = list(prefix_ids)
            draft_target_tokens: list[int] = []
            accepted_count = 0
            mismatch_at: int | None = None
            bonus_token: int | None = None

            for token_index, draft_token in enumerate(draft_tokens):
                target_token = int(torch.argmax(next_logits.detach().float()).item())
                draft_target_tokens.append(target_token)
                if target_token != int(draft_token):
                    mismatch_at = int(token_index)
                    bonus_token = target_token
                    next_logits, event = self._forward_greedy_cache_token(
                        torch,
                        token_id=target_token,
                        seq_index=len(committed_tokens),
                        event_index=len(forward_events),
                        prefix_len=len(committed_tokens),
                    )
                    event.update(
                        {
                            "kind": "linear_target_session_mismatch_commit",
                            "greedy_forward_kind": "qwen3_graph_linear_target_session_commit",
                            "target_session_cache_key": cache_key,
                            "linear_session_verify": True,
                            "graph_greedy_draft": False,
                        }
                    )
                    forward_events.append(event)
                    committed_tokens.append(target_token)
                    break
                committed_tokens.append(int(draft_token))
                accepted_count += 1
                next_logits, event = self._forward_greedy_cache_token(
                    torch,
                    token_id=int(draft_token),
                    seq_index=len(committed_tokens) - 1,
                    event_index=len(forward_events),
                    prefix_len=len(committed_tokens) - 1,
                )
                event.update(
                    {
                        "kind": "linear_target_session_accept_decode",
                        "greedy_forward_kind": "qwen3_graph_linear_target_session_decode",
                        "target_session_cache_key": cache_key,
                        "linear_session_verify": True,
                        "graph_greedy_draft": False,
                    }
                )
                forward_events.append(event)

            matched_all = mismatch_at is None and accepted_count == len(draft_tokens)
            if matched_all and request.allow_bonus:
                bonus_token = int(torch.argmax(next_logits.detach().float()).item())
                next_logits, event = self._forward_greedy_cache_token(
                    torch,
                    token_id=bonus_token,
                    seq_index=len(committed_tokens),
                    event_index=len(forward_events),
                    prefix_len=len(committed_tokens),
                )
                event.update(
                    {
                        "kind": "linear_target_session_bonus_commit",
                        "greedy_forward_kind": "qwen3_graph_linear_target_session_commit",
                        "target_session_cache_key": cache_key,
                        "linear_session_verify": True,
                        "graph_greedy_draft": False,
                    }
                )
                forward_events.append(event)
                committed_tokens.append(bonus_token)

            self._target_linear_session_cache = {
                "cache_key": cache_key,
                "tokens": tuple(committed_tokens),
                "next_logits": next_logits.detach().clone(),
                "request_id": metadata.get("request_id"),
            }
            return LinearForwardOutput(
                draft_target_tokens=draft_target_tokens,
                bonus_token=bonus_token if matched_all and request.allow_bonus else None,
                metadata={
                    "linear_forward_kind": "linear_target_session_qwen3_graph",
                    "linear_forward_batch_kind": "linear_target_session_qwen3_graph",
                    "batch_index": batch_index,
                    "batch_size": batch_size,
                    "draft_token_count": len(draft_tokens),
                    "graph_verify_token_count": len(draft_target_tokens),
                    "graph_output_token_count": len(draft_target_tokens)
                    + (1 if matched_all and request.allow_bonus and bonus_token is not None else 0),
                    "graph_prefill_token_count": len(prefix_ids),
                    "graph_prefill_forwarded_token_count": prefill_forwarded_token_count,
                    "graph_sequence_token_count": len(committed_tokens),
                    "target_forward_call_count": len(forward_events),
                    "target_session_cache_key": cache_key,
                    "target_session_cache_reused": cache_reused,
                    "target_session_cache_token_count": len(committed_tokens),
                    "target_session_cache_reset_reason": cache_reset_reason,
                    "linear_session_verify": True,
                    "linear_early_mismatch_return": mismatch_at is not None,
                    "linear_early_mismatch_at": mismatch_at,
                    "single_pass_linear_verify": False,
                    "full_prefill_linear_verify": False,
                    "causal_safe_prefix_batch": True,
                    "explicit_kv_cache": True,
                    "cuda_graph": False,
                    "max_graph_tokens": self.max_graph_tokens,
                    "target_forward_events": forward_events,
                },
            )

    def _linear_verify_batch_target_sessions(self, requests: list[LinearForwardInput]) -> list[LinearForwardOutput]:
        """Verify batched linear drafts while preserving per-request target KV sessions."""
        import torch

        if not requests:
            return []
        if self.batch_engine is None:
            return [
                self._linear_verify_graph(request, batch_index=index, batch_size=len(requests))
                for index, request in enumerate(requests)
            ]
        if len(requests) > int(self.max_graph_batch_size):
            raise Qwen3GraphBackendUnavailable(
                f"qwen3_graph linear batch size {len(requests)} exceeds captured batch size {self.max_graph_batch_size}"
            )
        seen_cache_keys: set[str] = set()
        for request in requests:
            if not request.prefix_ids:
                raise ValueError("qwen3_graph linear batch session requires non-empty prefixes.")
            metadata = dict(request.metadata or {})
            cache_key = _linear_target_session_cache_key(
                request_id=metadata.get("request_id"),
                metadata=metadata,
            )
            if cache_key in seen_cache_keys:
                raise Qwen3GraphBackendUnavailable(
                    "qwen3_graph linear batch session requires at most one proposal per target session"
                )
            seen_cache_keys.add(cache_key)
            draft_tokens = [int(token_id) for token_id in request.draft_tokens]
            if len(draft_tokens) > int(self.max_graph_tokens):
                raise Qwen3GraphBackendUnavailable(
                    f"qwen3_graph verify token count {len(draft_tokens)} exceeds captured max {self.max_graph_tokens}"
                )
            if len(request.prefix_ids) + len(draft_tokens) + (1 if request.allow_bonus else 0) > int(self.max_len):
                raise Qwen3GraphBackendUnavailable(
                    "qwen3_graph linear batch session length exceeds cache max"
                )

        max_group_size, max_group_size_source = _linear_batch_session_max_group_size(requests)

        with self._graph_lock:
            self._clear_greedy_draft_cache()
            cache = self._target_linear_batch_session_cache
            if cache is None:
                cache = {"sessions": {}, "row_keys": {}, "next_use": 0}
                self._target_linear_batch_session_cache = cache
            sessions: dict[str, dict[str, Any]] = cache.setdefault("sessions", {})
            row_keys: dict[int, str] = cache.setdefault("row_keys", {})
            active_keys = set(seen_cache_keys)
            dtype = self.model.dtype
            device = self.device
            pad_token_id = _pad_token_id(self.tokenizer, self.model)
            shared_forward_id = f"linear_target_batch_session_qwen3_graph:{perf_counter_ns()}:{len(requests)}"
            states: list[dict[str, Any]] = []
            decode_group_sizes: list[int] = []
            decode_group_seq_indices: list[int] = []
            decode_group_durations_ms: list[float] = []

            for index, request in enumerate(requests):
                prefix_ids = [int(token_id) for token_id in request.prefix_ids]
                draft_tokens = [int(token_id) for token_id in request.draft_tokens]
                metadata = dict(request.metadata or {})
                cache_key = _linear_target_session_cache_key(
                    request_id=metadata.get("request_id"),
                    metadata=metadata,
                )
                prefix_tuple = tuple(prefix_ids)
                cached = sessions.get(cache_key)
                cache_reused = (
                    cached is not None
                    and tuple(int(token_id) for token_id in cached.get("tokens") or ()) == prefix_tuple
                    and cached.get("next_logits") is not None
                    and cached.get("row_index") is not None
                )
                forward_events: list[dict[str, Any]] = []
                if cache_reused:
                    row_index = int(cached["row_index"])
                    next_logits = cached["next_logits"].detach().clone()
                    prefill_forwarded_token_count = 0
                    cache_reset_reason = None
                else:
                    cache_reset_reason = "empty_cache"
                    if cached is not None:
                        cache_reset_reason = "prefix_tokens_not_exact"
                        row_index = int(cached["row_index"])
                    else:
                        row_index = self._allocate_target_linear_batch_row(
                            torch,
                            sessions=sessions,
                            row_keys=row_keys,
                            active_keys=active_keys,
                        )
                    self._clear_target_linear_batch_row(torch, row_index)
                    input_ids = torch.tensor([prefix_ids], dtype=torch.long, device=device)
                    position_ids = torch.arange(len(prefix_ids), dtype=torch.long, device=device).unsqueeze(0)
                    cache_seq_indices = torch.arange(len(prefix_ids), dtype=torch.long, device=device)
                    attention_mask = _causal_allow_mask(
                        torch,
                        query_seq_indices=cache_seq_indices,
                        max_len=self.max_len,
                        dtype=dtype,
                        device=device,
                    )
                    prefill_start_ns = perf_counter_ns()
                    prefix_logits = self.batch_engine.prefill(
                        input_ids=input_ids,
                        position_ids=position_ids,
                        batch_idx=row_index,
                        cache_seq_indices=cache_seq_indices,
                        attention_mask=attention_mask,
                    )
                    prefill_end_ns = perf_counter_ns()
                    next_logits = prefix_logits[0, -1].detach().clone()
                    prefill_forwarded_token_count = len(prefix_ids)
                    sessions[cache_key] = {
                        "cache_key": cache_key,
                        "row_index": row_index,
                        "tokens": prefix_tuple,
                        "next_logits": next_logits.detach().clone(),
                        "request_id": metadata.get("request_id"),
                        "last_use": int(cache.get("next_use", 0)),
                    }
                    row_keys[int(row_index)] = cache_key
                    forward_events.append(
                        {
                            "kind": "linear_target_batch_session_prefill",
                            "greedy_forward_kind": "qwen3_graph_linear_target_batch_session_prefill",
                            "target_session_cache_key": cache_key,
                            "target_session_row_index": int(row_index),
                            "prefix_len": len(prefix_ids),
                            "token_id": int(prefix_ids[-1]),
                            "start_ns": prefill_start_ns,
                            "end_ns": prefill_end_ns,
                            "duration_ms": _duration_ms(prefill_start_ns, prefill_end_ns),
                            "linear_session_verify": True,
                            "linear_batch_session_verify": True,
                            "explicit_kv_cache": True,
                            "cuda_graph": False,
                        }
                    )

                states.append(
                    {
                        "request": request,
                        "request_index": index,
                        "cache_key": cache_key,
                        "row_index": int(row_index),
                        "prefix_ids": prefix_ids,
                        "draft_tokens": draft_tokens,
                        "committed_tokens": list(prefix_ids),
                        "next_logits": next_logits.detach().clone(),
                        "draft_target_tokens": [],
                        "bonus_token": None,
                        "accepted_count": 0,
                        "mismatch_at": None,
                        "finished": False,
                        "cache_reused": bool(cache_reused),
                        "cache_reset_reason": cache_reset_reason,
                        "prefill_forwarded_token_count": prefill_forwarded_token_count,
                        "forward_events": forward_events,
                    }
                )

            def run_session_decode(feed_specs: list[dict[str, Any]]) -> None:
                if not feed_specs:
                    return
                grouped_specs: dict[int, list[dict[str, Any]]] = {}
                for spec in feed_specs:
                    grouped_specs.setdefault(int(spec["seq_index"]), []).append(spec)
                for seq_index in sorted(grouped_specs):
                    seq_specs = grouped_specs[seq_index]
                    if max_group_size <= 0:
                        run_session_decode_group(seq_specs)
                        continue
                    for chunk_start in range(0, len(seq_specs), max_group_size):
                        run_session_decode_group(seq_specs[chunk_start : chunk_start + max_group_size])

            def run_session_decode_group(feed_specs: list[dict[str, Any]]) -> None:
                forward_batch_size = len(feed_specs)
                input_ids = torch.full((forward_batch_size, 1), pad_token_id, dtype=torch.long, device=device)
                position_ids = torch.zeros((forward_batch_size, 1), dtype=torch.long, device=device)
                cache_seq_indices = torch.zeros((forward_batch_size, 1), dtype=torch.long, device=device)
                row_indices = torch.empty((forward_batch_size,), dtype=torch.long, device=device)
                attention_mask = torch.zeros((forward_batch_size, 1, 1, self.max_len), dtype=dtype, device=device)
                for local_index, spec in enumerate(feed_specs):
                    row_index = int(spec["row_index"])
                    seq_index = int(spec["seq_index"])
                    if seq_index >= int(self.max_len):
                        raise Qwen3GraphBackendUnavailable("qwen3_graph linear batch session exceeded cache max")
                    row_indices[local_index] = row_index
                    input_ids[local_index, 0] = int(spec["token_id"])
                    position_ids[local_index, 0] = seq_index
                    cache_seq_indices[local_index, 0] = seq_index
                    attention_mask[local_index, 0, 0, : seq_index + 1] = 1
                start_ns = perf_counter_ns()
                logits = self.batch_engine.forward_rows(
                    input_ids=input_ids,
                    position_ids=position_ids,
                    row_indices=row_indices,
                    cache_seq_indices=cache_seq_indices,
                    attention_mask=attention_mask,
                )
                end_ns = perf_counter_ns()
                decode_group_sizes.append(int(forward_batch_size))
                decode_group_seq_indices.append(int(feed_specs[0]["seq_index"]))
                decode_group_durations_ms.append(_duration_ms(start_ns, end_ns))
                step_forward_id = f"{shared_forward_id}:{start_ns}:{len(feed_specs)}"
                for local_index, spec in enumerate(feed_specs):
                    state = states[int(spec["state_index"])]
                    row_index = int(spec["row_index"])
                    token_id = int(spec["token_id"])
                    state["next_logits"] = logits[local_index, 0].detach().clone()
                    state["committed_tokens"].append(token_id)
                    state["forward_events"].append(
                        {
                            "kind": str(spec["kind"]),
                            "greedy_forward_kind": str(spec["greedy_forward_kind"]),
                            "target_session_cache_key": state["cache_key"],
                            "target_session_row_index": row_index,
                            "prefix_len": int(spec["seq_index"]),
                            "token_id": token_id,
                            "start_ns": start_ns,
                            "end_ns": end_ns,
                            "duration_ms": _duration_ms(start_ns, end_ns),
                            "shared_forward_id": step_forward_id,
                            "active_batch_size": len(feed_specs),
                            "graph_batch_size": forward_batch_size,
                            "compact_batch_index": local_index,
                            "length_group_seq_index": int(spec["seq_index"]),
                            "linear_session_verify": True,
                            "linear_batch_session_verify": True,
                            "linear_batch_session_max_group_size": int(max_group_size),
                            "linear_batch_session_max_group_size_source": max_group_size_source,
                            "linear_batch_session_decode_group_size": int(forward_batch_size),
                            "linear_batch_session_decode_group_seq_index": int(feed_specs[0]["seq_index"]),
                            "graph_greedy_draft": False,
                            "explicit_kv_cache": True,
                            "cuda_graph": False,
                        }
                    )

            empty_bonus_specs: list[dict[str, Any]] = []
            for state_index, state in enumerate(states):
                if state["draft_tokens"]:
                    continue
                if state["request"].allow_bonus:
                    bonus_token = int(torch.argmax(state["next_logits"].detach().float()).item())
                    state["bonus_token"] = bonus_token
                    empty_bonus_specs.append(
                        {
                            "state_index": state_index,
                            "row_index": state["row_index"],
                            "seq_index": len(state["committed_tokens"]),
                            "token_id": bonus_token,
                            "kind": "linear_target_batch_session_bonus_commit",
                            "greedy_forward_kind": "qwen3_graph_linear_target_batch_session_commit",
                        }
                    )
                else:
                    state["finished"] = True
            run_session_decode(empty_bonus_specs)
            for spec in empty_bonus_specs:
                states[int(spec["state_index"])]["finished"] = True

            max_draft_len = max(len(state["draft_tokens"]) for state in states)
            for step_index in range(max_draft_len):
                feed_specs = []
                for state_index, state in enumerate(states):
                    if state["finished"] or step_index >= len(state["draft_tokens"]):
                        continue
                    target_token = int(torch.argmax(state["next_logits"].detach().float()).item())
                    draft_token = int(state["draft_tokens"][step_index])
                    state["draft_target_tokens"].append(target_token)
                    if target_token != draft_token:
                        state["mismatch_at"] = int(step_index)
                        feed_specs.append(
                            {
                                "state_index": state_index,
                                "row_index": state["row_index"],
                                "seq_index": len(state["committed_tokens"]),
                                "token_id": target_token,
                                "kind": "linear_target_batch_session_mismatch_commit",
                                "greedy_forward_kind": "qwen3_graph_linear_target_batch_session_commit",
                                "finish_after": True,
                            }
                        )
                        continue
                    state["accepted_count"] += 1
                    final_draft_token = step_index + 1 >= len(state["draft_tokens"])
                    feed_specs.append(
                        {
                            "state_index": state_index,
                            "row_index": state["row_index"],
                            "seq_index": len(state["committed_tokens"]),
                            "token_id": draft_token,
                            "kind": "linear_target_batch_session_accept_decode",
                            "greedy_forward_kind": "qwen3_graph_linear_target_batch_session_decode",
                            "needs_bonus_after": bool(final_draft_token and state["request"].allow_bonus),
                            "finish_after": bool(final_draft_token and not state["request"].allow_bonus),
                        }
                    )
                run_session_decode(feed_specs)
                bonus_specs = []
                for spec in feed_specs:
                    state = states[int(spec["state_index"])]
                    if spec.get("needs_bonus_after"):
                        bonus_token = int(torch.argmax(state["next_logits"].detach().float()).item())
                        state["bonus_token"] = bonus_token
                        bonus_specs.append(
                            {
                                "state_index": spec["state_index"],
                                "row_index": state["row_index"],
                                "seq_index": len(state["committed_tokens"]),
                                "token_id": bonus_token,
                                "kind": "linear_target_batch_session_bonus_commit",
                                "greedy_forward_kind": "qwen3_graph_linear_target_batch_session_commit",
                            }
                        )
                    elif spec.get("finish_after"):
                        state["finished"] = True
                run_session_decode(bonus_specs)
                for spec in bonus_specs:
                    states[int(spec["state_index"])]["finished"] = True

            outputs: list[LinearForwardOutput] = []
            for state in states:
                cache["next_use"] = int(cache.get("next_use", 0)) + 1
                sessions[state["cache_key"]] = {
                    "cache_key": state["cache_key"],
                    "row_index": int(state["row_index"]),
                    "tokens": tuple(int(token_id) for token_id in state["committed_tokens"]),
                    "next_logits": state["next_logits"].detach().clone(),
                    "request_id": dict(state["request"].metadata or {}).get("request_id"),
                    "last_use": int(cache["next_use"]),
                }
                row_keys[int(state["row_index"])] = state["cache_key"]
                matched_all = state["mismatch_at"] is None and int(state["accepted_count"]) == len(state["draft_tokens"])
                forward_events = [dict(event) for event in state["forward_events"]]
                effective_decode_group_max = max(decode_group_sizes) if decode_group_sizes else 0
                decode_group_count = len(decode_group_sizes)
                outputs.append(
                    LinearForwardOutput(
                        draft_target_tokens=[int(token_id) for token_id in state["draft_target_tokens"]],
                        bonus_token=int(state["bonus_token"])
                        if matched_all and state["request"].allow_bonus and state["bonus_token"] is not None
                        else None,
                        metadata={
                            "linear_forward_kind": "linear_target_batch_session_qwen3_graph",
                            "linear_forward_batch_kind": "linear_target_batch_session_qwen3_graph",
                            "batch_index": int(state["request_index"]),
                            "batch_size": len(requests),
                            "active_batch_size": len(requests),
                            "draft_token_count": len(state["draft_tokens"]),
                            "graph_verify_token_count": len(state["draft_target_tokens"]),
                            "graph_output_token_count": len(state["draft_target_tokens"])
                            + (
                                1
                                if matched_all
                                and state["request"].allow_bonus
                                and state["bonus_token"] is not None
                                else 0
                            ),
                            "graph_prefill_token_count": len(state["prefix_ids"]),
                            "graph_prefill_forwarded_token_count": int(state["prefill_forwarded_token_count"]),
                            "graph_sequence_token_count": len(state["committed_tokens"]),
                            "target_forward_call_count": len(forward_events),
                            "target_session_cache_key": state["cache_key"],
                            "target_session_cache_reused": bool(state["cache_reused"]),
                            "target_session_cache_row_index": int(state["row_index"]),
                            "target_session_cache_token_count": len(state["committed_tokens"]),
                            "target_session_cache_reset_reason": state["cache_reset_reason"],
                            "target_forward_events": forward_events,
                            "shared_forward_id": shared_forward_id,
                            "linear_session_verify": True,
                            "linear_batch_session_verify": True,
                            "linear_batch_session_max_group_size": int(max_group_size),
                            "linear_batch_session_max_group_size_source": max_group_size_source,
                            "linear_batch_session_decode_group_count": int(decode_group_count),
                            "linear_batch_session_decode_group_sizes": list(decode_group_sizes),
                            "linear_batch_session_decode_group_seq_indices": list(decode_group_seq_indices),
                            "linear_batch_session_decode_group_durations_ms": list(decode_group_durations_ms),
                            "linear_batch_session_effective_decode_group_max_size": int(effective_decode_group_max),
                            "linear_batch_session_decode_group_split_count": int(
                                max(0, decode_group_count - len({int(value) for value in decode_group_seq_indices}))
                            ),
                            "linear_early_mismatch_return": state["mismatch_at"] is not None,
                            "linear_early_mismatch_at": state["mismatch_at"],
                            "single_pass_linear_verify": False,
                            "full_prefill_linear_verify": False,
                            "causal_safe_prefix_batch": True,
                            "explicit_kv_cache": True,
                            "cuda_graph": False,
                            "max_graph_tokens": self.max_graph_tokens,
                            "max_graph_batch_size": self.max_graph_batch_size,
                        },
                    )
                )
            return outputs

    def _commit_sampling_target_session_tokens(
        self,
        torch: Any,
        *,
        cache_key: str,
        request_id: Any,
        proposal_id: Any,
        target_tokens: list[int],
        stop_reason: str,
    ) -> dict[str, Any]:
        """Move the target session cache from speculative draft path to real output path."""
        with self._graph_lock:
            target_tokens = [int(token_id) for token_id in target_tokens]
            if not target_tokens:
                self._clear_target_linear_session_cache()
                return {
                    "target_session_cache_commit": False,
                    "reason": "empty_target_tokens",
                    "sampling_target_session_stop_reason": stop_reason,
                }
            cached = self._target_linear_session_cache
            cached_tokens = tuple(int(token_id) for token_id in (cached or {}).get("tokens") or ())
            cache_matches = (
                cached is not None
                and str(cached.get("cache_key")) == str(cache_key)
                and cached.get("next_logits") is not None
            )
            commit_events: list[dict[str, Any]] = []
            if cache_matches and cached_tokens == tuple(target_tokens):
                return {
                    "target_session_cache_commit": True,
                    "target_session_cache_key": cache_key,
                    "target_session_cache_token_count": len(target_tokens),
                    "target_session_cache_commit_kind": "already_exact",
                    "sampling_target_session_stop_reason": stop_reason,
                    "sampling_target_session_commit_forward_count": 0,
                    "sampling_target_session_commit_events": [],
                }
            if (
                cache_matches
                and len(target_tokens) == len(cached_tokens) + 1
                and tuple(target_tokens[:-1]) == cached_tokens
            ):
                next_logits, event = self._forward_greedy_cache_token(
                    torch,
                    token_id=int(target_tokens[-1]),
                    seq_index=len(cached_tokens),
                    event_index=0,
                    prefix_len=len(cached_tokens),
                )
                event.update(
                    {
                        "kind": "sampling_target_session_commit_decode",
                        "greedy_forward_kind": "qwen3_graph_sampling_target_session_commit_decode",
                        "target_session_cache_key": cache_key,
                        "sampling_target_session_verify": True,
                        "graph_greedy_draft": False,
                    }
                )
                commit_events.append(event)
                self._target_linear_session_cache = {
                    "cache_key": cache_key,
                    "tokens": tuple(target_tokens),
                    "next_logits": next_logits.detach().clone(),
                    "request_id": request_id,
                }
                return {
                    "target_session_cache_commit": True,
                    "target_session_cache_key": cache_key,
                    "target_session_cache_token_count": len(target_tokens),
                    "target_session_cache_commit_kind": "append_one",
                    "sampling_target_session_stop_reason": stop_reason,
                    "sampling_target_session_commit_forward_count": len(commit_events),
                    "sampling_target_session_commit_events": commit_events,
                }

            self._clear_target_linear_session_cache()
            self.engine.reset()
            input_ids = torch.tensor([target_tokens], dtype=torch.long, device=self.device)
            position_ids = torch.arange(len(target_tokens), dtype=torch.long, device=self.device).unsqueeze(0)
            cache_seq_indices = torch.arange(len(target_tokens), dtype=torch.long, device=self.device)
            attention_mask = _causal_allow_mask(
                torch,
                query_seq_indices=cache_seq_indices,
                max_len=self.max_len,
                dtype=self.model.dtype,
                device=self.device,
            )
            start_ns = perf_counter_ns()
            logits = self.engine.prefill(
                input_ids=input_ids,
                position_ids=position_ids,
                batch_idx=0,
                cache_seq_indices=cache_seq_indices,
                attention_mask=attention_mask,
            )
            end_ns = perf_counter_ns()
            commit_events.append(
                {
                    "kind": "sampling_target_session_commit_rebuild",
                    "greedy_forward_kind": "qwen3_graph_sampling_target_session_commit_rebuild",
                    "target_session_cache_key": cache_key,
                    "prefix_len": len(target_tokens),
                    "token_id": int(target_tokens[-1]),
                    "start_ns": start_ns,
                    "end_ns": end_ns,
                    "duration_ms": _duration_ms(start_ns, end_ns),
                    "sampling_target_session_verify": True,
                    "graph_greedy_draft": False,
                    "explicit_kv_cache": True,
                    "cuda_graph": False,
                }
            )
            self._target_linear_session_cache = {
                "cache_key": cache_key,
                "tokens": tuple(target_tokens),
                "next_logits": logits[0, -1].detach().clone(),
                "request_id": request_id,
            }
            return {
                "target_session_cache_commit": True,
                "target_session_cache_key": cache_key,
                "target_session_cache_token_count": len(target_tokens),
                "target_session_cache_commit_kind": "rebuild_actual_path",
                "proposal_id": proposal_id,
                "sampling_target_session_stop_reason": stop_reason,
                "sampling_target_session_commit_forward_count": len(commit_events),
                "sampling_target_session_commit_events": commit_events,
            }

    def _commit_sampling_target_batch_session_tokens(
        self,
        torch: Any,
        *,
        cache_key: str,
        row_index: int,
        request_id: Any,
        proposal_id: Any,
        target_tokens: list[int],
        stop_reason: str,
    ) -> dict[str, Any]:
        """Commit a batch-session row to the actual sampled output path."""
        with self._graph_lock:
            if self.batch_engine is None:
                self._clear_target_linear_batch_session_cache()
                return {
                    "target_session_cache_commit": False,
                    "reason": "missing_batch_engine",
                    "sampling_target_session_stop_reason": stop_reason,
                }
            target_tokens = [int(token_id) for token_id in target_tokens]
            if not target_tokens:
                return {
                    "target_session_cache_commit": False,
                    "reason": "empty_target_tokens",
                    "sampling_target_session_stop_reason": stop_reason,
                }
            cache = self._target_linear_batch_session_cache
            if cache is None:
                cache = {"sessions": {}, "row_keys": {}, "next_use": 0}
                self._target_linear_batch_session_cache = cache
            sessions: dict[str, dict[str, Any]] = cache.setdefault("sessions", {})
            row_keys: dict[int, str] = cache.setdefault("row_keys", {})
            cached = sessions.get(cache_key)
            cached_tokens = tuple(int(token_id) for token_id in (cached or {}).get("tokens") or ())
            cached_row_index = int((cached or {}).get("row_index", row_index))
            cache_matches = (
                cached is not None
                and int(cached_row_index) == int(row_index)
                and cached.get("next_logits") is not None
            )
            commit_events: list[dict[str, Any]] = []
            if cache_matches and cached_tokens == tuple(target_tokens):
                cache["next_use"] = int(cache.get("next_use", 0)) + 1
                cached["last_use"] = int(cache["next_use"])
                return {
                    "target_session_cache_commit": True,
                    "target_session_cache_key": cache_key,
                    "target_session_cache_row_index": int(row_index),
                    "target_session_cache_token_count": len(target_tokens),
                    "target_session_cache_commit_kind": "already_exact",
                    "sampling_target_session_stop_reason": stop_reason,
                    "sampling_target_session_commit_forward_count": 0,
                    "sampling_target_session_commit_events": [],
                }
            if (
                cache_matches
                and len(target_tokens) == len(cached_tokens) + 1
                and tuple(target_tokens[:-1]) == cached_tokens
            ):
                input_ids = torch.tensor([[int(target_tokens[-1])]], dtype=torch.long, device=self.device)
                position_ids = torch.tensor([[len(cached_tokens)]], dtype=torch.long, device=self.device)
                cache_seq_indices = torch.tensor([[len(cached_tokens)]], dtype=torch.long, device=self.device)
                row_indices = torch.tensor([int(row_index)], dtype=torch.long, device=self.device)
                attention_mask = torch.zeros((1, 1, 1, self.max_len), dtype=self.model.dtype, device=self.device)
                attention_mask[0, 0, 0, : len(cached_tokens) + 1] = 1
                start_ns = perf_counter_ns()
                logits = self.batch_engine.forward_rows(
                    input_ids=input_ids,
                    position_ids=position_ids,
                    row_indices=row_indices,
                    cache_seq_indices=cache_seq_indices,
                    attention_mask=attention_mask,
                )
                end_ns = perf_counter_ns()
                commit_events.append(
                    {
                        "kind": "sampling_target_batch_session_commit_decode",
                        "greedy_forward_kind": "qwen3_graph_sampling_target_batch_session_commit_decode",
                        "target_session_cache_key": cache_key,
                        "target_session_row_index": int(row_index),
                        "prefix_len": len(cached_tokens),
                        "token_id": int(target_tokens[-1]),
                        "start_ns": start_ns,
                        "end_ns": end_ns,
                        "duration_ms": _duration_ms(start_ns, end_ns),
                        "sampling_target_session_verify": True,
                        "sampling_target_session_batch_verify": True,
                        "graph_greedy_draft": False,
                        "explicit_kv_cache": True,
                        "cuda_graph": False,
                    }
                )
                cache["next_use"] = int(cache.get("next_use", 0)) + 1
                sessions[cache_key] = {
                    "cache_key": cache_key,
                    "row_index": int(row_index),
                    "tokens": tuple(target_tokens),
                    "next_logits": logits[0, 0].detach().clone(),
                    "request_id": request_id,
                    "last_use": int(cache["next_use"]),
                }
                row_keys[int(row_index)] = cache_key
                return {
                    "target_session_cache_commit": True,
                    "target_session_cache_key": cache_key,
                    "target_session_cache_row_index": int(row_index),
                    "target_session_cache_token_count": len(target_tokens),
                    "target_session_cache_commit_kind": "append_one",
                    "sampling_target_session_stop_reason": stop_reason,
                    "sampling_target_session_commit_forward_count": len(commit_events),
                    "sampling_target_session_commit_events": commit_events,
                }

            self._clear_target_linear_batch_row(torch, int(row_index))
            input_ids = torch.tensor([target_tokens], dtype=torch.long, device=self.device)
            position_ids = torch.arange(len(target_tokens), dtype=torch.long, device=self.device).unsqueeze(0)
            cache_seq_indices = torch.arange(len(target_tokens), dtype=torch.long, device=self.device)
            attention_mask = _causal_allow_mask(
                torch,
                query_seq_indices=cache_seq_indices,
                max_len=self.max_len,
                dtype=self.model.dtype,
                device=self.device,
            )
            start_ns = perf_counter_ns()
            logits = self.batch_engine.prefill(
                input_ids=input_ids,
                position_ids=position_ids,
                batch_idx=int(row_index),
                cache_seq_indices=cache_seq_indices,
                attention_mask=attention_mask,
            )
            end_ns = perf_counter_ns()
            commit_events.append(
                {
                    "kind": "sampling_target_batch_session_commit_rebuild",
                    "greedy_forward_kind": "qwen3_graph_sampling_target_batch_session_commit_rebuild",
                    "target_session_cache_key": cache_key,
                    "target_session_row_index": int(row_index),
                    "prefix_len": len(target_tokens),
                    "token_id": int(target_tokens[-1]),
                    "start_ns": start_ns,
                    "end_ns": end_ns,
                    "duration_ms": _duration_ms(start_ns, end_ns),
                    "sampling_target_session_verify": True,
                    "sampling_target_session_batch_verify": True,
                    "graph_greedy_draft": False,
                    "explicit_kv_cache": True,
                    "cuda_graph": False,
                }
            )
            cache["next_use"] = int(cache.get("next_use", 0)) + 1
            sessions[cache_key] = {
                "cache_key": cache_key,
                "row_index": int(row_index),
                "tokens": tuple(target_tokens),
                "next_logits": logits[0, -1].detach().clone(),
                "request_id": request_id,
                "last_use": int(cache["next_use"]),
            }
            row_keys[int(row_index)] = cache_key
            return {
                "target_session_cache_commit": True,
                "target_session_cache_key": cache_key,
                "target_session_cache_row_index": int(row_index),
                "target_session_cache_token_count": len(target_tokens),
                "target_session_cache_commit_kind": "rebuild_actual_path",
                "proposal_id": proposal_id,
                "sampling_target_session_stop_reason": stop_reason,
                "sampling_target_session_commit_forward_count": len(commit_events),
                "sampling_target_session_commit_events": commit_events,
            }

    def _linear_verify_batch_tree_attention(self, requests: list[LinearForwardInput]) -> list[LinearForwardOutput]:
        """Map each linear draft to a chain tree and verify the batch in one graph step."""
        shared_forward_id = f"linear_tree_attention_qwen3_graph:{perf_counter_ns()}:{len(requests)}"
        tree_inputs = [_linear_request_to_tree_input(request) for request in requests]
        tree_outputs = self.tree_forward_batch(tree_inputs)
        outputs: list[LinearForwardOutput] = []
        for index, (request, tree_output) in enumerate(zip(requests, tree_outputs)):
            output = _linear_output_from_tree_output(
                request,
                tree_output,
                batch_index=index,
                batch_size=len(requests),
                shared_forward_id=shared_forward_id,
            )
            outputs.append(output)
        return outputs

    def _linear_verify_batch_prefix_attention(self, requests: list[LinearForwardInput]) -> list[LinearForwardOutput]:
        """Verify linear drafts with per-prefix prefill and batched decode steps."""
        import torch

        if not requests:
            return []
        if self.batch_engine is None:
            return [
                self._linear_verify_graph(request, batch_index=index, batch_size=len(requests))
                for index, request in enumerate(requests)
            ]
        if len(requests) > int(self.max_graph_batch_size):
            raise Qwen3GraphBackendUnavailable(
                f"qwen3_graph linear batch size {len(requests)} exceeds captured batch size {self.max_graph_batch_size}"
            )
        for request in requests:
            if not request.prefix_ids:
                raise ValueError("qwen3_graph linear prefix batch requires non-empty prefixes.")
            draft_tokens = [int(token_id) for token_id in request.draft_tokens]
            if len(draft_tokens) > int(self.max_graph_tokens):
                raise Qwen3GraphBackendUnavailable(
                    f"qwen3_graph verify token count {len(draft_tokens)} exceeds captured max {self.max_graph_tokens}"
                )
            if len(request.prefix_ids) + len(draft_tokens) > int(self.max_len):
                raise Qwen3GraphBackendUnavailable(
                    f"qwen3_graph linear verify length {len(request.prefix_ids) + len(draft_tokens)} exceeds cache max {self.max_len}"
                )

        with self._graph_lock:
            pad_token_id = _pad_token_id(self.tokenizer, self.model)
            batch_size = len(requests)
            dtype = self.model.dtype
            device = self.device
            self.batch_engine.reset()
            prefix_last_logits: list[Any] = []
            for row_index, request in enumerate(requests):
                prefix_ids = [int(token_id) for token_id in request.prefix_ids]
                prefix_len = len(prefix_ids)
                input_ids = torch.tensor([prefix_ids], dtype=torch.long, device=device)
                position_ids = torch.arange(prefix_len, dtype=torch.long, device=device).unsqueeze(0)
                cache_seq_indices = torch.arange(prefix_len, dtype=torch.long, device=device)
                attention_mask = _causal_allow_mask(
                    torch,
                    query_seq_indices=cache_seq_indices,
                    max_len=self.max_len,
                    dtype=dtype,
                    device=device,
                )
                logits = self.batch_engine.prefill(
                    input_ids=input_ids,
                    position_ids=position_ids,
                    batch_idx=row_index,
                    cache_seq_indices=cache_seq_indices,
                    attention_mask=attention_mask,
                )
                prefix_last_logits.append(logits[0, -1].detach())

            forward_start_ns = perf_counter_ns()
            next_logits_by_row: list[Any | None] = [logits for logits in prefix_last_logits]
            draft_target_tokens_by_row: list[list[int]] = [[] for _ in requests]
            bonus_tokens: list[int | None] = [None for _ in requests]
            matched: list[bool] = [True for _ in requests]
            finished: list[bool] = [False for _ in requests]
            decode_step_count = 0
            used_compact_decode_forward = False
            decode_active_sizes: list[int] = []
            max_draft_len = max(len(request.draft_tokens) for request in requests)

            for step_index in range(max_draft_len):
                feed_rows: list[int] = []
                bonus_after_feed: list[int] = []
                for row_index, request in enumerate(requests):
                    if finished[row_index] or not matched[row_index]:
                        continue
                    draft_tokens = [int(token_id) for token_id in request.draft_tokens]
                    if step_index >= len(draft_tokens):
                        continue
                    logits_for_row = next_logits_by_row[row_index]
                    if logits_for_row is None:
                        raise ValueError("qwen3_graph linear prefix batch missing logits for active row.")
                    target_token = int(torch.argmax(logits_for_row.detach().float()).item())
                    draft_target_tokens_by_row[row_index].append(target_token)
                    if target_token != int(draft_tokens[step_index]):
                        matched[row_index] = False
                        finished[row_index] = True
                        continue
                    if step_index + 1 < len(draft_tokens):
                        feed_rows.append(row_index)
                    elif request.allow_bonus:
                        feed_rows.append(row_index)
                        bonus_after_feed.append(row_index)
                    else:
                        finished[row_index] = True

                if not feed_rows:
                    continue

                decode_active_sizes.append(len(feed_rows))
                if hasattr(self.batch_engine, "forward_rows"):
                    used_compact_decode_forward = True
                    active_batch_size = len(feed_rows)
                    input_ids = torch.empty((active_batch_size, 1), dtype=torch.long, device=device)
                    position_ids = torch.empty((active_batch_size, 1), dtype=torch.long, device=device)
                    cache_seq_indices = torch.empty((active_batch_size, 1), dtype=torch.long, device=device)
                    attention_mask = torch.zeros((active_batch_size, 1, 1, self.max_len), dtype=dtype, device=device)
                    for local_index, row_index in enumerate(feed_rows):
                        draft_token = int(requests[row_index].draft_tokens[step_index])
                        seq_index = len(requests[row_index].prefix_ids) + step_index
                        input_ids[local_index, 0] = draft_token
                        position_ids[local_index, 0] = seq_index
                        cache_seq_indices[local_index, 0] = seq_index
                        attention_mask[local_index, 0, 0, : seq_index + 1] = 1
                    row_indices = torch.tensor(feed_rows, dtype=torch.long, device=device)
                    step_logits = self.batch_engine.forward_rows(
                        input_ids=input_ids,
                        position_ids=position_ids,
                        row_indices=row_indices,
                        cache_seq_indices=cache_seq_indices,
                        attention_mask=attention_mask,
                    )
                    step_logits_by_row = {
                        int(row_index): step_logits[local_index, 0].detach()
                        for local_index, row_index in enumerate(feed_rows)
                    }
                else:
                    input_ids = torch.full((batch_size, 1), pad_token_id, dtype=torch.long, device=device)
                    position_ids = torch.full((batch_size, 1), self.max_len - 1, dtype=torch.long, device=device)
                    cache_seq_indices = torch.full((batch_size, 1), self.max_len - 1, dtype=torch.long, device=device)
                    attention_mask = torch.zeros((batch_size, 1, 1, self.max_len), dtype=dtype, device=device)
                    attention_mask[:, :, :, 0] = 1
                    for row_index in feed_rows:
                        draft_token = int(requests[row_index].draft_tokens[step_index])
                        seq_index = len(requests[row_index].prefix_ids) + step_index
                        input_ids[row_index, 0] = draft_token
                        position_ids[row_index, 0] = seq_index
                        cache_seq_indices[row_index, 0] = seq_index
                        attention_mask[row_index, 0, 0, : seq_index + 1] = 1

                    cache_batch_indices = torch.arange(batch_size, dtype=torch.long, device=device)
                    step_logits = self.batch_engine.forward(
                        input_ids=input_ids,
                        position_ids=position_ids,
                        cache_batch_indices=cache_batch_indices,
                        cache_seq_indices=cache_seq_indices.flatten(),
                        attention_mask=attention_mask,
                    )
                    step_logits_by_row = {
                        int(row_index): step_logits[row_index, 0].detach() for row_index in feed_rows
                    }
                decode_step_count += 1
                for row_index in feed_rows:
                    next_logits_by_row[row_index] = step_logits_by_row[int(row_index)]
                for row_index in bonus_after_feed:
                    logits_for_row = next_logits_by_row[row_index]
                    if logits_for_row is None:
                        raise ValueError("qwen3_graph linear prefix batch missing bonus logits.")
                    bonus_tokens[row_index] = int(torch.argmax(logits_for_row.detach().float()).item())
                    finished[row_index] = True

            forward_end_ns = perf_counter_ns()

        shared_forward_id = f"linear_prefix_batch_qwen3_graph:{forward_start_ns}:{len(requests)}"
        use_cuda_graph = (
            not used_compact_decode_forward
            and bool(getattr(self.batch_engine, "_use_cuda_graphs", True))
            and batch_size == int(self.max_graph_batch_size)
        )
        outputs: list[LinearForwardOutput] = []
        for index, request in enumerate(requests):
            draft_tokens = [int(token_id) for token_id in request.draft_tokens]
            prefix_len = len(request.prefix_ids)
            draft_target_tokens = list(draft_target_tokens_by_row[index])
            bonus_token = bonus_tokens[index]
            outputs.append(
                LinearForwardOutput(
                    draft_target_tokens=draft_target_tokens,
                    bonus_token=bonus_token,
                    metadata={
                        "linear_forward_kind": "linear_prefix_batch_qwen3_graph",
                        "linear_forward_batch_kind": "linear_prefix_batch_qwen3_graph",
                        "batch_index": index,
                        "batch_size": batch_size,
                        "active_batch_size": batch_size,
                        "draft_token_count": len(draft_tokens),
                        "graph_verify_token_count": len(draft_target_tokens),
                        "graph_output_token_count": len(draft_target_tokens) + (1 if bonus_token is not None else 0),
                        "graph_prefill_token_count": prefix_len,
                        "graph_sequence_token_count": prefix_len + len(draft_tokens),
                        "graph_decode_step_count": decode_step_count,
                        "target_forward_call_count": max(1, decode_step_count),
                        "shared_forward_id": shared_forward_id,
                        "single_pass_linear_verify": False,
                        "step_batched_linear_verify": True,
                        "linear_prefix_batch_compact_forward": used_compact_decode_forward,
                        "linear_prefix_batch_decode_active_sizes": list(decode_active_sizes),
                        "causal_safe_prefix_batch": True,
                        "explicit_kv_cache": True,
                        "cuda_graph": use_cuda_graph,
                        "max_graph_tokens": self.max_graph_tokens,
                        "max_graph_batch_size": self.max_graph_batch_size,
                    },
                )
            )
        return outputs

    def _linear_verify_batch_grouped_by_draft_length(
        self,
        requests: list[LinearForwardInput],
    ) -> list[LinearForwardOutput]:
        """Batch linear verify by draft length to keep graph positions exact."""
        if _env_flag("SPECPLATFORM_QWEN3_GRAPH_LINEAR_CHAIN_TREE_BATCH", False):
            outputs = self._linear_verify_batch_tree_attention(requests)
            for index, output in enumerate(outputs):
                metadata = dict(output.metadata)
                metadata.update(
                    {
                        "batch_index": int(index),
                        "batch_size": len(requests),
                        "linear_forward_batch_grouped_by_draft_length": False,
                        "linear_forward_batch_group_count": 1,
                        "linear_forward_batch_group_index": 0,
                        "linear_forward_batch_group_local_index": int(index),
                        "linear_forward_batch_group_size": len(requests),
                        "linear_forward_batch_original_size": len(requests),
                        "linear_forward_batch_split_reason": "linear_chain_tree_batch_experimental",
                    }
                )
                output.metadata = metadata
            return outputs

        groups: dict[int, list[tuple[int, LinearForwardInput]]] = {}
        for index, request in enumerate(requests):
            groups.setdefault(len(request.draft_tokens), []).append((index, request))
        if len(groups) == 1 and next(iter(groups)) == 1:
            return self._linear_verify_batch_tree_attention(requests)

        outputs: list[LinearForwardOutput | None] = [None for _ in requests]
        group_count = len(groups)
        for group_index, (draft_length, entries) in enumerate(groups.items()):
            group_requests = [request for _index, request in entries]
            if (
                len(group_requests) == 1
                and _env_flag("SPECPLATFORM_QWEN3_GRAPH_LINEAR_SINGLE_REQUEST_BATCH_PATH", False)
                and int(draft_length) > 0
            ):
                if int(draft_length) == 1:
                    group_outputs = self._linear_verify_batch_tree_attention(group_requests)
                else:
                    group_outputs = self._linear_verify_batch_prefix_attention(group_requests)
            elif len(group_requests) == 1:
                group_outputs = []
                for original_index, group_request in entries:
                    group_outputs.append(
                        self._linear_verify_graph(
                            group_request,
                            batch_index=int(original_index),
                            batch_size=len(requests),
                        )
                    )
            elif int(draft_length) == 0:
                group_outputs = []
                for original_index, group_request in entries:
                    group_outputs.append(
                        self._linear_verify_graph(
                            group_request,
                            batch_index=int(original_index),
                            batch_size=len(requests),
                        )
                    )
            elif int(draft_length) == 1:
                group_outputs = self._linear_verify_batch_tree_attention(group_requests)
            else:
                group_outputs = self._linear_verify_batch_tree_attention(group_requests)
            for local_index, ((original_index, _request), output) in enumerate(zip(entries, group_outputs)):
                metadata = dict(output.metadata)
                metadata.update(
                    {
                        "batch_index": int(original_index),
                        "batch_size": len(requests),
                        "linear_forward_batch_grouped_by_draft_length": True,
                        "linear_forward_batch_group_count": group_count,
                        "linear_forward_batch_group_index": int(group_index),
                        "linear_forward_batch_group_local_index": int(local_index),
                        "linear_forward_batch_group_size": len(entries),
                        "linear_forward_batch_group_draft_length": int(draft_length),
                        "linear_forward_batch_original_size": len(requests),
                        "linear_forward_batch_split_reason": (
                            "mixed_draft_length"
                            if int(draft_length) == 1
                            else "multi_token_linear_tree_batch"
                        ),
                    }
                )
                output.metadata = metadata
                outputs[int(original_index)] = output
        if any(output is None for output in outputs):
            raise ValueError("qwen3_graph grouped linear verify did not produce all outputs.")
        return [output for output in outputs if output is not None]

    def _greedy_next_token_graph(self, prefix_ids: list[int]) -> int:
        import torch

        logits = self._verify_path_logits(prefix_ids=[int(token_id) for token_id in prefix_ids], draft_tokens=[])[0, -1]
        return int(torch.argmax(logits.detach().float()).item())

    def _tree_forward_batch_graph(self, requests: list[TreeForwardInput]) -> list[TreeForwardOutput]:
        import torch

        pad_token_id = _pad_token_id(self.tokenizer, self.model)
        request_count = len(requests)
        use_cuda_graph = bool(getattr(self.batch_engine, "_use_cuda_graphs", True))
        graph_batch_size = int(self.max_graph_batch_size) if use_cuda_graph else request_count
        active_nodes = max(1, max(len(request.nodes) for request in requests))
        dtype = self.model.dtype
        device = self.device

        self.batch_engine.reset()
        prefix_last_logits: list[Any] = []
        for row_index, request in enumerate(requests):
            prefix_ids = [int(token_id) for token_id in request.prefix_ids]
            prefix_len = len(prefix_ids)
            input_ids = torch.tensor([prefix_ids], dtype=torch.long, device=device)
            position_ids = torch.arange(prefix_len, dtype=torch.long, device=device).unsqueeze(0)
            cache_seq_indices = torch.arange(prefix_len, dtype=torch.long, device=device)
            attention_mask = _causal_allow_mask(
                torch,
                query_seq_indices=cache_seq_indices,
                max_len=self.max_len,
                dtype=dtype,
                device=device,
            )
            logits = self.batch_engine.prefill(
                input_ids=input_ids,
                position_ids=position_ids,
                batch_idx=row_index,
                cache_seq_indices=cache_seq_indices,
                attention_mask=attention_mask,
            )
            prefix_last_logits.append(logits[0, -1].detach())

        input_ids = torch.full((graph_batch_size, active_nodes), pad_token_id, dtype=torch.long, device=device)
        position_ids = torch.full((graph_batch_size, active_nodes), self.max_len - 1, dtype=torch.long, device=device)
        cache_seq_indices = torch.full((graph_batch_size, active_nodes), self.max_len - 1, dtype=torch.long, device=device)
        _fill_unique_cache_seq_padding(
            torch,
            cache_seq_indices,
            max_len=int(self.max_len),
            prefix_lens=[
                *[len(request.prefix_ids) for request in requests],
                *[0 for _ in range(max(0, graph_batch_size - request_count))],
            ],
        )
        attention_mask = torch.zeros((graph_batch_size, 1, active_nodes, self.max_len), dtype=dtype, device=device)
        attention_mask[:, :, :, 0] = 1

        for row_index, request in enumerate(requests):
            prefix_len = len(request.prefix_ids)
            for node_index, node in enumerate(request.nodes):
                cache_index = prefix_len + node_index
                input_ids[row_index, node_index] = int(node.token_id)
                position_ids[row_index, node_index] = prefix_len + int(node.depth) - 1
                cache_seq_indices[row_index, node_index] = cache_index
                _fill_tree_node_allow_mask(
                    attention_mask[row_index, 0, node_index],
                    prefix_len=prefix_len,
                    node=node,
                    node_index=node_index,
                    nodes=request.nodes,
                )

        cache_batch_indices = torch.arange(graph_batch_size, dtype=torch.long, device=device).repeat_interleave(active_nodes)
        graph_logits = self.batch_engine.forward(
            input_ids=input_ids,
            position_ids=position_ids,
            cache_batch_indices=cache_batch_indices,
            cache_seq_indices=cache_seq_indices.flatten(),
            attention_mask=attention_mask,
        )

        outputs: list[TreeForwardOutput] = []
        for row_index, request in enumerate(requests):
            parent_ids = _tree_parent_ids_with_extra(request.nodes, request.metadata)
            node_index_by_id = {int(node.node_id): index for index, node in enumerate(request.nodes)}
            choices: list[TreeForwardChoice] = []
            for parent_id in parent_ids:
                logits = (
                    prefix_last_logits[row_index]
                    if parent_id is None
                    else graph_logits[row_index, node_index_by_id[int(parent_id)]].detach()
                )
                choices.append(
                    TreeForwardChoice(
                        parent_node_id=parent_id,
                        target_token_id=int(torch.argmax(logits.detach().float()).item()),
                        prefix_len=_tree_parent_prefix_len(len(request.prefix_ids), request.nodes, parent_id),
                    )
                )
            outputs.append(
                TreeForwardOutput(
                    choices=choices,
                    metadata={
                        "tree_forward_kind": "tree_attention_qwen3_graph",
                        "tree_forward_batch_kind": "tree_attention_batch_qwen3_graph",
                        "batch_index": row_index,
                        "batch_size": request_count,
                        "active_batch_size": graph_batch_size,
                        "graph_batch_size": graph_batch_size,
                        "node_count": len(request.nodes),
                        "choice_count": len(parent_ids),
                        "padded_token_count": active_nodes,
                        "graph_prefill_token_count": len(request.prefix_ids),
                        "graph_verify_token_count": len(request.nodes),
                        "target_forward_call_count": 1,
                        "single_pass_tree_verify": True,
                        "explicit_kv_cache": True,
                        "cuda_graph": use_cuda_graph,
                        "max_graph_tokens": self.max_graph_tokens,
                        "max_graph_batch_size": self.max_graph_batch_size,
                    },
                )
            )
        return outputs

    def _tree_forward_batch_graph_full_prefill(
        self, requests: list[TreeForwardInput]
    ) -> list[TreeForwardOutput]:
        """Run full-prefix tree verification for a request batch in one compact forward."""
        import torch

        if self.batch_engine is None:
            return [
                self._tree_forward_graph_full_prefill(
                    request,
                    batch_index=index,
                    batch_size=len(requests),
                )
                for index, request in enumerate(requests)
            ]

        self._clear_greedy_draft_cache()
        batch_size = len(requests)
        pad_token_id = _pad_token_id(self.tokenizer, self.model)
        dtype = self.model.dtype
        device = self.device
        packed_lengths = [len(request.prefix_ids) + len(request.nodes) for request in requests]
        active_len = max(1, max(packed_lengths))
        forward_max_len = active_len

        if active_len > int(self.max_len):
            raise Qwen3GraphBackendUnavailable(
                f"qwen3_graph packed tree length {active_len} exceeds cache max {self.max_len}"
            )

        input_ids = torch.full((batch_size, active_len), pad_token_id, dtype=torch.long, device=device)
        position_ids = torch.zeros((batch_size, active_len), dtype=torch.long, device=device)
        cache_seq_indices = (
            torch.arange(active_len, dtype=torch.long, device=device)
            .unsqueeze(0)
            .repeat(batch_size, 1)
        )
        attention_mask = torch.zeros((batch_size, 1, active_len, forward_max_len), dtype=dtype, device=device)
        attention_mask[:, :, :, 0] = 1

        for row_index, request in enumerate(requests):
            prefix_ids = [int(token_id) for token_id in request.prefix_ids]
            prefix_len = len(prefix_ids)
            for token_index, token_id in enumerate(prefix_ids):
                input_ids[row_index, token_index] = int(token_id)
                position_ids[row_index, token_index] = token_index
                attention_mask[row_index, 0, token_index, : token_index + 1] = 1
            for node_index, node in enumerate(request.nodes):
                packed_index = prefix_len + node_index
                input_ids[row_index, packed_index] = int(node.token_id)
                position_ids[row_index, packed_index] = prefix_len + int(node.depth) - 1
                _fill_tree_node_allow_mask(
                    attention_mask[row_index, 0, packed_index],
                    prefix_len=prefix_len,
                    node=node,
                    node_index=node_index,
                    nodes=request.nodes,
                )

        cache_batch_indices = torch.arange(batch_size, dtype=torch.long, device=device).repeat_interleave(active_len)
        model_attention_mask = attention_mask
        if model_attention_mask.min() == 0:
            model_attention_mask = torch.zeros_like(model_attention_mask).masked_fill(
                model_attention_mask.eq(0.0), float("-inf")
            )
        temp_cache = KVCache(
            config=self.model.config,
            max_n_beams=active_len,
            max_len=forward_max_len,
            device=device,
            dtype=dtype,
            batch_size=batch_size,
        )
        with torch.inference_mode():
            logits, _ = self.model.forward(
                input_ids=input_ids,
                position_ids=position_ids,
                cache_batch_indices=cache_batch_indices,
                cache_seq_indices=cache_seq_indices.flatten(),
                attention_mask=model_attention_mask,
                past_key_values=temp_cache,
            )

        shared_forward_id = f"tree_attention_full_prefill_batch_qwen3_graph:{perf_counter_ns()}:{batch_size}"
        outputs: list[TreeForwardOutput] = []
        for row_index, request in enumerate(requests):
            prefix_len = len(request.prefix_ids)
            parent_ids = _tree_parent_ids_with_extra(request.nodes, request.metadata)
            node_index_by_id = {int(node.node_id): index for index, node in enumerate(request.nodes)}
            choices: list[TreeForwardChoice] = []
            for parent_id in parent_ids:
                logit_pos = prefix_len - 1 if parent_id is None else prefix_len + int(node_index_by_id[int(parent_id)])
                parent_logits = logits[row_index, logit_pos].detach()
                choices.append(
                    TreeForwardChoice(
                        parent_node_id=parent_id,
                        target_token_id=int(torch.argmax(parent_logits.float()).item()),
                        prefix_len=_tree_parent_prefix_len(prefix_len, request.nodes, parent_id),
                    )
                )
            outputs.append(
                TreeForwardOutput(
                    choices=choices,
                    metadata={
                        "tree_forward_kind": "tree_attention_full_prefill_batch_qwen3_graph",
                        "tree_forward_batch_kind": "tree_attention_full_prefill_batch_qwen3_graph",
                        "batch_index": row_index,
                        "batch_size": batch_size,
                        "active_batch_size": batch_size,
                        "graph_batch_size": batch_size,
                        "node_count": len(request.nodes),
                        "choice_count": len(parent_ids),
                        "packed_token_count": packed_lengths[row_index],
                        "padded_token_count": active_len,
                        "full_prefill_temp_cache_max_len": forward_max_len,
                        "graph_prefill_token_count": prefix_len,
                        "graph_verify_token_count": len(request.nodes),
                        "target_forward_call_count": 1,
                        "shared_forward_id": shared_forward_id,
                        "single_pass_tree_verify": True,
                        "full_prefill_tree_verify": True,
                        "batched_full_prefill_tree_verify": True,
                        "explicit_kv_cache": True,
                        "cuda_graph": False,
                        "max_graph_tokens": self.max_graph_tokens,
                        "max_graph_batch_size": self.max_graph_batch_size,
                    },
                )
            )
        return outputs

    def _tree_forward_graph_full_prefill(
        self,
        request: TreeForwardInput,
        *,
        batch_index: int,
        batch_size: int,
    ) -> TreeForwardOutput:
        import torch

        self._clear_greedy_draft_cache()
        self.engine.reset()
        prefix_ids = [int(token_id) for token_id in request.prefix_ids]
        prefix_len = len(prefix_ids)
        packed_token_ids = [*prefix_ids, *[int(node.token_id) for node in request.nodes]]
        total_len = len(packed_token_ids)
        if total_len > int(self.max_len):
            raise Qwen3GraphBackendUnavailable(
                f"qwen3_graph packed tree length {total_len} exceeds cache max {self.max_len}"
            )

        dtype = self.model.dtype
        device = self.device
        input_ids = torch.tensor([packed_token_ids], dtype=torch.long, device=device)
        position_ids = torch.tensor(
            [
                [
                    *range(prefix_len),
                    *[prefix_len + int(node.depth) - 1 for node in request.nodes],
                ]
            ],
            dtype=torch.long,
            device=device,
        )
        cache_seq_indices = torch.arange(total_len, dtype=torch.long, device=device)
        attention_mask = torch.zeros((1, 1, total_len, self.max_len), dtype=dtype, device=device)
        for query_pos in range(prefix_len):
            attention_mask[0, 0, query_pos, : query_pos + 1] = 1
        for node_index, node in enumerate(request.nodes):
            _fill_tree_node_allow_mask(
                attention_mask[0, 0, prefix_len + node_index],
                prefix_len=prefix_len,
                node=node,
                node_index=node_index,
                nodes=request.nodes,
            )

        logits = self.engine.prefill(
            input_ids=input_ids,
            position_ids=position_ids,
            batch_idx=0,
            cache_seq_indices=cache_seq_indices,
            attention_mask=attention_mask,
        )
        parent_ids = _tree_parent_ids_with_extra(request.nodes, request.metadata)
        node_index_by_id = {int(node.node_id): index for index, node in enumerate(request.nodes)}
        choices: list[TreeForwardChoice] = []
        for parent_id in parent_ids:
            logit_pos = prefix_len - 1 if parent_id is None else prefix_len + int(node_index_by_id[int(parent_id)])
            parent_logits = logits[0, logit_pos].detach()
            choices.append(
                TreeForwardChoice(
                    parent_node_id=parent_id,
                    target_token_id=int(torch.argmax(parent_logits.float()).item()),
                    prefix_len=_tree_parent_prefix_len(prefix_len, request.nodes, parent_id),
                )
            )
        return TreeForwardOutput(
            choices=choices,
            metadata={
                "tree_forward_kind": "tree_attention_full_prefill_qwen3_graph",
                "tree_forward_batch_kind": "tree_attention_full_prefill_qwen3_graph",
                "batch_index": int(batch_index),
                "batch_size": int(batch_size),
                "active_batch_size": 1,
                "graph_batch_size": 1,
                "node_count": len(request.nodes),
                "choice_count": len(parent_ids),
                "packed_token_count": total_len,
                "graph_prefill_token_count": prefix_len,
                "graph_verify_token_count": len(request.nodes),
                "target_forward_call_count": 1,
                "single_pass_tree_verify": True,
                "full_prefill_tree_verify": True,
                "explicit_kv_cache": True,
                "cuda_graph": False,
                "max_graph_tokens": self.max_graph_tokens,
                "max_graph_batch_size": self.max_graph_batch_size,
            },
        )

    def _target_session_prefill_or_reuse(
        self,
        torch: Any,
        request: TreeForwardInput,
        prefix_ids: list[int],
    ) -> tuple[Any, dict[str, Any]]:
        """Return next-token logits for a tree root using a persistent target session cache."""
        prefix_tuple = tuple(int(token_id) for token_id in prefix_ids)
        metadata = dict(request.metadata or {})
        cache_key = _tree_target_session_cache_key(
            request_id=metadata.get("request_id"),
            metadata=metadata,
        )
        cached = self._target_session_cache
        if (
            cached is not None
            and str(cached.get("cache_key")) == cache_key
            and tuple(int(token_id) for token_id in cached.get("tokens") or ()) == prefix_tuple
            and cached.get("next_logits") is not None
        ):
            return cached["next_logits"].detach(), {
                "target_session_cache_key": cache_key,
                "target_session_cache_reused": True,
                "target_session_cache_seeded": False,
                "target_session_cache_token_count": len(prefix_tuple),
                "target_session_prefill_forwarded_token_count": 0,
            }

        reset_reason = "empty_cache"
        if cached is not None and str(cached.get("cache_key")) != cache_key:
            reset_reason = "cache_key_mismatch"
        elif cached is not None:
            reset_reason = "prefix_tokens_not_exact"
        self._clear_target_session_cache()
        self.engine.reset()
        prefix_len = len(prefix_ids)
        input_ids = torch.tensor([prefix_ids], dtype=torch.long, device=self.device)
        position_ids = torch.arange(prefix_len, dtype=torch.long, device=self.device).unsqueeze(0)
        cache_seq_indices = torch.arange(prefix_len, dtype=torch.long, device=self.device)
        attention_mask = _causal_allow_mask(
            torch,
            query_seq_indices=cache_seq_indices,
            max_len=self.max_len,
            dtype=self.model.dtype,
            device=self.device,
        )
        prefix_logits = self.engine.prefill(
            input_ids=input_ids,
            position_ids=position_ids,
            batch_idx=0,
            cache_seq_indices=cache_seq_indices,
            attention_mask=attention_mask,
        )
        next_logits = prefix_logits[0, -1].detach().clone()
        self._target_session_cache = {
            "cache_key": cache_key,
            "tokens": prefix_tuple,
            "next_logits": next_logits,
            "request_id": metadata.get("request_id"),
        }
        return next_logits, {
            "target_session_cache_key": cache_key,
            "target_session_cache_reused": False,
            "target_session_cache_seeded": True,
            "target_session_cache_reset_reason": reset_reason,
            "target_session_cache_token_count": len(prefix_tuple),
            "target_session_prefill_forwarded_token_count": prefix_len,
        }

    def _tree_forward_graph_session_single_pass(self, request: TreeForwardInput) -> TreeForwardOutput:
        import torch

        self._clear_greedy_draft_cache()
        prefix_ids = [int(token_id) for token_id in request.prefix_ids]
        prefix_len = len(prefix_ids)
        node_count = len(request.nodes)
        if node_count <= 0:
            prefix_last_logits, target_session_metadata = self._target_session_prefill_or_reuse(
                torch,
                request,
                prefix_ids,
            )
            return TreeForwardOutput(
                choices=[
                    TreeForwardChoice(
                        parent_node_id=None,
                        target_token_id=int(torch.argmax(prefix_last_logits.detach().float()).item()),
                        prefix_len=prefix_len,
                    )
                ],
                metadata={
                    "tree_forward_kind": "tree_attention_session_single_pass_qwen3_graph",
                    "tree_forward_batch_kind": "tree_attention_session_single_pass_qwen3_graph",
                    "batch_index": 0,
                    "batch_size": 1,
                    "active_batch_size": 1,
                    "graph_batch_size": 1,
                    "node_count": 0,
                    "choice_count": 1,
                    "graph_prefill_token_count": prefix_len,
                    "graph_verify_token_count": 0,
                    "target_forward_call_count": 1,
                    "single_pass_tree_verify": True,
                    "session_single_pass_tree_verify": True,
                    "explicit_kv_cache": True,
                    "cuda_graph": True,
                    **target_session_metadata,
                },
            )
        if node_count > int(self.max_graph_tokens):
            raise Qwen3GraphBackendUnavailable(
                f"qwen3_graph session tree node count {node_count} exceeds captured max {self.max_graph_tokens}"
            )

        dtype = self.model.dtype
        device = self.device
        prefix_last_logits, target_session_metadata = self._target_session_prefill_or_reuse(
            torch,
            request,
            prefix_ids,
        )

        input_ids = torch.tensor(
            [[int(node.token_id) for node in request.nodes]],
            dtype=torch.long,
            device=device,
        )
        position_ids = torch.tensor(
            [[prefix_len + int(node.depth) - 1 for node in request.nodes]],
            dtype=torch.long,
            device=device,
        )
        cache_batch_indices = torch.zeros((node_count,), dtype=torch.long, device=device)
        cache_seq_indices = torch.tensor(
            [prefix_len + index for index, _node in enumerate(request.nodes)],
            dtype=torch.long,
            device=device,
        )
        attention_mask = torch.zeros((1, 1, node_count, self.max_len), dtype=dtype, device=device)
        for node_index, node in enumerate(request.nodes):
            _fill_tree_node_allow_mask(
                attention_mask[0, 0, node_index],
                prefix_len=prefix_len,
                node=node,
                node_index=node_index,
                nodes=request.nodes,
            )

        graph_logits = self.engine.forward(
            input_ids=input_ids,
            position_ids=position_ids,
            cache_batch_indices=cache_batch_indices,
            cache_seq_indices=cache_seq_indices,
            attention_mask=attention_mask,
        )
        metadata = dict(request.metadata or {})
        self._target_tree_forward_cache = {
            "cache_key": _tree_target_session_cache_key(
                request_id=metadata.get("request_id"),
                metadata=metadata,
            ),
            "prefix_tokens": tuple(prefix_ids),
            "node_logits": {
                int(node.node_id): graph_logits[0, index].detach().clone()
                for index, node in enumerate(request.nodes)
            },
            "node_positions": {
                int(node.node_id): int(prefix_len + index)
                for index, node in enumerate(request.nodes)
            },
            "tree_forward_kind": "tree_attention_session_single_pass_qwen3_graph",
        }

        parent_ids = _tree_parent_ids_with_extra(request.nodes, request.metadata)
        node_index_by_id = {int(node.node_id): index for index, node in enumerate(request.nodes)}
        choices: list[TreeForwardChoice] = []
        for parent_id in parent_ids:
            logits = (
                prefix_last_logits
                if parent_id is None
                else graph_logits[0, int(node_index_by_id[int(parent_id)])].detach()
            )
            choices.append(
                TreeForwardChoice(
                    parent_node_id=parent_id,
                    target_token_id=int(torch.argmax(logits.detach().float()).item()),
                    prefix_len=_tree_parent_prefix_len(prefix_len, request.nodes, parent_id),
                )
            )
        path_exact_metadata: dict[str, Any] = {}
        if _env_flag("SPECPLATFORM_QWEN3_GRAPH_SESSION_SINGLE_PASS_EXACT_PATH", True):
            choices, path_exact_metadata = self._correct_session_single_pass_path_choices(
                torch,
                request,
                choices,
                prefix_len=prefix_len,
            )
        target_session_prefill_forwarded = int(
            target_session_metadata.get("target_session_prefill_forwarded_token_count", prefix_len)
        )
        return TreeForwardOutput(
            choices=choices,
            metadata={
                "tree_forward_kind": "tree_attention_session_single_pass_qwen3_graph",
                "tree_forward_batch_kind": "tree_attention_session_single_pass_qwen3_graph",
                "batch_index": 0,
                "batch_size": 1,
                "active_batch_size": 1,
                "graph_batch_size": 1,
                "node_count": len(request.nodes),
                "choice_count": len(parent_ids),
                "padded_token_count": node_count,
                "graph_prefill_token_count": prefix_len,
                "graph_prefill_forwarded_token_count": target_session_prefill_forwarded,
                "graph_verify_token_count": len(request.nodes),
                "target_forward_call_count": 1 + int(path_exact_metadata.get("exact_path_forward_count") or 0),
                "single_pass_tree_verify": True,
                "session_single_pass_tree_verify": True,
                **path_exact_metadata,
                "explicit_kv_cache": True,
                "cuda_graph": True,
                "max_graph_tokens": self.max_graph_tokens,
                "max_graph_batch_size": self.max_graph_batch_size,
                **target_session_metadata,
            },
        )

    def _correct_session_single_pass_path_choices(
        self,
        torch: Any,
        request: TreeForwardInput,
        choices: list[TreeForwardChoice],
        *,
        prefix_len: int,
    ) -> tuple[list[TreeForwardChoice], dict[str, Any]]:
        """Recompute the accepted path with exact cached target decode."""
        children_by_parent: dict[int | None, list[TreeForwardNode]] = {}
        for node in request.nodes:
            parent_id = None if node.parent_id is None else int(node.parent_id)
            children_by_parent.setdefault(parent_id, []).append(node)
        choice_by_parent = {choice.parent_node_id: choice for choice in choices}
        corrected = dict(choice_by_parent)
        current_parent: int | None = None
        accepted_node_ids: list[int] = []
        forward_events: list[dict[str, Any]] = []
        next_logits = None
        while current_parent in corrected:
            choice = corrected[current_parent]
            children = children_by_parent.get(current_parent, [])
            matched = next(
                (child for child in children if int(child.token_id) == int(choice.target_token_id)),
                None,
            )
            if matched is None:
                break
            accepted_node_ids.append(int(matched.node_id))
            seq_index = int(prefix_len) + len(accepted_node_ids) - 1
            next_logits, cache_event = self._forward_greedy_cache_token(
                torch,
                token_id=int(matched.token_id),
                seq_index=seq_index,
                event_index=len(accepted_node_ids) - 1,
                prefix_len=seq_index,
            )
            cache_event.update(
                {
                    "kind": "tree_session_single_pass_exact_path",
                    "greedy_forward_kind": "qwen3_graph_session_single_pass_exact_path",
                    "graph_greedy_draft": False,
                    "session_single_pass_exact_path": True,
                }
            )
            forward_events.append(cache_event)
            current_parent = int(matched.node_id)
            if current_parent not in corrected:
                break
            corrected[current_parent] = TreeForwardChoice(
                parent_node_id=current_parent,
                target_token_id=int(torch.argmax(next_logits.detach().float()).item()),
                prefix_len=int(prefix_len) + len(accepted_node_ids),
            )
        if self._target_tree_forward_cache is not None:
            self._target_tree_forward_cache.update(
                {
                    "exact_path_node_ids": tuple(accepted_node_ids),
                    "exact_path_forward_count": len(forward_events),
                    "exact_path_next_logits": None if next_logits is None else next_logits.detach().clone(),
                    "exact_path_forward_events": forward_events,
                }
            )
        corrected_choices = [corrected.get(choice.parent_node_id, choice) for choice in choices]
        return corrected_choices, {
            "session_single_pass_exact_path": True,
            "exact_path_node_ids": accepted_node_ids,
            "exact_path_forward_count": len(forward_events),
            "exact_path_forward_total_ms": sum(float(event.get("duration_ms") or 0.0) for event in forward_events),
        }

    def _tree_forward_graph_depth_staged(self, request: TreeForwardInput) -> TreeForwardOutput:
        import torch

        self._clear_greedy_draft_cache()
        prefix_ids = [int(token_id) for token_id in request.prefix_ids]
        prefix_len = len(prefix_ids)
        dtype = self.model.dtype
        device = self.device

        prefix_last_logits, target_session_metadata = self._target_session_prefill_or_reuse(
            torch,
            request,
            prefix_ids,
        )

        node_index_by_id = {int(node.node_id): index for index, node in enumerate(request.nodes)}
        node_logits: dict[int, Any] = {}
        max_depth = max((int(node.depth) for node in request.nodes), default=0)
        max_depth_width = max(
            (len([node for node in request.nodes if int(node.depth) == depth]) for depth in range(1, max_depth + 1)),
            default=0,
        )
        use_batch_row_verify = (
            _env_flag("SPECPLATFORM_QWEN3_GRAPH_DEPTH_BATCH_ROW_VERIFY", False)
            and self.batch_engine is not None
            and max_depth_width <= int(self.max_graph_batch_size)
        )
        if use_batch_row_verify:
            self.batch_engine.reset()
        depth_forward_step_count = 0
        node_row_by_id: dict[int, int] = {}
        for depth in range(1, max_depth + 1):
            depth_nodes = [node for node in request.nodes if int(node.depth) == depth]
            if not depth_nodes:
                continue
            if not use_batch_row_verify:
                for node in depth_nodes:
                    node_index = int(node_index_by_id[int(node.node_id)])
                    input_ids = torch.tensor([[int(node.token_id)]], dtype=torch.long, device=device)
                    position_ids = torch.tensor(
                        [[prefix_len + int(node.depth) - 1]],
                        dtype=torch.long,
                        device=device,
                    )
                    cache_batch_indices = torch.zeros((1,), dtype=torch.long, device=device)
                    cache_seq_indices = torch.tensor([prefix_len + node_index], dtype=torch.long, device=device)
                    attention_mask = torch.zeros((1, 1, 1, self.max_len), dtype=dtype, device=device)
                    _fill_tree_node_allow_mask(
                        attention_mask[0, 0, 0],
                        prefix_len=prefix_len,
                        node=node,
                        node_index=node_index,
                        nodes=request.nodes,
                    )
                    graph_logits = self.engine.forward(
                        input_ids=input_ids,
                        position_ids=position_ids,
                        cache_batch_indices=cache_batch_indices,
                        cache_seq_indices=cache_seq_indices,
                        attention_mask=attention_mask,
                    )
                    depth_forward_step_count += 1
                    node_logits[int(node.node_id)] = graph_logits[0, 0].detach().clone()
                continue

            active_width = len(depth_nodes)
            path_len = prefix_len + depth - 1
            if depth == 1:
                source_cache = self.engine._past_key_values
                source_rows = [0 for _node in depth_nodes]
            else:
                source_cache = self.batch_engine._past_key_values
                source_rows = [int(node_row_by_id[int(node.parent_id)]) for node in depth_nodes]
            for row_index, source_row in enumerate(source_rows):
                _copy_kv_cache_prefix(
                    source_cache,
                    source_batch_index=int(source_row),
                    destination_cache=self.batch_engine._past_key_values,
                    destination_batch_index=row_index,
                    token_count=path_len,
                )
            input_ids = torch.tensor(
                [[int(node.token_id)] for node in depth_nodes],
                dtype=torch.long,
                device=device,
            )
            position_ids = torch.full(
                (active_width, 1),
                int(path_len),
                dtype=torch.long,
                device=device,
            )
            cache_batch_indices = torch.arange(active_width, dtype=torch.long, device=device)
            cache_seq_indices = torch.full((active_width,), int(path_len), dtype=torch.long, device=device)
            attention_mask = torch.zeros((active_width, 1, 1, self.max_len), dtype=dtype, device=device)
            attention_mask[:, :, :, : path_len + 1] = 1
            graph_logits = self.batch_engine.forward(
                input_ids=input_ids,
                position_ids=position_ids,
                cache_batch_indices=cache_batch_indices,
                cache_seq_indices=cache_seq_indices,
                attention_mask=attention_mask,
            )
            depth_forward_step_count += 1
            for row_index, node in enumerate(depth_nodes):
                node_logits[int(node.node_id)] = graph_logits[row_index, 0].detach().clone()
                node_row_by_id[int(node.node_id)] = row_index

        parent_ids = _tree_parent_ids_with_extra(request.nodes, request.metadata)
        choices: list[TreeForwardChoice] = []
        for parent_id in parent_ids:
            logits = prefix_last_logits if parent_id is None else node_logits[int(parent_id)]
            choices.append(
                TreeForwardChoice(
                    parent_node_id=parent_id,
                    target_token_id=int(torch.argmax(logits.detach().float()).item()),
                    prefix_len=_tree_parent_prefix_len(prefix_len, request.nodes, parent_id),
                )
            )
        target_session_prefill_forwarded = int(
            target_session_metadata.get("target_session_prefill_forwarded_token_count", prefix_len)
        )
        return TreeForwardOutput(
            choices=choices,
            metadata={
                "tree_forward_kind": "tree_attention_depth_staged_qwen3_graph_single",
                "tree_forward_batch_kind": "tree_attention_depth_staged_qwen3_graph_single",
                "batch_index": 0,
                "batch_size": 1,
                "active_batch_size": 1,
                "graph_batch_size": 1,
                "node_count": len(request.nodes),
                "choice_count": len(parent_ids),
                "padded_token_count": max_depth_width,
                "graph_prefill_token_count": prefix_len,
                "graph_prefill_forwarded_token_count": target_session_prefill_forwarded,
                "graph_verify_token_count": len(request.nodes),
                "graph_depth_forward_step_count": depth_forward_step_count,
                "graph_depth_forwarded_node_count": len(request.nodes),
                "target_forward_call_count": max(1, depth_forward_step_count),
                "single_pass_tree_verify": False,
                "depth_staged_tree_verify": True,
                "depth_staged_node_serial": not use_batch_row_verify,
                "depth_staged_batch_row_verify": bool(use_batch_row_verify),
                "single_graph_engine_tree_verify": True,
                "explicit_kv_cache": True,
                "cuda_graph": True,
                "max_graph_tokens": self.max_graph_tokens,
                "max_graph_batch_size": self.max_graph_batch_size,
                **target_session_metadata,
            },
        )

    def _tree_forward_batch_graph_depth_staged(self, requests: list[TreeForwardInput]) -> list[TreeForwardOutput]:
        import torch

        pad_token_id = _pad_token_id(self.tokenizer, self.model)
        request_count = len(requests)
        use_cuda_graph = bool(getattr(self.batch_engine, "_use_cuda_graphs", True))
        graph_batch_size = int(self.max_graph_batch_size) if use_cuda_graph else request_count
        dtype = self.model.dtype
        device = self.device

        self.batch_engine.reset()
        prefix_last_logits: list[Any] = []
        node_logits_by_request: list[dict[int, Any]] = [dict() for _request in requests]
        node_index_by_request: list[dict[int, int]] = [
            {int(node.node_id): index for index, node in enumerate(request.nodes)}
            for request in requests
        ]

        for row_index, request in enumerate(requests):
            prefix_ids = [int(token_id) for token_id in request.prefix_ids]
            prefix_len = len(prefix_ids)
            input_ids = torch.tensor([prefix_ids], dtype=torch.long, device=device)
            position_ids = torch.arange(prefix_len, dtype=torch.long, device=device).unsqueeze(0)
            cache_seq_indices = torch.arange(prefix_len, dtype=torch.long, device=device)
            attention_mask = _causal_allow_mask(
                torch,
                query_seq_indices=cache_seq_indices,
                max_len=self.max_len,
                dtype=dtype,
                device=device,
            )
            logits = self.batch_engine.prefill(
                input_ids=input_ids,
                position_ids=position_ids,
                batch_idx=row_index,
                cache_seq_indices=cache_seq_indices,
                attention_mask=attention_mask,
            )
            prefix_last_logits.append(logits[0, -1].detach())

        max_depth = max((int(node.depth) for request in requests for node in request.nodes), default=0)
        depth_forward_step_count = 0
        total_forwarded_nodes = 0
        for depth in range(1, max_depth + 1):
            nodes_by_row = [
                [node for node in request.nodes if int(node.depth) == depth]
                for request in requests
            ]
            active_width = max((len(nodes) for nodes in nodes_by_row), default=0)
            if active_width <= 0:
                continue
            input_ids = torch.full((graph_batch_size, active_width), pad_token_id, dtype=torch.long, device=device)
            position_ids = torch.full((graph_batch_size, active_width), self.max_len - 1, dtype=torch.long, device=device)
            cache_seq_indices = torch.full(
                (graph_batch_size, active_width),
                self.max_len - 1,
                dtype=torch.long,
                device=device,
            )
            _fill_unique_cache_seq_padding(
                torch,
                cache_seq_indices,
                max_len=int(self.max_len),
                prefix_lens=[
                    *[len(request.prefix_ids) for request in requests],
                    *[0 for _ in range(max(0, graph_batch_size - request_count))],
                ],
            )
            attention_mask = torch.zeros((graph_batch_size, 1, active_width, self.max_len), dtype=dtype, device=device)
            attention_mask[:, :, :, 0] = 1

            for row_index, (request, depth_nodes) in enumerate(zip(requests, nodes_by_row)):
                prefix_len = len(request.prefix_ids)
                node_index_by_id = node_index_by_request[row_index]
                for local_index, node in enumerate(depth_nodes):
                    node_index = int(node_index_by_id[int(node.node_id)])
                    input_ids[row_index, local_index] = int(node.token_id)
                    position_ids[row_index, local_index] = prefix_len + int(node.depth) - 1
                    cache_seq_indices[row_index, local_index] = prefix_len + node_index
                    _fill_tree_node_allow_mask(
                        attention_mask[row_index, 0, local_index],
                        prefix_len=prefix_len,
                        node=node,
                        node_index=node_index,
                        nodes=request.nodes,
                    )

            cache_batch_indices = torch.arange(graph_batch_size, dtype=torch.long, device=device).repeat_interleave(
                active_width
            )
            graph_logits = self.batch_engine.forward(
                input_ids=input_ids,
                position_ids=position_ids,
                cache_batch_indices=cache_batch_indices,
                cache_seq_indices=cache_seq_indices.flatten(),
                attention_mask=attention_mask,
            )
            depth_forward_step_count += 1
            total_forwarded_nodes += sum(len(nodes) for nodes in nodes_by_row)
            for row_index, depth_nodes in enumerate(nodes_by_row):
                for local_index, node in enumerate(depth_nodes):
                    node_logits_by_request[row_index][int(node.node_id)] = graph_logits[row_index, local_index].detach().clone()

        outputs: list[TreeForwardOutput] = []
        for row_index, request in enumerate(requests):
            parent_ids = _tree_parent_ids_with_extra(request.nodes, request.metadata)
            choices: list[TreeForwardChoice] = []
            for parent_id in parent_ids:
                logits = prefix_last_logits[row_index] if parent_id is None else node_logits_by_request[row_index][
                    int(parent_id)
                ]
                choices.append(
                    TreeForwardChoice(
                        parent_node_id=parent_id,
                        target_token_id=int(torch.argmax(logits.detach().float()).item()),
                        prefix_len=_tree_parent_prefix_len(len(request.prefix_ids), request.nodes, parent_id),
                    )
                )
            outputs.append(
                TreeForwardOutput(
                    choices=choices,
                    metadata={
                        "tree_forward_kind": "tree_attention_depth_staged_qwen3_graph",
                        "tree_forward_batch_kind": "tree_attention_depth_staged_batch_qwen3_graph",
                        "batch_index": row_index,
                        "batch_size": request_count,
                        "active_batch_size": graph_batch_size,
                        "graph_batch_size": graph_batch_size,
                        "node_count": len(request.nodes),
                        "choice_count": len(parent_ids),
                        "padded_token_count": max((len(nodes) for nodes in [[node for node in request.nodes if int(node.depth) == depth] for depth in range(1, max_depth + 1)]), default=0),
                        "graph_prefill_token_count": len(request.prefix_ids),
                        "graph_verify_token_count": len(request.nodes),
                        "graph_depth_forward_step_count": depth_forward_step_count,
                        "graph_depth_forwarded_node_count": total_forwarded_nodes,
                        "target_forward_call_count": max(1, depth_forward_step_count),
                        "single_pass_tree_verify": False,
                        "depth_staged_tree_verify": True,
                        "explicit_kv_cache": True,
                        "cuda_graph": use_cuda_graph,
                        "max_graph_tokens": self.max_graph_tokens,
                        "max_graph_batch_size": self.max_graph_batch_size,
                    },
                )
            )
        return outputs

    def _verify_path_logits(self, *, prefix_ids: list[int], draft_tokens: list[int]) -> Any:
        """Return logits for predictions after prefix and each draft token."""
        import torch

        with self._graph_lock:
            if not prefix_ids:
                raise ValueError("qwen3_graph verification requires a non-empty prefix.")
            draft_tokens = [int(token_id) for token_id in draft_tokens]
            full_tokens = [*list(prefix_ids), *draft_tokens]
            if len(full_tokens) > int(self.max_len):
                raise Qwen3GraphBackendUnavailable(
                    f"qwen3_graph verify length {len(full_tokens)} exceeds cache max {self.max_len}"
                )
            if len(draft_tokens) > int(self.max_graph_tokens):
                raise Qwen3GraphBackendUnavailable(
                    f"qwen3_graph verify token count {len(draft_tokens)} exceeds captured max {self.max_graph_tokens}"
                )

            self._clear_greedy_draft_cache()
            self.engine.reset()
            prefix_len = len(prefix_ids)
            input_ids = torch.tensor([full_tokens], dtype=torch.long, device=self.device)
            position_ids = torch.arange(len(full_tokens), dtype=torch.long, device=self.device).unsqueeze(0)
            cache_seq_indices = torch.arange(len(full_tokens), dtype=torch.long, device=self.device)
            attention_mask = _causal_allow_mask(
                torch,
                query_seq_indices=cache_seq_indices,
                max_len=self.max_len,
                dtype=self.model.dtype,
                device=self.device,
            )
            logits = self.engine.prefill(
                input_ids=input_ids,
                position_ids=position_ids,
                batch_idx=0,
                cache_seq_indices=cache_seq_indices,
                attention_mask=attention_mask,
            )
            return logits[:, prefix_len - 1 :, :]

    def _forward_greedy_cache_token(
        self,
        torch: Any,
        *,
        token_id: Any,
        seq_index: int,
        event_index: int,
        prefix_len: int,
    ) -> tuple[Any, dict[str, Any]]:
        (
            input_ids,
            position_ids,
            cache_batch_indices,
            cache_seq_indices,
            attention_mask,
        ) = self._single_decode_tensors(
            torch,
            token_id=int(token_id),
            seq_index=int(seq_index),
        )
        start_ns = perf_counter_ns()
        logits = self.engine.forward(
            input_ids=input_ids,
            position_ids=position_ids,
            cache_batch_indices=cache_batch_indices,
            cache_seq_indices=cache_seq_indices,
            attention_mask=attention_mask,
        )
        end_ns = perf_counter_ns()
        return logits[0, -1], {
            "phase": "draft.graph_greedy_cache_seed",
            "index": int(event_index),
            "prefix_len": int(prefix_len),
            "start_ns": start_ns,
            "end_ns": end_ns,
            "duration_ms": _duration_ms(start_ns, end_ns),
            "greedy_forward_kind": "qwen3_graph_persistent_greedy_cache_seed",
            "graph_greedy_draft": True,
            "cache_seed_only": True,
            "explicit_kv_cache": True,
            "cuda_graph": True,
        }

    def _single_decode_tensors(
        self,
        torch: Any,
        *,
        token_id: Any,
        seq_index: int,
    ) -> tuple[Any, Any, Any, Any, Any]:
        """Return reusable fixed-shape tensors for one-token KV decode."""
        dtype = self.model.dtype
        scratch = self._single_decode_scratch
        if (
            scratch is None
            or scratch.get("device") != self.device
            or scratch.get("dtype") != dtype
            or int(scratch.get("max_len") or 0) != int(self.max_len)
        ):
            scratch = {
                "device": self.device,
                "dtype": dtype,
                "max_len": int(self.max_len),
                "input_ids": torch.empty((1, 1), dtype=torch.long, device=self.device),
                "position_ids": torch.empty((1, 1), dtype=torch.long, device=self.device),
                "cache_batch_indices": torch.zeros((1,), dtype=torch.long, device=self.device),
                "cache_seq_indices": torch.empty((1,), dtype=torch.long, device=self.device),
                "attention_mask": torch.zeros((1, 1, 1, int(self.max_len)), dtype=dtype, device=self.device),
                "mask_seq_index": -1,
            }
            self._single_decode_scratch = scratch

        input_ids = scratch["input_ids"]
        position_ids = scratch["position_ids"]
        cache_batch_indices = scratch["cache_batch_indices"]
        cache_seq_indices = scratch["cache_seq_indices"]
        attention_mask = scratch["attention_mask"]
        seq_index = int(seq_index)
        if _is_torch_tensor(torch, token_id):
            input_ids.view(-1).copy_(token_id.detach().to(device=self.device, dtype=torch.long).reshape(-1)[:1])
        else:
            input_ids.fill_(int(token_id))
        position_ids.fill_(seq_index)
        cache_seq_indices.fill_(seq_index)

        previous_seq_index = int(scratch.get("mask_seq_index") or -1)
        if previous_seq_index < 0 or seq_index < previous_seq_index:
            attention_mask.zero_()
            attention_mask[:, :, :, : seq_index + 1] = 1
        elif seq_index > previous_seq_index:
            attention_mask[:, :, :, previous_seq_index + 1 : seq_index + 1] = 1
        scratch["mask_seq_index"] = seq_index
        return input_ids, position_ids, cache_batch_indices, cache_seq_indices, attention_mask

    def _clear_greedy_draft_cache(self) -> None:
        self._greedy_draft_cache = None

    def _clear_target_linear_session_cache(self) -> None:
        self._target_linear_session_cache = None

    def _clear_target_linear_batch_session_cache(self) -> None:
        self._target_linear_batch_session_cache = None

    def _allocate_target_linear_batch_row(
        self,
        torch: Any,
        *,
        sessions: dict[str, dict[str, Any]],
        row_keys: dict[int, str],
        active_keys: set[str],
    ) -> int:
        for row_index in range(int(self.max_graph_batch_size)):
            if row_index not in row_keys:
                return row_index
        for row_index, cache_key in list(row_keys.items()):
            if cache_key in active_keys:
                continue
            sessions.pop(cache_key, None)
            row_keys.pop(int(row_index), None)
            self._clear_target_linear_batch_row(torch, int(row_index))
            return int(row_index)
        raise Qwen3GraphBackendUnavailable(
            "qwen3_graph linear batch session cache is full; increase max_graph_batch_size"
        )

    def _clear_target_linear_batch_row(self, torch: Any, row_index: int) -> None:
        if self.batch_engine is None:
            return
        remove_requests = getattr(self.batch_engine, "remove_requests", None)
        if callable(remove_requests):
            row = torch.tensor([int(row_index)], dtype=torch.long, device=self.device)
            remove_requests(row)

    def _clear_target_session_cache(self) -> None:
        self._target_session_cache = None

    def _clear_target_tree_forward_cache(self) -> None:
        self._target_tree_forward_cache = None


def load_qwen3_graph_or_fallback(
    model_path: str,
    *,
    runner_id: str,
    device: str | None = "cuda",
    torch_dtype: str | None = "auto",
    device_map: str | None = None,
    attn_implementation: str | None = None,
    trust_remote_code: bool = True,
    allow_fallback: bool = True,
    max_graph_len: int | None = None,
    max_graph_tokens: int | None = None,
    max_graph_batch_size: int | None = None,
) -> CausalLMRunner:
    """Load a Qwen3 graph backend, or a cached fallback with explicit metadata.

    When graph loading fails and `allow_fallback` is true, returns the explicit
    HF cached fallback with visible fallback metadata. Set `allow_fallback=False`
    for paper-facing experiments so graph setup errors fail fast.
    """
    reason = _graph_unavailable_reason(model_path)
    if reason is not None:
        if not allow_fallback:
            raise Qwen3GraphBackendUnavailable(reason)
        runner = CachedTransformersCausalLMRunner.from_pretrained(
            model_path,
            runner_id=runner_id,
            device=device,
            torch_dtype=torch_dtype,
            device_map=device_map,
            attn_implementation=attn_implementation,
            trust_remote_code=trust_remote_code,
        )
        return replace(
            runner,
            backend_name="qwen3_graph_fallback_hf_cached",
            backend_fallback=True,
            fallback_reason=reason,
        )
    del attn_implementation
    try:
        return Qwen3GraphCausalLMRunner.from_pretrained(
            model_path,
            runner_id=runner_id,
            device=device,
            torch_dtype=torch_dtype,
            device_map=device_map,
            trust_remote_code=trust_remote_code,
            max_graph_len=max_graph_len,
            max_graph_tokens=max_graph_tokens,
            max_graph_batch_size=max_graph_batch_size,
        )
    except Exception as exc:
        if not allow_fallback:
            raise
        runner = CachedTransformersCausalLMRunner.from_pretrained(
            model_path,
            runner_id=runner_id,
            device=device,
            torch_dtype=torch_dtype,
            device_map=device_map,
            trust_remote_code=trust_remote_code,
        )
        return replace(
            runner,
            backend_name="qwen3_graph_fallback_hf_cached",
            backend_fallback=True,
            fallback_reason=f"qwen3_graph backend load failed: {exc}",
        )


def qwen3_graph_fallback_capabilities(reason: str) -> ModelBackendCapabilities:
    """Return capabilities used by tests and dry-run config validation."""
    return ModelBackendCapabilities(
        backend_name="qwen3_graph_fallback_hf_cached",
        backend_fallback=True,
        fallback_reason=reason,
        supports_topk=True,
        supports_batched_topk=False,
        supports_batched_next_token=True,
        supports_linear_verify_batch=True,
        supports_tree_attention=True,
        supports_tree_forward_batch=True,
        supports_kv_cache=True,
        supports_cuda_graph=False,
    )


def _graph_unavailable_reason(model_path: str) -> str | None:
    """Return a concrete reason if graph backend cannot be used."""
    if "qwen3" not in str(model_path).lower():
        return "qwen3_graph backend only supports Qwen3 model paths"
    try:
        import torch
    except Exception as exc:  # pragma: no cover - depends on environment
        return f"torch import failed: {exc}"
    if not torch.cuda.is_available():
        return "CUDA is not available for qwen3_graph backend"
    # CUDA is present, but custom Qwen3 graph execution is still not wired into
    # specplatform. The loader will attempt graph setup and fallback only if
    # allow_fallback=True.
    return None


def _resolve_torch_dtype(torch: Any, torch_dtype: str | None) -> Any | None:
    """Convert config dtype strings into torch dtype values."""
    if torch_dtype in (None, "auto"):
        return None if torch_dtype is None else "auto"
    if torch_dtype == "bf16":
        return torch.bfloat16
    if torch_dtype == "fp16":
        return torch.float16
    if torch_dtype == "fp32":
        return torch.float32
    raise ValueError(f"Unsupported torch_dtype: {torch_dtype}")


def _env_flag(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return bool(default)
    return str(raw).strip().lower() not in {"0", "false", "no", "off"}


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None:
        return int(default)
    try:
        return int(str(raw).strip())
    except ValueError:
        return int(default)


def _causal_allow_mask(
    torch: Any,
    *,
    query_seq_indices: Any,
    max_len: int,
    dtype: Any,
    device: str,
) -> Any:
    """Build the 1/0 allow mask expected by the vendored GraphEngine."""
    col_indices = torch.arange(int(max_len), dtype=torch.long, device=device)
    allowed = col_indices.unsqueeze(0) <= query_seq_indices.unsqueeze(1)
    return allowed.to(dtype=dtype).unsqueeze(0).unsqueeze(0)


def _pad_token_id(tokenizer: Any, model: Any) -> int:
    """Infer a harmless token id for ignored fixed-shape graph slots."""
    candidates = [
        getattr(tokenizer, "pad_token_id", None),
        getattr(tokenizer, "eos_token_id", None),
        getattr(getattr(model, "config", None), "pad_token_id", None),
        getattr(getattr(model, "config", None), "eos_token_id", None),
    ]
    for candidate in candidates:
        if isinstance(candidate, (list, tuple)):
            candidate = candidate[0] if candidate else None
        if candidate is not None:
            return int(candidate)
    return 0


def _validate_tree_forward_nodes(nodes: list[TreeForwardNode]) -> None:
    """Validate the parent-before-child topology expected by graph tree verify."""
    seen: set[int] = set()
    for node in nodes:
        node_id = int(node.node_id)
        if node_id in seen:
            raise ValueError(f"Duplicate tree_forward node id: {node_id}")
        if node.parent_id is None:
            if int(node.depth) != 1:
                raise ValueError(f"Root child depth must be 1: {node_id}")
        else:
            parent_id = int(node.parent_id)
            if parent_id not in seen:
                raise ValueError(f"tree_forward parent must appear before child: {node_id}")
        seen.add(node_id)


def _tree_parent_ids(nodes: list[TreeForwardNode]) -> list[int | None]:
    """Return parent ids that need target next-token choices, preserving order."""
    parent_ids: list[int | None] = []
    for node in nodes:
        parent_id = None if node.parent_id is None else int(node.parent_id)
        if parent_id not in parent_ids:
            parent_ids.append(parent_id)
    return parent_ids


def _tree_parent_ids_with_extra(nodes: list[TreeForwardNode], metadata: dict[str, Any]) -> list[int | None]:
    """Return normal tree parent choices plus explicit extra parent choices."""
    parent_ids = _tree_parent_ids(nodes)
    for raw_parent_id in list(dict(metadata or {}).get("extra_choice_parent_ids") or []):
        parent_id = None if raw_parent_id is None else int(raw_parent_id)
        if parent_id not in parent_ids:
            parent_ids.append(parent_id)
    return parent_ids


def _linear_request_to_tree_input(request: LinearForwardInput) -> TreeForwardInput:
    """Represent a linear draft as a single chain tree for graph verification."""
    draft_tokens = [int(token_id) for token_id in request.draft_tokens]
    nodes: list[TreeForwardNode] = []
    parent_id: int | None = None
    for index, token_id in enumerate(draft_tokens):
        node_id = int(index)
        nodes.append(
            TreeForwardNode(
                node_id=node_id,
                parent_id=parent_id,
                token_id=token_id,
                depth=index + 1,
            )
        )
        parent_id = node_id
    extra_choice_parent_ids: list[int | None] = []
    if request.allow_bonus:
        extra_choice_parent_ids.append(None if not nodes else int(nodes[-1].node_id))
    return TreeForwardInput(
        prefix_ids=[int(token_id) for token_id in request.prefix_ids],
        nodes=nodes,
        metadata={
            **dict(request.metadata or {}),
            "linear_chain_tree": True,
            "extra_choice_parent_ids": extra_choice_parent_ids,
        },
    )


def _linear_output_from_tree_output(
    request: LinearForwardInput,
    tree_output: TreeForwardOutput,
    *,
    batch_index: int,
    batch_size: int,
    shared_forward_id: str,
) -> LinearForwardOutput:
    """Convert chain-tree target choices back into a linear verification output."""
    choices_by_parent = {
        (None if choice.parent_node_id is None else int(choice.parent_node_id)): int(choice.target_token_id)
        for choice in tree_output.choices
    }
    draft_tokens = [int(token_id) for token_id in request.draft_tokens]
    draft_target_tokens: list[int] = []
    for index, _draft_token in enumerate(draft_tokens):
        parent_id = None if index == 0 else index - 1
        if parent_id not in choices_by_parent:
            raise ValueError(f"qwen3_graph linear tree output missing parent choice: {parent_id}")
        draft_target_tokens.append(int(choices_by_parent[parent_id]))

    matched_all = all(int(target) == int(draft) for target, draft in zip(draft_target_tokens, draft_tokens))
    bonus_token = None
    if request.allow_bonus and matched_all:
        bonus_parent_id = None if not draft_tokens else len(draft_tokens) - 1
        if bonus_parent_id not in choices_by_parent:
            raise ValueError(f"qwen3_graph linear tree output missing bonus parent choice: {bonus_parent_id}")
        bonus_token = int(choices_by_parent[bonus_parent_id])

    tree_metadata = dict(tree_output.metadata or {})
    return LinearForwardOutput(
        draft_target_tokens=draft_target_tokens,
        bonus_token=bonus_token,
        metadata={
            **tree_metadata,
            "linear_forward_kind": "linear_tree_attention_qwen3_graph",
            "linear_forward_batch_kind": "linear_tree_attention_batch_qwen3_graph",
            "batch_index": int(batch_index),
            "batch_size": int(batch_size),
            "active_batch_size": int(tree_metadata.get("active_batch_size") or batch_size),
            "draft_token_count": len(draft_tokens),
            "graph_verify_token_count": len(draft_tokens),
            "graph_output_token_count": len(draft_target_tokens) + (1 if bonus_token is not None else 0),
            "target_forward_call_count": max(0, int(tree_metadata.get("target_forward_call_count") or 1)),
            "shared_forward_id": shared_forward_id,
            "single_pass_linear_verify": True,
            "causal_safe_prefix_batch": True,
            "explicit_kv_cache": bool(tree_metadata.get("explicit_kv_cache", True)),
            "cuda_graph": bool(tree_metadata.get("cuda_graph", True)),
        },
    )


def _tree_parent_prefix_len(prefix_len: int, nodes: list[TreeForwardNode], parent_id: int | None) -> int:
    """Return token length of the prefix represented by a tree parent node."""
    if parent_id is None:
        return int(prefix_len)
    nodes_by_id = {int(node.node_id): node for node in nodes}
    depth = 0
    current = nodes_by_id[int(parent_id)]
    while current is not None:
        depth += 1
        current = nodes_by_id.get(int(current.parent_id)) if current.parent_id is not None else None
    return int(prefix_len) + depth


def _fill_unique_cache_seq_padding(
    torch: Any,
    cache_seq_indices: Any,
    *,
    max_len: int,
    prefix_lens: list[int],
) -> None:
    """Give fixed-shape padding slots stable, non-duplicated KV positions."""
    rows, width = cache_seq_indices.shape
    for row_index in range(int(rows)):
        prefix_len = int(prefix_lens[row_index]) if row_index < len(prefix_lens) else 0
        if prefix_len + int(width) > int(max_len):
            continue
        cache_seq_indices[row_index] = torch.arange(
            prefix_len,
            prefix_len + int(width),
            dtype=torch.long,
            device=cache_seq_indices.device,
        )


def _fill_tree_node_allow_mask(
    row: Any,
    *,
    prefix_len: int,
    node: TreeForwardNode,
    node_index: int,
    nodes: list[TreeForwardNode],
) -> None:
    """Fill one fixed-length allow-mask row for a tree node query."""
    row.zero_()
    row[: int(prefix_len)] = 1
    node_positions = {int(tree_node.node_id): int(prefix_len) + index for index, tree_node in enumerate(nodes)}
    nodes_by_id = {int(tree_node.node_id): tree_node for tree_node in nodes}
    ancestors: list[int] = []
    current = nodes_by_id.get(int(node.parent_id)) if node.parent_id is not None else None
    while current is not None:
        ancestors.append(int(current.node_id))
        current = nodes_by_id.get(int(current.parent_id)) if current.parent_id is not None else None
    for ancestor_id in reversed(ancestors):
        row[node_positions[ancestor_id]] = 1
    row[int(prefix_len) + int(node_index)] = 1


def _copy_kv_cache_prefix(
    source_cache: Any,
    *,
    source_batch_index: int,
    destination_cache: Any,
    destination_batch_index: int,
    token_count: int,
) -> None:
    """Copy one committed KV path into a destination batch row."""
    import torch

    token_count = int(token_count)
    destination_batch_index = int(destination_batch_index)
    source_batch_index = int(source_batch_index)
    with torch.inference_mode():
        key_prefix = None
        value_prefix = None
        if token_count > 0:
            key_prefix = source_cache.k_cache[:, source_batch_index, :, :token_count, :].clone()
            value_prefix = source_cache.v_cache[:, source_batch_index, :, :token_count, :].clone()
        destination_cache.k_cache[:, destination_batch_index, ...].zero_()
        destination_cache.v_cache[:, destination_batch_index, ...].zero_()
        if token_count <= 0:
            return
        destination_cache.k_cache[:, destination_batch_index, :, :token_count, :].copy_(key_prefix)
        destination_cache.v_cache[:, destination_batch_index, :, :token_count, :].copy_(value_prefix)


def _copy_kv_cache_positions(
    cache: Any,
    *,
    batch_index: int,
    source_positions: list[int],
    destination_positions: list[int],
) -> None:
    if len(source_positions) != len(destination_positions):
        raise ValueError("source_positions and destination_positions must have the same length.")
    if not source_positions:
        return
    import torch

    batch_index = int(batch_index)
    src = torch.tensor([int(position) for position in source_positions], dtype=torch.long, device=cache.device)
    dst = torch.tensor([int(position) for position in destination_positions], dtype=torch.long, device=cache.device)
    with torch.inference_mode():
        key_values = cache.k_cache[:, batch_index, :, src, :].clone()
        value_values = cache.v_cache[:, batch_index, :, src, :].clone()
        cache.k_cache[:, batch_index, :, dst, :].copy_(key_values)
        cache.v_cache[:, batch_index, :, dst, :].copy_(value_values)


def _topk_tokens(torch: Any, logits: Any, k: int) -> list[TopKToken]:
    """Return sorted log-softmax top-k tokens from a device logits row."""
    if k <= 0:
        return []
    k = min(int(k), int(logits.numel()))
    values, indices = torch.topk(torch.log_softmax(logits.detach().float(), dim=-1), k=k, largest=True, sorted=True)
    return [
        TopKToken(token_id=int(token_id), logprob=float(logprob), rank=rank)
        for rank, (token_id, logprob) in enumerate(zip(indices.detach().cpu().tolist(), values.detach().cpu().tolist()))
    ]


def _greedy_token_from_logits(
    torch: Any,
    logits: Any,
    *,
    include_confidence: bool,
) -> tuple[int, float | None, float | None]:
    """Return argmax token and optional log-prob/confidence from a logits row."""
    logits = logits.detach().float()
    token_id = int(torch.argmax(logits).item())
    if not include_confidence:
        return token_id, None, None
    logprobs = torch.log_softmax(logits, dim=-1)
    logprob = float(logprobs[token_id].item())
    return token_id, logprob, float(math.exp(logprob))


def _greedy_token_tensor_from_logits(torch: Any, logits: Any) -> Any:
    """Return the greedy token as a device scalar without synchronizing to CPU."""
    return torch.argmax(logits.detach().float()).to(dtype=torch.long).reshape(())


def _token_tensors_to_ints(torch: Any, token_tensors: list[Any]) -> list[int]:
    if not token_tensors:
        return []
    stacked = torch.stack([token.reshape(()) for token in token_tensors], dim=0)
    return [int(token_id) for token_id in stacked.detach().cpu().tolist()]


def _is_torch_tensor(torch: Any, value: Any) -> bool:
    tensor_type = getattr(torch, "Tensor", None)
    return tensor_type is not None and isinstance(value, tensor_type)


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


def _sample_sparse_topk_from_logits(
    torch: Any,
    logits: Any,
    *,
    decoding: dict[str, Any],
    rng: Any,
    include_debug: bool = True,
) -> dict[str, Any]:
    """Sample one token from a sparse top-k q distribution."""
    temperature = float(decoding.get("temperature", 1.0) or 1.0)
    if temperature <= 0.0:
        raise ValueError("classic_spec sampling temperature must be positive.")
    top_p = float(decoding.get("top_p", 1.0) or 1.0)
    if top_p <= 0.0:
        raise ValueError("top_p must be positive.")
    top_k = decoding.get("top_k")
    if top_k is None or int(top_k) <= 0:
        raise ValueError("qwen3_graph sampled draft requires positive top_k for sparse q transport.")
    scaled = logits.detach().float() / temperature
    k = min(int(top_k), int(scaled.numel()))
    top_values, top_indices = torch.topk(scaled, k=k, largest=True, sorted=True)
    if top_p < 1.0:
        logsumexp = torch.logsumexp(scaled, dim=-1)
        full_probs = torch.exp(top_values - logsumexp)
        cumulative = torch.cumsum(full_probs, dim=0)
        cumulative_before = torch.cat([torch.zeros_like(cumulative[:1]), cumulative[:-1]], dim=0)
        allowed = cumulative_before < top_p
        top_values = top_values[allowed]
        top_indices = top_indices[allowed]
        if int(top_values.numel()) <= 0:
            top_values = scaled[top_indices[:1]]
            top_indices = top_indices[:1]
    probs = torch.softmax(top_values, dim=-1)
    indices = _tensor_to_array(torch, top_indices, typecode="i", dtype=torch.int32)
    values = _tensor_to_array(torch, probs, typecode="f", dtype=torch.float32)
    uniform = rng.random()
    cumulative_value = 0.0
    selected_index = len(values) - 1
    for index, prob in enumerate(values):
        cumulative_value += float(prob)
        if uniform <= cumulative_value:
            selected_index = index
            break
    token_id = int(indices[selected_index])
    token_prob = float(values[selected_index])
    if token_prob <= 0.0:
        raise ValueError("classic_spec sampled a token with zero draft probability.")
    result = {
        "token_id": token_id,
        "indices": indices,
        "values": values,
    }
    if include_debug:
        result.update(
            {
                "token_prob": token_prob,
                "token_logprob": math.log(token_prob),
                "uniform": float(uniform),
            }
        )
    return result


def _tensor_to_array(torch: Any, tensor: Any, *, typecode: str, dtype: Any) -> array:
    values = array(typecode)
    cpu_tensor = tensor.detach().to(device="cpu", dtype=dtype).contiguous()
    try:
        values.frombytes(cpu_tensor.numpy().tobytes())
    except (AttributeError, TypeError, RuntimeError):
        values.extend(cpu_tensor.tolist())
    return values


def _qwen3_sampling_has_sparse_q(metadata: dict[str, Any]) -> bool:
    if str(metadata.get("draft_distribution_format") or "") in {"sparse_binary_v1", "sparse_flat_v1"}:
        return True
    return (
        metadata.get("draft_token_distribution_indices") is not None
        and metadata.get("draft_token_distribution_values") is not None
    )


def _qwen3_compact_sampling_response_metadata(metadata: dict[str, Any]) -> dict[str, Any]:
    """Drop per-forward event arrays from sampling verify response metadata."""
    compacted = dict(metadata or {})
    removed_keys: list[str] = []

    if "sampling_trace" in compacted:
        sampling_trace = _qwen3_event_dicts(compacted.pop("sampling_trace"))
        removed_keys.append("sampling_trace")
        compacted.update(_qwen3_sampling_trace_summary(sampling_trace))

    if "target_forward_events" in compacted:
        target_forward_events = _qwen3_event_dicts(compacted.pop("target_forward_events"))
        removed_keys.append("target_forward_events")
        compacted.update(_qwen3_event_summary("target_forward", target_forward_events))

    commit_events: list[dict[str, Any]] = []
    if "sampling_target_session_commit_events" in compacted:
        commit_events = _qwen3_event_dicts(compacted.pop("sampling_target_session_commit_events"))
        removed_keys.append("sampling_target_session_commit_events")

    if "sampling_target_session_commit_metadata" in compacted:
        commit_metadata = dict(compacted.pop("sampling_target_session_commit_metadata") or {})
        removed_keys.append("sampling_target_session_commit_metadata")
        nested_commit_events = _qwen3_event_dicts(
            commit_metadata.pop("sampling_target_session_commit_events", [])
        )
        if not commit_events:
            commit_events = nested_commit_events
        compacted["sampling_target_session_commit_metadata_compacted"] = True
        compacted["sampling_target_session_commit_metadata_keys"] = sorted(commit_metadata)

    if commit_events:
        compacted.update(_qwen3_event_summary("sampling_target_session_commit", commit_events))
    elif "sampling_target_session_commit_forward_count" in compacted:
        compacted.setdefault("sampling_target_session_commit_event_count", 0)
        compacted.setdefault("sampling_target_session_commit_event_total_ms", 0.0)
        compacted.setdefault("sampling_target_session_commit_event_kinds", [])

    if removed_keys:
        compacted["sampling_response_metadata_compacted"] = True
        compacted["sampling_response_metadata_removed_keys"] = removed_keys
    return compacted


def _qwen3_sampling_trace_summary(trace: list[dict[str, Any]]) -> dict[str, Any]:
    rejected_steps = [
        int(item.get("step"))
        for item in trace
        if item.get("step") is not None and not bool(item.get("accepted", True))
    ]
    return {
        "sampling_trace_compacted": True,
        "sampling_trace_count": len(trace),
        "sampling_trace_accepted_count": sum(1 for item in trace if bool(item.get("accepted"))),
        "sampling_trace_rejected_at": rejected_steps[0] if rejected_steps else None,
    }


def _qwen3_event_dicts(raw_events: Any) -> list[dict[str, Any]]:
    if not isinstance(raw_events, list):
        return []
    return [
        dict(event)
        for event in raw_events
        if isinstance(event, dict)
    ]


def _qwen3_event_summary(prefix: str, events: list[dict[str, Any]]) -> dict[str, Any]:
    kinds = list(dict.fromkeys(str(event.get("kind") or "") for event in events if event.get("kind") is not None))
    return {
        f"{prefix}_event_count": len(events),
        f"{prefix}_event_kinds": kinds,
        f"{prefix}_event_total_ms": sum(float(event.get("duration_ms") or 0.0) for event in events),
    }


def _qwen3_sparse_q_metadata(metadata: dict[str, Any]) -> tuple[list[list[int]], list[list[float]], int]:
    if str(metadata.get("draft_distribution_format") or "") == "sparse_binary_v1":
        from specplatform.verification.binary_q import decode_sparse_binary_distribution_metadata

        decoded = decode_sparse_binary_distribution_metadata(metadata)
        if decoded is None:
            raise ValueError("sparse binary draft distribution metadata could not be decoded.")
        indices_by_step, values_by_step = decoded
    elif str(metadata.get("draft_distribution_format") or "") == "sparse_flat_v1":
        from specplatform.verification.binary_q import decode_sparse_flat_distribution_metadata

        decoded = decode_sparse_flat_distribution_metadata(metadata)
        if decoded is None:
            raise ValueError("sparse flat draft distribution metadata could not be decoded.")
        indices_by_step, values_by_step = decoded
    else:
        raw_indices = metadata.get("draft_token_distribution_indices")
        raw_values = metadata.get("draft_token_distribution_values")
        if raw_indices is None or raw_values is None:
            raise ValueError("tensor-native sampling verify requires sparse draft distribution metadata.")
        indices_by_step = [
            [int(index) for index in list(step_indices)]
            for step_indices in list(raw_indices)
        ]
        values_by_step = [
            [float(value) for value in list(step_values)]
            for step_values in list(raw_values)
        ]
    if len(indices_by_step) != len(values_by_step):
        raise ValueError("sparse draft distribution indices/values step count mismatch.")
    vocab_size = int(metadata.get("draft_distribution_vocab_size") or 0)
    return indices_by_step, values_by_step, vocab_size


def _qwen3_sparse_q_step_tensors(
    torch: Any,
    *,
    metadata: dict[str, Any],
    step_index: int,
    vocab_size: int,
    device: Any,
) -> tuple[Any, Any]:
    indices_by_step, values_by_step, metadata_vocab_size = _qwen3_sparse_q_metadata(metadata)
    if metadata_vocab_size and int(metadata_vocab_size) != int(vocab_size):
        raise ValueError("sparse draft distribution vocabulary size differs from target.")
    if step_index >= len(indices_by_step) or step_index >= len(values_by_step):
        raise ValueError("sparse draft distribution metadata is shorter than draft tokens.")
    step_indices = [int(index) for index in list(indices_by_step[step_index])]
    step_values = [float(value) for value in list(values_by_step[step_index])]
    if len(step_indices) != len(step_values):
        raise ValueError("sparse draft distribution indices/values length mismatch.")
    if any(index < 0 or index >= int(vocab_size) for index in step_indices):
        raise ValueError("sparse draft distribution index outside target vocabulary range.")
    return (
        torch.tensor(step_indices, dtype=torch.long, device=device),
        torch.tensor(step_values, dtype=torch.float32, device=device),
    )


def _qwen3_sparse_q_step_tensor_cache(
    torch: Any,
    *,
    metadata: dict[str, Any],
    step_count: int,
    vocab_size: int,
    device: Any,
) -> dict[str, Any]:
    if str(metadata.get("draft_distribution_format") or "") == "sparse_binary_v1":
        from specplatform.verification.binary_q import decode_sparse_binary_distribution_flat

        decoded = decode_sparse_binary_distribution_flat(metadata)
        if decoded is None:
            raise ValueError("sparse binary draft distribution metadata could not be decoded.")
        lengths, flat_indices_array, flat_values_array = decoded
        metadata_vocab_size = int(metadata.get("draft_distribution_vocab_size") or 0)
        if metadata_vocab_size and int(metadata_vocab_size) != int(vocab_size):
            raise ValueError("sparse draft distribution vocabulary size differs from target.")
        if len(lengths) < int(step_count):
            raise ValueError("sparse binary draft distribution metadata is shorter than draft tokens.")
        if any(int(length) < 0 for length in lengths[: int(step_count)]):
            raise ValueError("sparse binary draft distribution step length cannot be negative.")
        flat_indices_cpu = torch.frombuffer(flat_indices_array, dtype=torch.int32)
        flat_values_cpu = torch.frombuffer(flat_values_array, dtype=torch.float32)
        if int(flat_indices_cpu.numel()) != int(flat_values_cpu.numel()):
            raise ValueError("sparse binary draft distribution flat tensor length mismatch.")
        if int(flat_indices_cpu.numel()) > 0:
            if bool(torch.any(flat_indices_cpu < 0).item()) or bool(torch.any(flat_indices_cpu >= int(vocab_size)).item()):
                raise ValueError("sparse binary draft distribution index outside target vocabulary range.")
        offsets: list[int] = []
        cursor = 0
        for step_index in range(int(step_count)):
            offsets.append(cursor)
            length = int(lengths[step_index])
            cursor += length
        return {
            "source": "binary_flat",
            "step_count": int(step_count),
            "vocab_size": int(vocab_size),
            "device": device,
            "lengths": [int(length) for length in lengths[: int(step_count)]],
            "offsets": offsets,
            "flat_indices_cpu": flat_indices_cpu,
            "flat_values_cpu": flat_values_cpu,
            "_flat_indices_array": flat_indices_array,
            "_flat_values_array": flat_values_array,
            "tensor_cache": {},
            "materialized_steps": [],
        }

    indices_by_step, values_by_step, metadata_vocab_size = _qwen3_sparse_q_metadata(metadata)
    if metadata_vocab_size and int(metadata_vocab_size) != int(vocab_size):
        raise ValueError("sparse draft distribution vocabulary size differs from target.")
    if len(indices_by_step) < int(step_count) or len(values_by_step) < int(step_count):
        raise ValueError("sparse draft distribution metadata is shorter than draft tokens.")
    cleaned_indices_by_step: list[list[int]] = []
    cleaned_values_by_step: list[list[float]] = []
    for step_index in range(int(step_count)):
        step_indices = [int(index) for index in list(indices_by_step[step_index])]
        step_values = [float(value) for value in list(values_by_step[step_index])]
        if len(step_indices) != len(step_values):
            raise ValueError("sparse draft distribution indices/values length mismatch.")
        if any(index < 0 or index >= int(vocab_size) for index in step_indices):
            raise ValueError("sparse draft distribution index outside target vocabulary range.")
        cleaned_indices_by_step.append(step_indices)
        cleaned_values_by_step.append(step_values)
    return {
        "source": "sparse_metadata",
        "step_count": int(step_count),
        "vocab_size": int(vocab_size),
        "device": device,
        "indices_by_step": cleaned_indices_by_step,
        "values_by_step": cleaned_values_by_step,
        "tensor_cache": {},
        "materialized_steps": [],
    }


def _qwen3_sparse_q_tensors_for_step(torch: Any, cache: dict[str, Any], step_index: int) -> tuple[Any, Any]:
    step_index = int(step_index)
    if step_index < 0 or step_index >= int(cache.get("step_count") or 0):
        raise ValueError("sparse draft distribution metadata is shorter than draft tokens.")
    tensor_cache = cache.setdefault("tensor_cache", {})
    cached = tensor_cache.get(step_index)
    if cached is not None:
        return cached

    device = cache.get("device")
    source = str(cache.get("source") or "")
    if source == "binary_flat":
        offset = int(list(cache.get("offsets") or [])[step_index])
        length = int(list(cache.get("lengths") or [])[step_index])
        flat_indices_cpu = cache["flat_indices_cpu"]
        flat_values_cpu = cache["flat_values_cpu"]
        q_indices = flat_indices_cpu.narrow(0, offset, length).to(device=device, dtype=torch.long)
        q_values = flat_values_cpu.narrow(0, offset, length).to(device=device, dtype=torch.float32)
    elif source == "sparse_metadata":
        q_indices = torch.tensor(
            [int(index) for index in list(cache["indices_by_step"][step_index])],
            dtype=torch.long,
            device=device,
        )
        q_values = torch.tensor(
            [float(value) for value in list(cache["values_by_step"][step_index])],
            dtype=torch.float32,
            device=device,
        )
    else:
        raise ValueError("unknown sparse draft distribution tensor cache source.")

    cached = (q_indices, q_values)
    tensor_cache[step_index] = cached
    materialized_steps = cache.setdefault("materialized_steps", [])
    if step_index not in materialized_steps:
        materialized_steps.append(step_index)
    return cached


def _qwen3_sampling_distribution_from_logits(torch: Any, logits: Any, config: Any) -> Any:
    temperature = float(getattr(config, "temperature", 1.0) or 1.0)
    if temperature <= 0.0:
        raise ValueError("sampling temperature must be positive.")
    probs = torch.softmax(logits.detach().float() / temperature, dim=-1)
    top_k = getattr(config, "top_k", None)
    if top_k is not None and int(top_k) > 0 and int(top_k) < int(probs.numel()):
        k = int(top_k)
        top_values, top_indices = torch.topk(probs, k=k, largest=True, sorted=True)
        sparse_probs = torch.zeros_like(probs)
        sparse_probs.scatter_(0, top_indices, top_values)
        probs = sparse_probs
    top_p = float(getattr(config, "top_p", 1.0) or 1.0)
    if top_p <= 0.0:
        raise ValueError("top_p must be positive.")
    if top_p < 1.0:
        sorted_probs, sorted_indices = torch.sort(probs, descending=True)
        cumulative = torch.cumsum(sorted_probs, dim=0)
        cumulative_before = torch.cat([torch.zeros_like(cumulative[:1]), cumulative[:-1]], dim=0)
        allowed = cumulative_before < top_p
        if not bool(torch.any(allowed).item()):
            allowed = torch.zeros_like(allowed, dtype=torch.bool)
            allowed[0] = True
        nucleus_probs = torch.zeros_like(probs)
        nucleus_probs.scatter_(0, sorted_indices[allowed], sorted_probs[allowed])
        probs = nucleus_probs
    return _qwen3_normalize_probs(torch, probs)


def _qwen3_sparse_target_distribution_from_logits(torch: Any, logits: Any, config: Any) -> tuple[Any, Any, int] | None:
    """Return the exact sparse target distribution when top-k makes p sparse."""
    temperature = float(getattr(config, "temperature", 1.0) or 1.0)
    if temperature <= 0.0:
        raise ValueError("sampling temperature must be positive.")
    top_p = float(getattr(config, "top_p", 1.0) or 1.0)
    if top_p <= 0.0:
        raise ValueError("top_p must be positive.")
    scaled = logits.detach().float() / temperature
    vocab_size = int(scaled.numel())
    top_k = getattr(config, "top_k", None)
    if top_k is None or int(top_k) <= 0 or int(top_k) >= vocab_size:
        return None
    k = min(int(top_k), vocab_size)
    top_values, top_indices = torch.topk(scaled, k=k, largest=True, sorted=True)
    if top_p < 1.0:
        logsumexp = torch.logsumexp(scaled, dim=-1)
        raw_probs = torch.exp(top_values - logsumexp)
        cumulative = torch.cumsum(raw_probs, dim=0)
        cumulative_before = torch.cat([torch.zeros_like(cumulative[:1]), cumulative[:-1]], dim=0)
        allowed = cumulative_before < top_p
        if not bool(torch.any(allowed).item()):
            allowed = torch.zeros_like(allowed, dtype=torch.bool)
            allowed[0] = True
        top_values = top_values[allowed]
        top_indices = top_indices[allowed]
    token_order = torch.argsort(top_indices)
    sparse_indices = top_indices[token_order].to(dtype=torch.long)
    sparse_values = torch.softmax(top_values[token_order], dim=-1).to(dtype=torch.float32)
    return sparse_indices, sparse_values, vocab_size


def _qwen3_normalize_probs(torch: Any, probs: Any) -> Any:
    total = torch.sum(probs)
    if float(total.detach().cpu().item()) <= 0.0:
        raise ValueError("cannot normalize an empty probability distribution.")
    return probs / total


def _qwen3_sample_index_from_probs(torch: Any, probs: Any, rng: Any) -> int:
    probs = _qwen3_normalize_probs(torch, probs.detach().float())
    cumulative = torch.cumsum(probs, dim=0)
    threshold = torch.tensor(float(rng.random()), dtype=cumulative.dtype, device=cumulative.device)
    token = torch.searchsorted(cumulative, threshold, right=False)
    token = torch.clamp(token, min=0, max=int(probs.numel()) - 1)
    return int(token.detach().cpu().item())


def _qwen3_sample_index_from_sparse_probs(torch: Any, indices: Any, values: Any, rng: Any) -> int:
    values = _qwen3_normalize_probs(torch, values.detach().float())
    cumulative = torch.cumsum(values, dim=0)
    threshold = torch.tensor(float(rng.random()), dtype=cumulative.dtype, device=cumulative.device)
    sparse_offset = torch.searchsorted(cumulative, threshold, right=False)
    sparse_offset = torch.clamp(sparse_offset, min=0, max=int(values.numel()) - 1)
    return int(indices[sparse_offset].detach().cpu().item())


def _qwen3_q_token_prob(torch: Any, q_indices: Any, q_values: Any, draft_token: int) -> float:
    mask = q_indices == int(draft_token)
    if not bool(torch.any(mask).item()):
        return 0.0
    return float(torch.sum(q_values[mask]).detach().cpu().item())


def _qwen3_sparse_token_prob_tensor(torch: Any, indices: Any, values: Any, token_id: int) -> Any:
    mask = indices == int(token_id)
    return torch.sum(values.detach().float()[mask])


def _qwen3_sparse_token_prob(torch: Any, indices: Any, values: Any, token_id: int) -> float:
    mask = indices == int(token_id)
    if not bool(torch.any(mask).item()):
        return 0.0
    return float(torch.sum(values[mask]).detach().cpu().item())


def _qwen3_residual_distribution(torch: Any, target_probs: Any, q_indices: Any, q_values: Any) -> Any:
    residual = target_probs.detach().float().clone()
    updated = torch.clamp(residual[q_indices] - q_values.detach().float(), min=0.0)
    residual[q_indices] = updated
    if float(torch.sum(residual).detach().cpu().item()) <= 0.0:
        return _qwen3_normalize_probs(torch, target_probs.detach().float())
    return _qwen3_normalize_probs(torch, residual)


def _qwen3_sparse_residual_distribution(torch: Any, p_indices: Any, p_values: Any, q_indices: Any, q_values: Any) -> tuple[Any, Any]:
    residual_values = p_values.detach().float().clone()
    if int(p_indices.numel()) > 0 and int(q_indices.numel()) > 0:
        matches = p_indices.unsqueeze(1) == q_indices.to(device=p_indices.device).unsqueeze(0)
        q_on_p_support = torch.sum(
            matches.to(dtype=residual_values.dtype) * q_values.detach().float().to(device=residual_values.device).unsqueeze(0),
            dim=1,
        )
        residual_values = torch.clamp(residual_values - q_on_p_support, min=0.0)
    if float(torch.sum(residual_values).detach().cpu().item()) <= 0.0:
        return p_indices, _qwen3_normalize_probs(torch, p_values.detach().float())
    return p_indices, _qwen3_normalize_probs(torch, residual_values)


def _qwen3_sampling_verify_tensor_result(
    torch: Any,
    *,
    raw_request: dict[str, Any],
    config: Any,
    target_result: dict[str, Any],
    rng: Any,
) -> dict[str, Any]:
    start_ns = perf_counter_ns()
    request_id = str(raw_request.get("request_id"))
    proposal_id = str(raw_request.get("proposal_id"))
    metadata = dict(raw_request.get("metadata") or {})
    draft_tokens = [int(token_id) for token_id in list(raw_request.get("draft_tokens") or [])]
    eos_token_ids = {int(token_id) for token_id in list(raw_request.get("eos_token_ids") or [])}
    allow_bonus = bool(raw_request.get("allow_bonus", True))
    step_logits = list(target_result.get("step_logits") or [])
    if len(step_logits) < len(draft_tokens):
        raise ValueError("target tensor sampling path returned too few draft logits.")
    target_metadata = {
        "sampling_target_verify_backend": "target_session_batch_qwen3_graph",
        "sampling_target_session_verify": True,
        "sampling_target_session_batch_verify": True,
        **dict(target_result.get("metadata") or {}),
        "sampling_target_tensor_native_verify": True,
        "sampling_target_sparse_q_tensor_verify": True,
    }
    accepted_prefix_len = 0
    verified_tokens: list[int] = []
    trace: list[dict[str, Any]] = []

    def finish(
        *,
        stop_reason: str,
        correction_token: int | None,
        bonus_token: int | None,
        accepted_tokens_for_commit: list[int],
        extra_metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        commit_metadata: dict[str, Any] = {}
        commit = target_result.get("commit")
        if callable(commit):
            commit_metadata = dict(
                commit(
                    accepted_tokens=[int(token_id) for token_id in accepted_tokens_for_commit],
                    correction_token=None if correction_token is None else int(correction_token),
                    bonus_token=None if bonus_token is None else int(bonus_token),
                    stop_reason=str(stop_reason),
                )
                or {}
            )
            commit_metadata = {
                "sampling_target_session_commit": True,
                "sampling_target_session_commit_metadata": commit_metadata,
                **commit_metadata,
            }
        end_ns = perf_counter_ns()
        response_metadata = {
            "decoding_mode": "sampling",
            "sampling_verifier": True,
            "sampling_correction": stop_reason == "sampling_rejected",
            "sampling_stop_reason": stop_reason,
            "single_run_token_match_required": False,
            "fixed_seed_reproducible": getattr(config, "seed", None) is not None,
            "target_forward_call_count": len(trace) + (1 if stop_reason == "all_accepted_bonus_sampled" else 0),
            "sampling_trace": trace,
            **target_metadata,
            **commit_metadata,
            **dict(extra_metadata or {}),
        }
        response_metadata = _qwen3_compact_sampling_response_metadata(response_metadata)
        return {
            "request_id": request_id,
            "proposal_id": proposal_id,
            "accepted_prefix_len": int(accepted_prefix_len),
            "verified_tokens": [int(token_id) for token_id in verified_tokens],
            "correction_token": None if correction_token is None else int(correction_token),
            "bonus_token": None if bonus_token is None else int(bonus_token),
            "decoding": config.to_dict(),
            "metadata": response_metadata,
            "timing": {
                "target_forward_total_ms": _duration_ms(start_ns, end_ns),
                "target_forward_events": [
                    {
                        "kind": "linear_sampling_tensor_verify",
                        "start_ns": start_ns,
                        "end_ns": end_ns,
                        "duration_ms": _duration_ms(start_ns, end_ns),
                        "metadata": response_metadata,
                    }
                ],
            },
        }

    for step_index, draft_token in enumerate(draft_tokens):
        target_probs = _qwen3_sampling_distribution_from_logits(torch, step_logits[step_index], config)
        vocab_size = int(target_probs.numel())
        if draft_token < 0 or draft_token >= vocab_size:
            raise ValueError("draft token is outside target vocabulary range.")
        q_indices, q_values = _qwen3_sparse_q_step_tensors(
            torch,
            metadata=metadata,
            step_index=step_index,
            vocab_size=vocab_size,
            device=target_probs.device,
        )
        q_token = _qwen3_q_token_prob(torch, q_indices, q_values, draft_token)
        if q_token <= 0.0:
            raise ValueError("draft distribution assigns zero probability to its emitted token.")
        p_token = float(target_probs[draft_token].detach().cpu().item())
        accept_probability = min(1.0, p_token / q_token)
        uniform = rng.random()
        accepted = uniform <= accept_probability
        trace.append(
            {
                "step": step_index,
                "draft_token": int(draft_token),
                "target_prob": float(p_token),
                "draft_prob": float(q_token),
                "accept_probability": float(accept_probability),
                "uniform": float(uniform),
                "accepted": bool(accepted),
            }
        )
        if accepted:
            accepted_prefix_len += 1
            verified_tokens.append(int(draft_token))
            if draft_token in eos_token_ids:
                return finish(
                    stop_reason="matched_eos",
                    correction_token=None,
                    bonus_token=None,
                    accepted_tokens_for_commit=list(verified_tokens),
                )
            continue

        correction_probs = _qwen3_residual_distribution(torch, target_probs, q_indices, q_values)
        correction_token = _qwen3_sample_index_from_probs(torch, correction_probs, rng)
        verified_tokens.append(int(correction_token))
        return finish(
            stop_reason="sampling_rejected",
            correction_token=int(correction_token),
            bonus_token=None,
            accepted_tokens_for_commit=list(verified_tokens[:-1]),
            extra_metadata={
                "sampling_rejected_at": int(step_index),
                "sampling_correction_token": int(correction_token),
            },
        )

    if not allow_bonus:
        return finish(
            stop_reason="bonus_skipped",
            correction_token=None,
            bonus_token=None,
            accepted_tokens_for_commit=list(verified_tokens),
        )

    bonus_logits = target_result.get("bonus_logits")
    if bonus_logits is None:
        raise ValueError("target tensor sampling path did not provide bonus logits.")
    bonus_probs = _qwen3_sampling_distribution_from_logits(torch, bonus_logits, config)
    bonus_token = _qwen3_sample_index_from_probs(torch, bonus_probs, rng)
    return finish(
        stop_reason="all_accepted_bonus_sampled",
        correction_token=None,
        bonus_token=int(bonus_token),
        accepted_tokens_for_commit=list(verified_tokens),
        extra_metadata={"sampling_bonus_token": int(bonus_token)},
    )


def _greedy_draft_cache_key(*, request_id: str | None, runner_id: str) -> str:
    return f"{runner_id}:{'' if request_id is None else str(request_id)}"


def _tree_target_session_cache_key(*, request_id: Any, metadata: dict[str, Any]) -> str:
    explicit_session_id = metadata.get("target_session_id") or metadata.get("session_id")
    if explicit_session_id is not None:
        return str(explicit_session_id)
    proposal_id = str(metadata.get("proposal_id") or "")
    method_family = proposal_id.split(":", 1)[0] if proposal_id else str(metadata.get("method") or "tree")
    run_id = str(metadata.get("target_session_run_id") or metadata.get("run_id") or "")
    return f"{run_id}:{method_family}:{'' if request_id is None else str(request_id)}"


def _linear_target_session_cache_key(*, request_id: Any, metadata: dict[str, Any]) -> str:
    explicit_session_id = metadata.get("target_session_id") or metadata.get("session_id")
    if explicit_session_id is not None:
        return str(explicit_session_id)
    run_id = str(metadata.get("target_session_run_id") or metadata.get("run_id") or "")
    return f"{run_id}:linear:{'' if request_id is None else str(request_id)}"


def _linear_verify_backend_mode(requests: list[LinearForwardInput]) -> tuple[str, str]:
    configured: str | None = None
    for request in requests:
        metadata = dict(request.metadata or {})
        raw = (
            metadata.get("linear_verify_backend")
            or metadata.get("target_linear_verify_backend")
            or metadata.get("linear_forward_backend")
        )
        if raw is None:
            continue
        value = str(raw).strip().lower()
        if not value:
            continue
        if configured is None:
            configured = value
        elif configured != value:
            raise Qwen3GraphBackendUnavailable(
                "qwen3_graph linear verify requires one backend mode per batch"
            )
    if configured is not None:
        return configured, "metadata"
    raw_env = os.environ.get("SPECPLATFORM_QWEN3_GRAPH_LINEAR_VERIFY_BACKEND", "")
    env_value = str(raw_env).strip().lower()
    if env_value:
        return env_value, "env"
    return "auto", "default"


def _tree_forward_verify_mode(requests: list[TreeForwardInput]) -> tuple[str, str]:
    configured: str | None = None
    for request in requests:
        metadata = dict(request.metadata or {})
        raw = (
            metadata.get("tree_forward_verify_mode")
            or metadata.get("target_tree_verify_mode")
            or metadata.get("tree_verify_mode")
        )
        if raw is None:
            continue
        value = str(raw).strip().lower()
        if not value:
            continue
        if configured is None:
            configured = value
        elif configured != value:
            raise Qwen3GraphBackendUnavailable(
                "qwen3_graph tree verify requires one verify mode per batch"
            )
    if configured is not None:
        return configured, "metadata"
    raw_env = os.environ.get("SPECPLATFORM_QWEN3_GRAPH_TREE_VERIFY_MODE", "")
    env_value = str(raw_env).strip().lower()
    if env_value:
        return env_value, "env"
    return "auto", "default"


def _linear_batch_session_max_group_size(requests: list[LinearForwardInput]) -> tuple[int, str]:
    configured: int | None = None
    for request in requests:
        metadata = dict(request.metadata or {})
        raw = metadata.get("linear_batch_session_max_group_size")
        if raw is None:
            raw = metadata.get("target_linear_batch_session_max_group_size")
        if raw is None:
            continue
        value = int(raw)
        if configured is None:
            configured = value
        elif configured != value:
            raise Qwen3GraphBackendUnavailable(
                "qwen3_graph linear batch session requires one max group size per batch"
            )
    if configured is not None:
        return int(configured), "metadata"
    return (
        _env_int("SPECPLATFORM_QWEN3_GRAPH_LINEAR_BATCH_SESSION_MAX_GROUP_SIZE", 1),
        "env",
    )


def _common_prefix_len(left: Any, right: Any) -> int:
    count = 0
    for left_token, right_token in zip(left, right):
        if int(left_token) != int(right_token):
            break
        count += 1
    return count


def _node_by_id(nodes: list[CandidateNode], node_id: int) -> CandidateNode:
    for node in nodes:
        if int(node.node_id) == int(node_id):
            return node
    raise KeyError(f"Unknown candidate node id: {node_id}")


def _node_index(nodes: list[CandidateNode], node_id: int) -> int:
    for index, node in enumerate(nodes):
        if int(node.node_id) == int(node_id):
            return index
    raise KeyError(f"Unknown candidate node id: {node_id}")


def _top_candidate_ids(nodes: list[CandidateNode], candidate_ids: list[int], *, max_count: int) -> list[int]:
    """Select official-style highest-logprob candidate beams for one graph step."""
    if max_count <= 0:
        return []
    nodes_by_id = {int(node.node_id): node for node in nodes}
    candidates = [nodes_by_id[int(node_id)] for node_id in candidate_ids if int(node_id) in nodes_by_id]
    candidates.sort(
        key=lambda node: (
            float("-inf") if node.draft_logprob is None else float(node.draft_logprob),
            -int(node.node_id),
        ),
        reverse=True,
    )
    return [int(node.node_id) for node in candidates[: int(max_count)]]


def _official_status_map(raw_statuses: Any, *, nodes: list[CandidateNode]) -> dict[int, int]:
    """Normalize official SpecEdge node statuses, defaulting unknown nodes to CANDIDATE."""
    statuses = {
        int(node_id): int(status)
        for node_id, status in dict(raw_statuses or {}).items()
    }
    for node in nodes:
        statuses.setdefault(int(node.node_id), 15)
    known_ids = {int(node.node_id) for node in nodes}
    return {
        int(node_id): int(status)
        for node_id, status in statuses.items()
        if int(node_id) in known_ids
    }


def _gather_batch_tree_after_trim(
    torch: Any,
    *,
    batch_engine: Any,
    batch_idx: int,
    prefix_len: int,
    old_nodes: list[CandidateNode],
    new_nodes: list[CandidateNode],
    device: str,
    detail_events: list[dict[str, Any]] | None = None,
    phase: str = "draft.batch_graph_budget_gather",
) -> bool:
    """Compact BatchGraphEngine KV positions after tree budget trimming."""
    if not new_nodes:
        return False
    old_ids = [int(node.node_id) for node in old_nodes]
    new_ids = [int(node.node_id) for node in new_nodes]
    if old_ids == new_ids:
        return False
    old_index_by_id = {int(node.node_id): index for index, node in enumerate(old_nodes)}
    source_seq_indices = [int(prefix_len) + old_index_by_id[int(node.node_id)] for node in new_nodes]
    dest_seq_indices = [int(prefix_len) + index for index, _node in enumerate(new_nodes)]
    if source_seq_indices == dest_seq_indices and len(new_nodes) == len(old_nodes):
        return False

    src = torch.tensor(source_seq_indices, dtype=torch.long, device=device)
    dst = torch.tensor(dest_seq_indices, dtype=torch.long, device=device)
    start_ns = perf_counter_ns()
    batch_engine.gather(int(batch_idx), src, dst)
    end_ns = perf_counter_ns()
    if detail_events is not None:
        detail_events.append(
            {
                "phase": phase,
                "start_ns": start_ns,
                "end_ns": end_ns,
                "duration_ms": _duration_ms(start_ns, end_ns),
                "batch_index": int(batch_idx),
                "prefix_len": int(prefix_len),
                "source_seq_indices": [int(index) for index in source_seq_indices],
                "dest_seq_indices": [int(index) for index in dest_seq_indices],
                "old_node_ids": old_ids,
                "new_node_ids": new_ids,
                "official_budget_kv_gather": True,
                "explicit_kv_cache": True,
            }
        )
    return True


def _candidate_path_tokens(node: CandidateNode, nodes_by_id: dict[int, CandidateNode]) -> list[int]:
    path: list[int] = []
    current: CandidateNode | None = node
    while current is not None:
        path.append(int(current.token_id))
        current = nodes_by_id.get(int(current.parent_id)) if current.parent_id is not None else None
    path.reverse()
    return path


def _normal_official_status_int(status: int) -> int:
    if int(status) == 25:
        return 10
    if int(status) == 20:
        return 15
    return int(status)


def _official_budget_children(
    nodes: list[CandidateNode],
    children: list[dict[str, Any]],
    *,
    max_nodes: int,
    score_floor: float = -10.0,
) -> list[dict[str, Any]]:
    """Filter incoming draft children with the official budget-bucket rule.

    Official SpecEdge compares existing tree logprobs and new child logprobs,
    keeps new children above the current top-budget threshold, and later trims
    the tree to the fixed budget.  Ties are intentionally kept here; the final
    closure-preserving trim resolves over-budget cases deterministically.
    """
    if not children:
        return []
    if len(nodes) + len(children) <= int(max_nodes):
        return list(children)
    scores = [
        float("-inf") if node.draft_logprob is None else float(node.draft_logprob)
        for node in nodes
    ]
    scores.extend(float(child["draft_logprob"]) for child in children)
    scores.sort(reverse=True)
    threshold_index = min(max(1, int(max_nodes)), len(scores)) - 1
    threshold = max(float(scores[threshold_index]), float(score_floor))
    return [child for child in children if float(child["draft_logprob"]) >= threshold]


def _trim_nodes_with_ancestors(nodes: list[CandidateNode], *, max_nodes: int) -> list[CandidateNode]:
    """Trim to budget while preserving parent-before-child topology."""
    if len(nodes) <= int(max_nodes):
        return list(nodes)
    nodes_by_id = {int(node.node_id): node for node in nodes}
    ranked = sorted(
        nodes,
        key=lambda node: (
            float("-inf") if node.draft_logprob is None else float(node.draft_logprob),
            -int(node.node_id),
        ),
        reverse=True,
    )
    selected: set[int] = set()
    for node in ranked:
        lineage: list[CandidateNode] = []
        current: CandidateNode | None = node
        while current is not None and int(current.node_id) not in selected:
            lineage.append(current)
            current = nodes_by_id.get(int(current.parent_id)) if current.parent_id is not None else None
        missing = [item for item in reversed(lineage) if int(item.node_id) not in selected]
        if len(selected) + len(missing) > int(max_nodes):
            continue
        selected.update(int(item.node_id) for item in missing)
        if len(selected) >= int(max_nodes):
            break
    return [node for node in nodes if int(node.node_id) in selected]


def _duration_ms(start_ns: int, end_ns: int) -> float:
    return (int(end_ns) - int(start_ns)) / 1_000_000
