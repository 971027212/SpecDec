from __future__ import annotations

"""A100 侧最小 target verifier HTTP 服务。

默认加载 /data/chajiahao/hf_models/Qwen3-14B，提供 POST /verify_linear、
POST /verify_tree 和 POST /generate_greedy。
服务只做 greedy target verification/generation，不决定 acceptance。
"""

import argparse
import json
import os
from dataclasses import dataclass, replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from time import perf_counter_ns
from typing import Any

from specplatform.model import load_causal_lm_runner
from specplatform.verification.binary_q import (
    BINARY_Q_CONTENT_TYPE,
    decode_batch_request_binary_q,
    decode_linear_request_binary_q,
)
from specplatform.verification import (
    BatchVerifyItem,
    BatchVerifyRequest,
    BatchVerifyResponse,
    BatchVerifyResultItem,
    GreedyGenerateRequest,
    GreedyGenerateResponse,
    LinearVerifier,
    LinearVerifyRequest,
    SamplingLinearVerifier,
    TreeVerifier,
    TreeVerifyRequest,
    TreeVerifyResponse,
    normalize_target_only_baseline,
    sample_index_from_distribution,
    sampling_config_from_metadata,
    sampling_distribution_from_logits,
    sampling_rng_for_key,
    target_only_sampling_baseline_enabled,
)


@dataclass
class TargetVerifyComponents:
    """A100-side verifier components and request router."""

    greedy_linear_verifier: LinearVerifier
    tree_verifier: TreeVerifier
    sampling_linear_verifier: SamplingLinearVerifier | None = None

    def __post_init__(self) -> None:
        if self.sampling_linear_verifier is None:
            self.sampling_linear_verifier = self.greedy_linear_verifier  # type: ignore[assignment]

    def linear_verifier_for_request(self, request: LinearVerifyRequest) -> Any:
        if _is_sampling_linear_request(request):
            return self.sampling_linear_verifier
        return self.greedy_linear_verifier

    def verify_linear_request(self, request: LinearVerifyRequest) -> Any:
        return self.linear_verifier_for_request(request).verify_request(request)

    def verify_linear_requests(
        self,
        requests: list[LinearVerifyRequest],
        *,
        batch_id: str | None = None,
    ) -> list[Any]:
        if not requests:
            return []
        if all(not _is_sampling_linear_request(request) for request in requests):
            return self.greedy_linear_verifier.verify_requests_batch(
                requests,
                batch_id=batch_id,
            )
        if all(_is_sampling_linear_request(request) for request in requests):
            verifier = self.sampling_linear_verifier
            batch_verify = getattr(verifier, "verify_requests_batch", None)
            if callable(batch_verify):
                return batch_verify(requests, batch_id=batch_id)
        return [self.verify_linear_request(request) for request in requests]


def build_parser() -> argparse.ArgumentParser:
    """解析服务启动参数。"""
    parser = argparse.ArgumentParser(description="Run minimal A100 linear verifier service.")
    parser.add_argument("--model-path", default="/data/chajiahao/hf_models/Qwen3-14B")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8010)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--torch-dtype", default="auto", choices=["auto", "bf16", "fp16", "fp32"])
    parser.add_argument("--device-map", default=None)
    parser.add_argument("--attn-implementation", default=None)
    parser.add_argument(
        "--backend",
        default="hf_cached",
        choices=["hf_eager", "eager", "hf_cached", "cached", "qwen3_graph", "graph"],
        help="Target model backend. Use hf_cached for SLED KV-cache single-pass verification.",
    )
    parser.add_argument(
        "--no-backend-fallback",
        action="store_true",
        help="Fail instead of falling back when a requested graph backend is unavailable.",
    )
    return parser


def make_handler(
    linear_verifier: LinearVerifier | TargetVerifyComponents,
    tree_verifier: TreeVerifier | None = None,
    sampling_linear_verifier: SamplingLinearVerifier | None = None,
) -> type[BaseHTTPRequestHandler]:
    """把 verifier 注入 HTTP handler；handler 自身不保存算法状态。"""
    if isinstance(linear_verifier, TargetVerifyComponents):
        components = linear_verifier
    else:
        if tree_verifier is None:
            raise ValueError("make_handler requires tree_verifier when components are not provided.")
        components = TargetVerifyComponents(
            greedy_linear_verifier=linear_verifier,
            tree_verifier=tree_verifier,
            sampling_linear_verifier=sampling_linear_verifier,
        )
    linear_verifier = components.greedy_linear_verifier
    tree_verifier = components.tree_verifier

    class VerifyHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802 - http.server 固定方法名
            if self.path == "/verify_linear":
                self._handle_verify_linear()
                return
            if self.path == "/verify_linear_batch":
                self._handle_verify_linear_batch()
                return
            if self.path == "/verify_tree":
                self._handle_verify_tree()
                return
            if self.path == "/verify_tree_batch":
                self._handle_verify_tree_batch()
                return
            if self.path == "/generate_greedy":
                self._handle_generate_greedy()
                return
            if self.path == "/reset_cache":
                self._handle_reset_cache()
                return
            self._send_json({"error": "not found"}, status=404)

        def _handle_verify_linear(self) -> None:
            server_start_ns = perf_counter_ns()
            try:
                read_start_ns = perf_counter_ns()
                raw = self._read_body_bytes()
                read_end_ns = perf_counter_ns()
                parse_start_ns = perf_counter_ns()
                if self._is_binary_q_request():
                    verify_request = decode_linear_request_binary_q(raw)
                else:
                    payload = json.loads(raw.decode("utf-8"))
                    verify_request = LinearVerifyRequest.from_dict(payload)
                parse_end_ns = perf_counter_ns()
                verify_start_ns = perf_counter_ns()
                response = components.verify_linear_request(verify_request)
                verify_end_ns = perf_counter_ns()
                timing = {
                    **dict(response.timing),
                    "request_read_ms": _duration_ms(read_start_ns, read_end_ns),
                    "request_parse_ms": _duration_ms(parse_start_ns, parse_end_ns),
                    "queue_wait_ms": 0.0,
                    "batch_wait_ms": 0.0,
                    "batch_id": str(verify_request.metadata.get("batch_id", verify_request.proposal_id)),
                    "batch_size": 1,
                    "verify_total_ms": _duration_ms(verify_start_ns, verify_end_ns),
                }
                timing["response_serialize_single_pass"] = True
                timing["server_total_ms"] = _duration_ms(server_start_ns, perf_counter_ns())
                self._send_json(_linear_response_payload(response, timing), status=200)
            except Exception as exc:  # pragma: no cover - 服务脚本兜底返回错误
                self._send_json({"error": str(exc)}, status=500)

        def _handle_verify_linear_batch(self) -> None:
            server_start_ns = perf_counter_ns()
            try:
                read_start_ns = perf_counter_ns()
                raw = self._read_body_bytes()
                read_end_ns = perf_counter_ns()
                parse_start_ns = perf_counter_ns()
                if self._is_binary_q_request():
                    batch_request = decode_batch_request_binary_q(raw)
                else:
                    payload = json.loads(raw.decode("utf-8"))
                    batch_request = BatchVerifyRequest.from_dict(payload)
                parse_end_ns = perf_counter_ns()
                verify_start_ns = perf_counter_ns()
                linear_requests: list[LinearVerifyRequest] = []
                for item in batch_request.items:
                    if item.kind != "linear" or not isinstance(item.request, LinearVerifyRequest):
                        raise ValueError("POST /verify_linear_batch only accepts linear items.")
                    linear_requests.append(item.request)
                responses = components.verify_linear_requests(
                    linear_requests,
                    batch_id=batch_request.batch_id,
                )
                results: list[dict[str, Any]] = []
                for index, response in enumerate(responses):
                    timing = {
                        **dict(response.timing),
                        "queue_arrival_ns": server_start_ns,
                        "queue_wait_ms": 0.0,
                        "batch_wait_ms": 0.0,
                        "batch_id": batch_request.batch_id,
                        "batch_size": len(batch_request.items),
                        "batch_index": index,
                        "verify_total_ms": float(response.timing.get("target_forward_total_ms") or 0.0),
                    }
                    results.append({"kind": "linear", "response": _linear_response_payload(response, timing)})
                verify_end_ns = perf_counter_ns()
                timing = {
                    "request_read_ms": _duration_ms(read_start_ns, read_end_ns),
                    "request_parse_ms": _duration_ms(parse_start_ns, parse_end_ns),
                    "queue_wait_ms": 0.0,
                    "batch_wait_ms": 0.0,
                    "batch_id": batch_request.batch_id,
                    "batch_size": len(batch_request.items),
                    "server_batch_verify_ms": _duration_ms(verify_start_ns, verify_end_ns),
                    "server_batch_total_ms": _duration_ms(server_start_ns, perf_counter_ns()),
                    "tree_forward_batch_kind": "not_applicable",
                    "linear_forward_batch_kind": _linear_forward_batch_kind(responses),
                }
                timing["response_serialize_single_pass"] = True
                timing["server_batch_total_ms"] = _duration_ms(server_start_ns, perf_counter_ns())
                self._send_json(
                    {
                        "batch_id": batch_request.batch_id,
                        "results": results,
                        "metadata": {"kind": "linear"},
                        "timing": timing,
                    },
                    status=200,
                )
            except Exception as exc:  # pragma: no cover - 服务脚本兜底返回错误
                self._send_json({"error": str(exc)}, status=500)

        def _handle_verify_tree(self) -> None:
            server_start_ns = perf_counter_ns()
            try:
                read_start_ns = perf_counter_ns()
                raw = self._read_body()
                read_end_ns = perf_counter_ns()
                parse_start_ns = perf_counter_ns()
                payload = json.loads(raw)
                parse_end_ns = perf_counter_ns()
                verify_request = TreeVerifyRequest.from_dict(payload)
                verify_start_ns = perf_counter_ns()
                response = tree_verifier.verify_request(verify_request)
                response = _commit_tree_target_session(tree_verifier, verify_request, response)
                verify_end_ns = perf_counter_ns()
                timing = {
                    **dict(response.timing),
                    "request_read_ms": _duration_ms(read_start_ns, read_end_ns),
                    "request_parse_ms": _duration_ms(parse_start_ns, parse_end_ns),
                    "queue_wait_ms": 0.0,
                    "batch_wait_ms": 0.0,
                    "batch_id": str(verify_request.metadata.get("batch_id", verify_request.proposal_id)),
                    "batch_size": 1,
                    "verify_total_ms": _duration_ms(verify_start_ns, verify_end_ns),
                }
                response = replace(response, timing=timing)
                serialize_start_ns = perf_counter_ns()
                _ = json.dumps(response.to_dict(), ensure_ascii=False).encode("utf-8")
                serialize_end_ns = perf_counter_ns()
                timing["response_serialize_ms"] = _duration_ms(serialize_start_ns, serialize_end_ns)
                timing["server_total_ms"] = _duration_ms(server_start_ns, perf_counter_ns())
                self._send_json(replace(response, timing=timing).to_dict(), status=200)
            except Exception as exc:  # pragma: no cover - 服务脚本兜底返回错误
                self._send_json({"error": str(exc)}, status=500)

        def _handle_verify_tree_batch(self) -> None:
            server_start_ns = perf_counter_ns()
            try:
                read_start_ns = perf_counter_ns()
                raw = self._read_body()
                read_end_ns = perf_counter_ns()
                parse_start_ns = perf_counter_ns()
                payload = json.loads(raw)
                parse_end_ns = perf_counter_ns()
                batch_request = BatchVerifyRequest.from_dict(payload)
                batch_items = _with_batched_root_guard(tree_verifier, batch_request.items)
                verify_start_ns = perf_counter_ns()
                requests: list[TreeVerifyRequest] = []
                for item in batch_items:
                    if item.kind != "tree" or not isinstance(item.request, TreeVerifyRequest):
                        raise ValueError("POST /verify_tree_batch only accepts tree items.")
                    requests.append(item.request)
                responses = tree_verifier.verify_requests_batch(
                    requests,
                    batch_id=batch_request.batch_id,
                )
                if len(requests) == 1 and len(responses) == 1:
                    responses = [_commit_tree_target_session(tree_verifier, requests[0], responses[0])]
                verify_end_ns = perf_counter_ns()
                batch_verify_ms = _duration_ms(verify_start_ns, verify_end_ns)
                results: list[BatchVerifyResultItem] = []
                tree_forward_batch_kinds = {
                    str(response.timing.get("tree_forward_batch_kind"))
                    for response in responses
                    if response.timing.get("tree_forward_batch_kind") is not None
                }
                tree_forward_batch_kind = (
                    sorted(tree_forward_batch_kinds)[0]
                    if len(tree_forward_batch_kinds) == 1
                    else ",".join(sorted(tree_forward_batch_kinds))
                ) or "unknown"
                for index, response in enumerate(responses):
                    timing = {
                        **dict(response.timing),
                        "queue_arrival_ns": server_start_ns,
                        "queue_wait_ms": 0.0,
                        "batch_wait_ms": 0.0,
                        "batch_id": batch_request.batch_id,
                        "batch_size": len(batch_request.items),
                        "batch_index": index,
                        "verify_total_ms": float(response.timing.get("verify_total_ms") or batch_verify_ms / max(1, len(responses))),
                        "tree_forward_batch_kind": tree_forward_batch_kind,
                    }
                    results.append(
                        BatchVerifyResultItem(
                            kind="tree",
                            response=replace(response, timing=timing),
                        )
                    )
                timing = {
                    "request_read_ms": _duration_ms(read_start_ns, read_end_ns),
                    "request_parse_ms": _duration_ms(parse_start_ns, parse_end_ns),
                    "queue_wait_ms": 0.0,
                    "batch_wait_ms": 0.0,
                    "batch_id": batch_request.batch_id,
                    "batch_size": len(batch_items),
                    "server_batch_verify_ms": batch_verify_ms,
                    "server_batch_total_ms": _duration_ms(server_start_ns, perf_counter_ns()),
                    "tree_forward_batch_kind": tree_forward_batch_kind,
                }
                response = BatchVerifyResponse(
                    batch_id=batch_request.batch_id,
                    results=results,
                    metadata={"kind": "tree"},
                    timing=timing,
                )
                serialize_start_ns = perf_counter_ns()
                _ = json.dumps(response.to_dict(), ensure_ascii=False).encode("utf-8")
                serialize_end_ns = perf_counter_ns()
                timing["response_serialize_ms"] = _duration_ms(serialize_start_ns, serialize_end_ns)
                timing["server_batch_total_ms"] = _duration_ms(server_start_ns, perf_counter_ns())
                self._send_json(replace(response, timing=timing).to_dict(), status=200)
            except Exception as exc:  # pragma: no cover - 服务脚本兜底返回错误
                self._send_json({"error": str(exc)}, status=500)

        def _handle_generate_greedy(self) -> None:
            server_start_ns = perf_counter_ns()
            try:
                read_start_ns = perf_counter_ns()
                raw = self._read_body()
                read_end_ns = perf_counter_ns()
                parse_start_ns = perf_counter_ns()
                payload = json.loads(raw)
                parse_end_ns = perf_counter_ns()
                generate_request = GreedyGenerateRequest.from_dict(payload)
                generate_start_ns = perf_counter_ns()
                response = _generate_greedy(tree_verifier, generate_request)
                generate_end_ns = perf_counter_ns()
                timing = {
                    **dict(response.timing),
                    "request_read_ms": _duration_ms(read_start_ns, read_end_ns),
                    "request_parse_ms": _duration_ms(parse_start_ns, parse_end_ns),
                    "queue_wait_ms": 0.0,
                    "batch_wait_ms": 0.0,
                    "batch_id": str(generate_request.metadata.get("batch_id", generate_request.request_id)),
                    "batch_size": 1,
                    "generate_total_ms": _duration_ms(generate_start_ns, generate_end_ns),
                }
                response = replace(response, timing=timing)
                serialize_start_ns = perf_counter_ns()
                _ = json.dumps(response.to_dict(), ensure_ascii=False).encode("utf-8")
                serialize_end_ns = perf_counter_ns()
                timing["response_serialize_ms"] = _duration_ms(serialize_start_ns, serialize_end_ns)
                timing["server_total_ms"] = _duration_ms(server_start_ns, perf_counter_ns())
                self._send_json(replace(response, timing=timing).to_dict(), status=200)
            except Exception as exc:  # pragma: no cover - 服务脚本兜底返回错误
                self._send_json({"error": str(exc)}, status=500)

        def do_GET(self) -> None:  # noqa: N802 - http.server 固定方法名
            if self.path == "/health":
                self._send_json(
                    {
                        "status": "ok",
                        "linear_backend": linear_verifier.backend_name,
                        "sampling_linear_backend": components.sampling_linear_verifier.backend_name
                        if components.sampling_linear_verifier is not None
                        else None,
                        "tree_backend": tree_verifier.backend_name,
                        "model_backend": linear_verifier.metadata.get("model_backend"),
                        "model_backend_capabilities": linear_verifier.metadata.get("model_backend_capabilities"),
                        **_classic_spec_official_sampling_capabilities(components),
                        "qwen3_graph_env": _qwen3_graph_env(),
                        "request_metadata_backend_override": True,
                        "supports_reset_cache": _model_reset_supported(linear_verifier.model),
                        "prefix_cache_entry_count": _prefix_cache_entry_count(linear_verifier.model),
                    },
                    status=200,
                )
                return
            self._send_json({"error": "not found"}, status=404)

        def _handle_reset_cache(self) -> None:
            start_ns = perf_counter_ns()
            try:
                before_count = _prefix_cache_entry_count(linear_verifier.model)
                reset = getattr(linear_verifier.model, "reset", None)
                if reset is None:
                    raise ValueError("target model backend does not support reset().")
                raw = self._read_body()
                reason = "http_reset_cache"
                if raw.strip():
                    payload = json.loads(raw)
                    reason = str(payload.get("reason") or reason)
                reset(reason)
                after_count = _prefix_cache_entry_count(linear_verifier.model)
                self._send_json(
                    {
                        "status": "ok",
                        "reset": True,
                        "reason": reason,
                        "prefix_cache_entry_count_before": before_count,
                        "prefix_cache_entry_count_after": after_count,
                        "duration_ms": _duration_ms(start_ns, perf_counter_ns()),
                    },
                    status=200,
                )
            except Exception as exc:  # pragma: no cover - 服务脚本兜底返回错误
                self._send_json({"error": str(exc)}, status=500)

        def _read_body(self) -> str:
            content_length = int(self.headers.get("Content-Length", "0"))
            return self.rfile.read(content_length).decode("utf-8")

        def _read_body_bytes(self) -> bytes:
            content_length = int(self.headers.get("Content-Length", "0"))
            return self.rfile.read(content_length)

        def _is_binary_q_request(self) -> bool:
            content_type = str(self.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
            return content_type == BINARY_Q_CONTENT_TYPE

        def _send_json(self, payload: dict[str, Any], *, status: int) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: Any) -> None:
            """保留 http.server 日志格式，但让输出更短。"""
            print(f"{self.address_string()} - {format % args}")

    return VerifyHandler


def _linear_response_payload(response: LinearVerifyResponse, timing: dict[str, Any]) -> dict[str, Any]:
    """Build the public LinearVerifyResponse JSON shape without dataclass copies."""
    return {
        "request_id": response.request_id,
        "proposal_id": response.proposal_id,
        "accepted_prefix_len": int(response.accepted_prefix_len),
        "verified_tokens": [int(token_id) for token_id in response.verified_tokens],
        "correction_token": response.correction_token,
        "bonus_token": response.bonus_token,
        "decoding": dict(response.decoding),
        "metadata": dict(response.metadata),
        "timing": dict(timing),
    }


def _classic_spec_official_sampling_capabilities(components: TargetVerifyComponents) -> dict[str, Any]:
    """Capabilities that prove this service can run official classic sampling paths."""
    return {
        "classic_spec_official_sampling": True,
        "supports_sampling_linear_verify": components.sampling_linear_verifier is not None,
        "supports_sampling_parallel_target_verify": True,
        "supports_tensor_native_sampling_verify": True,
        "supports_target_only_sampling": True,
        "supports_correction_token_schema": True,
        "supports_sparse_draft_distributions": True,
        "supports_binary_sparse_draft_distributions": True,
    }


def _commit_tree_target_session(
    verifier: TreeVerifier,
    request: TreeVerifyRequest,
    response: TreeVerifyResponse,
) -> TreeVerifyResponse:
    """Let graph backends advance a persistent target KV session after tree acceptance."""
    commit = getattr(verifier.model, "commit_target_tree_acceptance", None)
    if not callable(commit):
        return response
    accepted_tokens = _tree_tokens_for_node_ids(response.accepted_node_ids, request)
    commit_metadata = dict(
        commit(
            request_id=request.request_id,
            proposal_id=request.proposal_id,
            prefix_ids=list(request.prefix_ids),
            accepted_tokens=accepted_tokens,
            bonus_token=response.bonus_token,
            accepted_node_ids=list(response.accepted_node_ids),
            metadata=dict(request.metadata),
        )
        or {}
    )
    cache_events = list(commit_metadata.pop("cache_seed_events", []) or [])
    metadata = dict(response.metadata)
    metadata["target_session_cache"] = commit_metadata
    timing = dict(response.timing)
    if cache_events:
        forward_events = list(timing.get("target_tree_forward_events") or [])
        for event in cache_events:
            updated_event = dict(event)
            updated_event["kind"] = "tree_target_session_cache_commit"
            updated_event["metadata"] = {
                **dict(updated_event.get("metadata") or {}),
                "target_session_cache_commit": True,
                "target_session_cache_key": commit_metadata.get("target_session_cache_key"),
            }
            forward_events.append(updated_event)
        timing["target_tree_forward_events"] = forward_events
        timing["target_tree_forward_event_count"] = len(forward_events)
        timing["target_tree_forward_total_ms"] = sum(
            float(event.get("duration_ms") or 0.0)
            for event in forward_events
        )
    kv_events = list(timing.get("kv_events") or [])
    kv_events.append({**commit_metadata, "cache_seed_event_count": len(cache_events)})
    timing["kv_events"] = kv_events
    return replace(response, metadata=metadata, timing=timing)


def _tree_tokens_for_node_ids(node_ids: list[int], request: TreeVerifyRequest) -> list[int]:
    nodes_by_id = request.tree.nodes_by_id()
    return [int(nodes_by_id[int(node_id)].token_id) for node_id in node_ids]


def _generate_greedy(verifier: TreeVerifier, request: GreedyGenerateRequest) -> GreedyGenerateResponse:
    """用 target model 跑 greedy baseline。"""
    if not request.prefix_ids:
        raise ValueError("Greedy generation requires a non-empty prefix.")
    baseline_mode = _target_only_baseline_mode(request)
    if target_only_sampling_baseline_enabled(baseline_mode):
        return _generate_target_only_sampling(verifier.model, request, baseline_mode=baseline_mode)
    if baseline_mode in {"plain_hf_full_prefill", "hf_full_prefill", "plain_full_prefill"}:
        return _generate_greedy_plain_hf_full_prefill(verifier.model, request)
    graph_generator = getattr(verifier.model, "generate_greedy_tokens_graph", None)
    if (
        baseline_mode in {"target_only_kv_decode", "kv_decode", "qwen3_graph_cached", "graph_cached", "graph_greedy"}
        or _env_flag("SPECPLATFORM_TARGET_ONLY_GRAPH_GREEDY", False)
    ) and callable(graph_generator):
        return _generate_greedy_with_graph_cache(graph_generator, request, baseline_mode=baseline_mode)
    eos_token_ids = set(request.eos_token_ids)
    working_prefix = list(request.prefix_ids)
    generated: list[int] = []
    forward_events: list[dict[str, Any]] = []
    stop_reason = None
    for index in range(max(0, int(request.max_new_tokens))):
        start_ns = perf_counter_ns()
        token_id = int(verifier.model.greedy_next_token(working_prefix))
        end_ns = perf_counter_ns()
        generated.append(token_id)
        working_prefix.append(token_id)
        forward_events.append(
            {
                "index": index,
                "kind": "target_only",
                "prefix_len": len(working_prefix) - 1,
                "token_id": token_id,
                "start_ns": start_ns,
                "end_ns": end_ns,
                "duration_ms": _duration_ms(start_ns, end_ns),
            }
        )
        if token_id in eos_token_ids:
            stop_reason = "eos"
            break
    if stop_reason is None:
        stop_reason = "length"
    return GreedyGenerateResponse(
        request_id=request.request_id,
        generated_tokens=generated,
        metadata={
            "target_only_backend": "greedy_next_token_loop",
            "target_only_baseline_mode": baseline_mode,
            "target_only_cache_decode": False,
        },
        stop_reason=stop_reason,
        timing={
            "target_forward_events": forward_events,
            "target_forward_total_ms": sum(float(event["duration_ms"]) for event in forward_events),
            "target_generate_mode": "greedy_next_token_loop",
        },
    )


def _generate_target_only_sampling(
    model_runner: Any,
    request: GreedyGenerateRequest,
    *,
    baseline_mode: str = "target_only_sampling",
) -> GreedyGenerateResponse:
    """Run target-only generation from the same sampling distribution used by classic_spec."""
    metadata = dict(request.metadata)
    decoding = {
        **dict(metadata.get("decoding") or {}),
        "mode": "sampling",
    }
    metadata["decoding"] = decoding
    config = sampling_config_from_metadata(metadata)
    rng = sampling_rng_for_key(config, request.request_id, "target_only_sampling")
    eos_token_ids = set(request.eos_token_ids)
    working_prefix = [int(token_id) for token_id in request.prefix_ids]
    generated: list[int] = []
    forward_events: list[dict[str, Any]] = []
    sample_trace: list[dict[str, Any]] = []
    stop_reason = None
    next_token_logits = getattr(model_runner, "next_token_logits", None)
    if not callable(next_token_logits):
        raise ValueError("target_only_sampling requires model.next_token_logits().")
    start_total_ns = perf_counter_ns()
    for index in range(max(0, int(request.max_new_tokens))):
        start_ns = perf_counter_ns()
        probs = sampling_distribution_from_logits(next_token_logits(working_prefix), config)
        token_id = sample_index_from_distribution(probs, rng)
        token_prob = float(probs[token_id])
        end_ns = perf_counter_ns()
        generated.append(int(token_id))
        sample_trace.append(
            {
                "index": index,
                "prefix_len": len(working_prefix),
                "token_id": int(token_id),
                "target_prob": token_prob,
            }
        )
        forward_events.append(
            {
                "index": index,
                "kind": "target_only_sampling",
                "prefix_len": len(working_prefix),
                "token_id": int(token_id),
                "target_prob": token_prob,
                "start_ns": start_ns,
                "end_ns": end_ns,
                "duration_ms": _duration_ms(start_ns, end_ns),
                "decoding": config.to_dict(),
            }
        )
        working_prefix.append(int(token_id))
        if int(token_id) in eos_token_ids:
            stop_reason = "eos"
            break
    if stop_reason is None:
        stop_reason = "length"
    end_total_ns = perf_counter_ns()
    return GreedyGenerateResponse(
        request_id=request.request_id,
        generated_tokens=generated,
        metadata={
            "target_only_backend": "target_only_sampling",
            "target_only_baseline_mode": baseline_mode,
            "target_only_cache_decode": False,
            "target_only_sampling": True,
            "decoding_mode": "sampling",
            "decoding": config.to_dict(),
            "sampling_trace": sample_trace,
            "fixed_seed_reproducible": config.seed is not None,
        },
        stop_reason=stop_reason,
        timing={
            "target_forward_events": forward_events,
            "target_forward_total_ms": sum(float(event["duration_ms"]) for event in forward_events),
            "target_generate_mode": "target_only_sampling",
            "target_generate_total_ms": _duration_ms(start_total_ns, end_total_ns),
        },
    )


def _target_only_baseline_mode(request: GreedyGenerateRequest) -> str:
    raw = request.metadata.get("target_only_baseline")
    if raw is None:
        raw = request.metadata.get("target_only_backend")
    if raw is None:
        raw = os.environ.get("SPECPLATFORM_TARGET_ONLY_BASELINE")
    return normalize_target_only_baseline(raw)


def _generate_greedy_plain_hf_full_prefill(model_runner: Any, request: GreedyGenerateRequest) -> GreedyGenerateResponse:
    """Strict target-only baseline: full-prefix HF forward per generated token.

    This intentionally avoids qwen3_graph verifier paths, CUDA graph decode, and
    past-key-value reuse so the baseline is an explicit plain autoregressive loop.
    """
    import torch

    hf_model = getattr(model_runner, "model", None)
    device = getattr(model_runner, "device", None)
    if hf_model is None or device is None:
        raise ValueError("plain_hf_full_prefill target-only requires a runner with .model and .device.")
    eos_token_ids = set(request.eos_token_ids)
    working_prefix = [int(token_id) for token_id in request.prefix_ids]
    generated: list[int] = []
    forward_events: list[dict[str, Any]] = []
    stop_reason = None
    for index in range(max(0, int(request.max_new_tokens))):
        start_ns = perf_counter_ns()
        token_id, plain_backend = _plain_full_prefill_next_token(
            torch,
            model=hf_model,
            device=device,
            prefix_ids=working_prefix,
        )
        end_ns = perf_counter_ns()
        generated.append(token_id)
        working_prefix.append(token_id)
        forward_events.append(
            {
                "index": index,
                "kind": "target_only_plain_hf_full_prefill",
                "prefix_len": len(working_prefix) - 1,
                "token_id": token_id,
                "start_ns": start_ns,
                "end_ns": end_ns,
                "duration_ms": _duration_ms(start_ns, end_ns),
                "target_only_plain_backend": plain_backend,
                "target_only_uses_qwen3_graph": False,
                "target_only_cache_decode": False,
                "target_only_uses_past_key_values": False,
            }
        )
        if token_id in eos_token_ids:
            stop_reason = "eos"
            break
    if stop_reason is None:
        stop_reason = "length"
    return GreedyGenerateResponse(
        request_id=request.request_id,
        generated_tokens=generated,
        metadata={
            "target_only_backend": "plain_hf_full_prefill",
            "target_only_baseline_mode": "plain_hf_full_prefill",
            "target_only_cache_decode": False,
            "target_only_uses_qwen3_graph": False,
            "target_only_uses_past_key_values": False,
        },
        stop_reason=stop_reason,
        timing={
            "target_forward_events": forward_events,
            "target_forward_total_ms": sum(float(event["duration_ms"]) for event in forward_events),
            "target_generate_mode": "plain_hf_full_prefill",
        },
    )


def _plain_full_prefill_next_token(
    torch: Any,
    *,
    model: Any,
    device: Any,
    prefix_ids: list[int],
) -> tuple[int, str]:
    input_ids = torch.tensor([prefix_ids], dtype=torch.long, device=device)
    with torch.inference_mode():
        try:
            output = model(input_ids=input_ids, use_cache=False)
            logits = output.logits[0, -1]
            return int(torch.argmax(logits.detach().float()).item()), "hf_standard_full_prefill"
        except TypeError as exc:
            first_exc = exc
            try:
                output = model(input_ids=input_ids)
                logits = output.logits[0, -1]
                return int(torch.argmax(logits.detach().float()).item()), "hf_standard_full_prefill_no_use_cache_arg"
            except TypeError as exc:
                if not (
                    _looks_like_qwen3_explicit_kv_forward_error(first_exc)
                    or _looks_like_qwen3_explicit_kv_forward_error(exc)
                ):
                    raise exc from first_exc
            logits = _qwen3_explicit_kv_full_prefill_logits(torch, model=model, input_ids=input_ids, device=device)
            return int(torch.argmax(logits.detach().float()).item()), "qwen3_explicit_kv_full_prefill"


def _looks_like_qwen3_explicit_kv_forward_error(exc: TypeError) -> bool:
    message = str(exc)
    return (
        (
            "position_ids" in message
            and "cache_batch_indices" in message
            and "cache_seq_indices" in message
            and "attention_mask" in message
            and "past_key_values" in message
        )
        or ("unexpected keyword argument 'use_cache'" in message)
    )


def _qwen3_explicit_kv_full_prefill_logits(torch: Any, *, model: Any, input_ids: Any, device: Any) -> Any:
    """Run the vendored Qwen3 model directly without graph replay or KV reuse."""
    from specplatform.model.qwen3_graph_backend.cache import KVCache

    seq_len = int(input_ids.shape[1])
    dtype = getattr(model, "dtype", torch.float16)
    position_ids = torch.arange(seq_len, dtype=torch.long, device=device).unsqueeze(0)
    cache_batch_indices = torch.zeros((seq_len,), dtype=torch.long, device=device)
    cache_seq_indices = torch.arange(seq_len, dtype=torch.long, device=device)
    row_indices = torch.arange(seq_len, dtype=torch.long, device=device).unsqueeze(1)
    col_indices = torch.arange(seq_len, dtype=torch.long, device=device).unsqueeze(0)
    causal_allowed = col_indices <= row_indices
    attention_mask = torch.zeros((1, 1, seq_len, seq_len), dtype=dtype, device=device).masked_fill(
        ~causal_allowed.unsqueeze(0).unsqueeze(0),
        float("-inf"),
    )
    temp_cache = KVCache(
        config=model.config,
        max_n_beams=max(1, seq_len),
        max_len=max(1, seq_len),
        device=device,
        dtype=dtype,
        batch_size=1,
    )
    logits, _ = model.forward(
        input_ids=input_ids,
        position_ids=position_ids,
        cache_batch_indices=cache_batch_indices,
        cache_seq_indices=cache_seq_indices,
        attention_mask=attention_mask,
        past_key_values=temp_cache,
    )
    return logits[0, -1]


def _generate_greedy_with_graph_cache(
    graph_generator: Any,
    request: GreedyGenerateRequest,
    *,
    baseline_mode: str = "target_only_kv_decode",
) -> GreedyGenerateResponse:
    """Run the standard target-only autoregressive baseline with KV decode."""
    metadata = dict(request.metadata)
    disable_reuse = _env_flag("SPECPLATFORM_TARGET_ONLY_GRAPH_GREEDY_DISABLE_KV_REUSE", True)
    metadata.setdefault("disable_graph_greedy_kv_reuse", disable_reuse)
    result = graph_generator(
        prefix_ids=[int(token_id) for token_id in request.prefix_ids],
        max_tokens=max(0, int(request.max_new_tokens)),
        request_id=request.request_id,
        runner_id="target-only",
        metadata=metadata,
    )
    generated = [int(token_id) for token_id in result.get("tokens", [])]
    stop_reason = "length"
    eos_token_ids = set(request.eos_token_ids)
    if eos_token_ids:
        for index, token_id in enumerate(generated):
            if token_id in eos_token_ids:
                generated = generated[: index + 1]
                stop_reason = "eos"
                break
    metadata = dict(result.get("metadata") or {})
    raw_events = list(metadata.pop("draft_token_forward_events", []) or [])
    cache_events = list(metadata.pop("draft_cache_forward_events", []) or [])
    forward_events = _target_forward_events_from_graph_events(raw_events, generated_count=len(generated))
    metadata.update(
        {
            "graph_greedy_draft": False,
            "greedy_forward_kind": "qwen3_graph_target_only_greedy",
            "target_only_backend": "target_only_kv_decode",
            "target_only_baseline_mode": baseline_mode,
            "target_only_kv_decode": True,
            "target_only_kv_backend": "qwen3_graph_cached",
            "target_only_cache_decode": True,
            "target_only_cache_reuse_disabled": bool(metadata.get("disable_graph_greedy_kv_reuse", False)),
            "target_only_raw_generated_tokens": len(result.get("tokens", []) or []),
            "target_only_dropped_after_eos": max(0, len(result.get("tokens", []) or []) - len(generated)),
            "target_only_cache_forward_event_count": len(cache_events),
        }
    )
    return GreedyGenerateResponse(
        request_id=request.request_id,
        generated_tokens=generated,
        stop_reason=stop_reason,
        metadata=metadata,
        timing={
            "target_forward_events": forward_events,
            "target_forward_total_ms": sum(float(event.get("duration_ms") or 0.0) for event in forward_events),
            "target_generate_mode": "target_only_kv_decode",
        },
    )


def _target_forward_events_from_graph_events(
    graph_events: list[dict[str, Any]], *, generated_count: int
) -> list[dict[str, Any]]:
    """把 graph draft 复用函数的事件改标为 target-only generation 事件。"""
    forward_events: list[dict[str, Any]] = []
    for index, event in enumerate(graph_events[: max(0, int(generated_count))]):
        target_event = dict(event)
        target_event.update(
            {
                "index": index,
                "kind": "target_only_graph_greedy",
                "target_only_graph_greedy": True,
                "graph_greedy_draft": False,
                "greedy_forward_kind": "qwen3_graph_target_only_greedy",
            }
        )
        forward_events.append(target_event)
    return forward_events


def _with_batched_root_guard(verifier: TreeVerifier, items: list[BatchVerifyItem]) -> list[BatchVerifyItem]:
    """为强 root guard 请求批量预取 safe root token。"""
    guard_entries: list[tuple[int, TreeVerifyRequest]] = []
    for index, item in enumerate(items):
        if item.kind == "tree" and isinstance(item.request, TreeVerifyRequest):
            if bool(item.request.metadata.get("force_root_guard", False)):
                guard_entries.append((index, item.request))
    if not guard_entries:
        return items

    prefixes = [request.prefix_ids for _index, request in guard_entries]
    start_ns = perf_counter_ns()
    token_ids = [int(token_id) for token_id in verifier.model.greedy_next_tokens(prefixes)]
    end_ns = perf_counter_ns()
    duration_ms = _duration_ms(start_ns, end_ns)
    per_item_ms = duration_ms / max(1, len(guard_entries))
    updated = list(items)
    for (index, request), token_id in zip(guard_entries, token_ids):
        metadata = dict(request.metadata)
        metadata["precomputed_root_guard_event"] = {
            "kind": "tree_root_guard",
            "prefix_len": len(request.prefix_ids),
            "token_id": int(token_id),
            "start_ns": start_ns,
            "end_ns": end_ns,
            "duration_ms": per_item_ms,
            "batch_size": len(guard_entries),
            "tree_forward_batch_kind": "root_guard_batch",
        }
        updated[index] = BatchVerifyItem(
            kind="tree",
            request=replace(request, metadata=metadata),
        )
    return updated


def _linear_forward_batch_kind(responses: list[LinearVerifyResponse]) -> str:
    kinds: set[str] = set()
    for response in responses:
        for kind in response.timing.get("linear_forward_batch_kinds", []):
            kinds.add(str(kind))
    return ",".join(sorted(kinds)) if kinds else "unknown"


def _is_sampling_linear_request(request: LinearVerifyRequest) -> bool:
    decoding = {**dict(request.metadata.get("decoding") or {}), **dict(request.decoding or {})}
    mode = decoding.get("mode") or request.metadata.get("decoding_mode")
    return str(mode or "").strip().lower() == "sampling"


def _duration_ms(start_ns: int, end_ns: int) -> float:
    """把 perf_counter_ns 差值转换为毫秒。"""
    return (int(end_ns) - int(start_ns)) / 1_000_000


def _env_flag(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return bool(default)
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _model_reset_supported(model: Any) -> bool:
    return callable(getattr(model, "reset", None))


def _prefix_cache_entry_count(model: Any) -> int | None:
    cache = getattr(model, "_prefix_cache", None)
    if cache is None:
        return None
    try:
        return len(cache)
    except TypeError:
        return None


def _qwen3_graph_env() -> dict[str, str | None]:
    keys = (
        "SPECPLATFORM_QWEN3_GRAPH_LINEAR_VERIFY_BACKEND",
        "SPECPLATFORM_QWEN3_GRAPH_LINEAR_SESSION_VERIFY",
        "SPECPLATFORM_QWEN3_GRAPH_LINEAR_BATCH_SESSION_VERIFY",
        "SPECPLATFORM_QWEN3_GRAPH_LINEAR_BATCH_SESSION_MAX_GROUP_SIZE",
        "SPECPLATFORM_QWEN3_GRAPH_LINEAR_SINGLE_REQUEST_BATCH_PATH",
        "SPECPLATFORM_QWEN3_GRAPH_MAX_LEN",
        "SPECPLATFORM_QWEN3_GRAPH_MAX_TOKENS",
        "SPECPLATFORM_QWEN3_GRAPH_MAX_BATCH_SIZE",
        "SPECPLATFORM_QWEN3_GRAPH_TREE_VERIFY_MODE",
        "SPECPLATFORM_QWEN3_GRAPH_TREE_FULL_PREFILL_BATCH",
        "SPECPLATFORM_TARGET_ONLY_GRAPH_GREEDY",
        "SPECPLATFORM_TARGET_ONLY_GRAPH_GREEDY_DISABLE_KV_REUSE",
        "SPECPLATFORM_TARGET_ONLY_BASELINE",
    )
    return {key: os.environ.get(key) for key in keys}


def main() -> None:
    """加载 target 模型并启动 HTTP verifier。"""
    args = build_parser().parse_args()
    runner = load_causal_lm_runner(
        args.model_path,
        runner_id="a100-qwen3-14b",
        backend=args.backend,
        device=args.device,
        torch_dtype=args.torch_dtype,
        device_map=args.device_map,
        attn_implementation=args.attn_implementation,
        allow_fallback=not args.no_backend_fallback,
    )
    capabilities = runner.backend_capabilities().to_dict()
    linear_verifier = LinearVerifier(
        model=runner,
        backend_name="a100_http_linear",
        metadata={
            "model_path": args.model_path,
            "model_backend": capabilities.get("backend_name"),
            "model_backend_capabilities": capabilities,
        },
    )
    sampling_linear_verifier = SamplingLinearVerifier(
        model=runner,
        backend_name="a100_http_linear_sampling",
        metadata={
            "model_path": args.model_path,
            "model_backend": capabilities.get("backend_name"),
            "model_backend_capabilities": capabilities,
        },
    )
    tree_verifier = TreeVerifier(
        model=runner,
        backend_name="a100_http_tree",
        metadata={
            "model_path": args.model_path,
            "model_backend": capabilities.get("backend_name"),
            "model_backend_capabilities": capabilities,
        },
    )
    server = ThreadingHTTPServer(
        (args.host, args.port),
        make_handler(linear_verifier, tree_verifier, sampling_linear_verifier),
    )
    print(
        "Serving /verify_linear(greedy/sampling), /verify_linear_batch, /verify_tree, "
        f"/verify_tree_batch, /generate_greedy and /reset_cache on {args.host}:{args.port} "
        f"with {args.model_path} backend={capabilities.get('backend_name')}"
    )
    server.serve_forever()


if __name__ == "__main__":
    main()
