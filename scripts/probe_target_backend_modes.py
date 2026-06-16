#!/usr/bin/env python3
from __future__ import annotations

"""Probe A100 target backend mode overrides without running a full experiment."""

import argparse
import json
import sys
from typing import Any
from urllib import request as urllib_request
from urllib.error import HTTPError, URLError

from specplatform.verification.binary_q import (
    BINARY_Q_CONTENT_TYPE,
    encode_batch_request_binary_q,
    encode_linear_request_binary_q,
)
from specplatform.verification.schema import BatchVerifyRequest, LinearVerifyRequest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Probe target verifier backend mode metadata support.")
    parser.add_argument("--target-url", default="http://172.16.11.62:8011")
    parser.add_argument("--timeout-s", type=float, default=30.0)
    parser.add_argument(
        "--classic-sampling",
        action="store_true",
        help="Also verify official classic speculative-sampling target paths.",
    )
    parser.add_argument("--vocab-size", type=int, default=151936)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    base_url = str(args.target_url).rstrip("/")
    health = _get_json(f"{base_url}/health", timeout_s=args.timeout_s)
    linear = _post_json(
        f"{base_url}/verify_linear_batch",
        _linear_probe_payload(),
        timeout_s=args.timeout_s,
    )
    tree = _post_json(
        f"{base_url}/verify_tree_batch",
        _tree_probe_payload(),
        timeout_s=args.timeout_s,
    )
    linear_kinds = [
        _nested(item, "response", "metadata", "linear_forward_batch_kind")
        for item in linear.get("results", [])
    ]
    tree_kinds = [
        _nested(item, "response", "timing", "tree_forward_batch_kind")
        for item in tree.get("results", [])
    ]
    summary = {
        "target_url": base_url,
        "health": health,
        "linear_probe": {
            "error": linear.get("error"),
            "batch_kind": _nested(linear, "timing", "linear_forward_batch_kind"),
            "result_kinds": linear_kinds,
            "prefix_override_ok": bool(linear_kinds)
            and all(str(kind).startswith("linear_prefix_batch") for kind in linear_kinds),
        },
        "tree_probe": {
            "error": tree.get("error"),
            "batch_kind": _nested(tree, "timing", "tree_forward_batch_kind"),
            "result_kinds": tree_kinds,
            "batch_override_ok": bool(tree_kinds)
            and all(str(kind).startswith("tree_attention_batch") for kind in tree_kinds),
        },
    }
    if args.classic_sampling:
        target_only_sampling = _post_json(
            f"{base_url}/generate_greedy",
            _target_only_sampling_probe_payload(),
            timeout_s=args.timeout_s,
        )
        sampling_verify = _post_linear_binary_q(
            f"{base_url}/verify_linear",
            _classic_sampling_verify_probe_payload(vocab_size=int(args.vocab_size)),
            timeout_s=args.timeout_s,
        )
        sampling_batch_verify = _post_batch_binary_q(
            f"{base_url}/verify_linear_batch",
            _classic_sampling_batch_verify_probe_payload(vocab_size=int(args.vocab_size)),
            timeout_s=args.timeout_s,
        )
        sampling_batch_result_metadata = [
            dict(_nested(item, "response", "metadata") or {})
            for item in sampling_batch_verify.get("results", [])
        ]
        sampling_batch_backends = [
            metadata.get("sampling_target_verify_backend")
            for metadata in sampling_batch_result_metadata
        ]
        sampling_batch_session_flags = [
            bool(metadata.get("sampling_target_session_batch_verify"))
            for metadata in sampling_batch_result_metadata
        ]
        sampling_batch_tensor_native_flags = [
            bool(metadata.get("sampling_target_tensor_native_verify"))
            for metadata in sampling_batch_result_metadata
        ]
        health_sampling_flags = {
            key: bool(health.get(key))
            for key in [
                "classic_spec_official_sampling",
                "supports_sampling_linear_verify",
                "supports_sampling_parallel_target_verify",
                "supports_tensor_native_sampling_verify",
                "supports_target_only_sampling",
                "supports_correction_token_schema",
                "supports_sparse_draft_distributions",
                "supports_binary_sparse_draft_distributions",
            ]
        }
        summary["classic_sampling_probe"] = {
            "health_flags": health_sampling_flags,
            "health_ok": all(health_sampling_flags.values()),
            "target_only_sampling": {
                "error": target_only_sampling.get("error"),
                "backend": _nested(target_only_sampling, "metadata", "target_only_backend"),
                "mode": _nested(target_only_sampling, "metadata", "decoding", "mode"),
                "ok": _nested(target_only_sampling, "metadata", "target_only_backend") == "target_only_sampling",
            },
            "sampling_verify": {
                "error": sampling_verify.get("error"),
                "sampling_verifier": _nested(sampling_verify, "metadata", "sampling_verifier"),
                "parallel_target_forward": _nested(
                    sampling_verify,
                    "metadata",
                    "sampling_parallel_target_forward",
                ),
                "target_session_verify": _nested(
                    sampling_verify,
                    "metadata",
                    "sampling_target_session_verify",
                ),
                "target_backend": _nested(sampling_verify, "metadata", "sampling_target_verify_backend"),
                "tensor_native_verify": bool(
                    _nested(sampling_verify, "metadata", "sampling_target_tensor_native_verify")
                ),
                "binary_q_transport": bool(sampling_verify.get("_binary_q_transport")),
                "has_correction_token_field": "correction_token" in sampling_verify,
                "has_bonus_token_field": "bonus_token" in sampling_verify,
                "ok": bool(_nested(sampling_verify, "metadata", "sampling_verifier"))
                and (
                    bool(_nested(sampling_verify, "metadata", "sampling_parallel_target_forward"))
                    or bool(_nested(sampling_verify, "metadata", "sampling_target_session_verify"))
                )
                and bool(sampling_verify.get("_binary_q_transport"))
                and bool(_nested(sampling_verify, "metadata", "sampling_target_tensor_native_verify"))
                and "correction_token" in sampling_verify,
            },
            "sampling_batch_verify": {
                "error": sampling_batch_verify.get("error"),
                "batch_kind": _nested(sampling_batch_verify, "timing", "linear_forward_batch_kind"),
                "target_backends": sampling_batch_backends,
                "target_session_batch_verify": sampling_batch_session_flags,
                "tensor_native_verify": sampling_batch_tensor_native_flags,
                "binary_q_transport": bool(sampling_batch_verify.get("_binary_q_transport")),
                "has_two_results": len(sampling_batch_result_metadata) == 2,
                "ok": len(sampling_batch_result_metadata) == 2
                and bool(sampling_batch_verify.get("_binary_q_transport"))
                and all(sampling_batch_session_flags)
                and all(sampling_batch_tensor_native_flags)
                and all(str(backend).startswith("target_session_batch") for backend in sampling_batch_backends),
            },
        }
    print(json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True))
    if not summary["linear_probe"]["prefix_override_ok"] or not summary["tree_probe"]["batch_override_ok"]:
        raise SystemExit(1)
    if args.classic_sampling:
        classic = summary["classic_sampling_probe"]
        if (
            not classic["health_ok"]
            or not classic["target_only_sampling"]["ok"]
            or not classic["sampling_verify"]["ok"]
            or not classic["sampling_batch_verify"]["ok"]
        ):
            raise SystemExit(1)


def _linear_probe_payload() -> dict[str, Any]:
    return {
        "batch_id": "metadata-probe-linear",
        "items": [
            {
                "kind": "linear",
                "request": {
                    "request_id": "probe-a",
                    "proposal_id": "probe-a-p0",
                    "prefix_ids": [151644, 8948, 198],
                    "draft_tokens": [1, 2],
                    "eos_token_ids": [],
                    "allow_bonus": True,
                    "metadata": {
                        "target_session_run_id": "probe",
                        "linear_verify_backend": "prefix",
                    },
                },
            },
            {
                "kind": "linear",
                "request": {
                    "request_id": "probe-b",
                    "proposal_id": "probe-b-p0",
                    "prefix_ids": [151644, 872, 198],
                    "draft_tokens": [3, 4],
                    "eos_token_ids": [],
                    "allow_bonus": True,
                    "metadata": {
                        "target_session_run_id": "probe",
                        "linear_verify_backend": "prefix",
                    },
                },
            },
        ],
        "metadata": {},
    }


def _tree_probe_payload() -> dict[str, Any]:
    return {
        "batch_id": "metadata-probe-tree",
        "items": [
            {
                "kind": "tree",
                "request": {
                    "request_id": "probe-tree-a",
                    "proposal_id": "probe-tree-a-p0",
                    "prefix_ids": [151644, 8948, 198],
                    "tree": {
                        "root_prefix_len": 3,
                        "nodes": [
                            {"node_id": 0, "parent_id": None, "token_id": 1, "depth": 1},
                            {"node_id": 1, "parent_id": 0, "token_id": 2, "depth": 2},
                        ],
                    },
                    "eos_token_ids": [],
                    "allow_bonus": False,
                    "metadata": {"tree_forward_verify_mode": "batch"},
                },
            },
            {
                "kind": "tree",
                "request": {
                    "request_id": "probe-tree-b",
                    "proposal_id": "probe-tree-b-p0",
                    "prefix_ids": [151644, 872, 198],
                    "tree": {
                        "root_prefix_len": 3,
                        "nodes": [
                            {"node_id": 0, "parent_id": None, "token_id": 3, "depth": 1},
                        ],
                    },
                    "eos_token_ids": [],
                    "allow_bonus": False,
                    "metadata": {"tree_forward_verify_mode": "batch"},
                },
            },
        ],
        "metadata": {},
    }


def _target_only_sampling_probe_payload() -> dict[str, Any]:
    return {
        "request_id": "classic-target-only-sampling-probe",
        "prefix_ids": [151644, 8948, 198],
        "max_new_tokens": 1,
        "eos_token_ids": [151645],
        "metadata": {
            "target_only_baseline": "target_only_sampling",
            "decoding": {
                "mode": "sampling",
                "seed": 31,
                "temperature": 1.0,
                "top_p": 1.0,
                "top_k": None,
            },
            "decoding_mode": "sampling",
        },
    }


def _classic_sampling_verify_probe_payload(*, vocab_size: int) -> dict[str, Any]:
    return {
        "request_id": "classic-sampling-verify-probe",
        "proposal_id": "classic-sampling-verify-probe-p0",
        "prefix_ids": [151644, 8948, 198],
        "draft_tokens": [0],
        "eos_token_ids": [151645],
        "allow_bonus": False,
        "decoding": {
            "mode": "sampling",
            "seed": 37,
            "temperature": 1.0,
            "top_p": 1.0,
            "top_k": None,
        },
        "metadata": {
            "classic_spec_official": True,
            "decoding_mode": "sampling",
            "draft_distribution_format": "sparse_nonzero",
            "draft_distribution_vocab_size": int(vocab_size),
            "draft_token_distribution_indices": [[0]],
            "draft_token_distribution_values": [[1.0]],
        },
    }


def _classic_sampling_batch_verify_probe_payload(*, vocab_size: int) -> dict[str, Any]:
    return {
        "batch_id": "classic-sampling-batch-probe",
        "items": [
            {
                "kind": "linear",
                "request": {
                    "request_id": "classic-sampling-batch-a",
                    "proposal_id": "classic-sampling-batch-a-p0",
                    "prefix_ids": [151644, 8948, 198],
                    "draft_tokens": [0],
                    "eos_token_ids": [151645],
                    "allow_bonus": False,
                    "decoding": {
                        "mode": "sampling",
                        "seed": 41,
                        "temperature": 1.0,
                        "top_p": 1.0,
                        "top_k": None,
                    },
                    "metadata": {
                        "classic_spec_official": True,
                        "decoding_mode": "sampling",
                        "target_session_run_id": "classic-sampling-batch-probe",
                        "draft_distribution_format": "sparse_nonzero",
                        "draft_distribution_vocab_size": int(vocab_size),
                        "draft_token_distribution_indices": [[0]],
                        "draft_token_distribution_values": [[1.0]],
                    },
                },
            },
            {
                "kind": "linear",
                "request": {
                    "request_id": "classic-sampling-batch-b",
                    "proposal_id": "classic-sampling-batch-b-p0",
                    "prefix_ids": [151644, 872, 198],
                    "draft_tokens": [1],
                    "eos_token_ids": [151645],
                    "allow_bonus": False,
                    "decoding": {
                        "mode": "sampling",
                        "seed": 43,
                        "temperature": 1.0,
                        "top_p": 1.0,
                        "top_k": None,
                    },
                    "metadata": {
                        "classic_spec_official": True,
                        "decoding_mode": "sampling",
                        "target_session_run_id": "classic-sampling-batch-probe",
                        "draft_distribution_format": "sparse_nonzero",
                        "draft_distribution_vocab_size": int(vocab_size),
                        "draft_token_distribution_indices": [[1]],
                        "draft_token_distribution_values": [[1.0]],
                    },
                },
            },
        ],
        "metadata": {"classic_spec_official": True},
    }


def _get_json(url: str, *, timeout_s: float) -> dict[str, Any]:
    try:
        with urllib_request.urlopen(url, timeout=timeout_s) as response:
            return json.loads(response.read().decode("utf-8"))
    except (HTTPError, URLError, TimeoutError, json.JSONDecodeError) as exc:
        return {"error": str(exc)}


def _post_json(url: str, payload: dict[str, Any], *, timeout_s: float) -> dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    req = urllib_request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib_request.urlopen(req, timeout=timeout_s) as response:
            return json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        try:
            return json.loads(detail)
        except json.JSONDecodeError:
            return {"error": f"HTTP {exc.code}: {detail}"}
    except (URLError, TimeoutError, json.JSONDecodeError) as exc:
        return {"error": str(exc)}


def _post_linear_binary_q(url: str, payload: dict[str, Any], *, timeout_s: float) -> dict[str, Any]:
    try:
        body = encode_linear_request_binary_q(LinearVerifyRequest.from_dict(payload))
        if body is None:
            return {"error": "linear binary-q probe payload did not contain sparse q"}
        response = _post_raw(url, body, content_type=BINARY_Q_CONTENT_TYPE, timeout_s=timeout_s)
        response["_binary_q_transport"] = True
        response["_binary_q_request_bytes"] = len(body)
        return response
    except Exception as exc:
        return {"error": str(exc)}


def _post_batch_binary_q(url: str, payload: dict[str, Any], *, timeout_s: float) -> dict[str, Any]:
    try:
        body = encode_batch_request_binary_q(BatchVerifyRequest.from_dict(payload))
        if body is None:
            return {"error": "batch binary-q probe payload did not contain sparse q"}
        response = _post_raw(url, body, content_type=BINARY_Q_CONTENT_TYPE, timeout_s=timeout_s)
        response["_binary_q_transport"] = True
        response["_binary_q_request_bytes"] = len(body)
        return response
    except Exception as exc:
        return {"error": str(exc)}


def _post_raw(url: str, body: bytes, *, content_type: str, timeout_s: float) -> dict[str, Any]:
    req = urllib_request.Request(
        url,
        data=body,
        headers={"Content-Type": content_type},
        method="POST",
    )
    try:
        with urllib_request.urlopen(req, timeout=timeout_s) as response:
            return json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        try:
            return json.loads(detail)
        except json.JSONDecodeError:
            return {"error": f"HTTP {exc.code}: {detail}"}
    except (URLError, TimeoutError, json.JSONDecodeError) as exc:
        return {"error": str(exc)}


def _nested(payload: dict[str, Any], *keys: str) -> Any:
    value: Any = payload
    for key in keys:
        if not isinstance(value, dict):
            return None
        value = value.get(key)
    return value


if __name__ == "__main__":
    main()
