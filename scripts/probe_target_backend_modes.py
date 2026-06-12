#!/usr/bin/env python3
from __future__ import annotations

"""Probe A100 target backend mode overrides without running a full experiment."""

import argparse
import json
import sys
from typing import Any
from urllib import request as urllib_request
from urllib.error import HTTPError, URLError


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Probe target verifier backend mode metadata support.")
    parser.add_argument("--target-url", default="http://172.16.11.62:8011")
    parser.add_argument("--timeout-s", type=float, default=30.0)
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
    print(json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True))
    if not summary["linear_probe"]["prefix_override_ok"] or not summary["tree_probe"]["batch_override_ok"]:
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


def _nested(payload: dict[str, Any], *keys: str) -> Any:
    value: Any = payload
    for key in keys:
        if not isinstance(value, dict):
            return None
        value = value.get(key)
    return value


if __name__ == "__main__":
    main()
