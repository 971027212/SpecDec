from __future__ import annotations

"""Target-only baseline policy helpers.

These helpers keep fairness choices outside individual method runners. A
sampling speculative method can declare the target-only sampling baseline
capability in the method registry, then runners can apply the same target-only
decoding policy without method-specific string checks.
"""

from typing import Any, Iterable


TARGET_ONLY_BASELINE_KEY = "target_only_baseline"
TARGET_ONLY_GREEDY_LOOP_BASELINE = "greedy_next_token_loop"
TARGET_ONLY_KV_DECODE_BASELINE = "target_only_kv_decode"
TARGET_ONLY_SAMPLING_BASELINE = "target_only_sampling"

TARGET_ONLY_SAMPLING_BASELINE_ALIASES = frozenset(
    {
        TARGET_ONLY_SAMPLING_BASELINE,
        "sampling",
        "official_sampling",
    }
)

TARGET_ONLY_BACKEND_ALIASES: dict[str, frozenset[str]] = {
    "plain_hf_full_prefill": frozenset(
        {
            "plain_hf_full_prefill",
            "hf_full_prefill",
            "plain_full_prefill",
        }
    ),
    "hf_full_prefill": frozenset(
        {
            "plain_hf_full_prefill",
            "hf_full_prefill",
            "plain_full_prefill",
        }
    ),
    "plain_full_prefill": frozenset(
        {
            "plain_hf_full_prefill",
            "hf_full_prefill",
            "plain_full_prefill",
        }
    ),
    "qwen3_graph_cached": frozenset(
        {
            TARGET_ONLY_KV_DECODE_BASELINE,
            "qwen3_graph_cached",
            "graph_cached",
            "graph_greedy",
            "kv_decode",
        }
    ),
    "graph_cached": frozenset(
        {
            TARGET_ONLY_KV_DECODE_BASELINE,
            "qwen3_graph_cached",
            "graph_cached",
            "graph_greedy",
            "kv_decode",
        }
    ),
    "graph_greedy": frozenset(
        {
            TARGET_ONLY_KV_DECODE_BASELINE,
            "qwen3_graph_cached",
            "graph_cached",
            "graph_greedy",
            "kv_decode",
        }
    ),
    TARGET_ONLY_KV_DECODE_BASELINE: frozenset(
        {
            TARGET_ONLY_KV_DECODE_BASELINE,
            "qwen3_graph_cached",
            "graph_cached",
            "graph_greedy",
            "kv_decode",
        }
    ),
    "kv_decode": frozenset(
        {
            TARGET_ONLY_KV_DECODE_BASELINE,
            "qwen3_graph_cached",
            "graph_cached",
            "graph_greedy",
            "kv_decode",
        }
    ),
    TARGET_ONLY_GREEDY_LOOP_BASELINE: frozenset({TARGET_ONLY_GREEDY_LOOP_BASELINE}),
    TARGET_ONLY_SAMPLING_BASELINE: TARGET_ONLY_SAMPLING_BASELINE_ALIASES,
    "sampling": TARGET_ONLY_SAMPLING_BASELINE_ALIASES,
    "official_sampling": TARGET_ONLY_SAMPLING_BASELINE_ALIASES,
}


def normalize_target_only_baseline(
    value: Any,
    *,
    default: str = TARGET_ONLY_GREEDY_LOOP_BASELINE,
) -> str:
    """Return a normalized target-only baseline/backend label."""

    raw = default if value is None else value
    return str(raw or default).strip().lower()


def target_only_sampling_baseline_enabled(value: Any) -> bool:
    """Return whether a baseline/backend label selects target sampling."""

    return normalize_target_only_baseline(value) in TARGET_ONLY_SAMPLING_BASELINE_ALIASES


def target_only_backend_aliases(value: Any) -> frozenset[str]:
    """Return accepted backend aliases for a requested target-only baseline."""

    normalized = normalize_target_only_baseline(value)
    return TARGET_ONLY_BACKEND_ALIASES.get(normalized, frozenset({normalized}))


def target_only_backend_matches(expected: Any, actual: Any) -> bool:
    """Return whether an observed target-only backend satisfies the request."""

    expected_normalized = normalize_target_only_baseline(expected, default="")
    if not expected_normalized:
        return True
    actual_normalized = normalize_target_only_baseline(actual, default="")
    if not actual_normalized:
        return False
    return actual_normalized in target_only_backend_aliases(expected_normalized)


def method_names_require_target_only_sampling_baseline(
    methods: Iterable[Any],
    *,
    sampling_baseline_methods: Iterable[Any],
) -> bool:
    """Return whether any selected method requires a sampling target baseline."""

    sampling_method_names = {str(method) for method in sampling_baseline_methods}
    return any(str(method) in sampling_method_names for method in methods)


def sampling_decoding_config(decoding: dict[str, Any] | None = None) -> dict[str, Any]:
    """Return decoding metadata pinned to sampling mode."""

    merged = dict(decoding or {})
    merged["mode"] = "sampling"
    return {key: value for key, value in merged.items() if value is not None}


def target_only_sampling_request_metadata(decoding: dict[str, Any] | None = None) -> dict[str, Any]:
    """Return metadata for target-only generation from the target sampling distribution."""

    sampling_decoding = sampling_decoding_config(decoding)
    return {
        TARGET_ONLY_BASELINE_KEY: TARGET_ONLY_SAMPLING_BASELINE,
        "decoding": sampling_decoding,
        "decoding_mode": sampling_decoding.get("mode"),
    }


def apply_target_only_sampling_baseline_config(
    config: dict[str, Any],
    *,
    methods: Iterable[Any],
    sampling_baseline_methods: Iterable[Any],
    method_decoding_key: str | None = None,
    method_decoding_keys: Iterable[str] | None = None,
) -> bool:
    """Apply a sampling target-only baseline to an experiment config if needed.

    The function mutates ``config`` and returns whether the sampling baseline was
    applied. ``method_decoding_key`` and ``method_decoding_keys`` let methods
    keep sampling settings under method-specific config sections while still
    making target-only use the same distribution.
    """

    if not method_names_require_target_only_sampling_baseline(
        methods,
        sampling_baseline_methods=sampling_baseline_methods,
    ):
        return False
    method_decoding: dict[str, Any] = {}
    decoding_keys = list(method_decoding_keys or [])
    if method_decoding_key is not None:
        decoding_keys.append(method_decoding_key)
    for decoding_key in decoding_keys:
        raw_method_config = config.get(decoding_key)
        if isinstance(raw_method_config, dict):
            method_decoding.update(dict(raw_method_config.get("decoding") or {}))
    config.setdefault("generation", {})
    generation_decoding = {
        **dict(config["generation"].get("decoding") or {}),
        **method_decoding,
    }
    config["generation"]["decoding"] = sampling_decoding_config(generation_decoding)
    config.setdefault("target", {})
    config["target"][TARGET_ONLY_BASELINE_KEY] = TARGET_ONLY_SAMPLING_BASELINE
    return True


def default_target_only_baseline(
    *,
    decoding: dict[str, Any] | None,
    methods: Iterable[Any],
    sampling_baseline_methods: Iterable[Any],
    default_non_sampling: str = TARGET_ONLY_KV_DECODE_BASELINE,
) -> str:
    """Return the fair target-only baseline for a run's decoding/method set."""

    decoding_mode = str((decoding or {}).get("mode") or (decoding or {}).get("decoding_mode") or "").strip().lower()
    if decoding_mode == "sampling" or method_names_require_target_only_sampling_baseline(
        methods,
        sampling_baseline_methods=sampling_baseline_methods,
    ):
        return TARGET_ONLY_SAMPLING_BASELINE
    return default_non_sampling
