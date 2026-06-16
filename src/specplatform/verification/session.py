from __future__ import annotations

"""Reusable target session / KV verify metadata helpers."""

from typing import Any

from specplatform.core import RuntimeContext


TARGET_SESSION_RUN_ID_KEY = "target_session_run_id"
LINEAR_VERIFY_BACKEND_KEY = "linear_verify_backend"
TARGET_LINEAR_VERIFY_BACKEND_KEY = "target_linear_verify_backend"
LINEAR_BATCH_SESSION_MAX_GROUP_SIZE_KEY = "linear_batch_session_max_group_size"
TARGET_LINEAR_BATCH_SESSION_MAX_GROUP_SIZE_KEY = "target_linear_batch_session_max_group_size"


def target_session_run_id(context: RuntimeContext, fallback_metadata: dict[str, Any] | None = None) -> Any:
    """Return the target session namespace for this invocation."""
    fallback = dict(fallback_metadata or {})
    return (
        context.run_config.get(TARGET_SESSION_RUN_ID_KEY)
        or context.run_config.get("run_id")
        or fallback.get(TARGET_SESSION_RUN_ID_KEY)
        or fallback.get("run_id")
    )


def target_linear_verify_backend(context: RuntimeContext, fallback_metadata: dict[str, Any] | None = None) -> Any:
    """Return the requested target linear verify backend, if configured."""
    fallback = dict(fallback_metadata or {})
    raw = context.run_config.get(TARGET_LINEAR_VERIFY_BACKEND_KEY)
    if raw is None:
        raw = context.method_config.get(TARGET_LINEAR_VERIFY_BACKEND_KEY)
    if raw is None:
        raw = fallback.get(LINEAR_VERIFY_BACKEND_KEY)
    if raw is None:
        raw = fallback.get(TARGET_LINEAR_VERIFY_BACKEND_KEY)
    return raw


def target_linear_batch_session_max_group_size(
    context: RuntimeContext,
    fallback_metadata: dict[str, Any] | None = None,
) -> Any:
    """Return an optional diagnostic max group size for target batch-session verify."""
    fallback = dict(fallback_metadata or {})
    raw = context.run_config.get(TARGET_LINEAR_BATCH_SESSION_MAX_GROUP_SIZE_KEY)
    if raw is None:
        raw = context.method_config.get(TARGET_LINEAR_BATCH_SESSION_MAX_GROUP_SIZE_KEY)
    if raw is None:
        raw = fallback.get(LINEAR_BATCH_SESSION_MAX_GROUP_SIZE_KEY)
    if raw is None:
        raw = fallback.get(TARGET_LINEAR_BATCH_SESSION_MAX_GROUP_SIZE_KEY)
    return raw


def linear_target_session_request_metadata(
    context: RuntimeContext,
    fallback_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build proposal/request metadata for low-cost target session linear verify."""
    metadata: dict[str, Any] = {}
    run_id = target_session_run_id(context, fallback_metadata)
    if run_id is not None:
        metadata[TARGET_SESSION_RUN_ID_KEY] = str(run_id)
    verify_backend = target_linear_verify_backend(context, fallback_metadata)
    if verify_backend:
        metadata[LINEAR_VERIFY_BACKEND_KEY] = str(verify_backend)
    max_group_size = target_linear_batch_session_max_group_size(context, fallback_metadata)
    if max_group_size is not None:
        metadata[LINEAR_BATCH_SESSION_MAX_GROUP_SIZE_KEY] = int(max_group_size)
    return metadata
