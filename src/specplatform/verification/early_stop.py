from __future__ import annotations

"""Reusable verifier early-stop / lazy-reject metadata helpers."""

from typing import Any


LINEAR_VERIFY_STOP_AFTER_FIRST_MISMATCH_KEY = "linear_verify_stop_after_first_mismatch"
LINEAR_EARLY_MISMATCH_RETURN_KEY = "linear_early_mismatch_return"
LINEAR_EARLY_MISMATCH_AT_KEY = "linear_early_mismatch_at"


def linear_verify_stop_after_first_mismatch_enabled(metadata_or_config: dict[str, Any]) -> bool:
    """Return whether linear verify may stop after the first draft mismatch."""
    return _boolish(metadata_or_config.get(LINEAR_VERIFY_STOP_AFTER_FIRST_MISMATCH_KEY))


def linear_early_stop_request_metadata(config: dict[str, Any]) -> dict[str, bool]:
    """Build verifier request metadata for reusable linear lazy-reject behavior."""
    if not linear_verify_stop_after_first_mismatch_enabled(config):
        return {}
    return {LINEAR_VERIFY_STOP_AFTER_FIRST_MISMATCH_KEY: True}


def linear_early_mismatch_metadata(mismatch_at: int | None) -> dict[str, Any]:
    """Build standardized target metadata for early mismatch returns."""
    return {
        LINEAR_EARLY_MISMATCH_RETURN_KEY: mismatch_at is not None,
        LINEAR_EARLY_MISMATCH_AT_KEY: mismatch_at,
    }


def _boolish(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    if isinstance(value, (int, float)):
        return bool(value)
    return str(value).strip().lower() in {"1", "true", "yes", "on", "enabled"}
