from __future__ import annotations

"""Binary sparse-q transport helpers for speculative sampling.

The algorithm still receives the same q distribution support.  These helpers
only replace JSON arrays of indices/values with raw int32/float32 blobs inside
a small binary HTTP envelope.  The envelope and typed-array helpers live in
``binary_payload.py`` so future cross-device payloads can reuse them.
"""

from array import array
from typing import Any

from specplatform.verification.binary_payload import (
    array_from_blob,
    array_values_to_blob,
    pack_binary_envelope,
    unpack_binary_envelope,
)
from specplatform.verification.schema import BatchVerifyRequest, LinearVerifyRequest


BINARY_Q_CONTENT_TYPE = "application/vnd.specplatform.verify-binary-q"
_MAGIC = b"SPQBIN1\0"
_BLOB_METADATA_KEY = "__binary_q_blobs__"


def encode_linear_request_binary_q(request: LinearVerifyRequest) -> bytes | None:
    payload, blobs = _encode_linear_payload_binary_q(request.to_dict())
    if not blobs:
        payload, blobs = _encode_payload_binary_q(payload)
    if not blobs:
        return None
    return _pack_envelope(payload, blobs)


def decode_linear_request_binary_q(body: bytes) -> LinearVerifyRequest:
    payload = _unpack_envelope(body)
    return LinearVerifyRequest.from_dict(payload)


def encode_batch_request_binary_q(request: BatchVerifyRequest) -> bytes | None:
    payload, blobs = _encode_batch_payload_binary_q(request.to_dict())
    if not blobs:
        payload, blobs = _encode_payload_binary_q(payload)
    if not blobs:
        return None
    return _pack_envelope(payload, blobs)


def decode_batch_request_binary_q(body: bytes) -> BatchVerifyRequest:
    payload = _unpack_envelope(body)
    return BatchVerifyRequest.from_dict(payload)


def decode_sparse_binary_distribution_flat(metadata: dict[str, Any]) -> tuple[list[int], array, array] | None:
    if str(metadata.get("draft_distribution_format") or "") != "sparse_binary_v1":
        return None
    binary = dict(metadata.get("draft_distribution_binary") or {})
    lengths = [int(value) for value in list(binary.get("step_lengths") or [])]
    index_blob = binary.get("indices")
    value_blob = binary.get("values")
    if not isinstance(index_blob, (bytes, bytearray, memoryview)) or not isinstance(
        value_blob,
        (bytes, bytearray, memoryview),
    ):
        raise ValueError("sparse binary draft distribution requires raw index/value blobs.")
    if str(binary.get("indices_dtype") or "int32") != "int32":
        raise ValueError("sparse binary draft distribution only supports int32 indices.")
    if str(binary.get("values_dtype") or "float32") != "float32":
        raise ValueError("sparse binary draft distribution only supports float32 values.")
    nonzero_count = sum(lengths)
    indices_array = array_from_blob(index_blob, typecode="i")
    values_array = array_from_blob(value_blob, typecode="f")
    if len(indices_array) != nonzero_count or len(values_array) != nonzero_count:
        raise ValueError("sparse binary draft distribution blob length does not match step lengths.")
    return lengths, indices_array, values_array


def decode_sparse_binary_distribution_metadata(metadata: dict[str, Any]) -> tuple[list[list[int]], list[list[float]]] | None:
    decoded = decode_sparse_binary_distribution_flat(metadata)
    if decoded is None:
        return None
    lengths, indices_array, values_array = decoded
    indices: list[list[int]] = []
    values: list[list[float]] = []
    cursor = 0
    for length in lengths:
        stop = cursor + int(length)
        indices.append([int(value) for value in indices_array[cursor:stop]])
        values.append([float(value) for value in values_array[cursor:stop]])
        cursor = stop
    return indices, values


def decode_sparse_flat_distribution_metadata(metadata: dict[str, Any]) -> tuple[list[list[int]], list[list[float]]] | None:
    if str(metadata.get("draft_distribution_format") or "") != "sparse_flat_v1":
        return None
    lengths = [int(value) for value in list(metadata.get("draft_distribution_step_lengths") or [])]
    flat_indices = [int(value) for value in list(metadata.get("draft_distribution_flat_indices") or [])]
    flat_values = [float(value) for value in list(metadata.get("draft_distribution_flat_values") or [])]
    if any(length < 0 for length in lengths):
        raise ValueError("sparse flat draft distribution step length cannot be negative.")
    if sum(lengths) != len(flat_indices) or len(flat_indices) != len(flat_values):
        raise ValueError("sparse flat draft distribution length metadata mismatch.")
    indices: list[list[int]] = []
    values: list[list[float]] = []
    cursor = 0
    for length in lengths:
        stop = cursor + int(length)
        indices.append([int(value) for value in flat_indices[cursor:stop]])
        values.append([float(value) for value in flat_values[cursor:stop]])
        cursor = stop
    return indices, values


def _encode_payload_binary_q(payload: dict[str, Any]) -> tuple[dict[str, Any], list[bytes]]:
    blobs: list[Any] = []

    def visit(value: Any) -> Any:
        if isinstance(value, dict):
            if _is_sparse_q_nested_metadata(value):
                return _encode_sparse_q_metadata(value, blobs)
            if _is_sparse_q_flat_metadata(value):
                return _encode_sparse_q_flat_metadata(value, blobs)
            return {key: visit(item) for key, item in value.items()}
        if isinstance(value, list):
            return [visit(item) for item in value]
        return value

    return visit(payload), blobs


def _encode_linear_payload_binary_q(payload: dict[str, Any]) -> tuple[dict[str, Any], list[bytes]]:
    blobs: list[bytes] = []
    metadata = payload.get("metadata")
    encoded_metadata = _encode_top_level_q_metadata(metadata, blobs) if isinstance(metadata, dict) else None
    if encoded_metadata is None:
        return payload, blobs
    payload = dict(payload)
    payload["metadata"] = encoded_metadata
    return payload, blobs


def _encode_batch_payload_binary_q(payload: dict[str, Any]) -> tuple[dict[str, Any], list[bytes]]:
    blobs: list[bytes] = []
    items = list(payload.get("items") or [])
    encoded_items: list[dict[str, Any]] | None = None
    for index, item in enumerate(items):
        item_payload = item
        request_payload = item.get("request") if isinstance(item, dict) else None
        if isinstance(request_payload, dict):
            metadata = request_payload.get("metadata")
            encoded_metadata = _encode_top_level_q_metadata(metadata, blobs) if isinstance(metadata, dict) else None
            if encoded_metadata is not None:
                if encoded_items is None:
                    encoded_items = list(items[:index])
                item_payload = dict(item)
                request_payload = dict(request_payload)
                request_payload["metadata"] = encoded_metadata
                item_payload["request"] = request_payload
        if encoded_items is not None:
            encoded_items.append(item_payload)
    if encoded_items is None:
        return payload, []
    payload = dict(payload)
    payload["items"] = encoded_items
    return payload, blobs


def _encode_top_level_q_metadata(metadata: dict[str, Any], blobs: list[bytes]) -> dict[str, Any] | None:
    if _is_sparse_q_nested_metadata(metadata):
        return _encode_sparse_q_metadata(metadata, blobs)
    if _is_sparse_q_flat_metadata(metadata):
        return _encode_sparse_q_flat_metadata(metadata, blobs)
    return None


def _is_sparse_q_nested_metadata(metadata: dict[str, Any]) -> bool:
    return (
        str(metadata.get("draft_distribution_format") or "") == "sparse_nonzero"
        and metadata.get("draft_token_distribution_indices") is not None
        and metadata.get("draft_token_distribution_values") is not None
    )


def _is_sparse_q_flat_metadata(metadata: dict[str, Any]) -> bool:
    return (
        str(metadata.get("draft_distribution_format") or "") == "sparse_flat_v1"
        and metadata.get("draft_distribution_step_lengths") is not None
        and metadata.get("draft_distribution_flat_indices") is not None
        and metadata.get("draft_distribution_flat_values") is not None
    )


def _encode_sparse_q_metadata(metadata: dict[str, Any], blobs: list[bytes]) -> dict[str, Any]:
    indices_by_step = [
        [int(index) for index in list(step_indices)]
        for step_indices in list(metadata.get("draft_token_distribution_indices") or [])
    ]
    values_by_step = [
        [float(value) for value in list(step_values)]
        for step_values in list(metadata.get("draft_token_distribution_values") or [])
    ]
    if len(indices_by_step) != len(values_by_step):
        raise ValueError("sparse draft distribution indices/values step count mismatch.")
    lengths = [len(step_indices) for step_indices in indices_by_step]
    if any(len(step_values) != length for step_values, length in zip(values_by_step, lengths)):
        raise ValueError("sparse draft distribution indices/values length mismatch.")
    flat_indices = [index for step_indices in indices_by_step for index in step_indices]
    flat_values = [value for step_values in values_by_step for value in step_values]
    index_blob = array_values_to_blob(flat_indices, typecode="i", converter=int)
    value_blob = array_values_to_blob(flat_values, typecode="f", converter=float)
    index_blob_id = len(blobs)
    blobs.append(index_blob)
    value_blob_id = len(blobs)
    blobs.append(value_blob)
    encoded = {
        key: value
        for key, value in metadata.items()
        if key not in {"draft_token_distribution_indices", "draft_token_distribution_values"}
    }
    encoded.update(
        {
            "draft_distribution_format": "sparse_binary_v1",
            "draft_distribution_original_format": "sparse_nonzero",
            "draft_distribution_binary": {
                "encoding": "raw",
                "indices_blob": index_blob_id,
                "values_blob": value_blob_id,
                "indices_dtype": "int32",
                "values_dtype": "float32",
                "step_lengths": lengths,
                "step_count": len(lengths),
                "nonzero_count": len(flat_indices),
                "indices_byte_length": len(index_blob),
                "values_byte_length": len(value_blob),
            },
            "draft_distribution_binary_transport": True,
        }
    )
    return encoded


def _encode_sparse_q_flat_metadata(metadata: dict[str, Any], blobs: list[bytes]) -> dict[str, Any]:
    lengths = [int(length) for length in list(metadata.get("draft_distribution_step_lengths") or [])]
    flat_indices = metadata.get("draft_distribution_flat_indices") or []
    flat_values = metadata.get("draft_distribution_flat_values") or []
    if any(length < 0 for length in lengths):
        raise ValueError("sparse flat draft distribution step length cannot be negative.")
    if sum(lengths) != len(flat_indices) or len(flat_indices) != len(flat_values):
        raise ValueError("sparse flat draft distribution length metadata mismatch.")
    index_blob = _array_blob(flat_indices, typecode="i", converter=int)
    value_blob = _array_blob(flat_values, typecode="f", converter=float)
    index_blob_id = len(blobs)
    blobs.append(index_blob)
    value_blob_id = len(blobs)
    blobs.append(value_blob)
    encoded = {
        key: value
        for key, value in metadata.items()
        if key
        not in {
            "draft_distribution_step_lengths",
            "draft_distribution_flat_indices",
            "draft_distribution_flat_values",
        }
    }
    encoded.update(
        {
            "draft_distribution_format": "sparse_binary_v1",
            "draft_distribution_original_format": "sparse_flat_v1",
            "draft_distribution_binary": {
                "encoding": "raw",
                "indices_blob": index_blob_id,
                "values_blob": value_blob_id,
                "indices_dtype": "int32",
                "values_dtype": "float32",
                "step_lengths": lengths,
                "step_count": len(lengths),
                "nonzero_count": len(flat_indices),
                "indices_byte_length": len(index_blob),
                "values_byte_length": len(value_blob),
            },
            "draft_distribution_binary_transport": True,
        }
    )
    return encoded


def _array_blob(values: Any, *, typecode: str, converter: Any) -> bytes:
    return array_values_to_blob(values, typecode=typecode, converter=converter)


def _pack_envelope(payload: dict[str, Any], blobs: list[bytes]) -> bytes:
    return pack_binary_envelope(payload, blobs, magic=_MAGIC, blob_metadata_key=_BLOB_METADATA_KEY)


def _unpack_envelope(body: bytes) -> dict[str, Any]:
    payload, blobs = unpack_binary_envelope(body, magic=_MAGIC, blob_metadata_key=_BLOB_METADATA_KEY)
    return _attach_blobs(payload, blobs)


def _attach_blobs(value: Any, blobs: list[Any]) -> Any:
    if isinstance(value, dict):
        binary = value.get("draft_distribution_binary")
        if isinstance(binary, dict) and binary.get("encoding") == "raw":
            index_blob_id = int(binary["indices_blob"])
            value_blob_id = int(binary["values_blob"])
            binary = dict(binary)
            binary["indices"] = blobs[index_blob_id]
            binary["values"] = blobs[value_blob_id]
            value = dict(value)
            value["draft_distribution_binary"] = binary
            return {key: _attach_blobs(item, blobs) for key, item in value.items()}
        return {key: _attach_blobs(item, blobs) for key, item in value.items()}
    if isinstance(value, list):
        return [_attach_blobs(item, blobs) for item in value]
    return value
