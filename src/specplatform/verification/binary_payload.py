from __future__ import annotations

"""Reusable binary envelope and typed-array helpers for verifier payloads.

Cross-device methods should not each invent their own JSON/list escape hatch
when a payload contains large numeric arrays. This module owns the generic
binary envelope; method-specific codecs decide which fields become blobs.
"""

import json
import struct
from array import array
from typing import Any, Callable


DEFAULT_BINARY_ENVELOPE_MAGIC = b"SPBLOB1\0"
DEFAULT_BLOB_METADATA_KEY = "__binary_payload_blobs__"
_HEADER = struct.Struct("<8sQI")


def array_values_to_blob(
    values: Any,
    *,
    typecode: str,
    converter: Callable[[Any], Any] | None = None,
) -> bytes:
    """Encode an iterable or same-type ``array`` as raw array bytes."""

    if isinstance(values, array) and values.typecode == typecode:
        return values.tobytes()
    try:
        return array(typecode, values).tobytes()
    except (TypeError, ValueError):
        if converter is None:
            raise
        return array(typecode, [converter(value) for value in values]).tobytes()


def array_from_blob(blob: bytes | bytearray | memoryview, *, typecode: str) -> array:
    """Decode raw bytes into a Python ``array`` without JSON numeric lists."""

    output = array(typecode)
    output.frombytes(blob)
    return output


def pack_binary_envelope(
    payload: dict[str, Any],
    blobs: list[bytes],
    *,
    magic: bytes = DEFAULT_BINARY_ENVELOPE_MAGIC,
    blob_metadata_key: str = DEFAULT_BLOB_METADATA_KEY,
) -> bytes:
    """Pack JSON metadata plus raw blobs into a single HTTP-ready body."""

    if len(magic) != 8:
        raise ValueError("binary envelope magic must be exactly 8 bytes.")
    blob_metadata: list[dict[str, int]] = []
    blob_offset = 0
    for blob in blobs:
        blob_metadata.append({"offset": blob_offset, "byte_length": len(blob)})
        blob_offset += len(blob)
    payload = dict(payload)
    payload[blob_metadata_key] = blob_metadata
    json_bytes = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    envelope = bytearray(_HEADER.size + len(json_bytes) + blob_offset)
    cursor = 0
    header = _HEADER.pack(magic, len(json_bytes), len(blobs))
    envelope[cursor : cursor + len(header)] = header
    cursor += len(header)
    envelope[cursor : cursor + len(json_bytes)] = json_bytes
    cursor += len(json_bytes)
    for blob in blobs:
        byte_length = len(blob)
        envelope[cursor : cursor + byte_length] = blob
        cursor += byte_length
    return bytes(envelope)


def unpack_binary_envelope(
    body: bytes,
    *,
    magic: bytes = DEFAULT_BINARY_ENVELOPE_MAGIC,
    blob_metadata_key: str = DEFAULT_BLOB_METADATA_KEY,
) -> tuple[dict[str, Any], list[memoryview]]:
    """Unpack a binary envelope into JSON payload and blob memoryviews."""

    if len(body) < _HEADER.size:
        raise ValueError("binary envelope body is too short.")
    actual_magic, json_length, blob_count = _HEADER.unpack(body[: _HEADER.size])
    if actual_magic != magic:
        raise ValueError("binary envelope body has invalid magic.")
    json_start = _HEADER.size
    json_end = json_start + int(json_length)
    payload = json.loads(body[json_start:json_end].decode("utf-8"))
    body_view = memoryview(body)
    blobs_region = body_view[json_end:]
    blob_metadata = list(payload.pop(blob_metadata_key, []) or [])
    if len(blob_metadata) != int(blob_count):
        raise ValueError("binary envelope blob metadata count mismatch.")
    blobs: list[memoryview] = []
    for item in blob_metadata:
        offset = int(item["offset"])
        byte_length = int(item["byte_length"])
        blobs.append(blobs_region[offset : offset + byte_length])
    return payload, blobs
