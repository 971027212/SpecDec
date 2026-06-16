from __future__ import annotations

"""Reusable verifier request transport encoders.

Algorithms produce verification requests.  This module owns the platform-level
wire-format decision: plain JSON or the optimized binary sparse-q envelope.
"""

import json
from dataclasses import dataclass

from specplatform.verification.binary_q import (
    BINARY_Q_CONTENT_TYPE,
    encode_batch_request_binary_q,
    encode_linear_request_binary_q,
)
from specplatform.verification.schema import BatchVerifyRequest, LinearVerifyRequest


JSON_CONTENT_TYPE = "application/json"


@dataclass(frozen=True)
class EncodedVerifyRequest:
    """HTTP-ready verifier request body plus transport metadata."""

    body: bytes
    content_type: str
    binary_q_transport: bool


@dataclass(frozen=True)
class VerifyRequestTransport:
    """Encode linear and batch verifier requests for cross-device transport."""

    allow_binary_q: bool = True

    def encode_linear(self, request: LinearVerifyRequest) -> EncodedVerifyRequest:
        binary_body = encode_linear_request_binary_q(request) if self.allow_binary_q else None
        if binary_body is not None:
            return EncodedVerifyRequest(
                body=binary_body,
                content_type=BINARY_Q_CONTENT_TYPE,
                binary_q_transport=True,
            )
        return EncodedVerifyRequest(
            body=json.dumps(request.to_dict()).encode("utf-8"),
            content_type=JSON_CONTENT_TYPE,
            binary_q_transport=False,
        )

    def encode_batch(self, request: BatchVerifyRequest) -> EncodedVerifyRequest:
        binary_body = encode_batch_request_binary_q(request) if self.allow_binary_q else None
        if binary_body is not None:
            return EncodedVerifyRequest(
                body=binary_body,
                content_type=BINARY_Q_CONTENT_TYPE,
                binary_q_transport=True,
            )
        return EncodedVerifyRequest(
            body=json.dumps(request.to_dict()).encode("utf-8"),
            content_type=JSON_CONTENT_TYPE,
            binary_q_transport=False,
        )
