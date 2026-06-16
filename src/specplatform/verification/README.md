# verification

Verification exposes method-facing verifier APIs for the Phase 1 unified runtime.

Current implementation:
- `schema.py` defines verifier request/response contracts such as `LinearVerifyRequest`.
- `request_builder.py` converts `CandidateProposal` objects into linear/tree
  verifier requests and batch requests.
- `batching.py` owns reusable empty/single/batch/chunk dispatch rules for
  verifier backends.
- `baseline.py` owns target-only baseline aliases and sampling-baseline policy
  helpers for fair method comparisons.
- `early_stop.py` owns reusable linear lazy-reject / early-mismatch metadata
  helpers.
- `session.py` owns reusable target-session/KV verify metadata helpers such as
  session run id, linear backend mode, and batch-session group size.
- `linear.py` implements local greedy prefix verification.
- `sampling.py` implements official classic speculative sampling verification:
  `min(1, p/q)`, residual correction, and optional bonus token.
- `binary_payload.py` owns the reusable binary envelope and typed-array blob
  helpers for low-copy cross-device payloads.
- `binary_q.py` encodes sparse draft distributions into a compact binary envelope.
- `transport.py` owns the reusable verifier wire-format choice:
  binary sparse-q when q metadata is available, otherwise plain JSON.
- `payload.py` owns reusable verifier metadata and response payload compaction
  helpers for cross-device methods.
- `result_adapter.py` maps verifier schema responses back to core
  `VerificationResult` objects.
- `http_client.py` lets the 3090 runtime call the A100 verifier service and uses
  `VerifyRequestTransport` for linear and batch verify requests.

Allowed:
- verify one `CandidateProposal`.
- verify a batch of proposals.
- return `VerificationResult` facts for acceptance policies.

Forbidden:
- method acceptance decisions.
- request/session execution loops.
- metrics attribution policy.

Reusable boundary for new methods:
- Build standard verifier requests instead of hand-writing HTTP payloads.
- Put draft distribution metadata on the request when the method needs sampling verify.
- Reuse request builders for proposal prefix/eos/decoding/batch-id rules.
- Reuse batch dispatch helpers for single fallback, max-batch chunking, and
  client-side chunk timing annotations.
- Reuse target-only baseline helpers so sampling methods compare against
  target sampling, not greedy target-only.
- Reuse early-stop helpers for linear verifier lazy-reject request and response
  metadata.
- Reuse target-session helpers for low-cost KV/session verify metadata instead
  of hand-writing backend-specific request fields in each method.
- Reuse `VerifyRequestTransport` / `HttpLinearVerifierClient` so sparse-q binary
  transport, batch verify, and timing metadata stay shared platform behavior.
- Reuse binary payload helpers for large numeric arrays instead of method-local
  JSON lists.
- Reuse payload compaction helpers instead of storing large timing trees or q
  arrays in nested request/result metadata.
- Reuse result adapters so backend implementations return the same core result
  fields while choosing compact or full local payloads explicitly.
