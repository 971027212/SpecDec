# Platform Capabilities

This repo should treat the cross-device speedups from the classic-spec work as
shared platform capabilities, not as code that belongs only to `classic_spec`.
The algorithm-specific parts stay inside method components; transport,
session, batching, compact payloads, and metrics should be reused by new
methods.

## Reusable System Capabilities

| capability | current module | reusable methods | purpose |
|---|---|---|---|
| Standard verifier request builders | `verification/request_builder.py` | classic_spec, SLED, DIP-SD, SpecEdge, future methods | Build linear/tree/batch requests from `CandidateProposal` without hand-written HTTP payloads. |
| Draft distribution producer | `draft/distribution.py` | classic_spec, future sampling speculative methods | Emit token candidates plus sparse/full draft distribution metadata. |
| Binary sparse-q transport | `verification/binary_q.py`, `verification/transport.py` | classic_spec, future sampling speculative methods | Send draft `q` support as typed int32/float32 blobs instead of full-vocab JSON. |
| Typed-array low-copy payloads | `verification/binary_payload.py` | all cross-device speculative methods | Reuse one binary envelope for large numeric arrays instead of method-local JSON lists. |
| Tensor-native sampling verify | `verification/sampling.py`, A100 graph backend | classic_spec, future methods that need target sampling distributions | Compute target `p`, `min(1, p/q)`, correction, and bonus without Python full-vocab list traffic. |
| Target session/KV verify path | `verification/session.py`, model backends | classic_spec, SLED, DIP-SD, SpecEdge | Keep target verification on low-cost session/KV paths. |
| Batch verify | `verification/batching.py`, `verification/http_client.py` | classic_spec, SLED, DIP-SD, SpecEdge | Amortize HTTP and target forward overhead across requests. |
| Lazy reject / early stop | `verification/early_stop.py` | classic_spec, linear speculative methods | Stop verifying invalid suffixes after first mismatch/reject when the method can use that fact. |
| Compact metadata and timing | `verification/payload.py`, `metrics/speculation.py` | all methods | Avoid large nested metadata/timing payloads and collect target calls, batch size, acceptance, correction, bonus, and timing consistently. |
| Target-only sampling baseline | `verification/baseline.py` | sampling methods | Compare sampling methods against target sampling, not greedy target-only. |

`src/specplatform/methods/registry.py` records these as
`platform_capabilities` on method recipes. New methods should declare the
capabilities they reuse instead of adding more runner-level special cases.

## Classic-Spec Algorithm Boundary

These parts are the official classic speculative decoding algorithm and should
not be copied into SLED, DIP-SD, or SpecEdge unless that method is explicitly
changed into a distribution-preserving sampling verifier:

- draft samples candidates from `q`;
- target computes `p`;
- acceptance probability is `min(1, p / q)`;
- rejection samples from residual correction `max(0, p - q)`;
- all accepted can produce one bonus token from the target distribution.

Those rules live in the classic sampling strategy/verifier path. They are
algorithm semantics, not generic platform optimization.

## New Method Checklist

A new method should define only the method-specific pieces:

1. Draft generation: how candidates are produced.
2. Verify rule: greedy prefix, sampling verifier, tree verifier, or a new rule.
3. Accept/commit policy: how `VerificationResult` becomes session updates.
4. Scheduler/runtime: single request, multi-request batch, worker assignment, or dynamic speculation length.

The method should reuse platform components for:

- request building;
- transport encoding;
- A100 verifier/session path;
- batch dispatch;
- compact payloads;
- timing and metrics.

The key engineering conclusion is that the classic-spec speedup recovery was
mostly a cross-device platform path improvement. Future methods should not need
to redo the path from slow full-vocab JSON and high-overhead target calls to
binary payloads, session verify, and batched verifier execution.
