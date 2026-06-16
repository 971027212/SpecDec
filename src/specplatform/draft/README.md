# draft

Draft modules expose draft runner adapters for the minimal speculative decoding
runtime.

Current minimal implementation:
- `GreedyDraftRunner.generate_tokens(prefix_ids, max_tokens)` repeatedly calls a
  `CausalLMRunner` and returns raw `DraftGeneration` tokens.
- `distribution.py` standardizes draft q metadata for sampling-style methods:
  dense full-vocab, sparse nonzero, and the auto sparse-size heuristic.

Allowed:
- generate draft tokens from the current prefix and a draft budget.
- keep draft-model execution details behind a runner interface.
- produce verifier-facing draft distribution metadata when an algorithm needs q.

Forbidden:
- method acceptance logic.
- verifier calls.
- batch scheduling decisions.
