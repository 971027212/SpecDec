# methods

Methods describe algorithm differences and reusable method components only.

Public experiment methods are declared as `MethodRecipe` objects in
`registry.py`. A recipe names the runtime plus the draft, verify, scheduler,
acceptance, proactive, and reconcile components used to assemble the method at
the runner boundary.

Recipes may also list `platform_capabilities`. These are reusable system
features, not new algorithm rules. For example, `classic_spec` uses the same
official sampling acceptance policy while reusing the standard verify request
builder, sparse-q binary transport, tensor-native/session target verification,
batch verify, linear early-stop helpers, compact/typed-array payloads, and the
`target_only_sampling` baseline policy.

Current public recipes:
- `target_only`
- `specedge_pipeline`
- `sled_async`
- `dip_sd`
- `classic_spec`

Allowed:
- `MethodRecipe` / `ComponentRegistry`: declare public methods and reusable component names.
- `CandidateStrategy`: create a `CandidateProposal` from a session, draft runner, and budget.
- `AcceptancePolicy`: turn a `VerificationResult` into an `AcceptResult`.
- `PlanningPolicy`: return planning hints for schedulers.

Forbidden:
- complete request loops.
- direct verifier calls from `AcceptancePolicy`.
- batch verify orchestration inside strategies.
- runner-specific artifact writing.
