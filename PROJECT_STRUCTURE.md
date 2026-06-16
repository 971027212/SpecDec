# Project Structure

This repository is intentionally scoped to the active 3090/A100 speculative
decoding comparison:

```text
target_only
specedge_pipeline
sled_async
dip_sd
```

`classic_spec` is registered as an optional public recipe for classic linear
speculative decoding, but it is not part of the default fast comparison.

## Active Paths

```text
3090 repo: /home/chajiahao/data/specDec
A100 repo: /data/chajiahao/specDec
A100 target URL: http://172.16.11.62:8011
```

## Source Layout

```text
src/specplatform/
  core/          shared request, proposal, result, and target data types
  draft/         draft worker registry and runner adapters
  methods/       component registry plus SpecEdge, SLED, DIP-SD, classic linear strategies
  metrics/       artifacts, summaries, plots, and timing chart writers
  model/         CausalLM runner interface plus Qwen3 graph backend
  runtime/       stop/wait, async, and distributed batch pipeline engines
  schedulers/    request, assignment, batch, and SLED queue schedulers
  timing/        spans, recorder, event conversion, and attribution
  verification/  HTTP/local linear, tree, sampling, and target-only verification
```

The default comparison uses:

```text
target_only,specedge_pipeline,sled_async,dip_sd
```

The public method registry also accepts `classic_spec` for explicit runs.

Internal `linear` and `tree` components are kept because SLED, DIP-SD, and
SpecEdge need them for proposal generation and target verification.

`PLATFORM_CAPABILITIES.md` records which cross-device optimizations are shared
platform capabilities and which parts remain method-specific algorithm logic.

## Scripts

```text
scripts/a100_target_service.py          A100 target generation/verification service
scripts/3090_specedge_smoke.py          3090-side active method runner
scripts/run_experiment_matrix.py        matrix expansion and matrix reports
scripts/run_method_tuning.py            method-specific tuning helper
scripts/build_dipsd_paper_plan_table.py DIP-SD offline plan table helper
scripts/probe_target_backend_modes.py   target backend diagnostic probe
scripts/render_timing_charts.py         offline timing chart renderer
```

Removed scripts are historical implementation or simulation entry points. Git
history is the archive for those.

## Configs

Active configs:

```text
configs/four_method_compare_1xa100.yaml
configs/generated/four_method_latest_locked.yaml
```

Local-only diagnostic config:

```text
configs/local_3090_tiny_target.yaml
```

Old smoke, old three-method, strict-only, replay, and failed-variant configs
are removed from the active tree. Keep performance runs on:

```yaml
target:
  tree_verify_mode: batch
  linear_verify_backend: session_block
  target_only_baseline: greedy_next_token_loop

dip_sd:
  solver: offline_table
  no_online_solver: true
```

## Local Reports

Reports are local artifacts and are ignored by Git. Current primary local
report:

```text
reports/three_methods_fast_only_recovered_20260612.md
reports/three_methods_fast_only_pdf_style_20260612/实验汇报.md
```

Diagnostic or historical reports:

```text
reports/a100_reconnect_optimization_20260612.md
reports/paper_aligned_no_classic_diagnosis_20260612.md
reports/specedge_dipsd_recovery_20260611.md
reports/target_only_plain_fullprefill_compare_20260612.md
reports/three_methods_full_no_classic_20260612.md
reports/three_methods_kv_correct_diagnosis_20260612.md
```

Keep local Markdown reports and any PNGs referenced by retained local Markdown
reports. Do not stage `reports/` unless the publication policy changes.

## Local Artifacts

Ignored by Git:

```text
experiments/
reports/
transfer/
runs/
outputs/
```

Current local artifact references:

```text
experiments/four_method_matrix/three_methods_fast_only_recovered_20260612
transfer/three_methods_fast_only_recovered_20260612_results.zip
```

The local `experiments/` tree also contains diagnostic runs. They can be
removed after their findings are copied into `HANDOFF_3090.md` or `reports/`.
Do not delete raw runs while a result still needs rerendering or audit.

## Tests

Focused smoke/regression set:

```text
tests.test_sled_async_queue
tests.test_specedge_smoke_runner
tests.test_dip_sd_solver
tests.test_a100_target_service
tests.test_experiment_matrix_runner
```

Broader local coverage:

```text
tests.test_model_interface
tests.test_specedge_tree_core
tests.test_dip_sd_calibration
tests.test_distributed_pipeline_runtime
tests.test_method_tuning_runner
tests.test_greedy_draft_runner
tests.test_timing_charts
tests.test_metrics_schema
tests.test_timing_phase1
tests.test_worker_registry_scheduler
```

Early cleanup/minimal-loop tests are removed because the active system is now a
focused 3090/A100 speculative decoding platform rather than the original
minimal skeleton.
