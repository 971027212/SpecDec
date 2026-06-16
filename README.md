# SpecPlatform Speculative Decoding

This repository is the active 3090/A100 experiment platform for the
target-only baseline plus three optimized speculative-decoding methods:

```text
target_only
specedge_pipeline
sled_async
dip_sd
```

The public method registry also includes `classic_spec`, a clean classic
linear speculative-decoding recipe. It is not part of the default fast
comparison unless explicitly requested with `--methods`.

`linear` and `tree` remain in `src/specplatform` as internal proposal and
verification infrastructure. They are not public experiment methods.

## Active State

Current handoff:

```text
HANDOFF_3090.md
```

Primary fast-only result artifacts on this machine:

```text
experiment: experiments/four_method_matrix/three_methods_fast_only_recovered_20260612
result zip: transfer/three_methods_fast_only_recovered_20260612_results.zip
report: reports/three_methods_fast_only_recovered_20260612.md
visual report: reports/three_methods_fast_only_pdf_style_20260612/实验汇报.md
```

`experiments/`, `transfer/`, and `reports/` are local artifacts ignored by
Git. Keep the paths above in sync with `HANDOFF_3090.md` when publishing a new
main result.

Active configs:

```text
configs/four_method_compare_1xa100.yaml
configs/generated/four_method_latest_locked.yaml
```

Latest aggregate speedups:

| method | mean speedup | mean total ms | winner cells | strict pass |
|---|---:|---:|---:|---:|
| SpecEdge | 1.206x | 2465.9 | 0 | 16/16 |
| SLED | 1.697x | 1974.9 | 8 | 16/16 |
| DIP-SD | 1.565x | 1965.1 | 8 | 15/16 |
| target-only | baseline | 3377.7 | 0 | baseline |

The current performance policy keeps strict token-match diagnostics separate
from fast-only performance reporting. Candidates must go through target
verification; the known DIP-SD strict mismatch is tracked in the reports.

## Repository Shape

```text
configs/
  four_method_compare_1xa100.yaml
  generated/four_method_latest_locked.yaml
scripts/
  a100_target_service.py
  3090_specedge_smoke.py
  run_experiment_matrix.py
  run_method_tuning.py
  build_dipsd_paper_plan_table.py
  probe_target_backend_modes.py
  render_timing_charts.py
src/specplatform/
  core/ draft/ methods/ metrics/ model/ runtime/ schedulers/ timing/ verification/
tests/
  runner, matrix, backend, timing, SpecEdge, SLED, DIP-SD, and A100 service tests
```

Method recipes are registered in `src/specplatform/methods/registry.py` so
draft, verification, scheduling, acceptance, and runtime components can be
composed without adding more runner-level method lists.

Reusable cross-device system optimizations are documented in
`PLATFORM_CAPABILITIES.md`. New methods should reuse those platform
capabilities before adding method-local transport, target-session, batching, or
payload code.

Large experiment outputs, transfer bundles, Python caches, local models, and
local environment files are ignored by Git. Reports are also kept local by
default. See `PROJECT_STRUCTURE.md` for the cleanup policy.

## A100 Target Service

Health check from the 3090 host:

```bash
curl -fsS http://172.16.11.62:8011/health
```

Start or restart on the A100 server:

```bash
cd /data/chajiahao/specDec

PYTHONPATH=src \
PYTORCH_ALLOC_CONF=expandable_segments:True \
SPECPLATFORM_QWEN3_GRAPH_MAX_LEN=2048 \
SPECPLATFORM_QWEN3_GRAPH_MAX_TOKENS=20 \
SPECPLATFORM_QWEN3_GRAPH_MAX_BATCH_SIZE=8 \
SPECPLATFORM_QWEN3_GRAPH_BATCH_CUDA_GRAPH=0 \
SPECPLATFORM_QWEN3_GRAPH_SDPA_MATH=1 \
SPECPLATFORM_QWEN3_GRAPH_LINEAR_SESSION_VERIFY=1 \
SPECPLATFORM_QWEN3_GRAPH_LINEAR_BATCH_SESSION_VERIFY=1 \
SPECPLATFORM_QWEN3_GRAPH_LINEAR_BATCH_SESSION_MAX_GROUP_SIZE=8 \
SPECPLATFORM_QWEN3_GRAPH_LINEAR_SINGLE_REQUEST_BATCH_PATH=0 \
SPECPLATFORM_QWEN3_GRAPH_TREE_VERIFY_MODE=batch \
/data/chajiahao/miniconda3/envs/specedge/bin/python scripts/a100_target_service.py \
  --model-path /data/chajiahao/hf_models/Qwen3-14B \
  --device cuda:1 \
  --torch-dtype auto \
  --backend qwen3_graph \
  --no-backend-fallback \
  --port 8011
```

Do not kill another user's job. Only restart a `chajiahao` owned
`scripts/a100_target_service.py` process when necessary.

## Run Active Smoke

```bash
PYTHONPATH=src /home/chajiahao/miniconda3/envs/edge-specdec/bin/python \
  scripts/3090_specedge_smoke.py \
  --config configs/four_method_compare_1xa100.yaml
```

Passing old public method names such as `linear`, `tree`, `tree_stop_wait`, or
`sled` intentionally fails with a clear error.

## Run Fast Matrix

```bash
PYTHONPATH=src /home/chajiahao/miniconda3/envs/edge-specdec/bin/python \
  scripts/run_experiment_matrix.py \
  --base-config configs/four_method_compare_1xa100.yaml \
  --output-dir experiments/four_method_matrix/three_methods_fast_only_recovered_20260612 \
  --request-draft-pairs 1-1,2-2,4-4,8-8 \
  --draft-worker-mode explicit \
  --worker-speed-profile model_size \
  --depths 1,2,4,8 \
  --tree-branch-widths locked \
  --tree-max-budgets locked \
  --proactive-depth 3 \
  --max-new-token-counts 16 \
  --network-profiles observe \
  --methods target_only,specedge_pipeline,sled_async,dip_sd \
  --plot-mode matrix \
  --summary-plot-formats png \
  --plot-formats png \
  --continue-on-error
```

Keep DIP-SD on the offline-table fast path for performance matrices:

```yaml
dip_sd:
  solver: offline_table
  no_online_solver: true
  no_online_solver_fallback: offline_heuristic
```

## Render Timing Plots

```bash
PYTHONPATH=src /home/chajiahao/miniconda3/envs/edge-specdec/bin/python \
  scripts/render_timing_charts.py \
  --mode single \
  --input-dir experiments/four_method_matrix/three_methods_fast_only_recovered_20260612/runs/rc8_dw8_d4_mt16_observe/dip_sd \
  --formats png
```

## Test

```bash
PYTHONPATH=src /home/chajiahao/miniconda3/envs/edge-specdec/bin/python -m unittest \
  tests.test_sled_async_queue \
  tests.test_specedge_smoke_runner \
  tests.test_dip_sd_solver \
  tests.test_a100_target_service \
  tests.test_experiment_matrix_runner
```

For a broader local regression pass, add the backend, timing, metrics, and
distributed pipeline tests listed in `PROJECT_STRUCTURE.md`.
