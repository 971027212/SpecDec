# Handoff: SpecPlatform 3090/A100

Updated: 2026-06-16 UTC

This is the active handoff for the 3090/A100 speculative decoding experiment
platform. It covers the local 3090 workspace, A100 connection and service
startup, environment configuration, active run commands, and the current
platform/module boundaries.

## Current State

```text
3090 repo: /home/chajiahao/data/specDec
3090 branch: cjh/optimize-specedge-sled-dipsd
3090 latest commit: 21a344d Document active fast-only workflow
A100 repo: /data/chajiahao/specDec
A100 branch observed: main
A100 latest commit observed: 606c0b3 Harden minimal speculative decoding loop
worktree: dirty on both 3090 and A100; do not reset
```

Current A100 reachability check on 2026-06-16:

```text
ssh a100-specdec: reachable, hostname server-A100-PCIe-2C
http://172.16.11.62:8011/health: connection refused
target service: not running at handoff generation time
```

The A100 service must be started before running remote-target experiments.

## Public Method Surface

Default fast comparison:

```text
target_only
specedge_pipeline
sled_async
dip_sd
```

Optional explicit method:

```text
classic_spec
```

Internal components such as `linear` and `tree` are not public experiment
methods. They remain shared proposal and verification infrastructure.

Reusable platform capability boundaries are documented in:

```text
PLATFORM_CAPABILITIES.md
```

Use that file when adding new methods. New methods should reuse request
builders, transport, A100 session verify, batch verify, compact payloads,
typed-array binary payloads, and metrics instead of adding method-local copies.

## 3090 Local Environment

Workspace:

```bash
cd /home/chajiahao/data/specDec
```

Python:

```text
/home/chajiahao/miniconda3/envs/edge-specdec/bin/python
```

Always run repo commands with:

```bash
PYTHONPATH=src /home/chajiahao/miniconda3/envs/edge-specdec/bin/python ...
```

Primary local draft models:

```text
/home/chajiahao/data/hf_models/Qwen3-0.6B
/home/chajiahao/data/hf_models/Qwen3-1.7B
```

Active config uses 8 explicit draft workers on local 3090-side CUDA devices
`cuda:0` through `cuda:7`, alternating Qwen3-0.6B and Qwen3-1.7B.

## A100 Connection

SSH alias from the 3090 host:

```bash
ssh a100-specdec
```

Observed SSH config / remote layout:

```text
Host alias: a100-specdec
User: chajiahao
HostName: 172.16.11.62
IdentityFile: ~/.ssh/specdec_a100_ed25519
Remote hostname: server-A100-PCIe-2C
Remote repo: /data/chajiahao/specDec
Remote Python env: /data/chajiahao/miniconda3/envs/specedge
Target model: /data/chajiahao/hf_models/Qwen3-14B
Target service URL from 3090: http://172.16.11.62:8011
```

Quick remote checks:

```bash
ssh a100-specdec 'hostname'
ssh a100-specdec 'ls -ld /data/chajiahao/specDec /data/chajiahao/miniconda3/envs/specedge /data/chajiahao/hf_models/Qwen3-14B'
ssh a100-specdec 'cd /data/chajiahao/specDec && git status --short | head -n 80'
```

Do not assume the A100 repo is clean. At handoff generation time it has a broad
dirty worktree and is on `main`, while the 3090 repo is on
`cjh/optimize-specedge-sled-dipsd`.

## A100 Code Sync

The 3090 side is the authoritative working copy for this thread. Before
starting the A100 target service after local verifier/model changes, sync the
service and required runtime modules.

Conservative sync command:

```bash
cd /home/chajiahao/data/specDec

rsync -av --relative \
  scripts/a100_target_service.py \
  src/specplatform/core \
  src/specplatform/model \
  src/specplatform/verification \
  a100-specdec:/data/chajiahao/specDec/
```

If you only changed runner-side matrix scripts, A100 sync is usually not
needed. If you changed any of these areas, sync before restarting A100:

```text
scripts/a100_target_service.py
src/specplatform/model/
src/specplatform/verification/
src/specplatform/core/result.py
src/specplatform/core/types.py
```

Use `rsync -avn --relative ...` first if you want a dry run.

## A100 Target Service

Health check from 3090:

```bash
curl -fsS http://172.16.11.62:8011/health
```

Check process on A100:

```bash
ssh a100-specdec 'pgrep -af "scripts/a100_target_service.py" || true'
```

Do not kill another user's job. Only restart a `chajiahao` owned
`scripts/a100_target_service.py` process when necessary.

Foreground start command on A100:

```bash
ssh a100-specdec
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

Detached start command:

```bash
ssh a100-specdec
cd /data/chajiahao/specDec
mkdir -p logs

nohup bash -lc '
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
' > logs/a100_target_service_8011.log 2>&1 &
```

After starting:

```bash
curl -fsS http://172.16.11.62:8011/health
ssh a100-specdec 'tail -n 80 /data/chajiahao/specDec/logs/a100_target_service_8011.log'
```

Expected health properties:

```text
status: ok
model_backend: qwen3_graph
backend_fallback: false
tree_verify_mode: batch
linear session verify: enabled
linear batch session verify: enabled
linear batch session max group size: 8
supports_sampling_linear_verify: true
supports_target_only_sampling: true
supports_sparse_draft_distributions: true
supports_binary_sparse_draft_distributions: true
```

Probe the classic/sampling backend features:

```bash
PYTHONPATH=src /home/chajiahao/miniconda3/envs/edge-specdec/bin/python \
  scripts/probe_target_backend_modes.py \
  --target-url http://172.16.11.62:8011
```

## Active Config

Primary configs:

```text
configs/four_method_compare_1xa100.yaml
configs/generated/four_method_latest_locked.yaml
```

Important target settings:

```yaml
target:
  url: http://172.16.11.62:8011
  require_graph: true
  required_backend: qwen3_graph
  required_replicas: 1
  tree_verify_mode: batch
  linear_verify_backend: session_block
  target_only_baseline: greedy_next_token_loop
  reset_cache_between_methods: false
```

Important draft settings:

```yaml
draft:
  backend: qwen3_graph
  worker_count: 8
  disable_backend_fallback: true
  max_graph_len: 2048
  max_graph_tokens: 20
  auto_graph_batch_size: true
```

Important fast-path method settings:

```yaml
dip_sd:
  linear_verify_backend: session_block
  solver: offline_table
  no_online_solver: true
  no_online_solver_fallback: offline_heuristic
  offline_plan_table_prefer: true
  steady_state_enabled: true

sled:
  strict: true
  batch_size: 8
  max_speculation_tokens: 8
  confidence_threshold: 0.35
  static_queue.enabled: true
  static_queue.max_wait_ms: 15.0
  online_queue.enabled: false

classic_spec:
  max_draft_tokens: 6
  require_sparse_q: true
  draft_distribution_transport: sparse
  linear_verify_backend: session_block
  decoding.mode: sampling
  decoding.top_k: 16
  dynamic_lookahead.enabled: true
```

Do not put DIP-SD online MILP solver in the hot path for performance runs.
Use `offline_table` unless the task is specifically a solver diagnostic.

## Run Smoke

First make sure A100 service is healthy:

```bash
curl -fsS http://172.16.11.62:8011/health
```

Run active default smoke:

```bash
cd /home/chajiahao/data/specDec

PYTHONPATH=src /home/chajiahao/miniconda3/envs/edge-specdec/bin/python \
  scripts/3090_specedge_smoke.py \
  --config configs/four_method_compare_1xa100.yaml
```

Run explicit classic_spec smoke:

```bash
PYTHONPATH=src /home/chajiahao/miniconda3/envs/edge-specdec/bin/python \
  scripts/3090_specedge_smoke.py \
  --config configs/four_method_compare_1xa100.yaml \
  --methods target_only,classic_spec
```

Sampling methods must compare against `target_only_sampling`, not greedy
target-only. The runner now applies this through
`src/specplatform/verification/baseline.py` and method registry capabilities.

## Run Matrix

Default fast matrix command:

```bash
cd /home/chajiahao/data/specDec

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

Small classic_spec worker scaling matrix can be run by changing methods and
request/draft pairs, for example:

```bash
PYTHONPATH=src /home/chajiahao/miniconda3/envs/edge-specdec/bin/python \
  scripts/run_experiment_matrix.py \
  --base-config configs/four_method_compare_1xa100.yaml \
  --output-dir experiments/classic_spec_worker_scaling/latest \
  --request-draft-pairs 8-1,8-2,8-4,8-8 \
  --draft-worker-mode explicit \
  --worker-speed-profile model_size \
  --depths locked \
  --max-new-token-counts 16 \
  --network-profiles observe \
  --methods target_only,classic_spec \
  --plot-mode matrix \
  --summary-plot-formats png \
  --plot-formats png \
  --continue-on-error
```

## Latest Local Results To Preserve

Main fast-only result artifacts:

```text
experiment: experiments/four_method_matrix/three_methods_fast_only_recovered_20260612
result zip: transfer/three_methods_fast_only_recovered_20260612_results.zip
report: reports/three_methods_fast_only_recovered_20260612.md
visual report: reports/three_methods_fast_only_pdf_style_20260612/实验汇报.md
```

Classic-spec optimization/report inputs:

```text
experiments/four_method_matrix/classic_spec_sparse_binary_20260614_041232
experiments/classic_spec_tuning/best_verify_20260616_0001
experiments/classic_spec_tuning/tensor_native_grid_20260616_0001
experiments/classic_spec_single_draft_20260616/qwen06
experiments/classic_spec_single_draft_20260616/qwen17
```

Representative fast-only aggregate:

| method | mean speedup | mean total ms | winner cells | strict pass |
|---|---:|---:|---:|---:|
| SpecEdge | 1.206x | 2465.9 | 0 | 16/16 |
| SLED | 1.697x | 1974.9 | 8 | 16/16 |
| DIP-SD | 1.565x | 1965.1 | 8 | 15/16 |
| target-only | baseline | 3377.7 | 0 | baseline |

Representative classic_spec recovery:

```text
before sparse/binary/session optimization: about 0.164x
8 draft workers, optimized verify path: about 3.685x
single draft GPU: about 2.84x - 2.87x
best tuning candidate observed: about 3.748x
correctness gate: sampling_distribution
```

These are local artifact references. Do not stage `experiments/`, `reports/`,
or `transfer/`.

## Platform Modules

Key reusable modules:

```text
src/specplatform/methods/registry.py          method recipes and platform_capabilities
src/specplatform/draft/distribution.py       draft q/sparse-q metadata helpers
src/specplatform/verification/request_builder.py
src/specplatform/verification/transport.py
src/specplatform/verification/binary_q.py
src/specplatform/verification/binary_payload.py
src/specplatform/verification/session.py
src/specplatform/verification/batching.py
src/specplatform/verification/early_stop.py
src/specplatform/verification/payload.py
src/specplatform/verification/baseline.py
src/specplatform/verification/sampling.py
src/specplatform/metrics/speculation.py
```

Classic-spec algorithm-specific pieces:

```text
draft samples from q
acceptance min(1, p/q)
residual correction max(0, p-q)
all-accepted target bonus sampling
```

Do not apply those rules to SLED, DIP-SD, or SpecEdge unless the method is
explicitly changed into a distribution-preserving sampling verifier.

## Tests

Focused regression after runner/service changes:

```bash
PYTHONPATH=src /home/chajiahao/miniconda3/envs/edge-specdec/bin/python -m unittest \
  tests.test_sled_async_queue \
  tests.test_specedge_smoke_runner \
  tests.test_dip_sd_solver \
  tests.test_a100_target_service \
  tests.test_experiment_matrix_runner \
  tests.test_method_tuning_runner
```

Platform capability regression:

```bash
PYTHONPATH=src /home/chajiahao/miniconda3/envs/edge-specdec/bin/python -m unittest \
  tests.test_verification_binary_payload \
  tests.test_verification_baseline \
  tests.test_verification_session \
  tests.test_verification_early_stop \
  tests.test_speculation_metrics \
  tests.test_draft_distribution \
  tests.test_verification_payload \
  tests.test_verification_request_builder \
  tests.test_verification_result_adapter \
  tests.test_verification_batching \
  tests.test_model_interface
```

Hygiene:

```bash
git diff --check
find . -type d -name __pycache__ -prune -exec rm -rf {} +
```

## Artifact Policy

Ignored local artifacts:

```text
experiments/
reports/
transfer/
runs/
outputs/
```

Keep raw experiment artifacts until their findings are copied into
`HANDOFF_3090.md`, `PLATFORM_CAPABILITIES.md`, or a local report. Do not delete
the 2+ GB `experiments/` tree unless the raw audit source is no longer needed.

## Common Failure Modes

- `curl http://172.16.11.62:8011/health` refuses connection:
  A100 target service is not running. SSH to A100 and start it.
- Health reports backend fallback:
  service was started without `--no-backend-fallback` or graph backend failed.
  Restart after checking model/backend logs.
- Matrix is much slower than expected:
  confirm `linear_verify_backend: session_block`, `tree_verify_mode: batch`,
  DIP-SD `solver: offline_table`, and batch/session env vars on A100.
- Sampling classic_spec is compared against greedy target-only:
  use current runner/config; sampling baseline should be applied through
  `verification/baseline.py`.
- A100 errors on missing binary/verification imports:
  sync `src/specplatform/verification`, `src/specplatform/model`, and
  `scripts/a100_target_service.py` from the 3090 repo, then restart service.

## Do Not

- Do not run `git reset --hard` in this repo.
- Do not push or open PRs unless explicitly requested.
- Do not stage `reports/`, `experiments/`, or `transfer/`.
- Do not kill non-`chajiahao` A100 jobs.
- Do not use old public method names such as `linear`, `tree`,
  `tree_stop_wait`, or `sled` in new experiment configs.
