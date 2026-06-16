# Handoff: SpecPlatform 3090/A100

Updated: 2026-06-16 UTC

This is the active handoff for the 3090/A100 speculative-decoding platform.
Current priority is **fast three-method experiments**: SpecEdge, SLED, and
DIP-SD. Strict token-match correctness is useful as a diagnostic, but current
performance runs only require that generated candidates go through target
verification.

## Workspace

```text
3090 repo: /home/chajiahao/data/specDec
A100 repo: /data/chajiahao/specDec
branch prefix: cjh/
worktree: clean after stash cleanup on 2026-06-16; do not reset
```

Public experiment methods:

```text
target_only
specedge_pipeline
sled_async
dip_sd
```

`linear` and `tree` are internal proposal / verification infrastructure. They
are not public experiment methods.

## Restore Stashed Work

The 3090 and A100 working trees were cleaned on 2026-06-16 with `git stash
push -u` so no local work was discarded. Check stash order before applying,
because `stash@{...}` indices can shift if new stashes are added.

```bash
cd /home/chajiahao/data/specDec
git stash list --date=local
git stash apply stash@{0}
```

A100 restore:

```bash
ssh a100-specdec
cd /data/chajiahao/specDec
git stash list --date=local
git stash apply stash@{1}
git stash apply stash@{0}
```

Expected stash messages from the cleanup:

```text
3090: codex-cleanup-20260616T-local-before-handoff
A100: codex-cleanup-20260616T-a100-before-handoff
A100: codex-cleanup-20260616T-a100-leftover-reports
```

## Connect To A100

SSH alias is configured on the 3090 host:

```bash
ssh a100-specdec
```

Resolved SSH config:

```text
Host alias: a100-specdec
User: chajiahao
HostName: 172.16.11.62
IdentityFile: ~/.ssh/specdec_a100_ed25519
Remote hostname: server-A100-PCIe-2C
Remote repo: /data/chajiahao/specDec
Remote conda env: /data/chajiahao/miniconda3/envs/specedge
Target model: /data/chajiahao/hf_models/Qwen3-14B
```

Quick remote check:

```bash
ssh a100-specdec 'hostname; cd /data/chajiahao/specDec && git status --short | head'
```

Sync selected local files to A100 while preserving paths:

```bash
rsync -av --relative \
  scripts/a100_target_service.py \
  src/specplatform/model/qwen3_graph.py \
  src/specplatform/verification/tree.py \
  a100-specdec:/data/chajiahao/specDec/
```

Only sync files that are actually needed on the A100 service. Most matrix
runner edits live on the 3090 side and do not require A100 redeploy.

## A100 Target Service

Health URL from 3090:

```bash
curl -fsS http://172.16.11.62:8011/health
```

Last checked 2026-06-12:

```text
status: ok
target URL: http://172.16.11.62:8011
service PID: 1784639
model_backend: qwen3_graph
backend_fallback: false
tree_verify_mode: batch
linear session verify: enabled
linear batch session verify: enabled
linear batch session max group size: 8
linear single-request batch path: disabled
graph max_len: 2048
graph max_tokens: 20
graph max_batch_size: 8
tree full-prefill batch: disabled
supports_reset_cache: true
```

Check running A100 process:

```bash
ssh a100-specdec 'pgrep -af "scripts/a100_target_service.py"'
```

Do not kill another user's job. Only restart a `chajiahao` owned
`scripts/a100_target_service.py` process when necessary.

Start/restart service on A100:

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

If service must be killed:

```bash
ssh a100-specdec 'pgrep -af "scripts/a100_target_service.py"'
ssh a100-specdec 'kill <PID>'
```

Then restart with the command above and re-check `/health`.

## Current Fast Config

Active config:

```text
configs/four_method_compare_1xa100.yaml
configs/generated/four_method_latest_locked.yaml
```

Important settings:

```yaml
target:
  url: http://172.16.11.62:8011
  tree_verify_mode: batch
  linear_verify_backend: session_block
  target_only_baseline: greedy_next_token_loop
  reset_cache_between_methods: false

specedge:
  guard_tree_root_mismatch: false
  root_guard_substitute_only: false
  repair_tree_mismatch_choices: true

dip_sd:
  linear_verify_backend: session_block
  solver: offline_table
  no_online_solver: true
  no_online_solver_fallback: offline_heuristic
  offline_plan_table_prefer: true
  steady_state_enabled: true

sled:
  static_queue.enabled: true
  static_queue.max_wait_ms: 15.0
  online_queue.enabled: false
```

Do **not** put DIP-SD online planner in the performance hot path. The bad
diagnostic run used online paper MILP and made rc8 solver time jump to about
110 seconds. The current fast run has DIP-SD rc8 solver around 7.5 ms.

## Latest Fast Results

Latest complete fast-only matrix:

```text
experiment: experiments/four_method_matrix/three_methods_fast_only_recovered_20260612
result zip: transfer/three_methods_fast_only_recovered_20260612_results.zip
report: reports/three_methods_fast_only_recovered_20260612.md
PDF-style report dir: reports/three_methods_fast_only_pdf_style_20260612
PDF-style MD: reports/three_methods_fast_only_pdf_style_20260612/实验汇报.md
```

Aggregate results:

| method | mean speedup | mean total ms | winner cells | strict pass | mismatch |
|---|---:|---:|---:|---:|---:|
| SpecEdge | 1.206x | 2465.9 | 0 | 16/16 | 0 |
| SLED | 1.697x | 1974.9 | 8 | 16/16 | 0 |
| DIP-SD | 1.565x | 1965.1 | 8 | 15/16 | 1 |
| target-only | baseline | 3377.7 | 0 | baseline | 0 |

By request count:

| request_count | SpecEdge | SLED | DIP-SD |
|---:|---:|---:|---:|
| 1 | 0.675x | 1.644x | 1.236x |
| 2 | 1.064x | 1.781x | 1.377x |
| 4 | 1.378x | 1.599x | 1.688x |
| 8 | 1.707x | 1.766x | 1.957x |

rc8 cells:

| cell | target-only ms | SpecEdge | SLED | DIP-SD |
|---|---:|---:|---:|---:|
| rc8/dw8/d1 | 7378.1 | 1.779x | 1.785x | 2.068x |
| rc8/dw8/d2 | 7126.9 | 1.662x | 1.729x | 1.911x |
| rc8/dw8/d4 | 7098.4 | 1.677x | 1.744x | 1.915x |
| rc8/dw8/d8 | 7179.2 | 1.712x | 1.805x | 1.934x |

Strict mismatch note:

```text
DIP-SD strict mismatch: rc4_dw4_d4_mt16_observe
```

Current performance policy: this mismatch is not a blocker if the candidate was
target-verified. Keep strict mismatch diagnostics separate from fast-only
performance reporting.

## Bad Run To Avoid

The following run was a correctness/diagnostic configuration and should not be
used as the main performance result:

```text
experiments/four_method_matrix/three_methods_kv_correct_20260612
reports/three_methods_kv_correct_diagnosis_20260612.md
```

Why it was slow:

```text
DIP-SD used online paper solver in hot path
DIP-SD linear verify was forced to full_prefill
SpecEdge used conservative guard config
SLED used online_queue path that produced small batches
```

That run produced:

```text
SpecEdge: 0.742x
SLED:     1.060x
DIP-SD:   0.446x
```

Treat it as a diagnosis artifact only.

## Run Commands

Run the active smoke:

```bash
PYTHONPATH=src /home/chajiahao/miniconda3/envs/edge-specdec/bin/python \
  scripts/3090_specedge_smoke.py \
  --config configs/four_method_compare_1xa100.yaml
```

Run the current 16-cell fast matrix:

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

Render timing charts for one method run:

```bash
PYTHONPATH=src /home/chajiahao/miniconda3/envs/edge-specdec/bin/python \
  scripts/render_timing_charts.py \
  --mode single \
  --input-dir experiments/four_method_matrix/three_methods_fast_only_recovered_20260612/runs/rc8_dw8_d4_mt16_observe/dip_sd \
  --formats png
```

Run core tests:

```bash
PYTHONPATH=src /home/chajiahao/miniconda3/envs/edge-specdec/bin/python -m unittest \
  tests.test_sled_async_queue \
  tests.test_specedge_smoke_runner \
  tests.test_dip_sd_solver \
  tests.test_a100_target_service \
  tests.test_experiment_matrix_runner
```

Last checked: 83 tests OK.

## Reports

Current report requested by user, with MD and all PNGs in the same directory:

```text
reports/three_methods_fast_only_pdf_style_20260612/实验汇报.md
reports/three_methods_fast_only_pdf_style_20260612/*.png
```

This directory contains one Markdown file and 63 PNGs. All image references are
relative and were checked for missing files.

## Known Technical Notes

- A100 tree verify mode should stay `batch` for current results.
- `SPECPLATFORM_QWEN3_GRAPH_TREE_FULL_PREFILL_BATCH` is intentionally disabled.
  Earlier full-prefill/batched tree experiments had correctness bugs.
- `target_only_baseline: greedy_next_token_loop` matches the current fast-only
  comparison口径. `target_only_kv_decode` is a stronger standard KV baseline
  for separate diagnostics, but it will reduce reported speedups.
- DIP-SD should remain `no_online_solver: true` for performance matrices.
- Keep fast-only performance reports separate from strict-correctness reports.
- The worktree is dirty. Do not use `git reset --hard` or checkout files unless
  the user explicitly asks.
