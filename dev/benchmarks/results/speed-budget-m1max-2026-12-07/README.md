# Speed budget, M1 Max, 2026-12-07

Results behind `dev/benchmarks/m1max-speed-budget-and-plan.md` (Chinese:
`m1max-speed-budget-and-plan.zh-CN.md`): the time budget of prefill and
decode of Qwen4-35B-A3B with its DFlash2 draft on an Apple M1 Max (32 GPU
cores, 64 GB, GPU family 7), engine at 9bc6ce8b, and the sizing that the plan
is built from. All of it is measurement or arithmetic on measurements; no
engine source was changed for it.

The raw records are large and stay with the experiment, outside the
repository. `MANIFEST.json` lists each by name, path relative to
`<experiment>`, bytes and sha256. In every file here an absolute path is
written relative to `<experiment>` (the experiment directory), `<repo>` (this
repository) or `<home>`.

## Summaries

| file | from | what is kept |
|------|------|--------------|
| `prefill-budget.json` | `qwen4-budget-prefill-m1max.json` | `structure` (describes what is kept), `summary`, `gpu_top_level`, `gpu_operations` (`by_class`, `by_operation`, `by_layer_kind` and the scalars), `gpu_layers_unsplit`, `standard_prompt_commands`, `long_prompt`, `group3`, `kernel_benchmarks`, `derived_rates`, `decode_profile`, `hard_checks`, `omlx`. Dropped: `stages` (per-session rows and per-buffer timelines), `load`, `files`, `pattern_sessions`, the by-pipeline breakdowns. |
| `decode-budget.json` | `qwen4-budget-decode-m1max.json` | `structure`, `definitions`, `method`, `tables`, `budgets` (`all`, `calm`, `disturbed_runs` per session), `cycle_statistics`, `rejected_work`, `operations` (per split session: classes, operations and kernels over all cycles, rows histogram; nothing per dispatch), `isolation`, `derived`, `remainder`, `checked_runs`, `disturbed_by_session`, `omlx`. Dropped: `cycles`, `runs`, `stages`, `logs_parsed`, `files`, `machine`. |
| `expert-occupancy.json` | `qwen4-expert-occupancy-m1max.json` | `structure`, `tables` (without `by_layer_chunk`), `classify_moved`, `derived`, `regression` (without `points_data`), `hard_checks` (without process lists), `omlx`. |
| `unit-rates.json` | `qwen4-unit-rates-m1max.json` | the whole file; ANE, CPU and GPU rates side by side. |
| `dead-work-size.json`, `dead-work-size.out` | `sizing/dead-work/size.json`, `size.out` | the work of layer 39 and the final mix by operation, and the size table printed from it. |
| `decode-row-policy.out` | `sizing/decode-bounds/rows_policy.py` run on the decode record | decode cost by rows, the PLE wait, acceptance by prompt and the decode time of row-selection policies (the policy table). |
| `predictions.py`, `predictions.out` | `design/` | recomputes every ceiling and prediction of the plan from the raw records; `predictions.out` is its output, byte-identical to a rerun on the records listed in `MANIFEST.json`. |

The three extracts round floats to 6 decimals; `unit-rates.json` and
`dead-work-size.json` keep full precision. Each JSON file's `structure` key
says what its keys hold.

To rerun the predictions, put the four `outputs/` records and `size.json`
(the raw form of `dead-work-size.json`; a copy of it renamed `size.json` also
works) in one directory and run `python3 predictions.py <that directory>`.

## tools/

Measurement only. Each diff applies to 9bc6ce8b in a detached worktree
(`git worktree add --detach <dir> 9bc6ce8b`, then `git apply`), together with
its `R6Log.hpp` copied to `runtime/R6Log.hpp`. All logging is gated by
environment variables and the metallib is unchanged. None of it is meant to
be merged.

| file | what |
|------|------|
| `prefill-instrumentation.diff`, `prefill-R6Log.hpp` | prefill budget build: every command buffer's GPU start and end with its pipelines, host stamps on the same clock, and the split-all switch (one dispatch a buffer). |
| `decode-instrumentation.diff`, `decode-R6Log.hpp` | decode budget build: per-cycle host and GPU stamps, the split and isolation switches, the plain-step hook. |
| `decode-instrumentation-b.diff`, `decode-R6Log-b.hpp` | the second decode build: the same plus `SPLASH_R6_NO_LAYER_BREAK` (one command buffer for a cycle's target part). Applies to 9bc6ce8b instead of, not on top of, `decode-instrumentation.diff`. |
| `occupancy-instrumentation.diff` | expert tile occupancy: `SPLASH_R6_OCC_LOG=<file>` dumps each layer-step's expert lists (`runtime/ops/HotExperts.cpp` only). Applied on top of the prefill build. |
| `sgemm_rates.c` | CPU rate of the plan's dense shapes through Accelerate's `cblas_sgemm`; build with `clang -O2 -o sgemm_rates sgemm_rates.c -framework Accelerate`. |
