# P2 sleeping CPU row-share probe

This reproduces the probe in §3 of the M1 Max prefill plan. It runs on an Apple7 M1 Max with Accelerate and Metal. The CPU sleeps 39 ms between products. Each shape gets 3 warm-ups and 30 measurements, with pickup, BF16 widening, SGEMM and BF16 round/store timestamps on the uptime clock. The process sets `VECLIB_MAXIMUM_THREADS=2`. It measures 192 and 256 rows for the production split and 320 for the planned larger share. The GDN probe multiplies all 12,544 columns, including the padded columns in that shape. Attention uses 9,216 columns. Both use K=2,048.

## Build

Use the prefill-instrumented GPU benchmark at commit `9bc6ce8b6026781ff2f0a4f2bc2bb731614768d4`. In a separate checkout at that commit, apply the `prefill-instrumentation.diff` from the [R6 tools](../results/speed-budget-m1max-2026-12-07/tools), copy `prefill-R6Log.hpp` to `runtime/R6Log.hpp`, and run the following command there.

```sh
make -j4 build/engine-tests/gguf-projection-benchmark build/splash.metallib
```

From the current repository root, build the CPU probe and the separate production-operator numerical test.

```sh
mkdir -p build/p2
clang -O3 dev/benchmarks/p2_cpu_inputs/cpu_projection_bursts.c -framework Accelerate -o build/p2/cpu_projection_bursts
make -j4 build/engine-tests/gguf-projection build/engine-tests/production-and-test.metallib
```

## Run

Set `R6_PROF` to the prefill-instrumented checkout and supply a new output directory. The operator test checks remapped quantized weights, dense and basis rows against a half-rounded fp64 oracle, an all-GPU reference, split/join output and row guards.

```sh
GGUF_PROJECTION_ONLY=cpu-input build/engine-tests/gguf-projection build/engine-tests/production-and-test.metallib
python3 dev/benchmarks/p2_cpu_inputs/bursts.py "$R6_PROF" build/p2/cpu_projection_bursts \
  dev/benchmarks/results/speed-budget-m1max-2026-12-07/prefill-budget.json build/p2/probe
```

For each output width, one long-running GPU process selects the device's production AF8G64 MMA policy at 2,048 rows. It first supplies three warm-up commands and at least twelve GPU-only commands. It then stays active across the CPU bursts. Every GPU command records Metal’s GPUStartTime and GPUEndTime. The driver waits for GPU timestamps past the last CPU burst, intersects every CPU compute interval with the actual GPU intervals, and requires at least 95% median GPU overlap per shape. The driver then terminates the sustained GPU workload.

The output includes the CPU trial CSVs, GPU buffer traces and `result.json`. GPU command slowdown is the median command duration across the CPU burst window divided by the preceding GPU-only median. This estimate includes gaps while the CPU sleeps. The prediction applies this ratio to the remaining GPU tiles of each input projection, using the R6 per-class time budget and the production split. Each split finishes at the later of the GPU prefix and CPU burst plus 1 ms slack, with a further 0.2 ms boundary cost. The stop line is half the median predicted prompt saving. A nonpositive prediction requires a positive measured saving.

The archived R6 run used benchmark SHA-256 `0a26d15076c7c921e99a94bdd1ec50b74ef4a59f3446a44607ea56cae8833580`, metallib `332e2b2b24321fb6df69529c7f44bcf42449454a190b87112a6a9a33c5cf9ce0`, instrumentation diff `461d044c4ecc152a26196de3684946f6e01be702c7fe24ebcb55dd16efbccd63`, and instrumented MetalBackend.mm `f908e857fb16da69b4549b95b3fdef582c4520b3373e30d083c6db52819aa576`. The probe records hashes of the actual input artifacts for each run.
