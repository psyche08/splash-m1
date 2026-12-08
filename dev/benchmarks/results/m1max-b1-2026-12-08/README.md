# B1 gate on M1 Max · 2026-12-08

**B1 missed the decode gate.** Computing only the last rows consumed from the final prefill layer passed both prefill time thresholds. On equal generated text and equal decode work, B1 took 1.33% longer on average. The gate required at least 1.11% less decode time. [中文](README.zh-CN.md)

| Workload | B0 | B1 | Paired time saved, mean (median) | Range | Faster pairs | Gate |
|---|---:|---:|---:|---:|---:|---:|
| 3763/3764 input tokens | 911.95 PPS | 928.66 PPS | 74.26 (91.28) ms | −522.52 to +557.65 ms | 7/8 | ≥46 ms |
| 8008 input tokens | 857.11 PPS | 881.77 PPS | 261.26 (250.54) ms | −597.10 to +1131.00 ms | 7/8 | ≥124 ms |
| 400-token decode budget, seven prompt types | 81.07 TPS | 79.75 TPS | −1.33 (−1.39)% | −6.41 to +3.38% | 3/8 | ≥1.11% |

Both arms ran GPU-only MoE prefill with the three-expert ANE profile disabled. The rates pool tokens and time. Each pair gets equal weight in the timing gate. Mean TTFT was 4126.87→4052.61 ms on the three shorter holdouts and 9343.19→9081.94 ms on the longer one. TTFT includes the queue-to-start interval. The prefill gate measures start to first emission.

Both arms ran the same native binary and Metal library, with DFlash2, fixed verification rows, greedy sampling and one request at a time. B0 used `--prefill-output-rows all --decode-breaks layer`; B1 used `--prefill-output-rows read --decode-breaks lane`. Startup logs confirmed both B1 switches. Each of 16 fresh servers ran a warmup, three holdouts, the longer prompt and one decode workload. A separate cache salt per prompt produced zero input cache hits throughout. The 40 measured request pairs had identical outputs, including reasoning and finish reason. All eight decode workloads agreed in scheduler cycles, post-first-emission tokens and speculative counters.

Session order alternated. Pair 1 (B0 first) saved 558/1131 ms on the two prefill lengths. Pair 4 (B1 first) lost 523/597 ms. Both are included above. The other six pairs saved 88–108 ms and 235–295 ms. The repeated code prompt saved 3.13% of decode time in pair 1 and lost 6.25% in pair 8. Background work continued during the comparison.

The preset load rule marked 15 of 80 measured requests disturbed. It flags a compiler, a Spotlight process above 20% of a core, or at least 300% total CPU use outside the benchmark. Among undisturbed pairs the mean prefill savings were 53.56 ms (4 short pairs) and 254.23 ms (4 long pairs). Decode time increased 2.86% (6 pairs). A short pair requires both arms of all three holdouts to pass the filter. This run used fixed verification width. Adaptive-width serving needs its own measurement.

[Formal data](formal.json) contains the per-request hashes and timings, native GPU and wall intervals, session order, excluded warmups, independent recomputation, and digests of the source patch, build, runner and raw archive. The measured build used commit `ed0af02c` plus the recorded patch. [Runner](../../m1max_b1_gate.py) · [Budget and gates, section 3.8](../../m1max-speed-budget-and-plan.md)

After the run, the runner’s introductory comment was updated to describe per-request load collection. Its executable code matches the archived runner.

## Isolating the two switches

A second test kept the 35B model loaded, held prefill at `read`, and changed only the decode break policy. It alternated the order across six pairs per workload. Each arm ran 2,688 cycles. The two arms returned the same tokens after every cycle. The cycle-weighted wall time fell by 0.94%, below the 1.11% threshold. These three workloads diagnose the formal result. The serving gate above covers seven workload types.

| Workload | Wall time saved per cycle, mean ± paired standard error |
|---|---:|
| Code | 0.761 ± 0.210 ms |
| Short context | 0.632 ± 0.272 ms |
| Chinese prose | −0.047 ± 0.643 ms |

A cycle used 5 Metal command buffers with `lane` and 44 with `layer`. Typical gaps shrank, but Chinese prose had 66 of 1,242 cycles with at least 5 ms of cumulative inter-buffer gaps under `lane`, up from 9 under `layer`. Its 95th percentile rose from 1.72 to 5.08 ms. Time outside the first-to-last GPU interval also grew. These timings do not identify an individual SSD read or host callback as the cause. The revised budget assigns zero confirmed serving TPS gain to T1a. The stage stop rule leaves the shared-expert ANE and CPU projection stages deferred. [Decode diagnostic and paired samples](decode-diagnostic.json)

Across the three workloads the first-to-last GPU interval fell by 1.418 ms per cycle. The rest of the native command grew by 0.763 ms, and time outside the command grew by 0.311 ms. That left 0.344 ms of wall-time savings per cycle, with a paired standard error of 0.252 ms.

The final B1 implementation is `960c96d1`. Its updated oracle also reads the output row of an intermediate command directly. This test-only accessor changes the deterministic source identity. Re-linking the final production code with the measured identity reproduced the exact formal binary SHA-256. The final build also passed `make verify-build-identity`.

The real-model oracle exercised 8 concurrent sequences, mixed scoring and generation, partial commands, state capture, and both read-row and full-row paths. With resident experts it observed 11 read-row commands and 2 full-row fallbacks. With streamed experts it observed all 12 commands on the full-row path. Across the checked rows, the maximum absolute hidden-state difference and next-token KL were both zero. KV, recurrent state, draft rings, scores and first tokens matched. [Oracle results](real-model-oracle.json)

The default Metal paged-attention plan suite passed. Four GGUF MoE read-row variants (standard, E512, biased and sigmoid) passed on Metal. The Qwen4 kernel and bitwise suites passed, including 48 down-projection plans. A separate binary with the final row copy removed failed the oracle at its first chunk, as expected.

With only the prefill switch changed in one loaded process, all four pairs improved at both lengths. The 3,763-token prompt saved 115.26 ms on average (7.76 ms paired standard error). The 8,008-token prompt saved 452.44 ms on average (153.27 ms standard error), with a median of 317.91 ms and one 910 ms pair. Each pair emitted the same first token. Use the eight serving pairs above for the end-to-end estimate. [Prefill diagnostic](prefill-diagnostic.json)

oMLX kept the same server process and default model, `Qwen4-35B-A3B-oQ4e-mtp`. Before and after the experiment it had zero loaded models, active requests, and waiting requests. Both configuration file digests matched. All serving measurements used independent Splash engines.
