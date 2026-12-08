# M1 Max T2 decode replay

The experiment used Qwen4-35B-A3B-oQ4e-mtp on Apple M1 Max and macOS 27.2.1 (26B131). Both repeats used BF16 activations, int8 KV, per-layer decode command buffers and full prefill output. The model manifest SHA-256 is `1aac9da1f75fd2f2920496d299df09e4d855231a0e829ce26d8ebe3a600dab4d`.

The seven prompts completed 112 runs and 8,170 decode cycles in 6 min 8.76 s. The first repeat selected floor `0.025`. The held-out replay estimated 0.00% change, and the measured pooled throughput fell 0.28%. The largest loss was 1.08% on the thinking prompt. All seven greedy output digests matched. The candidate missed the 5% pooled gain and 1% maximum per-prompt loss criteria. [Replay data](replay.json)

The actual cuts below compare each eight-row step with the same draft tree at floor zero. Counts were identical in both repeats.

| Floor | Cycles per repeat | Cycles with a cut | Rows removed |
| ---: | ---: | ---: | ---: |
| 0 | 341 | 0 | 0 |
| 0.025 | 341 | 0 | 0 |
| 0.075 | 358 | 85 | 122 |
| 0.15 | 371 | 296 | 857 |
| 0.30 | 407 | 366 | 1,774 |

The real-model oracle passed under Metal GPU validation in 29.71 s. Its diagnostic floor of `1.0` reduced live rows from eight to one on the same eight-row grid for greedy and temperature `0.8`. The oracle also checked step counters and the fixed, forced and two-lane paths. Its uncapped single-lane choice already used eight rows. The cost unit test separately exercised a 16-row choice with the optional eight-row cap. [Oracle log](oracle.log)

## Verify the archived trace

Run from the repository root. The replay reads the committed prompt manifest and verifies trace shape and counts. This procedure only replays the archived log.

```sh
evidence=dev/benchmarks/results/m1max-features-2026-12-08/t2
scratch=$(mktemp -d)
(cd "$evidence" && shasum -a 256 -c SHA256SUMS)
gzip -dc "$evidence/cycles.log.gz" > "$scratch/cycles.log"
cp "$evidence/cycles-uncompressed.sha256" "$scratch/"
(cd "$scratch" && shasum -a 256 -c cycles-uncompressed.sha256)
python3 dev/benchmarks/t2_replay/replay.py "$scratch"
cmp "$evidence/replay.json" "$scratch/replay.json"
```

The profiler, toolchain commands and token fixtures are included in the repository. To rerun the real-model oracle after building `build/engine-tests/model-runtime-oracle` and `build/splash.metallib`, use `MTL_SHADER_VALIDATION=1 build/engine-tests/model-runtime-oracle build/splash.metallib "$model_bundle" --decode-policy-only`. [Profiling commands and fixtures](../../../t2_replay/README.md)
