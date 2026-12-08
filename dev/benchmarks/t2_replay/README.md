# T2 causal verify-floor replay

The replay uses seven fixed, tokenized prompts from the M1 Max decode budget. Use the same Qwen4-35B-A3B tokenizer and checkpoint. The input manifest records token counts in the order used by the trace.

```sh
make build/engine-tests/decode-profile
zsh dev/benchmarks/t2_replay/build.zsh /absolute/path/to/new-output-directory
zsh dev/benchmarks/t2_replay/run.zsh /absolute/path/to/new-output-directory /absolute/path/to/model-bundle
```

The first command builds the current runtime library, instrumented Metal object and shader library. The second builds a profiling executable from the current runtime and profiler sources with the trace instrumentation inserted. It records hashes and keeps a copy of the shader library. The output directory must be new.

Each of two repeats measures one-, two-, three- and eight-row reference grids with floor zero. It also measures the eight-row grid at floors 0.025, 0.075, 0.15 and 0.30. Both arms use full prefill output, per-layer decode breaks, BF16 activations and int8 KV. Each run logs the draft tree's pre-verification estimates, the retained row path, draft candidate ranks and timing. It records the count and digest of the greedy output for each run.

The first repeat fits the time per live row for each prompt and selects a candidate. The second tests the selected floor against the same baseline rows. The replay decides from the draft estimates before using the retained path to score that decision. The gate requires at least 5% pooled estimated throughput gain, at most 1% loss for any prompt and identical held-out greedy output digests. The JSON includes observed timing alongside the replay estimate. The experiment keeps the eight-row grid fixed while estimating the floor's cost, so it does not measure the optional cap or predict arbitrary auto grid choices.
