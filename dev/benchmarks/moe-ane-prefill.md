# MoE hot experts on the ANE: prefill on an M1 Max

`--moe-ane-experts` moves a fixed set of hot experts of Qwen4-35B-A3B to the
ANE during prefill; the GPU runs every other (cold) expert beside it. `serial`
runs one ANE evaluation per expert, `group3` (commit 15063627) fuses up to
three equal-capacity experts of a layer into one evaluation. This note
records the round of 2026-12-07: why fusing did not raise prefill speed, the
two host-step changes tried, and a formal comparison. Neither ANE variant
beats GPU-only prefill on this machine with this profile.

Compact result files are in `results/moe-ane-prefill-m1max-2026-12-07/`;
`summary.json` there has the headline numbers below and the sha256 of each
full local result file they were reduced from.

## Protocol

- Device: Apple M1 Max (Apple7 GPU family, 32 GPU cores, 64 GB), macOS
  27.2.1, AC power, no thermal or performance warning recorded at the start
  or end of any run.
- Model `omlx/Qwen4-35B-A3B-oQ4e-mtp-dccbbf48` with its DFlash2 draft;
  `--max-context 8192 --activations bf16 --kv-format int8` (full server
  arguments in each result file).
- Hot set: profile `3x40` (sha256 `8b507a7d...`), 3 fixed experts in each of
  the 40 layers, capacity 128 each, the same as in the earlier round.
- Prompts: warm-up MANGO (excluded) and the holdouts APPLE, PEAR and PLUM, of
  3763, 3763 and 3764 tokens. Each prompt is two prefill commands, so 80 hot
  layer-steps. Per prompt the ANE takes 30,720 expert-route rows (120 experts
  x 128 slots x 2 commands), about 2.55% of the prompt's 8 x 40 routes per
  token. `serial` makes 240 ANE calls per prompt, `group3` 80.
- A fresh server per session; input cache hits are 0 on every row; every
  hot row had the expected ANE counters (all calls, rows and capacity slots,
  no failed evaluation, no GPU fallback).
- PPS is pooled: total prompt tokens over total prefill seconds of the
  holdout rows. "Session spread" is the range of per-session PPS within one
  configuration, in percent.
- With `SPLASH_MOE_ANE_TIMING=1` the engine writes one timing line per
  prefill command, which the harness sums per prompt. The probes cost time,
  so timed and untimed figures are not compared with each other.
- oMLX on the same machine was left running, with no model loaded; the
  harness checks it before and after every run and records its state.

## How to rerun

Build each tree to be compared with the Metal toolchain variable set
(`TOOLCHAINS=<Metal toolchain> make -j10`), then:

```sh
python3 dev/benchmarks/moe_ane_prefill.py \
  --tree base=<tree at 15063627> --tree exp=<tree under test> \
  --session r1-G:exp:gpu --session r1-B:base:group3 --session r1-O:exp:group3 \
  [more rounds, permuted] \
  [--session t1:exp:group3:SPLASH_MOE_ANE_TIMING=1  for a timed profile] \
  --coverage <qwen4-npumoe-coverage-m1max.json> --profile-key 3x40 \
  --weights <Splash models>/.resolved/<model digest> \
  --python <Splash-M1 package>/current/python/bin/python3 \
  --log-dir <logs> --out <result.json>
```

Sessions run one at a time in the order given. Pass each `--session` as its
own word. The exit code is 0 only when every row passes its checks.

## A. Why fusing 240 into 80 ANE calls did not raise PPS

Profile run at 2b4ee804 (timing probes only on top of 15063627), timing on,
two sessions per mode, per prompt (`profile.json`):

| per prompt                         | serial | group3 |
|------------------------------------|-------:|-------:|
| ANE submit to complete, ms         |  636.8 |  271.3 |
| BF16/FP16 conversions, ms          |  417.1 |  316.1 |
| wake after completion, ms          |   36.7 |   10.6 |
| evaluate step, ms per layer-step   |   13.6 |    7.5 |
| GPU cold pass, ms per layer-step   |   15.7 |   15.7 |
| layer-steps where the GPU ends last|   61.3 |   78.5 |
| ANE ending last (positive margin), ms | 49.0 |   4.9 |
| GPU idle around classify, ms       |  135.1 |   82.5 |
| GPU idle around merge, ms          |  117.1 |   43.0 |

The evaluate step runs beside the GPU's cold-expert pass, and with group3 the
GPU finishes last in 78.5 of 80 layer-steps. Fusing removed about 492 ms of
ANE-side time per prompt, but at most 44 ms of it (49.0 - 4.9) was on the
critical path; the rest became the ANE result waiting for the GPU.

What lengthens a hot layer is the GPU idling around the two short host steps
of each hot layer, classify and merge. Against GPU-only (engine wall 3962.9
ms per prompt), group3 adds 125.4 ms of such idle per prompt (classify 82.5,
merge 43.0) and saves 23.3 ms of GPU time: +101.2 ms of engine wall (+2.6%),
which the parts explain to within 0.93 ms. Serial: +228.6 ms (+5.8%), with
252.2 ms of idle and 22.7 ms saved.

The earlier round's 850.1 PPS (group3) against 852.6 (serial) was inside
that round's session noise and compared binaries from different build trees;
it does not show that fusing costs speed.

## B. Rejected: awake classify and merge steps

`metal::HostStepGpu::Awake` on the classify and merge steps, against 2b4ee804,
two timed sessions each (`awake-probe.json`): GPU idle 123.3 -> 124.8 ms per
prompt (+1.4), engine wall 4025.5 -> 4025.7 ms (+0.3). The backend runs awake
host steps as plain ones on GPU families 7 and 8 (5250df25), so on this
machine the change does nothing. Reverted, not committed. This run predates
c833ae21 and records `all_checks_pass: false` only because one answer (opt-2,
PLUM) ended before the number; its cache, counter and timing checks passed.

## C. Kept: the classify step beside the row gather (2c337d3f)

The classify step used to run between two GPU buffers, so the GPU idled from
the gather's end to the cold passes' start. It now runs beside the row
gather, which has a buffer of its own. The existing tile gather could not be
used: it reads the tile list the classify step rewrites, and the backend
refuses that pairing. A new kernel, `moe_gather_routes`, copies the same rows
by the grouped routes alone.

Timing on, pooled over 5 baseline sessions at 2b4ee804 (15 prompts) and 6
sessions with the change (18 prompts), per prompt (`beside-probe.json`,
`beside-confirm-1.json`, `beside-confirm-2.json`):

| per prompt, ms             | 2b4ee804 | with the change | change |
|----------------------------|---------:|----------------:|-------:|
| GPU idle, total            |    112.0 |            81.7 |  -30.3 |
| GPU idle around classify   |     75.2 |            45.4 |  -29.8 |
| GPU idle around merge      |     34.2 |            34.5 |   +0.3 |
| GPU busy                   |   3898.5 |          3899.8 |   +1.3 |
| engine prefill wall        |   4013.3 |          3984.0 |  -29.3 |

Per layer-step the idle around classify fell from 0.94 to 0.57 ms. Steps
under 1.6 ms account for about 12 ms of the fall (10 to 14 ms for a threshold
of 0.8 to 3.2 ms): that part is steady. The rest is fewer and shorter
multi-millisecond stalls, which vary from session to session (per-session
classify idle 53.7-98.3 ms before, 35.9-59.4 ms after). Two of the six
sessions (bs-1, bs-2) ran the uncommitted form of the change; the other four
ran c833ae21, the binary measured in D.

## D. Formal comparison

Timing off, six rounds in a Latin-square order, three holdout rows per
session, 18 rows per configuration (`formal.json`). GPU-only and the
optimized group3 ran c833ae21 (binary `a3d72fe4...`); the existing group3 ran
15063627 (binary `f8eba660...`).

| configuration              | PPS    | mean ms | stdev ms | session spread |
|----------------------------|-------:|--------:|---------:|---------------:|
| GPU-only, c833ae21         | 954.46 |  3942.9 |      3.5 |          0.11% |
| group3, 15063627           | 933.30 |  4032.3 |     23.8 |          1.21% |
| group3, c833ae21           | 937.99 |  4012.1 |     20.0 |          0.78% |

Paired by round (difference of session means):

| comparison                        | mean ms | stdev ms | rounds in favour |
|-----------------------------------|--------:|---------:|-----------------:|
| group3 c833ae21 - group3 15063627 |   -20.2 |     25.7 |       4 of 6     |
| group3 c833ae21 - GPU-only        |   +69.2 |     11.2 |  0 of 6 (+1.76%) |
| group3 15063627 - GPU-only        |   +89.4 |     18.1 |  0 of 6 (+2.27%) |

The optimized build is 20.2 ms (+0.50% PPS) faster than the existing one.
That is inside the session spread (1.21%), so this run alone does not confirm
the gain. The timed probes in C do: idle time fell in the same direction and
by a similar amount. Both ANE variants stay slower than GPU-only in every
round. In GPU-only mode the two binaries agree (two extra sessions of
15063627: 955.03 PPS, +0.06%, inside their 0.11% spread).

The formal run measured c833ae21. Two later commits change only comments, a
precondition check, a test and a harness check: d05e849e (host-step ordering
contract in comments, a metal-backend case, `MoE::addRouteGather` refusing a
step with lanes, comments in `HotExperts.cpp`) and ba7ea996 (a harness row
check that the evaluate step started after the gather). A sanity run of five
group3 sessions (`hardened-check.json`) found no difference beyond the
session spread: c833ae21 3999.6 ms (940.94 PPS), ba7ea996 4020.1 ms (936.12
PPS), two untimed sessions each, with the gap coming from one 4126.8 ms row.
`build/splash.metallib` is identical in both builds.

## E. Numeric error

The hot-experts engine test, on every build of the round (before and after
the change): relative RMS error of the fused group-of-three operator against
the GPU baseline 0.000421-0.000436 (limit 0.002), of a partly filled group
0.000588-0.000597. A poisoned evaluation replays on the GPU, and that replay
and the GPU-only batch after it match the baseline exactly. All 60 formal
answers contain 42.

## F. What remains

With this profile the ANE path saves at most about 23 ms of GPU time per
prompt (0.6%). It cannot beat GPU-only until both of these happen:

- the remaining idle goes: the merge round trip (about 34 ms per prompt) and
  the signal-only buffer and restart after classify (about 45 ms);
- more rows move to the ANE. The evaluate step uses about half of the cold
  pass's window (7.5 of 15.7 ms per layer-step), and about 4 ms of it is
  scalar BF16/FP16 conversion.

Not built: publishing the ANE rows inside the evaluate step to drop the merge
round trip (higher risk), removing the signal-only buffer, and vectorising the
conversions to leave room for a larger hot set.

## G. Caveats

- Machine speed drifts between rounds: GPU-only was 957.4 PPS on 2026-12-06,
  859.7 in the morning round of 2026-12-07 and 954.5 in this round. Only
  same-round comparisons count.
- The hot-experts engine test fails under `MTL_SHADER_VALIDATION=1` on the
  untouched 15063627 too (the ANE cannot share an event the validation layer
  wraps); it passes without the layer.
- A hot layer now takes one more command buffer, about 240 of the queue's 512
  per prefill command.
- The timed sessions in A to C are two to six per configuration. Their idle
  times are consistent; their PPS is not used for any conclusion.
