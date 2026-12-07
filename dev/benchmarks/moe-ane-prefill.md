# MoE hot experts on the ANE: prefill on an M1 Max

`--moe-ane-experts` moves a fixed set of hot experts of Qwen4-35B-A3B to the
ANE during prefill; the GPU runs every other (cold) expert beside it. `serial`
runs one ANE evaluation per expert, `group3` (commit 15063627) fuses up to
three equal-capacity experts of a layer into one evaluation. This note
records the rounds of 2026-12-07. The morning (A to G): why fusing did not
raise prefill speed, the two host-step changes tried, and a formal
comparison, after which neither ANE variant beat GPU-only prefill on this
machine with this profile. The afternoon (H to N): the ANE's rows merged on
the GPU from the evaluate step, a pickup spin for the classify step, their
formal comparison and a confirm, a feasibility benchmark of the shared
expert on the ANE, known limitations and what was not measured.

The morning's conclusion is superseded by J: on a quiet machine the merge +
spin build (ab66af52) is 0.28% faster than GPU-only, 10.9 ms a prompt, in
8 of 8 rounds, at about 3.6 s more engine CPU a prompt, and 1.97% faster
than the build without the merge and the spin. The gain needs a free
performance core and reverses when every core is taken (I).

Compact result files are in `results/moe-ane-prefill-m1max-2026-12-07/`;
`summary.json` there has the headline numbers below and the sha256 of each
full local result file they were reduced from. A compact file keeps the
harness record as written, less the per-row log slices, the raw per-command
timing records, each row's millisecond buckets and busiest commands of the
timing parts, and the process lists; floats are rounded to 4 decimals and
local paths replaced by `<placeholders>`.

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

The afternoon's formal run (J) used three trees, `--tree base=<tree at
15063627> --tree prev=<tree at ba7ea996> --tree exp=<tree at ab66af52>`, and
32 sessions named `rN-G` (exp:gpu), `rN-B` (base:group3), `rN-P`
(prev:group3) and `rN-N` (exp:group3), in the order recorded in
`merge-hint-formal.json` (`plan`). Since ab66af52 each row records the
engine's CPU time for the prompt (`engine_cpu`).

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
prompt (0.6%). It cannot beat GPU-only until both of these happen
(superseded in part: the first of the two largely happened in the afternoon,
and with the GPU idle down to about 18 to 25 ms a prompt the merge + spin
build beats GPU-only by 10.9 ms a prompt, J; the second has not been tried):

- the remaining idle goes: the merge round trip (about 34 ms per prompt) and
  the signal-only buffer and restart after classify (about 45 ms);
- more rows move to the ANE. The evaluate step uses about half of the cold
  pass's window (7.5 of 15.7 ms per layer-step), and about 4 ms of it is
  scalar BF16/FP16 conversion.

Not built that morning: publishing the ANE rows inside the evaluate step to
drop the merge round trip (higher risk), removing the signal-only buffer, and
vectorising the conversions to leave room for a larger hot set. The first was
built in the afternoon (H, I; ef7d665c); the other two are still not built.

## G. Caveats

- Machine speed drifts between rounds: GPU-only was 957.4 PPS on 2026-12-06,
  859.7 in the morning round of 2026-12-07 and 954.5 in this round; in the
  afternoon 955.5 in the formal round (J) and 914.6 to 950.4 a session in the
  confirm about half an hour later (K). Only same-round comparisons count.
- The hot-experts engine test fails under `MTL_SHADER_VALIDATION=1` on the
  untouched 15063627 too (the ANE cannot share an event the validation layer
  wraps); it passes without the layer.
- A hot layer now takes one more command buffer, about 240 of the queue's 512
  per prefill command. (Corrected by ef7d665c: a hot layer now has four
  command buffers instead of five, five with `SPLASH_MOE_ANE_TIMING=2`,
  since the merge host step is gone; derived from the code, not counted at
  run time.)
- The timed sessions in A to C are two to six per configuration. Their idle
  times are consistent; their PPS is not used for any conclusion.

## H. Publishing the merge from the evaluate step alone

In the afternoon the merge host step went: the evaluate step publishes the
ANE's rows to a stage of the layer (rows, routes, the tiles left to replay
and a control block), and the buffer committed as the step returns begins
with `moe_merge_rows`, which puts the published rows into the expert output
on the GPU. This "design M", without anything else, was probed uncommitted on
a8c95564 against ba7ea996 (the morning's build), timing on, three sessions
each, nine prompts, and one GPU-only session (`merge-probe.json`):

| per prompt, ms             | ba7ea996 | design M alone | GPU-only |
|----------------------------|---------:|---------------:|---------:|
| engine prefill wall        |   3977.2 |         4031.2 |   3955.6 |
| GPU busy                   |   3927.5 |         3927.6 |   3950.5 |
| GPU idle, total            |     48.2 |          101.6 |      3.6 |
| GPU idle around classify   |     15.5 |           92.3 |        - |
| GPU idle around merge      |     30.7 |            6.8 |        - |
| classify step pickup       |      9.6 |           38.8 |        - |
| conversions in / out       | 93.6 / 96.7 | 150.7 / 154.5 |    - |

The merge's idle went as intended (30.7 to 6.8 ms), but total GPU idle rose
from 48.2 to 101.6 ms a prompt. The merge host step used to wake the runner
once in each hot layer; without it the runner sleeps in its blocking wait
through the roughly 40 ms of GPU work between one hot layer's evaluate step
and the next one's classify step (measured later as `classify_wait`: 43.4
ms on average, 26.0 to 71.2), and wakes slowly: the classify step was taken
up late (31.2 ms a prompt against 0.06), and the runner's conversions for
the ANE ran about 1.6 times as long. Against GPU-only that is +75.6 ms of
wall, which the hot gaps (99.1 ms) less the GPU time saved (22.9) explain to
within 0.7 ms. A session with `SPLASH_MOE_ANE_TIMING=2`, which gives the
merge its own buffer, idled 83.8 ms.

A diagnostic build of design M whose runner spun 60 ms for every host step
(not kept: it spins for steps that never wait that long) settled the cause
(`merge-spin-diagnostic.json`, two sessions of each build, run right after the
round): GPU idle 18.6 ms a prompt (classify 12.1, merge 3.4), classify
pickup 4.6 ms, conversions 60.9 / 61.0 ms, and engine wall 3949.8 ms against
3976.2 for ba7ea996 in the same round and 3955.6 for GPU-only in the round
before it (no GPU-only session ran beside the diagnostic).

## I. The pickup spin, as built (ef7d665c), and three probe rounds

A host step can ask the runner to spin for it:

- `metal::EventStep::pickupSpin` (default zero) and a new last argument of
  `CommandGraph::host(work, timed, gpu, then, beside, writes, pickupSpin)`.
  Where it is longer than the runner's own 5 ms spin for any step
  (`kHostStepSpin`, unchanged), the runner spins on that step's event that
  long and then sleeps in the same blocking wait as for any step. The spin is
  that step's alone; an unhinted step gets exactly the old 5 ms.
- `kMaximumPickupSpin` caps it at one second. The backend refuses a spin on a
  step that is not a host step and one below zero or above the cap.
- The spin ends at the event, at the bound, when the backend is stopping, and
  when the buffer before the step has failed; the last two are checked on
  every turn of the spin, as in the 5 ms spin. A step of a halted command gets
  no spin. The dispatch-profiling path runs steps inline and ignores it.
- Only the classify step of a hot layer asks for one, `kClassifyPickupSpin`
  = 100 ms. The evaluate step follows the gather beside the classify step
  within about 0.2 ms, inside the runner's own spin, and asks for none.
- The bound: the waits the runner spins through ran 34.4 to 59.3 ms (312
  waits, median 42.5) in the session it was chosen from, 26.0 to 71.2 ms
  (mean 43.4) in the probe round below, at most 70.0 ms in any later run.
  100 ms is 1.4 times the longest wait seen (the comment of ef7d665c said 1.7
  times, from 59.3 ms; 2cc51f7d corrected it). No wait reached the bound. A
  wait longer than the bound costs the whole 100 ms of a core and the step is
  still taken up late.
- The timing probes gain `classify_wait`, and `HostStepTiming` gains
  `awaited`, the moment the runner begins to wait for the step.

Probe round 1, timing on, the specified order p1 e1 e2 p2 e3 p3 gpu-e, three
prompts a session (`merge-hint-probe-1.json`; exp is the uncommitted tree
whose binary, b57230be, is the one committed as ef7d665c and ab66af52 and
measured in J):

| per prompt                | ba7ea996 | merge + spin | GPU-only |
|---------------------------|---------:|-------------:|---------:|
| engine prefill wall, ms   |   3985.6 |       3975.1 |   3962.5 |
| GPU busy, ms              |   3919.9 |       3948.4 |   3957.6 |
| GPU idle, total, ms       |     64.2 |         24.8 |      3.7 |
| GPU idle around classify  |     24.0 |         18.0 |        - |
| GPU idle around merge     |     38.2 |          3.8 |        - |
| engine CPU, s             |     1.12 |         3.69 |     0.06 |

GPU idle was lower in each of the three pairs (by 41.4, 45.7 and 31.0 ms).
Wall was lower in two (by 53.3 and 30.6 ms) and higher in one (by 52.3 ms),
where the GPU's own work (e1, 3996.6 ms busy against 3928.2 and 3920.3 in e2
and e3) took the difference. The harness's line for the round: pooled PPS
+0.26%, inside the session range (2.32%).

The machine was not quiet that hour: another agent session was building and
testing Rust and Xcode projects, and a video call ran. Two repeats of the
same order followed (`merge-hint-probe-2.json`, `-3.json`), engine wall and
GPU idle per prompt, ms:

| session | round 2 wall / idle | round 3 wall / idle |
|---------|--------------------:|--------------------:|
| p1      |      4217.9 / 164.4 |      4155.2 / 120.3 |
| e1      |      4179.9 / 135.4 |        4058.7 / 17.7 |
| e2      |        4076.3 / 18.0 |        4053.1 / 18.2 |
| p2      |      4287.1 / 197.8 |      4185.7 / 145.6 |
| e3      |        4137.7 / 19.5 |      4824.9 / 770.8 |
| p3      |       4218.8 / 85.3 |       4094.2 / 51.8 |
| gpu-e   |        4680.6 / 3.2 |        4027.2 / 3.8 |

Under moderate load the merge + spin build was the steadier one: 17.7 to
19.5 ms of idle in four sessions where ba7ea996 idled 51.8 to 197.8 ms in
six. But two sessions and one row collapsed:

- round 2, e1: one row (PLUM) idled 362.2 ms (the other two 20.3 and 23.7);
  a compiler at 178.7% CPU was sampled in that row's seconds;
- round 3, e3: rows of 887.8, 1072.5 and 352.0 ms idle, a prefill of 4824.9
  ms against 4094.2 to 4185.7 for ba7ea996 in that round; compilers (rustc,
  ld) were seen in every 10 s sample through the session;
- a controlled check with ten busy processes for the whole run, while the
  other session's builds also ran (load average 60 to 70;
  `merge-hint-stress.json`): se1 idled 1291.1 ms a prompt (wall 5214.2)
  where ba7ea996 idled 607.9 and 603.1 (wall about 4500); se2 idled 316.4.

In the collapsed sessions the engine got only 2.4 to 2.6 s of CPU a prompt
(3.4 to 3.9 in the other merge + spin sessions) and the runner's own work slowed about threefold
(se1: conversions in / out 407 / 400 ms a prompt against 130 / 174 in se2).
A thread that spins without pause appears to lose its turn when every core
is contended, where one that mostly sleeps is served at once; that reading
was not verified. ba7ea996 degraded under the same load, but never that far.

CPU cost (round 1): 3.69 s of engine CPU a prompt (3.66 to 3.79; user 3.61,
system 0.08) against 1.12 for ba7ea996 and 0.06 for GPU-only; paired +2.54
to +2.62 s a prompt (+2.64 to +2.80 in the repeats), all of it user time.
The runner spins through about 3.47 s of classify waits a prompt (80 waits
of 43 ms): over a 3.98 s prefill about 0.93 of a core against 0.28.

## J. Formal comparison: merge + spin on a quiet machine

Timing off, eight rounds in two 4x4 Latin squares (r1-G B P N, r2-B N G P,
r3-P G N B, r4-N P B G, r5-N P B G, r6-P G N B, r7-B N G P, r8-G B P N),
three holdout rows a session, 24 rows a configuration, a fresh engine a
session, 16:38 to 16:58 (`merge-hint-formal.json`). All three trees were
clean: base 15063627 (binary `f8eba660...`), prev ba7ea996 (`42cbdd91...`),
exp ab66af52 (`b57230be...`). Every group3 row had 80 ANE calls, 30,720
rows, 0 fallbacks and 0 failed evaluations; every GPU-only row 0 calls;
cached 0 on every row; all checks pass.

| configuration                   | PPS    | mean ms | stdev ms | session spread | engine CPU s |
|---------------------------------|-------:|--------:|---------:|---------------:|-------------:|
| G: GPU-only, ab66af52           | 955.46 |  3938.8 |      2.1 |          0.06% |         0.06 |
| B: group3, 15063627             | 934.94 |  4025.2 |     24.9 |          1.48% |         1.28 |
| P: group3, ba7ea996             | 939.61 |  4005.2 |     20.6 |          0.73% |         1.27 |
| N: group3, ab66af52 (merge + spin) | 958.12 | 3927.8 |    2.7 |          0.10% |         3.65 |

Engine CPU is a mean over the 24 rows (N: 3.63 to 3.68 s, user 3.58).

Paired by round, the difference of session-mean prefill ms; "unflagged"
leaves out the rounds with a flagged session (r2, r6, r7), keeping r1, r3,
r4, r5 and r8:

| comparison | all 8: mean ms (%) | sd | SEM | sign | unflagged 5: mean ms (%) | sd | SEM | sign |
|------------|-------------------:|---:|----:|-----:|-------------------------:|---:|----:|-----:|
| N - G      |  -10.9 (-0.28%) |  1.5 | 0.5 | 8 of 8 negative |  -10.1 (-0.26%) |  0.9 | 0.4 | 5 of 5 negative |
| N - P      |  -77.4 (-1.93%) | 10.5 | 3.7 | 8 of 8 negative |  -77.1 (-1.92%) |  7.7 | 3.4 | 5 of 5 negative |
| N - B      |  -97.4 (-2.42%) | 20.2 | 7.2 | 8 of 8 negative |  -89.7 (-2.23%) | 16.4 | 7.3 | 5 of 5 negative |
| P - B      |  -20.0 (-0.50%) | 21.3 | 7.5 | 7 of 8 negative |  -12.6 (-0.31%) | 15.9 | 7.1 | 4 of 5 negative |
| P - G      |  +66.4 (+1.69%) | 10.2 | 3.6 | 8 of 8 positive |  +67.0 (+1.70%) |  8.0 | 3.6 | 5 of 5 positive |
| B - G      |  +86.5 (+2.19%) | 20.1 | 7.1 | 8 of 8 positive |  +79.6 (+2.02%) | 16.9 | 7.5 | 5 of 5 positive |

Per round, N - G was -10.3, -12.4, -11.1, -10.6, -9.8, -13.7, -11.0 and
-8.6 ms. The spread of session means within a configuration (sd / range,
ms): G 0.7 / 2.3, B 19.7 / 59.6, P 10.3 / 29.1, N 1.4 / 3.8.

What is and is not outside the session spread:

- N - G, N - P, N - B, P - G and B - G are each larger than the session-mean
  sd and range of either configuration and than twice their SEM, over all
  rounds and over the unflagged ones. The harness's pooled PPS lines agree:
  N against G +0.28% (session range 0.10%), against P +1.97% (0.73%),
  against B +2.48% (1.48%); B against G -2.15%, P against G -1.66%, all
  outside.
- P - B is not: 20.0 ms is about B's session-mean sd (19.7) and inside its
  range (59.6); over the unflagged rounds 12.6 ms is inside both and not
  beyond twice its SEM. The harness: P against B +0.50%, inside 1.48%. As in
  the morning (D), ba7ea996's gain over 15063627 is not confirmed by a formal
  run alone.

Result: the merge + spin build is 0.28% faster than GPU-only, 10.9 ms a
prompt, in 8 of 8 rounds, at about 3.6 s more engine CPU a prompt (3.65 s
against 0.06), and 1.97% faster than the build without the merge and the
spin (ba7ea996), 77.4 ms a prompt, 8 of 8 rounds.

Machine: AC power, no thermal or performance warning at start or end; load
averages 3.39 / 13.48 / 20.44 at the start and 4.69 / 5.46 / 8.75 at the
end. The run started after a quiet check (its samples are in the stage's
report, not in the result file): another agent session had finished its
builds before the run, and six samples in a row showed no compiler and 60 to
97% CPU outside the harness, with load averages still falling from that
session's builds. zoom.us was running (whether a meeting or a share
was active was not determined), and Spotlight was indexing. The load log
(`load_log` in `merge-hint-formal.json`, sampled every 30 s, one or two
samples a session) saw no compiler in any of its 39 samples. Three sessions
are flagged, each for more than 200% CPU outside the harness, all of them
group3 at 15063627: r2-B (239.9%, corespotlightd 176%), r6-B (220.4%,
corespotlightd 94%, PerfPowerServicesSignpostReader 40%) and r7-B (248.0%,
ChatGPT 36%, corespotlightd 25%, WindowServer 16%). Every unflagged session
stayed at or below 175%.

Two of the 96 answers end before the number, both r6 PLUM rows (r6-P and
r6-B) cut at the same 12 tokens ("#### Result of 31 + 11 / The"); every G
and N answer contains 42. The answer check is outside the harness's verdict
and neither row was rerun. oMLX was the same before and after.

## K. Confirm after the comment and test commits

Two later commits change comments and tests only: 2cc51f7d (HotExperts.cpp
and HotExperts.hpp, every changed line a comment) and a34da37f (the
hot-experts and metal-backend tests). build/splash from a34da37f
(`c9447769...`) differs from the measured b57230be by 140 bytes (LC_UUID,
the build identity string, which hashes the runtime sources, and the code
signature); its `__TEXT,__text` section hashes the same (`f0f668e1...`) and
`build/splash.metallib` is identical and was not relinked.

A confirm run of that binary, timing off, two GPU-only/group3 pairs, and a
repeat in mirrored order (`merge-hint-confirm-1.json`, `-2.json`), prefill
ms a session (mean of three rows) and N - G:

| pair | N       | G       | N - G  |
|------|--------:|--------:|-------:|
| c1   |  3973.4 |  3983.8 |  -10.4 |
| c2   |  4024.7 |  3985.3 |  +39.4 |
| c3   |  4161.1 |  4114.9 |  +46.2 |
| c4   |  3951.9 |  3959.7 |   -7.8 |

All checks pass, every N row with 80 calls, 30,720 rows, 0 fallbacks. The
confirm does not reproduce J: N was below G in two pairs of four. The machine
was not in J's state: GPU-only, which uses 0.06 s of CPU, ran 0.5% to 4.5%
slower than in J (c3-G 4.5%), a video call ran (avconferenced, coreaudiod),
WindowServer used about 40% of a core and other agent sessions ran; no
compiler was running at the start or in any 10 s sample (the first run waited
214 s for another job's build to end; load averages 15.8 / 27.2 / 18.5 at its
start). It shows what the build does on a machine that is not quiet, which I
says already; that the committed build behaves as the measured one rests on
the identical code section and kernel library, not on these timings.

## L. The shared expert on the ANE: feasibility

A microbenchmark (3ca415cd, `dev/benchmarks/moe_shared_ane_benchmark.mm`;
results in `results/moe-shared-ane-m1max-2026-12-07/`) asked whether the
35B's shared expert slice, about a tenth of a prefill chunk's expert passes
(1.77 ms a layer-step at 2048 rows, 1.49 at 1715), could run on the ANE
beside the GPU, one constant-weight FP16 program a layer (2048 channels by
2048 tokens), with an event boundary instead of a host step. Verdict:
IN-BETWEEN.

Timing holds on medians:

- net saving a layer-step (base command minus the split one) 1.40 to 1.82 ms
  at 2048 rows and 1.19 to 1.38 ms at 1715 rows padded, in each of four
  40-program runs (criterion 1.0 / 0.8 ms); single rounds went negative only
  in blocks where the machine's bursts moved the stand-in command itself by
  2.5 to 8%;
- the ANE job beside a busy GPU, median 2.21 to 2.23 ms (p90 2.29 to 2.32)
  against a window of 15.6 ms at 2048 rows and 13.1 at 1715; inside commands
  3.9 to 4.9 ms, longest 6.3;
- 40 of 40 programs load in one process, 2.6 s cold, 0.5 to 0.6 s warm, all
  binding one surface pair; after 20 s idle a later program's first
  evaluation still costs 1.9 to 6.4 ms more on an idle GPU, which commands do
  not show;
- the event boundary costs 0.15 to 0.20 ms a layer-step.

Projected per 3763-token prompt: 40 x (1.566 + 1.377) ms less 16 ms assumed
for a GPU pack and join that were not built = 101.7 ms (2.58% of 3942.9),
87.5 to 111.9 over the runs, against a ceiling of 113.5 to 115.6 ms (the
slice's own GPU cost less the same 16 ms).

The numeric criterion fails for the program as specified. It asks, on
layers 0, 20 and 39 and inputs S1 to S3, for an error against a double
reference of at most max(2 x the GPU's, 0.5%) (the GPU's is 0.33 to 0.35%),
at most 1% against the GPU, a worst row of 5% and a block error of 0.002.
The sigmoid form of SiLU fails S1 (1.63 to 2.51%) and S2 (0.73 to 1.20%);
the tanh form passes S1 (0.22 to 0.27%) and S2 (0.19 to 0.20%), but both
fail S3, rows of 1/16 unit RMS (sigmoid 15.5 to 24.3%, tanh 12.0 to 21.7%,
worst row up to 32.8%). The loss on small rows is an absolute precision
floor of the up and down branch in FP16, not the activation. A form beyond
the brief, a per-token scale input and a gain of 2^4 on the up branch (tanh),
brings S1 to S4 to 0.17 to 0.19% against the reference on all three layers,
with no non-finite value and an output headroom of at least 22; a token
scale alone leaves S3 at up to 1.4%, and a gain alone overflows S4 on layer
0. That form was measured against the reference only: not against the GPU,
not its worst row or block error.

A full path would still have to show: the scaled form's whole numeric
criterion, on real MoE input rows (no dump was supplied, so whether
production rows sit where S3 does is unknown); the GPU pack, with the
per-token scale, and the join, whose cost is assumed; the end-to-end prefill
effect with real routing, a full 40-layer two-chunk prompt and 40 more
buffer boundaries a chunk command; coexistence with the hot experts' use of
the ANE in the same window; and the memory of 40 loaded programs.

## M. Known limitations

A read-only review of ef7d665c found nothing blocking and five notes. The
first, in full:

> A hot layer's classify step does not run to its end: the buffer before it
> fails, it throws "invalid MoE tile count", or an earlier step of the
> command threw and halted it. The evaluate step is then skipped too, but
> the gather, cold-pass and following buffers are still committed. The cold
> pass computes every tile correctly, because the count is still as the
> grouping wrote it. Then `moe_merge_rows` runs on the grid and routes the
> previous hot layer on that scratch published (or the previous command's
> last hot layer) and copies that layer's ANE rows into this layer's expert
> output; the replay passes run that layer's leftover tile list. The result
> is finite but wrong rows in the combine, repeated for every later hot
> layer of the command. The old encoding left such a layer a complete,
> correct GPU pass. Today nothing consumes the output: the command fails and
> `finish()` marks the backend unhealthy, and the stale indices stay inside
> the same prefill arena scratch, so it is memory-safe. A never-written stage
> is zero-filled and dispatches nothing. Suggestion: correct the claim "a
> step that is skipped or fails leaves the layer to the replay passes as
> before": it holds for the evaluate step only. If failed commands should
> stay harmless, disarm on the GPU (zero the merge grid and the replay
> grids' y at the end of the replay), or put a layer serial in
> `MoeHotControl` that `moe_merge_rows` compares with a constant.

What was done (2cc51f7d, comments only): `HotExperts::add` records it as a
known limitation with both remedies, the stage's and the phase comments now
say that only the evaluate step, after a classify step that ran to its end,
leaves the layer to the replay passes, and `HotExperts.hpp` says the same.
Neither remedy is implemented. `runtime/metal/abi/MoE.h` and
`kernels/shared/moe.metal` still describe the stage without the limitation;
editing them would have relinked the kernel library.

The other four notes, and what was done:

2. The spin is a fixed 100 ms taken at the start of the wait. Where the GPU
   work between two hot layers exceeds it (a long history, a slower or
   shared GPU, hot layers far apart) every classify step burns 100 ms of a
   core and is still taken up late; on a saturated machine the spin loses
   (I). The comment's "1.7 times the longest wait" was 1.4 times. Done
   (2cc51f7d): the comment gives 71.2 ms and 1.4 times, and says what a
   longer wait costs; `HotExperts.hpp` says the spin assumes a free
   performance core, with J's figures and the reversal under load. Not done:
   dropping the spin for the rest of a command after a wait overran it.
3. The test fixture is 256 wide, so `moe_merge_rows` only ran one column
   part; a skipped evaluate step, a throwing classify step and the
   `SPLASH_MOE_ANE_TIMING=2` encoding were not exercised. Done (a34da37f): a
   512-wide case runs the merge with a grid two parts high (asserted) and
   compares each part's merged rows against the GPU baseline, beside a
   poisoned evaluation and with a poisoned group whose replay over both parts
   matches the baseline exactly. A merge whose second part reads the first
   part's columns, one whose every part writes the first, a grid one part
   high, and one column group read from its neighbour all fail it (the test
   of ab66af52 passed the first three); one staged row of one block taken
   from the row before does not (0.0991 against 0.0966). The hot-experts
   test passes plain and with `SPLASH_MOE_ANE_TIMING=1` and `=2`. Not done:
   an evaluate step throwing an exception that is not a `std::exception`
   (no fault hook allows it without a runtime change), a throwing classify
   step.
4. The pickup-spin test's lower bounds on the runner's CPU time (36 ms of a
   60 ms hold, 12 ms of a 20 ms spin) need a free core. Done (a34da37f): the
   comment says so, the upper bounds hold of every measurement, and a
   measurement short of a lower bound is taken once more before the case
   fails. This weakens the lower bounds to one of two measurements.
5. Stages are keyed by the address of the scratch's tile count and never
   erased, which is sound while the prefill arena lives as long as the
   runtime. Done (2cc51f7d): a comment says so.

Also: on the 512-wide fixture the ANE's expert rows are about 10% RMS off
the GPU's (0.063 to 0.097 of their norm), while the output's error stays
under 0.0004 because the experts add about 0.34% of its norm there; the
output bound of the hot-experts cases therefore says little of a merged row.
That was not investigated. The hot-experts test still fails under
`MTL_SHADER_VALIDATION=1`, as before (G).

## N. Not measured

- Timing with `SPLASH_MOE_ANE_TIMING` on for the merge + spin build on a
  quiet machine beside J; the probe rounds in I ran on a busy one.
- A quiet-machine confirm of the committed a34da37f binary (K ran on a busy
  machine), and any formal run with every core taken: the reversal rests on
  two sessions, one row and a controlled check.
- A sleep-then-spin variant (sleep until shortly before the expected end of
  the wait, then spin), which might keep the pickup at a fraction of the CPU.
- Prompts other than the three holdouts of 3763 and 3764 tokens, other hot
  profiles than 3x40, other machines; power and thermal behaviour over long
  runs.
- The number of command buffers a hot layer adds, at run time.
- The merge + spin build under ThreadSanitizer as a whole: the metal-backend
  behaviour cases passed under it; `make test-sanitizers-metal` was stopped
  inside its expert-store test.
- For L: everything listed at its end.
