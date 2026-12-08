# Qwen4-35B-A3B on an M1 Max: the time budget and one plan for speed

Prefill: 3763 tokens take 3938 ms (955.5 tokens/s); 99.67 % is GPU busy, 75.2
% of that quantized matrix products. Decode: a cycle takes 38.6 ms (target
step 81.5 %, draft 8.2 %, GPU idle 8.4 %); TPS follows tokens a cycle. Prefill
levers a prompt, theoretical ceiling then planned: CPU row shares of the dense
projections, 230 to 259 ms, 65 to 130 (485 to 528 with the ANE, its rate
unmeasured, none planned); the shared expert on the ANE, 130 to 141, 99; layer
39's unread work, 113, 92. Decode levers a cycle, bounds: verifying only
retained rows, 4.93 to 5.59 ms (oracle); the PLE wait, 1.42 to 1.56; the layer
break, 0.82 (8 pairs). The pickup spin: blocking there was measured slower, as
the runner wakes slowly; static splits joined with slack need no such spin.

## December 8 independent feature measurements

With adaptive decode, computing only consumed final-layer rows saved **88 / 240 ms** on the 3.76k / 8k prefill workloads. With read rows and per-layer decode buffers held fixed, shared-expert ANE execution saved **82 / 198 ms** and CPU input projection saved **105 / 218 ms** against their respective paired controls. CPU service measurements reversed the sign of the burst-probe forecast; the CPU option reserves roughly 3.6 GiB of host memory. On the 8k arithmetic prompt, CPU and ANE both answered 42, with zero of eight answers matching the baseline text exactly for each. ANE slowed down in one of eight rounds. The combined run verified in-process weight restoration.

Across seven equally weighted decode prompt classes, served TPS changed by +1.51% with cap8, +3.32% with probability floor 0.1, and +5.21% with per-lane breaks. The adaptive policy can change cycles and outputs. The separate fixed-grid replay selected 0.025, removed no rows in the seven classes, and measured −0.28% held-out pooled TPS against a +5% gate. [Paired PPS, TTFT, output equality, load and rollout guidance](results/m1max-features-2026-12-08/README.md)

## December 8 review and next experiment

The original sequence stopped at B1 under section 3.8. The next comparison isolates final-layer read rows (P1a) with the usual per-layer decode breaks. Section 3.6 retains the December 7 forecasts. The eight serving pairs below used one build, fixed verification width (`all`) and GPU-only MoE prefill. The formal comparison switched P1a and T1a together. [Serving report and paired measurements](results/m1max-b1-2026-12-08/README.md)

| Change | Original forecast | Gate | Observed paired mean | Budget decision |
|---|---:|---:|---:|---|
| P1a, 3,763/3,764 tokens | Save 91.7 ms | Save 46 ms | Saved 74.26 ms | 81% of forecast, median saving 91.28 ms |
| P1a, 8,008 tokens | Save 248.2 ms | Save 124 ms | Saved 261.26 ms | 105% of forecast, median saving 250.54 ms |
| T1a, coarser decode command buffers | 2.27% more throughput | 1.11% less time at equal work | Took 1.33% longer | Credit zero confirmed serving throughput gain |

Among pairs free of flagged load, the two lengths saved 53.56 and 254.23 ms and decode took 2.86% longer. Changing prefill alone improved all four pairs at each length, supporting attribution to P1a. Changing decode alone cut buffers per cycle from 44 to 5. The first-to-last GPU interval saved 1.418 ms, other intervals added 1.074 ms, and wall time fell by only 0.344 ms (0.94%). The initial 0.82 ms/cycle estimate overstated the recoverable time. Formal decode pair differences had a standard deviation of 3.99 percentage points against the original estimate of 0.74. Eight pairs across seven prompt types cannot establish a half-point shift or a per-type regression here. [Prefill switch comparison](results/m1max-b1-2026-12-08/prefill-diagnostic.json) · [Decode timing breakdown](results/m1max-b1-2026-12-08/decode-diagnostic.json)

1. **Validate the serving configuration first.** Fix `--decode-breaks layer` and compare only `--prefill-output-rows all` and `read` in one build. Use eight fresh-server pairs in alternating order, record actual load per request and prioritize `--verify-rows auto`. Keep the 46/124 ms gates at the two lengths. Include different content, a short prompt and a first request after 20 seconds idle. Count trimmed commands and fallbacks, then compare outputs, cache hits, TTFT, PPS and decode TPS. The real-model check matched carried state bitwise. All 12 commands with streamed experts took the full-row fallback, so budget zero there. [Real-model oracle](results/m1max-b1-2026-12-08/real-model-oracle.json)
2. **Evaluate decode independently.** Keep `lane` available for diagnostics. Any T1a retest should hold text, cycles and prefill policy fixed, repeat pairs within each prompt and report dispersion and time inside and outside the buffers against the original 1.11% gate. T2 starts with offline replay of per-cycle records. Its admission criteria remain at least +5% pooled throughput and at least −1% for each prompt type.
3. **Probe the shared expert on the ANE before CPU projections.** Once isolated P1a passes, use `read + layer` as the baseline. Check shared-expert numerics on real rows, measure GPU pack, join and fallback costs, then compare that switch alone against the 50/104 ms net-saving gates. For CPU projections, measure 256–320-row bursts beside a busy GPU, including wake-up and conversion, and set the gate to half the probe’s predicted gain. Both arms in this run had three-expert group3 disabled. Cumulative B2/B3 PPS and T2 TPS remain open until the individual contributions are measured.

## About this note

Measured on the night of 2026-12-07 on an Apple M1 Max (32 GPU cores, 64 GB,
GPU family 7), engine at commit 9bc6ce8b, model Qwen4-35B-A3B (40 layers, 10
of them attention; 256 experts, 8 a token plus a shared one) with the DFlash2
draft. Part 3 was unimplemented when the December 7 budget was written. The subsequent B1 results appear in the review above. Figures are marked measured (timed that
night), derived (arithmetic on measured figures), read (from the code, the
bundle or `dev/benchmarks/moe-ane-prefill.md`, "the notes") or inferred (and
by whom). MAC is a multiply-accumulate; a layer-step is one layer of one
command; GB is 10^9 bytes, GiB 2^30.
`results/speed-budget-m1max-2026-12-07/predictions.py` recomputes every
ceiling and prediction (output `predictions.out`; tables marked (script) are
its copies) from five raw records, kept with the experiment, not committed:

| raw record                          | sha256                                                             |
|-------------------------------------|--------------------------------------------------------------------|
| `qwen4-budget-prefill-m1max.json`   | `04e7f954324bc71c9ef93a8003c7849703207c91f524c116065ebc3c14aa2561` |
| `qwen4-budget-decode-m1max.json`    | `bd6a84ccecc9071407a09bec648f431ad91f0759adfdc7b54155d34752f78666` |
| `qwen4-expert-occupancy-m1max.json` | `d7186197deb4562e4dbcc94654265dc0ac3d60802899d772dbe597c19e477380` |
| `qwen4-unit-rates-m1max.json`       | `0862373ef79004ab2fe2e8e23286d24fcc5fc6845e3a13c316146cbd428587f9` |
| `size.json` (layer 39's operations) | `79d81474d837e3318af6698771fa81ff5a9ac52538098fcaa548fac96118c2bc` |

## Part 1. The budget

Prefill: the notes' harness, a fresh engine a session, a warm-up and three
measured prompts (20 sessions at 3763 or 3764 tokens, four at 8008). An
instrumented build of that commit stamped every command buffer's GPU start and
end and the host's steps on one clock, so a request is GPU busy + GPU idle +
host exactly. Class times come from sessions with each of a prompt's 2399
dispatches in its own buffer, scaled layer by layer to the unsplit buffers.
Decode: 343 runs of seven prompts (plus sampled variants), 400 tokens, at
temperature 0 except the default-sampling controls; a cycle (one draft pass,
one target verification step) is cut into 16 parts that sum to the decode
time. Both ran with `--max-memory 36G --ple-memory 215M` (decode controls
c-ple-off and o-auto excepted); a separate check recomputed both (1.3).

### 1.1 Prefill, GPU-only

Top level, ms a 3763-token prompt (measured, 9 prompts in 3 sessions):

| part                      |    mean |     min |     max |   sd |
|---------------------------|--------:|--------:|--------:|-----:|
| request                   | 3938.20 | 3935.47 | 3940.34 | 1.62 |
| GPU busy                  | 3925.24 | 3922.92 | 3927.27 | 1.33 |
| GPU idle                  |    3.75 |    3.69 |    3.79 | 0.03 |
| host on the critical path |    9.21 |    7.39 |   10.77 | 1.30 |

That is 955.5 tokens/s: GPU busy 99.67 %, idle 0.10 % (78 gaps of 48 us
between 80 layer buffers), host 0.23 %. The unmodified binary takes 3938.66
ms. GPU time by class (measured split, scaled; a step is a layer-step):

| class                             |      ms | % of busy | steps | ms a step |
|-----------------------------------|--------:|----------:|------:|----------:|
| expert gate-up (shared inside)    |  836.50 |     21.31 |    80 |    10.456 |
| GDN input projection 2048>12544   |  766.47 |     19.53 |    60 |    12.775 |
| expert down (shared inside)       |  433.41 |     11.04 |    80 |     5.418 |
| attention itself (sparse read)    |  399.64 |     10.18 |    20 |    19.982 |
| attention projections, in and out |  274.74 |      7.00 |    20 |    13.737 |
| GDN output projection 4096>2048   |  253.47 |      6.46 |    60 |     4.224 |
| GDN recurrent scan                |  218.97 |      5.58 |    60 |     3.649 |
| hyper-connection down 8192>256    |  202.91 |      5.17 |    80 |     2.536 |
| hyper-connection up 256>8192      |  182.89 |      4.66 |    80 |     2.286 |
| 18 smaller classes                |  356.24 |      9.08 |       |           |
| sum = GPU busy                    | 3925.24 |    100.00 |       |           |

Groups (derived): the experts 1269.90 ms (32.35 %, 15.87 ms a layer-step) and
the af8g64 projections of all kinds 1680.48 ms (42.81 %), together 75.2 %, at
3.16e12 to 3.80e12 MAC/s. By layer kind (measured): the 60 GDN layer-steps
take 2713.69 ms (69.13 % of busy), the 20 attention layer-steps 1187.32 ms
(30.25 %). At 8008 tokens the request takes 8917.11 ms (898.0 tokens/s):
attention itself is 1396.7 ms (15.71 % of busy) against 399.6 (10.18 %), and
the rest less QSA 0.924 ms a token against 0.928 (derived). Attention itself
costs 12.66, 32.90, 45.48 and 53.66 ms an attention layer and 2048 rows at
positions 0 to 6144 (derived): all growth with length is the attention read.

With group3, 3 hot experts a layer on the ANE (measured), the request takes
3929.16 ms (-9.05 against GPU-only; 3927.75 in the unmodified binary, -10.91),
GPU busy 3900.66 ms (-24.58), GPU idle 18.78 ms (+15.03) and the engine 3.65 s
of CPU against 0.06. The cold expert passes fall by 23.63 ms. Of group3's
18.78 ms of GPU idle, 12.03 are around the classify step (150 us a step), 3.63
around the merge and about 3.1 ordinary gaps. An evaluate step takes 5.39 ms
and ends 10.23 ms before its cold buffer on all 80 steps.

### 1.2 Decode

TPS by prompt (measured): auto is `--verify-rows auto` as served, 15 runs; all
is `--verify-rows all`, always 8 rows, 9 runs; plain is without the draft:

| prompt    | tokens |   auto |   sd | tok/cycle | ms/cycle |    all | plain |
|-----------|-------:|-------:|-----:|----------:|---------:|-------:|------:|
| code      |     75 | 119.25 | 4.78 |     4.553 |    38.19 | 113.68 | 39.91 |
| prose     |     63 |  67.55 | 2.92 |     2.470 |    36.60 |  70.30 | 39.88 |
| steps     |    142 | 151.98 | 5.52 |     6.206 |    40.85 | 153.45 | 40.00 |
| think     |    141 | 162.49 | 4.47 |     6.597 |    40.61 | 160.33 | 40.09 |
| prose_zh  |     54 |  52.16 | 1.60 |     1.877 |    35.99 |  53.89 | 39.95 |
| ctx_short |    332 |  67.18 | 2.55 |     2.471 |    36.79 |  70.18 | 39.42 |
| ctx_long  |   3817 |  62.20 | 1.77 |     2.433 |    39.12 |  62.64 | 37.10 |

Without the draft a token costs 25.0 ms. auto against all runs from +4.9 %
(code) to -4.3 % (ctx_short), mean -0.97 %. A cycle in parts (measured; 1828,
1785 and 8379 cycles; no draft is the plain session):

| ms a cycle                                |   auto |    all | no draft |
|-------------------------------------------|-------:|-------:|---------:|
| host between GPU work                     |  0.316 |  0.343 |    0.563 |
| Metal and wake-up latencies               |  0.445 |  0.429 |    0.311 |
| GPU: draft pass (about 105 dispatches)    |  3.149 |  3.110 |        0 |
| GPU: target verification step             | 31.487 | 31.479 |   22.714 |
| GPU idle: draft end to the target step    |  0.086 |  0.061 |        0 |
| GPU idle: waiting for the PLE host stage  |  1.420 |  1.560 |    0.157 |
| GPU idle: between the target's 42 buffers |  1.721 |  1.684 |    1.602 |
| sum = decode time a cycle                 | 38.625 | 38.665 |   25.348 |

Under auto 7.44 rows a cycle were verified, 3.06 retained: 58.9 % rejected
(all: 60.8 %). Target GPU ms by rows (medians): 1: 22.53 (p-plain, no draft),
2: 25.81, 4: 27.71, 6: 29.38, 8: 31.67, 16: 46.34. By class (split times
measured; less per-dispatch excess, so derived; dispatches at 8 rows):

| class                  | disp. | 8 rows, ms |     % | 1 row, ms |     % |
|------------------------|------:|-----------:|------:|----------:|------:|
| expert passes          |    80 |      11.68 | 37.31 |     5.777 | 25.09 |
| GDN mixer              |    90 |      6.309 | 20.15 |     4.932 | 21.41 |
| hyper-connection reads |   400 |      4.684 | 14.96 |     4.672 | 20.29 |
| output head            |     7 |      1.836 |  5.87 |     1.296 |  5.63 |
| stream norms           |    81 |      1.740 |  5.56 |     1.617 |  7.02 |
| attention projections  |    20 |      1.195 |  3.82 |     1.063 |  4.62 |
| attention read (KV)    |    20 |      1.089 |  3.48 |     1.178 |  5.12 |
| 10 smaller classes     |   282 |      2.773 |  8.86 |     2.495 | 10.83 |
| sum                    |   980 |      31.31 | 100.0 |     23.03 | 100.0 |

The draft step, 3.087 ms in 105 dispatches: output head 1.177 ms (38.1 %), MLP
0.593, ring attention read 0.378, selector 0.279, mixer 0.278, attention
projections 0.264, rest 0.118. The same essay at 63, 332 and 3817 prompt
tokens (measured): 67.55, 67.18 and 62.20 tokens/s under auto; target step
30.56, 31.15 and 32.81 GPU ms, of it the attention read 0.733, 1.014 and
2.454; draft step 3.006, 3.217 and 3.539 GPU ms.

### 1.3 The check's corrections and the method's uncertainty

Every headline table reproduced from the raw logs. Corrections, applied here:
the 75.2 % is not one kind of tile (experts run a 32-row tile, projections
64-row tiles); the code row is 4.553 tokens and 38.19 ms a cycle; without the
layer break target GPU time rises 0.57 to 0.63 ms; 52 of the 343 runs were
disturbed; like for like the 8- and 1-row target steps are 31.31 and 23.03 ms.

Uncertainty, as the method states it. Prefill requests: session means agree
within 1.76 ms, 2.38 ms in the unmodified build, 3.71 ms at 8008 tokens.
Prefill classes: three layouts and the isolated kernels agree within 0.3 % on
the five largest classes, 1 to 3 % on the hyper projections, 4 to 7 % on
sub-millisecond operations. Decode: as served the text differs from run to run
(cv 2.8 to 4.3 % a prompt); under all, the same text and cycles repeat to
-0.15 % (sd 0.74 %, 21 pairs); large classes are good to 1 to 2 %. The decode
cycle budget (1.2) includes its disturbed runs; without them a cycle is 37.914
ms (auto, 9 runs) and 38.390 ms (all, 7 runs), the shares within 0.5 points.
In prefill the one run that moved (pa PLUM, +57 ms busy) feeds no figure.

## Part 2. Sizing

### 2.1 Dead work in layer 39

Verdict (read; sizes derived from the logs): in each prefill command layer
39's output path runs for every row and is read for one row a lane, by the
CPU's finiteness check and, in the prompt's last command, the head. The draft
reads layers 19 to 35, and all state carried to later commands and to decode
is written before or beside that path. The mechanism that plans the last layer
for read rows (`QwenTarget::planOutputRows`) is called only by the other
target. Scaled GPU ms, by command of the 3763-token prompt and by prompt:

| part of layer 39                    |  cmd 1 |  cmd 2 |    3763 |    8008 |
|-------------------------------------|-------:|-------:|--------:|--------:|
| A1 attention read                   | 12.667 | 27.068 |  39.735 | 139.545 |
| A2 attention output projection      |  4.573 |  3.878 |   8.451 |  17.870 |
| A5 experts                          | 17.716 | 15.102 |  32.818 |  69.457 |
| A3 A4 A6 A7 hyper reads, router     |  7.514 |  6.480 |  13.993 |  29.567 |
| B1 input projection, query segment  |  9.087 |  7.692 |  16.779 |  35.526 |
| B2 QSA score, select, block lists   |  0.000 |  0.980 |   0.980 |   4.269 |
| A + B                               | 51.556 | 61.201 | 112.757 | 296.234 |

Where it is used the mechanism skips A; nothing skips B. A + B is 2.86 % of
the request at 3763 tokens, 3.32 % at 8008: free, prompts would run at 983.7
and 928.9 tokens/s (derived). Bit-exactness: carried state cannot change,
written outside A and B. For the read row the attention read is bitwise equal
and the projections are if the plan keeps the chunk's configuration at its own
rows (a repo test covers each; read, not run), and norms, router and route
select do not depend on other rows. The experts are not if the plan shrinks: a
plan of read rows selects the 8-row tile, which sums in another order
(next-token KL about 1e-8 for the other target; read).

### 2.2 Expert tile occupancy

The engine's trace mode wrote every layer's tile list for the same prompts
(measured; at 3763 tokens two sessions gave identical lists; 8008 is one):

| pooled over three prompts       |        3763 tokens |        8008 tokens |
|---------------------------------|-------------------:|-------------------:|
| experts with rows, a layer-step | 187.7 (105 to 242) | 177.4 (101 to 242) |
| routed tiles, a layer-step      |              585.5 |              608.2 |
| rows / row slots, routed, %     |              80.34 |              82.21 |
| route-rows in tails, %          |              14.72 |              13.25 |
| top 3 / 16 / 32 experts, %      | 14.8 / 46.2 / 66.5 | 15.6 / 48.7 / 69.7 |

The fit (derived): the two expert passes of a layer-step cost 7.00 us a tile
plus 5.16 us an 8-row fragment (R2 0.99955, residual sd 0.030 ms on a 15.9 ms
mean; mean error +0.002 ms at 8008 tokens). Time follows neither tiles nor
rows alone: of a 3763-token prompt's 1272.7 ms of passes, 361.0 ms go with
tiles and 911.7 ms with fragments. A third term, experts with rows, fits a
little better (4.61 us a tile) but is too correlated with tiles to separate.
Tails (an expert's last tile, under 32 rows) are 31.49 % of routed tiles and
hold 14.72 % of route-rows. Time above every row in a full tile: 102.8 ms a
prompt by the fit, 85.1 ms with the third term, 192.7 ms at 8008 tokens.

N fixed hot experts a layer by capacity in rows a command (derived, the
classify rule applied): % of a 3763-token prompt's route-rows, then ms of
fitted GPU pass time. Capacity binds: 0.85 % of route-rows a hot expert at 128
rows. The shipped profile's 26.5 ms agrees with the measured 26.4:

| N a layer |          128 |          256 |          512 |    unlimited |
|----------:|-------------:|-------------:|-------------:|-------------:|
|         3 |   2.55, 26.5 |   5.10, 53.0 |  9.76, 101.8 | 14.24, 149.4 |
|         8 |   6.80, 70.7 | 13.53, 140.8 | 23.29, 244.0 | 28.99, 305.1 |
|        16 | 13.57, 141.1 | 25.96, 271.2 | 35.12, 369.3 | 44.73, 472.3 |

### 2.3 Unit rates

The ANE beside a busy GPU, by form and width (group3 measured; the dense form
read from section L and its result files `run-1.json` and `run-2.json`; MAC/s
derived; 3,145,728 MAC a row of one expert):

| ANE program               | rows |  ms a call |              MAC/s |
|---------------------------|-----:|-----------:|-------------------:|
| hot experts, 3 x 128 rows |  384 |      3.883 |            3.11e11 |
| shared expert, dense      |  128 |       0.79 |            5.08e11 |
|                           |  384 |       0.99 |            1.22e12 |
|                           | 1024 |       1.48 |            2.18e12 |
|                           | 2048 |       2.22 |            2.90e12 |
| the same, inside commands | 2048 | 3.9 to 4.9 | 1.31e12 to 1.65e12 |

The engine's conversions are scalar loops on the evaluating thread, 1.92 us a
row in and 1.90 us out at 2048 columns (measured); in series with the dense
call they would cut 2.90e12 to 6.4e11 (derived). The CPU, `cblas_sgemm` on
fp32 weights (measured): 1.03e12 MAC/s on the GDN input shape alone and
9.48e11 beside a busy GPU; 8.58e11 and 8.17e11 on the expert shape; flat from
2 threads on, and the GPU benchmark beside it not slowed (-0.03 %). Upper
bounds: weights already fp32 and resident, no gather, scatter or
synchronisation. The GPU, two processes against one (measured): two copies of
the GDN input projection benchmark took 168.6 and 169.0 s against 84.9 s
alone, 1.005 to 1.007 times one process's throughput. Matrix work of a
3763-token prompt (derived): 1.0397e13 MAC, of it projections 6.14e12 and
experts 4.26e12 (the shared expert 4.73e11); group3's 30,720 rows are 9.66e10
MAC, 0.93 %.

### 2.4 Decode bounds

The 23.03 ms of a 1-row target step (derived; 806 dispatches, 2.92 GB of
weights read): weight traffic at 343 GB/s 8.5 ms (37 %), a floor of 4 us a
dispatch 3.2 ms (14 %), arithmetic and latency above both 11.3 ms (49 %).
Seven more rows add 8.28 ms and 174 dispatches (derived): experts +5.90 ms (71
%), the rest +2.38. The two idle items (measured): the PLE host stage reads
table rows from the SSD while the GPU waits 1.42 to 1.56 ms a cycle (0.02 ms
with every row cached, so it is read latency), and the command buffer break
after every layer leaves 1.68 to 1.72 ms a cycle of gaps.

Policies on the instrumented always-8 session, i-all (script). rej. % is its
share of rows rejected; oracle is the same cycles each verifying only the rows
it retained, at the measured cost by rows, in tokens/s and as a gain in %, as
are the last three: 1 as 2 is the oracle with its derived 1-row cost set to
the 2-row cost; no lane leaves every rejected row in the step as a row of no
lane, saving at most its expert passes (T2); fixed N is the best N if a cycle
retained min(retained, N), an upper bound, at the prompt's mean 8-row period
plus the cost by rows (counting rows retained, 799 of think's 800 tokens):

| prompt    | rej. % | i-all | oracle | gain % | 1 as 2 | no lane |  fixed N |
|-----------|-------:|------:|-------:|-------:|-------:|--------:|---------:|
| code      |   46.8 | 111.1 |  124.5 |  +12.1 |  +11.2 |    +9.0 |  8: +0.0 |
| prose     |   67.5 |  67.6 |   80.4 |  +18.9 |  +16.7 |   +13.4 |  4: +6.4 |
| steps     |   24.8 | 153.3 |  162.0 |   +5.7 |   +5.6 |    +4.5 |  8: +0.0 |
| think     |   22.6 | 162.8 |  171.7 |   +5.4 |   +5.2 |    +4.2 |  8: -0.1 |
| prose_zh  |   75.4 |  53.1 |   66.1 |  +24.5 |  +19.3 |   +15.9 | 4: +11.0 |
| ctx_short |   67.1 |  69.3 |   82.5 |  +19.0 |  +16.8 |   +13.5 |  4: +7.6 |
| ctx_long  |   68.6 |  60.4 |   71.1 |  +17.6 |  +15.4 |   +12.5 |  4: +7.5 |
| pooled    |   60.8 |  81.1 |   94.9 |  +16.9 |  +14.6 |   +11.9 |          |

The oracle removes 4.93 to 5.59 ms a cycle (12.8 to 14.5 %). 4.81 of the 5.59
ms come from cycles that retain 1, 2 or 3 rows, whose costs are derived (1
row, 21.8 % of cycles) or medians of 7 and 4 cycles; and it bounds only rules
of at most 8 rows, where 8.1 % of cycles retain all 8. Levers of a cycle
(script). They overlap and do not add; "above both" is time above weight
traffic at 343 GB/s and a floor of 4 us a dispatch, a bound and not a saving:

| lever, of a 38.6 ms cycle      |   ms a cycle |            % |    basis |
|--------------------------------|-------------:|-------------:|---------:|
| T1a layer break, by accounting | 1.68 to 1.72 |   4.4 to 4.5 | measured |
| T1a layer break, removed       |         0.82 |          2.1 |  derived |
| T1b PLE wait, whole            | 1.42 to 1.56 |   3.7 to 4.0 | measured |
| T1b PLE wait, rows cached      |         0.75 |          2.0 | measured |
| T1c steps over 8 rows, gross   |         0.35 |          0.9 |  derived |
| T1c steps over 8 rows, net     |         0.27 |          0.7 |  derived |
| T2 rows as the oracle picks    | 4.93 to 5.59 | 12.8 to 14.5 |  derived |
| T2 rejected rows of no lane    |         4.10 |         10.6 |  derived |
| T3 expert passes, above both   |         6.29 |         16.3 | inferred |
| T3 dense projections, the same |         1.92 |          5.0 |  derived |
| T3 hyper down, the same        |         1.74 |          4.5 |  derived |
| T3 dispatch floor, 1085 x 4 us |         4.34 |         11.2 |  derived |
| T3 stream norms, whole         |         1.74 |          4.5 | measured |
| T3 table preparation, whole    | 0.38 to 0.64 |   1.0 to 1.6 | measured |
| ANE or CPU: the anchor row     | 1.00 to 1.20 |   2.6 to 3.1 |  derived |

## Part 3. The design

### 3.1 Findings that shape it

- F1. Prefill is bound by GPU arithmetic (99.67 % busy; two processes get 1.00
  times one's throughput): scheduling is worth at most 0.33 %.
- F2. Other units' rates (2.3): the ANE's depends on the form, 3.11e11 MAC/s
  on hot experts and 1.31e12 to 1.65e12 on a dense 2048-row call inside
  commands; the CPU does 8.17e11 to 9.48e11 on fp32 weights beside a busy GPU
  without slowing it (a hot loop at 2048 rows; not bursts or share widths).
- F3. Decode is one dependency chain a cycle, bound by weight traffic and
  per-dispatch cost; 59 to 61 % of the rows it verifies are rejected.
- F4. The pickup spin exists because the classify step is a GPU to CPU to GPU
  round trip without slack, and this Mac's runner wakes slowly (3.7).

### 3.2 Principles

1. Every lever has a ceiling from the budget before it is built; stages are
   bundles, compared in one protocol that reports PPS and TPS together.
2. Other units get only dense, static, wide work, joined with slack, at splits
   fixed before serving, so that a prompt's bits do not follow timing.
3. The hot-expert path gets no more work (2.2): the ANE runs that form at
   1/9.3 of its dense rate call against call, 1/5.9 to 1/7.4 by job (derived).

### 3.3 Prefill stages

- P1a. Layer 39 for the read row; a change to the layer, not wiring (read):
  `planOutputRows` is called by the other target only, `Qwen4ExpTarget` gives
  its mixer no residual rows, and read rows are compacted, so the mixes,
  routing, experts and the row the runtime reads need row views or gathers,
  and part B a plan per segment. Ceiling (derived): 112.8 ms (2.86 %) at 3763
  tokens, 296.2 (3.32 %) at 8008. Planned: part A less one 64-row tile a
  command, 91.7 and 248.2 ms. Bit-exactness as in 2.1.
- P1b. The hyper down projection's plan takes split S2 at 2048 rows (1.3178
  ms) where S1 takes 1.2255 in the isolated benchmark (measured): 7.4 ms a
  3763-token prompt (0.19 %), 22.2 (0.25 %) at 8008. In situ the kernel is 3.1
  % slower and nothing was tried: planned 0 until checked.
- P2. The CPU as a dense producer: a row share of the GDN input and attention
  input projections by `cblas_sgemm` on fp32 weights beside the GPU's rows.
  Against the GPU's 3.75e12 to 3.80e12 MAC/s its share is 17.7 to 20.2 %: a
  theoretical ceiling (script; before fork, join, conversion and slack) of 170
  to 191 ms at 3763 tokens for the two inputs, 230 to 259 for all four on 5.18
  GB of weights. The outputs cannot pay inside one operator: the CPU's 0.75 to
  0.85 ms of a 4.22 ms step is under the 1.2 ms of slack and boundary.
- P2, planned (derived; whole 64-row tiles, 1.0 ms of slack, 0.2 ms of
  boundaries): 65 to 130 ms a prompt at 3763 tokens (1.7 to 3.3 %), 162 to 276
  at 8008. The top assumes the hot loop's rate, a fork taken up at once and
  free conversions, none measured. The runner spins 5 ms and then sleeps
  (read), so it is asleep at every fork; section H measured that here as a
  step taken up 0.39 to 0.49 ms late and work 1.6 times as long, and the
  bottom divides the rate by 1.6. Scalar conversions in series cut the top to
  81.3 ms (script): vectorised ones belong to the stage. A probe without an
  engine change sets the figure and its stop line: `cblas_sgemm` in bursts at
  the share widths (256 to 320 rows, 10 ms on, 39 off, from a thread that
  sleeps between) beside the GPU benchmark. The fp32 copies must hold the
  half-rounded values the GPU's tile computes with (read): a numeric gate.
- P2, a wider window, a study (the review's proposal; script, theoretical). If
  a prompt's chunks advanced layer by layer in one command, as the engine's
  prefill group does (read; unchecked for this target), a chunk's GDN input
  rows would have 41 to 49 ms, not 12 to 14, and the CPU could take 41 to 61
  %: 300 to 454 ms at 3763 tokens (7.6 to 11.5 %) for 4.3 to 4.6 s of CPU, 633
  to 958 at 8008, in one command of 3.5 to 8 s that others wait behind.
- P3. The ANE as a dense producer in section L's scaled FP16 form, by the
  event hand-off the tree has for another target's dense FFN (read,
  `ops::AneFfn`, `ane::Handoff`): GPU kernels pack the rows and join the
  result, a shared event orders the ANE between, no host thread wakes, a
  status word is checked, a failed command reruns on the GPU. First the shared
  expert, whole: 130 to 141 ms of GPU a 3763-token prompt (three estimates),
  297 at 8008. Section L timed its program with an event boundary and projects
  a net 101.7 ms (87.5 to 111.9 over its runs), the ANE's effect on the GPU
  included, after an assumed 16 ms for a GPU pack and join not built. Over the
  39 layers P1a leaves: 99.2 ms, 208.8 at 8008, B2's planned figure once such
  kernels replace the 16 ms by a measured cost. A host step would take 16.4 to
  17.4 ms after a slept runner, past the windows of 15.6 and 13.1 (script).
- P3, row shares of the four projections, same hand-off. Theoretical ceilings
  at 3763 tokens (script; before pack, join, conversion; rates simply added,
  though the three never ran together): 334 to 394 ms with the ANE at its
  in-command rate, 485 to 528 with the CPU; the call alone (2.90e12) gives 562
  and 653, an outer bound no path reaches. No program of a projection shape
  exists, and shares are narrow (444 to 621 of 2048 rows): no gain is planned.
  Six probes, no engine change, gate it: the ANE's rate at these shapes and
  widths, alone and beside the GPU; pack and join; numerics on real rows;
  program memory and load time; three units at once; sustained load.
- P1c, P4: studies, ceilings only. Expert tiles (2.2): if the 361 ms that go
  with tiles are an expert's weights read again per 32-row tile (the lead's
  inference), two full tiles of a routed expert sharing one read would save 64
  to 98 ms over 13,978 pairs (1.6 to 2.5 %). The attention read, the one cost
  growing per token (10.18 % of busy at 3763 tokens, 15.71 % at 8008), and the
  GDN scan (5.58 and 5.22 %): what binds in either is unmeasured.

### 3.4 The row-split operator and its two hand-offs

- Form. A dense projection becomes one operator over GPU | ANE | CPU rows; the
  ANE's go by the event hand-off (P3), the CPU's by a host step. Splits are
  fixed per shape, build and Mac, from a cost table made offline or at load:
  whole 64-row tiles off the end of the GPU's range, as many as the other unit
  finishes a set slack before the GPU ends. Following each join's slack would
  change carried state's bits from run to run, outside any numeric gate.
- Fork and join. A host step beside the next buffer starts the CPU on rows in
  shared memory as the GPU starts its own; the consumer's buffer commits once
  the step returns, a wait that with slack seldom blocks. No merge kernel: a
  projection row is a whole number of 128-byte lines in a shared arena, and
  the rule for writes beside a host step is by line (read).
- Guard and fallback. The hot stage's serial guard (c0f3bbc1, d070ef87)
  carries over. The only fallback is every row on the GPU, logged: where a
  unit or table entry is missing, and from the next graph on after a join
  blocked; a graph is built once a command, so a join that loses slack
  mid-command holds the GPU to its end. The split returns as `AneFfn`'s
  breaker does, by one probe after a pause (read). An ANE result is joined
  only after its status check; a failed one reruns the command on the GPU.

### 3.5 Decode stages

- T1a. No command buffer break after every layer of a short step. Family 7
  breaks after every layer to leave display work room between long prefill
  layers (read, `QwenTarget.hpp:725`), whatever the step: a decode cycle's
  target step is 42 buffers, not 3. Removed for decode (measured): -2.22 %
  decode time on the same text and cycles (8 pairs on code, prose, steps and
  ctx_long, -1.10 to -3.23 %), 0.82 ms a cycle (derived; 0.64 to 1.13 by
  prompt, applied to all seven): gaps -1.63 ms, target GPU time +0.60, PLE
  wait +0.15, draft +0.04. The condition should test a step's expected
  duration: a long multi-lane step may still need the gap. Bit-exact.
- T1b. The PLE wait. With the same text run again under always 8, its rows
  then cached: -1.99 % (0.755 ms a cycle as the mean of 21 pairs, 0.84
  weighted by cycles; -3.96 to +0.24 %; measured). New text has its rows on
  the SSD, and a cache short of the whole table cannot hold them; the whole
  table in memory (-2.58 %) decides nothing: an unchanged control shows -2.03
  %, and the run reported memory pressure. Only 16 of a step's 128 ids are
  known before the draft pass ends, so ordering cannot remove the wait. The
  rest is read latency, not decomposed: a row's read has its median in the
  0.51 to 1.02 ms bucket (measured); the readers' rate implies 0.14 ms (read).
  No gain is planned before new text is measured with the read's parts timed.
- T1c. Steps over 8 rows under auto: 47 of 1828 cycles ran 13 to 16 rows at
  +9.3 to +13.5 ms with the prompt held (16 rows: +13.6 by pooled medians) and
  returned 23 tokens past the eighth row: 0.89 % of decode time gross, 0.69 %
  net (derived), nearly all on steps, think and code (3.31, 3.15 and 1.52 %).
  The cost table prices a row at 0.84 ms where 1.0 to 1.1 is measured. It
  ships with T2, whose rule holds a lane to a draft's block.
- T2. Rows chosen with this cycle's information. Today they are fixed before
  the draft pass from the last cycle's chances (read) and correlate with rows
  retained at +0.04 to +0.18 on prose, prose_zh, ctx_short and ctx_long, +0.26
  to +0.45 on code, steps and think (derived). The step cannot follow the
  draft: it sizes the draft's rows, and the target part is encoded beside it
  (read). But `draft_verify_rows` already takes a floor: a row estimated under
  it is a row of no lane, which routes no expert (read; on only where experts
  stream). T2 is that floor for this target, host policy only; a row is
  admitted by its own estimate and the rows ranked above it, never by its own
  draws, so sampled lanes stay exact. A row cut saves at most its expert
  passes, 5.90 of the 8.28 ms seven rows add: 4.10 ms a cycle, +11.9 % if
  every rejected row were cut (derived). The oracle's +14.6 to +16.9 % is for
  rows not run at all; `CostLine`'s replays on other models gave 0.6 to 2.8 %
  (read): expect single digits. First measure, by the forced-step hook: cycles
  forced to 1, 2 and 3 rows; 8-row cycles under a floor; under always 8 each
  cycle's estimates, rows and retained rows, and the target token's rank among
  the draft's candidates (what the tree itself loses). Then replay the rule at
  those costs; enable it only if that predicts +5 % pooled against always 8
  and no prompt kind below -1 % (my threshold).
- T3. Kernel choices, sized with existing tools first (bounds in 2.4; no
  saving claimed). No stage sizes the draft's head (1.18 ms a cycle), the
  turnaround between cycles (0.76 ms) or, at the default temperature, the
  sampling kernels (0.65 ms a cycle against 0.035).

### 3.6 Predictions by build

B0 is 9bc6ce8b as served (GPU-only prefill, `--verify-rows auto`). B1 = B0 +
P1a + T1a, and P1b if its in-situ check passes. B2 = B1 + the shared expert on
the ANE and, if T2's replay passes its gate, T2 with T1c. B3 = B2 + P2 on the
two inputs, at its probe's figure. The shared expert comes before P2: 0.23 GiB
against 3.57, a program built and timed, a hand-off in the tree. The ANE's row
shares join no build before their probes. Prefill (script): ms saved a prompt
against B0, tokens/s and gain as planned, then the same for the theoretical
ceiling of the same levers: P1a and P1b whole, the shared expert's GPU cost
over 39 layers, all four projections shared with the CPU at 9.48e11 less layer
39's part and, in the last row, with the ANE at 1.65e12 too. Ceilings leave
out fork, pack, join, conversion, slack and the surviving row or tile, and add
the units' rates. GiB is the weights held (read from the bundle's files and
shapes; K/V, arenas and state not counted), under a `--max-memory` of 36:

| build               |  ms |   PPS |    % | ceiling |  PPS |     % |   GiB |
|---------------------|----:|------:|-----:|--------:|-----:|------:|------:|
| B0 at 3763          |   0 | 955.5 |      |         |      |       | 21.82 |
| B1: P1              |  92 |   978 | +2.4 |     120 |  986 |  +3.1 | 21.82 |
| B2: + shared expert | 191 |  1004 | +5.1 |     258 | 1022 |  +7.0 | 22.06 |
| B3: + P2, low       | 256 |  1022 | +7.0 |         |      |       | 25.63 |
| B3: + P2, high      | 321 |  1040 | +8.9 |     512 | 1098 | +14.9 | 25.63 |
| every row share     |     |       |      |     775 | 1190 | +24.5 | 29.29 |
| B0 at 8008          |   0 | 898.0 |      |         |      |       | 21.82 |
| B1: P1              | 248 |   924 | +2.9 |     318 |  931 |  +3.7 | 21.82 |
| B2: + shared expert | 457 |   947 | +5.4 |     608 |  964 |  +7.3 | 22.06 |
| B3: + P2, low       | 619 |   965 | +7.5 |         |      |       | 25.63 |
| B3: + P2, high      | 733 |   978 | +9.0 |    1147 | 1031 | +14.8 | 25.63 |
| every row share     |     |       |      |    1703 | 1110 | +23.6 | 29.29 |

B3's two rows are P2's range. With the least shared-expert estimate and the
ANE at 1.31e12 the last three ceilings are 247, 502 and 723 ms at 3763 tokens.
The whole PLE table in memory would add 11.71 GiB: 33.53 beside B0, 37.34
beside B3. Decode (script): B0 to `+ T1b` are tokens/s as served; B1 low is
T1a at its smallest pair, planned at its mean; `+ T1b` adds the gain measured
with the rows cached (repeated text, always 8): a bound, not planned. The last
two are B2's bounds in % over always 8, like for like on the instrumented
always-8 cycles (-3.9 to +1.6 % off the served session by prompt): T1a with
every rejected row a row of no lane, and T1a with the oracle; pooled +14.6 and
+19.9 %. Neither holds T1b; T2 has no planned figure before its replay:

| prompt    | B0 tok/s | B1 low | planned | + T1b | no lane % | oracle % |
|-----------|---------:|-------:|--------:|------:|----------:|---------:|
| code      |    119.2 |  120.6 |   122.0 | 124.1 |     +11.6 |    +14.8 |
| prose     |     67.6 |   68.3 |    69.1 |  70.6 |     +16.2 |    +22.0 |
| steps     |    152.0 |  153.7 |   155.4 | 157.7 |      +6.8 |     +8.1 |
| think     |    162.5 |  164.3 |   166.2 | 168.1 |      +6.6 |     +7.9 |
| prose_zh  |     52.2 |   52.7 |    53.3 |  55.3 |     +19.0 |    +28.0 |
| ctx_short |     67.2 |   67.9 |    68.7 |  70.4 |     +16.4 |    +22.1 |
| ctx_long  |     62.2 |   62.9 |    63.6 |  64.6 |     +15.1 |    +20.5 |
| mean, %   |          |   +1.1 |    +2.3 |  +4.4 |     +13.1 |    +17.6 |

### 3.7 The scheduling model, and the spin question

One model serves both phases: work leaves the GPU only where its rows are
known at graph build, wide enough for the unit's rate to hold, and needed late
enough for the join to have slack. Nothing in decode meets the last.

Would the hot-expert path's spin be more efficient as a producer and consumer
model? Not at that hand-off, and the reason is this Mac's wake, not queue
against spin. The GPU cannot start the cold passes until the host has read the
tile list, and a runner that blocks there sleeps through about 43 ms of GPU
work, wakes late and works slowly for a while. Measured as design M alone
(section H): 92.3 ms of GPU idle a prompt around the classify step against
15.5, conversions 1.6 times as long, 75.6 ms lost to GPU-only. The spin buys
that back for 3.65 s of engine CPU a prompt, still leaves 12.0 ms of idle, and
collapsed under load when the spinning thread lost its turn (section I). Only
a full spin and a full block were compared. Open: a sleep until shortly before
the expected end, then a spin, for tenths of a second of CPU (unmeasured,
section N); a consumer that is no CPU thread, `ane::Handoff`'s shared event,
which wakes nobody; and, the hot set being a static profile, a cold list the
GPU builds itself (a question, not checked against the merge guard).

A blocking join is free where the producer has slack: the evaluate step ends
10.23 ms before the cold buffer on all 80 steps. So the plan removes the
hand-off without slack instead of tuning its wait: with static row ranges
there is no classify step, a fork does not hold the GPU, and joins have slack
by construction. Some spin remains: the runner's 5 ms at every host step, 0.40
s a prompt over P2's 80 forks beside 1.35 s of products, against group3's 3.65
s; the shared expert's event hand-off spends none. group3 stays off in B0 to
B3, giving up its 9 to 11 ms (0.23 to 0.28 %).

### 3.8 The formal comparison

- Before B2, no engine change: P2's probe, the ANE's six, T2's measurements.
- A gate a stage before the next commit: 8 same-work pairs, the stage's flag
  on and off in one build, so the arms share every other bit. Pairs are
  checked for equal text; a diverged one is counted and compared as served.
- Then B0 to B3 once, as section J ran it: cumulative, one commit each, a flag
  a stage (the shared expert and P2 are also measured apart), group3 off; 8
  rounds of the four builds in the orders of two 4 x 4 Latin squares; a fresh
  engine a session, the budget's server arguments, one warm-up prompt. Each
  build also reports rows by unit, fallbacks, each join's slack, peak memory,
  thermal state, load time and the cost table's state.
- Prefill, a session: the three 3763-token prompts, the 8008-token prompt, one
  of other content (the four share their functions, which flatters a
  calibrated share), a short prompt (fixed costs, no gain) and one after 20 s
  idle (section L: a first evaluation is then 1.9 to 6.4 ms slower).
- Decode, a session: the seven prompts, 400 tokens at temperature 0, three
  repeats under `--verify-rows auto` (24 runs a prompt and build); an engine
  under `--verify-rows all`, two repeats, for the same-work comparison; prose
  and code at the default sampling (63.27 against 69.63 and 109.28 against
  121.05 tokens/s in the budget); new text for anything said of T1b.
- A quiet check before every measured request; disturbed runs marked by the
  budget's rule and reported with and without. One more round with every core
  taken, as in section I, reported apart: it can show a reversal, not size it.
- Noise floors (measured). PPS: session means within 1.76 to 2.38 ms at 3763
  tokens, 3.71 at 8008. TPS on the same text and cycles: pair differences have
  sd 0.74 %, so 8 pairs resolve 0.5 %. TPS as served: cv 2.8 to 4.3 %, so two
  24-run means resolve 1.6 to 2.5 % at twice the standard error (code 2.3,
  prose 2.5), the seven-prompt mean 0.8 %. B1's decode gain, planned +2.27 %
  and at least +1.11 %, is confirmed by same-work pairs only.
- Stop rules. A stage whose gain is below half its plan stops the sequence at
  its gate; the instrumented sessions then run on that build. In ms a prompt
  at 3763 and 8008 tokens (script): B1 below 46 and 124, the shared expert
  below 50 and 104, P2 below half its probe's figure. T1a: below 1.11 % of
  decode time on the same work. T2: under half its replay's prediction, or a
  seven-prompt mean below -1 %. One prompt kind's loss counts only if a second
  set of runs repeats it: with no true change at least one of seven reads
  below -1 % in 55 to 81 % of cases (the design review's arithmetic).

### 3.9 Risks

- Numerics. P1a: carried state bitwise equal to B0's; if the read row's
  experts change tile kind, the next-token KL is reported. P2: the
  half-rounding gate; CPU rows as near a double reference as the GPU's. P3:
  section L's scaled form is 0.17 to 0.19 % off a double reference (the GPU
  0.33 to 0.35 %; read), for the shared expert, on synthetic rows. P2 and P3
  feed the K/V store and GDN state: text can part from B0's at a near tie.
- Memory, load (3.6). `--max-memory` is a Metal budget (read): whether it
  counts P2's fp32 copies or ANE programs is unknown. P2's copy is built at
  load, time not measured; the shared expert's 40 programs load in 2.6 s cold,
  0.5 to 0.6 warm (section L). The whole PLE table leaves 2.47 GiB beside B0
  (the one such run reported pressure) and does not fit beside B3.
- Desktop. T1a makes a cycle's target step 3 buffers, 32.5 ms (31.9 ms in 42
  with the break), where display work now gets a gap every 0.7 to 1.0 ms.
  Prefill's layer buffers are 41 to 106 ms, but the desktop in decode without
  the break was not observed. P2 holds 2 cores for 0.68 s of a 3.9 s prefill.
- Untried: the ANE, 2 CPU threads and the GPU together (thermal state was
  nominal with one unit loaded at a time), and a split operator under load
  (group3's 15 prompts had 0 fallbacks and 0 failed evaluations).

### 3.10 Left out, and why

More hot experts, or tuning of group3: 16 a layer at capacity 128 takes 13.57
% of route-rows, 141 ms of GPU passes, in the form that needs the classify
step. Routed experts on the CPU (128.8 GB of fp32, derived) or the ANE (256 x
40 programs). A queue in place of the pickup spin (3.7). Keeping the GPU awake
over the PLE stage, which the backend switches off below family 9 for a reason
measured on an M2 Max (read). The hyper projections as split operators: a
dispatch is 1.14 to 1.27 ms, about slack and boundary. The draft and its tree,
though TPS follows tokens a cycle: T2's log sizes that first.

### 3.11 Still unknown

- The CPU's rate in bursts at share widths and a fork's wake latency; the
  ANE's rate at projection shapes and share widths, with three units at once
  and under sustained load; what pack and join cost.
- What the surviving row or tile of layer 39 costs; whether a short expert
  plan can keep the 32-row tile kind; per-tile against per-expert cost in the
  expert passes; what binds inside the attention read and the GDN scan.
- What a row of no lane costs and how much of its +11.9 % a causal floor
  reaches; what 1-, 2- and 3-row cycles cost; why 0.57 to 0.63 ms returns as
  target GPU time without the layer break; what makes up a PLE row's read.
- Whether this target can run a prompt as a group; whether the GPU can list
  the cold tiles; what the Metal budget counts; P2's fp32 copy's build time.
