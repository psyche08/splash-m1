#!/usr/bin/env python3
"""Ceilings and predictions of the M1 Max speed plan, recomputed from the round's records.

Reads the four raw records (qwen4-budget-prefill-m1max.json, qwen4-budget-decode-m1max.json,
qwen4-expert-occupancy-m1max.json, qwen4-unit-rates-m1max.json) and the dead-work sizes
(size.json). Given a directory, it looks for all five there; given none, it looks where the
round kept them, relative to this file. Runs nothing on the GPU, the ANE or a server.
Usage: python3 predictions.py [directory of the records] > predictions.out

Every figure printed is arithmetic on those files, except the constants below, each marked
with the report or note it was read from. The tables between "<<< name" and ">>>" lines are
written for the design document: it carries pps-builds, tps-policies, tps-levers and tps-builds
verbatim and quotes figures of the other five in its text.
"""
import collections
import json
import statistics as st
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROUND = HERE.parent
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROUND.parents[1] / "outputs"
P = json.loads((OUT / "qwen4-budget-prefill-m1max.json").read_text())
D = json.loads((OUT / "qwen4-budget-decode-m1max.json").read_text())
O = json.loads((OUT / "qwen4-expert-occupancy-m1max.json").read_text())
U = json.loads((OUT / "qwen4-unit-rates-m1max.json").read_text())
S = json.loads(((OUT if len(sys.argv) > 1 else ROUND / "sizing/dead-work") / "size.json").read_text())

# ---- constants read from reports and notes, not from the raw records ----------------------
# moe-ane-prefill.md, section L: the dense shared-expert program inside commands, ms a call.
# A row share runs inside commands, so its ceilings take the two rates these give (ANE_RATES,
# below); the rate of the call alone is printed as an outer bound and enters no build.
ANE_INSIDE_COMMANDS_MS = (3.9, 4.9)
# Section L: the ANE job's window beside the GPU's passes, ms, at 2048 and 1715 rows.
L_WINDOW_MS = (15.6, 13.1)
# Section L: net saving of the shared expert on the ANE a layer-step at 2048 and 1715 rows
# (medians), the range of its projection over its runs, the 16 ms a two-command prompt it
# assumes for a GPU pack and join that were not built, and the slice's GPU cost a layer-step.
L_SHARED_STEP_MS = {2048: 1.566, 1715: 1.377}
L_SHARED_NET_RANGE_MS = (87.5, 111.9)
L_PACK_JOIN_MS_A_COMMAND = 8.0
L_SHARED_GPU_MS_A_STEP = (1.77, 1.49)
# Layer 39's expert passes, the shared slice among them, already go with P1a's part A.
P3_LAYERS = 39 / 40
# Section H: a runner that slept through the GPU's work took its step up 0.39 to 0.49 ms late
# and its conversions ran about 1.6 times as long.
H_PICKUP_MS, H_SLOWER = 0.45, 1.6
# MetalBackend.mm, kHostStepSpin: the runner spins this long at every host step before it sleeps.
RUNNER_SPIN_MS = 5.0
# Section L: an event boundary costs 0.15 to 0.20 ms a layer-step.
BOUNDARY_MS = 0.20
# This plan's own choice: the other unit's share is sized to end this long before the GPU's.
SLACK_MS = 1.0
# Unit-rates report, T1: the engine's scalar conversion loops, us a row of 2048 columns.
CONVERT_IN_US, CONVERT_OUT_US = 1.92, 1.90
# Occupancy report: the three-term fit's cost a tile, and the tails' time under that fit.
MS_TILE_3TERM = 0.0046073
TAILS_3TERM_MS = 85.1
# Decode-bounds report, table 1b (8 rows): dispatches, us each, weight MB a step.
T3_8ROWS = {
    "GDN input": (30, 110.0, 819.0), "GDN output": (30, 40.6, 267.4),
    "attention input": (10, 78.7, 200.5), "attention output": (10, 40.8, 89.1),
    "vocabulary head": (1, 1747.0, 413.2), "hyper down": (80, 32.2, 178.3),
}
T3_TRAFFIC_GB_S = 343.0     # decode-bounds report: the 1-row dense projections' marginal rate
T3_FLOOR_US = 4.0           # decode-bounds report: per-dispatch floor
T3_EXPERT_MB = 1740.0       # decode-bounds report: inferred weight bytes of an 8-row step
T3_DISPATCHES = 1085        # target 980 + draft 105
T3_NORMS_MS = 1.740         # decode budget, table 4: stream norms at 8 rows
T3_PREPARE_MS = (0.382, 0.635)  # decode-bounds report: table preparation, two corrections
ANCHOR_ROW_MS = (1.0, 1.2)  # decode-bounds report: the anchor row's marginal cost
T2_GATE_POOLED, T2_GATE_WORST = 5.0, -1.0   # this plan's own choice: what the replay must predict
BYTES_AF4G64 = 0.5625       # QuantFormat.h, read by the decode-bounds report
# Read from the bundle: bytes of the target's files, of the PLE table's tensors in them (their
# headers) and of the draft's files; and the server's --ple-memory help text.
TARGET_FILES_B, PLE_TABLE_B, DRAFT_FILES_B, PLE_HELP_GB = 35215477491, 12800286720, 790328424, 11.5
# The harness's --max-memory 36G and --ple-memory 215M; the suffixes are powers of 1024
# (server/serve_options.py), so the memory table below is in GiB.
MAX_MEMORY_B, PLE_CACHE_B, GIB = 36 * 2**30, 215 * 2**20, 2.0**30

EXPERT_MAC_A_ROW = 3 * 2048 * 512
PROMPTS = ("code", "prose", "steps", "think", "prose_zh", "ctx_short", "ctx_long")


def table(name, header, rows):
    print(f"<<< {name}")
    widths = [max(len(str(r[i])) for r in [header] + rows) for i in range(len(header))]
    def line(r):
        cells = [str(c).ljust(widths[i]) if i == 0 else str(c).rjust(widths[i]) for i, c in enumerate(r)]
        return "| " + " | ".join(cells) + " |"
    print(line(header))
    print("|" + "|".join(("-" * (w + 1) + ":") if i else ("-" * (w + 2)) for i, w in enumerate(widths)) + "|")
    for r in rows:
        print(line(r))
    print(">>>\n")


def pps(tokens, ms):
    return tokens * 1000.0 / ms


def pct(a, b):
    return 100.0 * a / b


def one(ms, total):
    return [f"{ms:.1f}", f"{pct(ms, total):.2f}"]


def span(lo, hi, total):
    d = 1 if pct(hi, total) < 10 else 0
    return [f"{lo:.0f} to {hi:.0f}", f"{pct(lo, total):.{d}f} to {pct(hi, total):.{d}f}"]


# =========================================================================================
print("PREDICTIONS AND CEILINGS, M1 MAX SPEED PLAN (recomputed from the round's records)\n")

g = P["summary"]["gpu_only"]
lp = P["long_prompt"]
T_STD, N_STD = g["request_prefill_ms"], g["tokens"]
T_LONG, N_LONG = lp["request_ms"], lp["tokens"]
TOTAL = {3763: T_STD, 8008: T_LONG}
print("== 0. baselines (measured)")
print(f"3763 tokens: request {T_STD:.2f} ms = busy {g['gpu_busy_ms']:.2f} ({pct(g['gpu_busy_ms'], T_STD):.2f} %) "
      f"+ idle {g['gpu_idle_ms']:.2f} ({pct(g['gpu_idle_ms'], T_STD):.2f} %) + host {g['host_critical_ms']:.2f} "
      f"({pct(g['host_critical_ms'], T_STD):.2f} %); {pps(N_STD, T_STD):.1f} tokens/s")
print(f"8008 tokens: request {T_LONG:.2f} ms, busy {lp['gpu_busy_ms']:.2f}; {pps(N_LONG, T_LONG):.1f} tokens/s")

# ---- findings F1 to F4, the figures the plan leans on -------------------------------------
print("\n== 1. findings checked against the files")
tm = U["gpu_pairs"]["times"]
alone = (tm["proj-alone1.a"]["wall_s"] + tm["proj-alone2.a"]["wall_s"]) / 2
for k in ("proj-pair.a", "proj-pair.b"):
    print(f"F1 two processes: {k} wall {tm[k]['wall_s']:.2f} s against {alone:.2f} alone: "
          f"{2 * alone / tm[k]['wall_s']:.3f} times one process's throughput")
a3 = U["ane_group3"]["summary"]
mw = U["matrix_work"]
g3_rows = 120 * 128 * 2
print(f"F2 hot-expert form: {a3['mac_per_s_computed']:.3g} MAC/s; {g3_rows} rows x {EXPERT_MAC_A_ROW} = "
      f"{g3_rows * EXPERT_MAC_A_ROW:.3g} MAC = {pct(g3_rows * EXPERT_MAC_A_ROW, mw['total_mac_prompt']):.2f} % "
      f"of {mw['total_mac_prompt']:.4g}")
dense = {}
for w in ("128", "384", "1024", "1715", "2048"):
    runs = ("run-1.json", "run-2.json")
    rate = [U["ane_shared_dense"][r]["beside_mac_per_s"][w] for r in runs]
    ms = [next(b["median_ms"] for b in U["ane_shared_dense"][r]["beside"] if str(b["rows"]) == w) for r in runs]
    dense[int(w)] = (sum(rate) / 2, sum(ms) / 2)
print("F2 dense form beside a busy GPU, call alone: " +
      ", ".join(f"{w} rows {r:.3g} ({m:.2f} ms)" for w, (r, m) in dense.items()))
ws = list(dense)
mx, my = sum(ws) / len(ws), sum(dense[w][1] for w in ws) / len(ws)
slope = sum((w - mx) * (dense[w][1] - my) for w in ws) / sum((w - mx) ** 2 for w in ws)
icpt = my - slope * mx
print(f"   line through the five widths: {icpt:.2f} ms + {slope * 1000:.3f} us a row "
      f"(marginal {EXPERT_MAC_A_ROW / (slope * 1e-3):.3g} MAC/s); worst residual "
      f"{max(abs(dense[w][1] - icpt - slope * w) for w in ws):.2f} ms")
inside = [2048 * EXPERT_MAC_A_ROW / (m * 1e-3) for m in ANE_INSIDE_COMMANDS_MS]
print(f"   inside commands (L: {ANE_INSIDE_COMMANDS_MS[0]} to {ANE_INSIDE_COMMANDS_MS[1]} ms at 2048 rows): "
      f"{inside[1]:.3g} to {inside[0]:.3g} MAC/s")
ANE_RATES = (inside[1], inside[0])     # a row share's two rates: inside commands, slow and fast
ANE_ALONE = dense[2048][0]             # the call alone: no hand-off, no conversion
job = a3["mac_per_call_computed"] / (P["summary"]["group3"]["host_parts_us_each"]["evaluate_work"] * 1e-6)
print(f"   hot-expert form over dense 2048, call against call: 1/{ANE_ALONE / a3['mac_per_s_computed']:.1f}; "
      f"by job, its evaluate step ({job:.3g} MAC/s) against the dense call inside commands: "
      f"1/{ANE_RATES[0] / job:.1f} to 1/{ANE_RATES[1] / job:.1f}")
rates = P["derived_rates"]
gr = [v["mac_per_second"] for k, v in rates.items() if not k.startswith("_")]
print(f"   GPU rates of the eight matrix classes: {min(gr):.3g} to {max(gr):.3g} MAC/s")
cb = U["cpu_beside_gpu"]
C_LOW = cb["cpu-expert-beside-moe"]["beside_inside_gpu_window"]["median_mac_per_s"]
C_HIGH = cb["cpu-gdnin-beside-proj"]["beside_inside_gpu_window"]["median_mac_per_s"]
print(f"F2 CPU beside a busy GPU: {C_LOW:.3g} (expert shape) to {C_HIGH:.3g} (GDN input shape) MAC/s")
ia = D["budgets"]["i-auto"]["all"]
pp = ia["parts_ms_per_cycle"]
CYCLE = ia["decode_ms"] / ia["cycles"]
target = pp["GPU: target part (buffers' exclusive time)"]
draft = pp["GPU: draft part"]
idle = sum(v for k, v in pp.items() if k.startswith("GPU idle"))
turn = CYCLE - target - draft - idle
print(f"F3 cycle {CYCLE:.3f} ms: target {pct(target, CYCLE):.1f} %, draft {pct(draft, CYCLE):.1f} %, "
      f"GPU idle {pct(idle, CYCLE):.1f} %, turnaround {turn:.2f} ms ({pct(turn, CYCLE):.1f} %)")
h = P["summary"]["group3"]
print(f"F4 group3: evaluate ends {-h['host_parts_us_each']['margin'] / 1000:.2f} ms before the cold buffer; "
      f"classify waits {h['host_parts_ms_a_prompt']['classify_wait'] / 1000:.2f} s a prompt; engine CPU "
      f"{h['engine_cpu_s']:.2f} s against {g['engine_cpu_s']:.2f}; request {h['minus_gpu_only']['request_ms']:.2f} "
      f"/ {h['minus_gpu_only']['production_binary_prefill_ms']:.2f} ms against GPU-only "
      f"({pct(-h['minus_gpu_only']['request_ms'], T_STD):.2f} / "
      f"{pct(-h['minus_gpu_only']['production_binary_prefill_ms'], g['production_binary_prefill_ms']):.2f} %)")

# =========================================================================================
print("\n== 2. P1, exact work removal")
B_OPS = {"attention input projection attn-q (8192 columns)", "QSA score", "QSA select", "QSA block lists"}
dead = {}
for title, commands in S.items():
    key = 3763 if title.startswith("3763") else 8008
    a_sum = b_sum = a_kept = 0.0
    for name, c in commands.items():
        if c.get("small"):
            continue
        read1 = sum(o["scaled_ms"] for o in c["operations"] if o["reader"] == "read1")
        b = sum(o["scaled_ms"] for o in c["operations"] if o["operation"] in B_OPS)
        a_sum += read1 - b
        b_sum += b
        a_kept += (read1 - b) * (1 - 64 / c["rows"][0])     # one 64-row tile of the command still runs
    dead[key] = (a_sum, b_sum, a_kept)
for key in (3763, 8008):
    a, b, kept = dead[key]
    print(f"P1a {key}: A {a:.3f} + B {b:.3f} = {a + b:.3f} ms ({pct(a + b, TOTAL[key]):.3f} % of the request); "
          f"A less one 64-row tile a command {kept:.2f} ({pct(kept, TOTAL[key]):.2f} %); with A + B free "
          f"{pps(key, TOTAL[key] - a - b):.1f} tokens/s")
kb = P["kernel_benchmarks"]["kb-hyper-down"]["rows"]
hd = {}
for rows in ("2048", "1715"):
    v = kb[rows]["variants"]
    best = min((x for x in v if x.startswith("prefill64")), key=lambda x: v[x]["ms"])
    hd[rows] = v[kb[rows]["plans_choice"]]["ms"] - v[best]["ms"]
    print(f"P1b hyper down at {rows} rows: plan takes {kb[rows]['plans_choice']} "
          f"{v[kb[rows]['plans_choice']]['ms']:.4f} ms, fastest {best} {v[best]['ms']:.4f}: gap {hd[rows]:.4f} ms; "
          f"in situ over benchmark {kb[rows]['in_situ_over_benchmark']:.3f}")
P1B = {3763: 80 * hd["2048"], 8008: 240 * hd["2048"]}
print(f"P1b ceiling: 80 dispatches at 2048 rows in a 3763-token prompt = {P1B[3763]:.2f} ms; 240 in an "
      f"8008-token prompt = {P1B[8008]:.2f} ms; the 1856-row command is not benchmarked")

slots = {k: O["derived"][k]["empty_row_slots"] for k in ("standard", "long")}
fit = slots["standard"]["in_time_from_fit"]["tiles_plus_fragments_model"]
MS_TILE, MS_FRAG = fit["ms_per_tile"], fit["ms_per_fragment"]
def tiles_of(session):
    out = collections.Counter()
    prompts = [p for p in O["sessions"][session]["prompts"] if not p["label"].startswith("warmup")]
    for p in prompts:
        for c in p["commands"]:
            for layer in c["layers"]:
                if layer["tile_rows"] != 32:
                    continue
                for i, n in enumerate(list(layer["rows_per_expert"]) + [layer["shared_rows"]]):
                    full, rest = divmod(n, 32)
                    out["tiles"] += full + (1 if rest else 0)
                    out["fragments"] += 4 * full + -(-rest // 8)
                    # The shared expert is another format, and P3 moves it off the GPU.
                    out["pairs" if i < len(layer["rows_per_expert"]) else "shared_pairs"] += full // 2
    return {k: v / len(prompts) for k, v in out.items()}
TALL = {}
for session, key, name in (("ot1", 3763, "standard"), ("Lt1", 8008, "long")):
    t = tiles_of(session)
    two = slots[name]["in_time_two_terms"]
    TALL[key] = (t["pairs"] * MS_TILE_3TERM, t["pairs"] * MS_TILE, two["excess_ms_per_prompt"])
    print(f"P1c {key}: {t['tiles']:.0f} tiles and {t['fragments']:.0f} fragments a prompt; fitted passes "
          f"{t['tiles'] * MS_TILE + t['fragments'] * MS_FRAG:.1f} ms = per tile {t['tiles'] * MS_TILE:.1f} "
          f"+ per fragment {t['fragments'] * MS_FRAG:.1f}; above every row in a full tile "
          f"{two['excess_ms_per_prompt']:.1f} ms; pairs of full tiles of one routed expert {t['pairs']:.0f} "
          f"({pct(t['pairs'], t['tiles']):.1f} % of tiles), worth {t['pairs'] * MS_TILE_3TERM:.0f} to "
          f"{t['pairs'] * MS_TILE:.0f} ms if a pair shared one read; the shared expert's {t['shared_pairs']:.0f} left out")
weights = EXPERT_MAC_A_ROW * BYTES_AF4G64
print(f"P1c check of the weight-read inference: an expert's two passes read {weights / 1e6:.2f} MB; "
      f"{MS_TILE * 1000:.2f} us a tile is {weights / (MS_TILE * 1e-3) / 1e9:.0f} GB/s "
      f"({weights / (MS_TILE_3TERM * 1e-3) / 1e9:.0f} at the three-term fit's {MS_TILE_3TERM * 1000:.2f} us); "
      f"a fragment's 8 rows are {8 * EXPERT_MAC_A_ROW / (MS_FRAG * 1e-3):.3g} MAC/s")

# =========================================================================================
print("\n== 3. P2 and P3, a row share of the dense projections on the CPU and the ANE")
cls = P["summary"]["classes"]["table"]
lcls = lp["by_class"]
mac_in, mac_out = 2048 * 9216, 4096 * 2048
f_in = mac_in / (mac_in + mac_out)
ATT = "attention projections (in 2048>9216, out 4096>2048)"
GIN, GOUT = "GDN mixer: input projection 2048>12544", "GDN mixer: output projection 4096>2048"
classes = [
    # name, K, N, layers, GPU rate, ms at 3763, ms at 8008, split operators at 3763, at 8008
    ("GDN input 2048>12544", 2048, 12544, 30, rates["GDN input projection"]["mac_per_second"],
     cls[GIN]["ms"], lcls[GIN]["scaled_ms"], 60, 120),
    ("attention input 2048>9216", 2048, 9216, 10, rates["attention input projection"]["mac_per_second"],
     cls[ATT]["ms"] * f_in, lcls[ATT]["scaled_ms"] * f_in, 20, 40),
    ("GDN output 4096>2048", 4096, 2048, 30, rates["GDN output projection"]["mac_per_second"],
     cls[GOUT]["ms"], lcls[GOUT]["scaled_ms"], 60, 120),
    ("attention output 4096>2048", 4096, 2048, 10, rates["attention output projection"]["mac_per_second"],
     cls[ATT]["ms"] * (1 - f_in), lcls[ATT]["scaled_ms"] * (1 - f_in), 20, 40),
]
INPUTS = ("GDN input 2048>12544", "attention input 2048>9216")
SHORT = {c[0]: c[0].rsplit(" ", 1)[0] for c in classes}     # the tables drop the shapes
ALL4 = tuple(c[0] for c in classes)

def share(gpu, *others):
    return sum(others) / (gpu + sum(others))

def split(names, tokens, *unit_rates, slack=0.0, boundary=0.0, convert=False, skip=None):
    """Saving in ms a prompt when other units of the given rates take a row share of the classes."""
    total = 0.0
    for name, k, n, layers, rate, t_std, t_long, n_std, n_long in classes:
        if name not in names:
            continue
        t, steps = (t_std, n_std) if tokens == 3763 else (t_long, n_long)
        if skip:
            t -= skip.get(name, 0.0)
        units = list(unit_rates)
        if convert:   # the engine's scalar loops in series with the product, on the unit's own time
            us_row = k * n / units[0] * 1e6 + CONVERT_IN_US * k / 2048 + CONVERT_OUT_US * n / 2048
            units[0] = k * n / (us_row * 1e-6)
        total += share(rate, *units) * (t - steps * slack) - steps * boundary
    return total

# 64-row tiles of each command's rows (2048 and 1715; 2048, 2048, 2048 and 1856; the 8-row command is left out).
COMMAND_TILES = {3763: (32, 27), 8008: (32, 32, 32, 29)}

def whole_tiles(names, tokens, cpu_rate, convert=0.0, pickup=0.0, detail=None):
    """Planned saving: the CPU takes whole 64-row tiles, as many as end SLACK_MS before the GPU's rows do.

    `convert` is the share of the engine's scalar conversion loops left in series with the
    products, `pickup` how late the fork is taken up, in ms."""
    total = cpu_ms = 0.0
    for name, k, n, layers, rate, t_std, t_long, n_std, n_long in classes:
        if name not in names:
            continue
        t = t_std if tokens == 3763 else t_long
        gpu_tile = t / (layers * sum(COMMAND_TILES[tokens]))      # GPU time follows the count of tiles
        cpu_tile = 64 * k * n / cpu_rate * 1e3
        cpu_tile += convert * 64 * (CONVERT_IN_US * k / 2048 + CONVERT_OUT_US * n / 2048) / 1e3
        for tiles in COMMAND_TILES[tokens]:
            taken = max(i for i in range(tiles) if i * cpu_tile + SLACK_MS + pickup <= (tiles - i) * gpu_tile)
            total += layers * (taken * gpu_tile - BOUNDARY_MS) if taken else 0.0
            cpu_ms += layers * taken * cpu_tile
            if detail is not None:
                detail.append(f"{SHORT[name]}, {tiles} tiles: CPU takes {taken} ({64 * taken} rows, "
                              f"{taken * cpu_tile:.2f} ms) beside the GPU's {(tiles - taken) * gpu_tile:.2f} ms; "
                              f"{taken * gpu_tile:.2f} ms a step off {tiles * gpu_tile:.2f}")
    return total, cpu_ms

rows = []
tot = collections.Counter()
for name, k, n, layers, rate, t_std, t_long, n_std, n_long in classes:
    s_lo, s_hi = share(rate, C_LOW), share(rate, C_HIGH)
    mb = k * n * 4 * layers / 1e6
    rows.append([SHORT[name], f"{t_std:.1f}", f"{rate / 1e12:.2f}", f"{100 * s_lo:.1f} to {100 * s_hi:.1f}",
                 f"{s_lo * t_std:.0f} to {s_hi * t_std:.0f}", f"{mb:.0f}"])
    tot["t"] += t_std; tot["lo"] += s_lo * t_std; tot["hi"] += s_hi * t_std; tot["mb"] += mb
rows.append(["all four", f"{tot['t']:.1f}", "", "", f"{tot['lo']:.0f} to {tot['hi']:.0f}", f"{tot['mb']:.0f}"])
table("p2-cpu-ceilings", ["at 3763 tokens", "GPU ms", "GPU e12", "CPU share %", "ceiling ms", "fp32 MB"], rows)
FP32_INPUTS_MB = sum(k * n * 4 * layers / 1e6 for name, k, n, layers, *_ in classes if name in INPUTS)
FP32_ALL_MB = tot["mb"]

C_NARROW = next(x["mac_per_s"] for x in U["cpu_table"]["default"] if x["shape"] == "expert384")
FORKS = {t: sum(c[7 if t == 3763 else 8] for c in classes if c[0] in INPUTS) for t in (3763, 8008)}
P2 = {}
for tokens in (3763, 8008):
    detail = []
    planned, cpu_ms = whole_tiles(INPUTS, tokens, C_LOW, detail=detail)
    low, low_cpu_ms = whole_tiles(INPUTS, tokens, C_LOW / H_SLOWER)
    P2[tokens] = v = {
        "planned": planned,       # the top of the range: the hot loop's rate, no late pickup, free conversions
        "low": low,               # the products as slow as section H's work after a slept runner
        "scalar": whole_tiles(INPUTS, tokens, C_LOW, convert=1.0)[0],
        "continuous": split(INPUTS, tokens, C_LOW, slack=SLACK_MS, boundary=BOUNDARY_MS),
        "inputs": (split(INPUTS, tokens, C_LOW), split(INPUTS, tokens, C_HIGH)),
        "all": (split(ALL4, tokens, C_LOW), split(ALL4, tokens, C_HIGH)),
    }
    print(f"P2 {tokens}: planned, the top of its range (inputs, CPU {C_LOW:.3g} as in a hot loop at 2048 rows, "
          f"whole 64-row tiles, at least {SLACK_MS} ms of slack and {BOUNDARY_MS} ms of boundaries a split "
          f"operator, no late pickup, conversions free) {v['planned']:.1f} ms ({pct(v['planned'], TOTAL[tokens]):.2f} %); "
          f"a share not bound to tiles {v['continuous']:.1f} ms; ceilings: inputs {v['inputs'][0]:.1f} to "
          f"{v['inputs'][1]:.1f}, all four {v['all'][0]:.1f} to {v['all'][1]:.1f} ms")
    print(f"   the bottom of the range, the CPU's rate over {H_SLOWER} (section H, work after a slept runner): "
          f"{v['low']:.1f} ms ({pct(v['low'], TOTAL[tokens]):.2f} %)")
    print(f"   between them: taken up {H_PICKUP_MS} ms late {whole_tiles(INPUTS, tokens, C_LOW, pickup=H_PICKUP_MS)[0]:.1f}; "
          f"that and conversions at a tenth of the scalar loops "
          f"{whole_tiles(INPUTS, tokens, C_LOW, convert=0.1, pickup=H_PICKUP_MS)[0]:.1f}; the rate of the one narrow "
          f"measurement, 384 rows alone ({C_NARROW:.3g}) {whole_tiles(INPUTS, tokens, C_NARROW)[0]:.1f}; the "
          f"engine's scalar conversions in series {v['scalar']:.1f}; below the range, the rate halved "
          f"{whole_tiles(INPUTS, tokens, C_LOW / 2)[0]:.1f} ms")
    print(f"   CPU a prompt: products {cpu_ms / 1000:.2f} s on 2 threads = {2 * cpu_ms / 1000:.2f} s "
          f"({2 * low_cpu_ms / 1000:.2f} s at the bottom of the range); {FORKS[tokens]} forks, at each of which the "
          f"runner spins {RUNNER_SPIN_MS:.0f} ms before it sleeps = {FORKS[tokens] * RUNNER_SPIN_MS / 1000:.2f} s")
    if tokens == 3763:
        for line in detail:
            print("   " + line)
k, n = 2048, 12544
conv = CONVERT_IN_US * k / 2048 + CONVERT_OUT_US * n / 2048
print(f"conversion of a GDN-input row by the engine's scalar loops: {conv:.1f} us against "
      f"{k * n / C_LOW * 1e6:.1f} (CPU at {C_LOW:.3g}), {k * n / ANE_RATES[1] * 1e6:.1f} to "
      f"{k * n / ANE_RATES[0] * 1e6:.1f} us (ANE inside commands) and {k * n / ANE_ALONE * 1e6:.1f} us "
      f"(the ANE's call alone) for the product itself")
out_step = [cls[GOUT]["ms"] / 60] * 2
print(f"the output projections inside one operator: the CPU's share of a {out_step[0]:.2f} ms GDN output step is "
      f"{share(classes[2][4], C_LOW) * out_step[0]:.2f} to {share(classes[2][4], C_HIGH) * out_step[0]:.2f} ms, "
      f"under the {SLACK_MS + BOUNDARY_MS:.1f} ms of slack and boundary")

# A wider window, not planned: the prompt's chunks as one command that advances layer by layer
# (the engine's prefill group), so that a chunk's GDN input rows have the other chunks' layer-steps
# as their window. f is the CPU's share of the rows: its products, f x c, fit the group's GPU time
# of a GDN layer with that share gone, T - f x p, less a slack an operator.
def layer_window(tokens, cpu_rate):
    commands = [c for c in (P["standard_prompt_commands"] if tokens == 3763 else lp["commands"]) if c["rows"][0] >= 64]
    t = cls[GIN]["ms"] if tokens == 3763 else lcls[GIN]["scaled_ms"]
    T = sum(c["gdn_layer_ms"] for c in commands)
    p = t / 30
    c = sum(c["rows"][0] for c in commands) * 2048 * 12544 / cpu_rate * 1e3
    f = min(1.0, (T - len(commands) * SLACK_MS) / (c + p))
    return f, f * t - 30 * len(commands) * BOUNDARY_MS, 2 * f * c * 30 / 1000, len(commands)
WINDOW = {}
for tokens in (3763, 8008):
    lo, hi = layer_window(tokens, C_LOW / H_SLOWER), layer_window(tokens, C_LOW)
    WINDOW[tokens] = (lo[1], hi[1])
    print(f"P2 with a layer as the window, {tokens} tokens (theoretical; GDN input only; {lo[3]} chunks in one "
          f"command): the CPU takes {100 * lo[0]:.0f} to {100 * hi[0]:.0f} % of the rows, {lo[1]:.0f} to {hi[1]:.0f} ms "
          f"({pct(lo[1], TOTAL[tokens]):.1f} to {pct(hi[1], TOTAL[tokens]):.1f} %), for {lo[2]:.1f} to {hi[2]:.1f} s "
          f"of CPU on 2 threads; rates {C_LOW / H_SLOWER:.3g} to {C_LOW:.3g}")

est = P["derived_rates"]["_shared_slice_estimate"]["ms_a_prompt"]
reg = slots["standard"]["in_time_from_fit"]["shared_ms_per_prompt"]
micro = sum(L_SHARED_GPU_MS_A_STEP) * 40
long_ninth = (lcls["expert gate-up (with shared slice)"]["scaled_ms"] +
              lcls["expert down (with shared slice)"]["scaled_ms"]) / 9
print(f"P3 shared expert, GPU cost a 3763-token prompt: {micro:.1f} (L's microbenchmark), {reg:.1f} (regression), "
      f"{est:.1f} (a ninth of the row passes) = {pct(micro, T_STD):.2f} to {pct(est, T_STD):.2f} %; "
      f"8008 tokens, a ninth: {long_ninth:.1f} ms ({pct(long_ninth, T_LONG):.2f} %)")
step_1856 = L_SHARED_STEP_MS[1715] + (L_SHARED_STEP_MS[2048] - L_SHARED_STEP_MS[1715]) * (1856 - 1715) / (2048 - 1715)
L_40 = 40 * (L_SHARED_STEP_MS[2048] + L_SHARED_STEP_MS[1715]) - 2 * L_PACK_JOIN_MS_A_COMMAND
L_40_LONG = 40 * (3 * L_SHARED_STEP_MS[2048] + step_1856) - 4 * L_PACK_JOIN_MS_A_COMMAND
L_STD, L_LONG = L_40 * P3_LAYERS, L_40_LONG * P3_LAYERS
print(f"P3 shared expert, L's projection: {L_40:.1f} ms at 3763 tokens ({L_SHARED_NET_RANGE_MS[0]} to "
      f"{L_SHARED_NET_RANGE_MS[1]} over L's runs); the same rule at 8008 tokens: {L_40_LONG:.1f} ms; over the 39 "
      f"layers P1a leaves: {L_STD:.1f} ({L_SHARED_NET_RANGE_MS[0] * P3_LAYERS:.1f} to "
      f"{L_SHARED_NET_RANGE_MS[1] * P3_LAYERS:.1f}) and {L_LONG:.1f} ms; its GPU cost over 39 layers "
      f"{micro * P3_LAYERS:.1f} to {est * P3_LAYERS:.1f} and {long_ninth * P3_LAYERS:.1f} ms")
# planned net, then the least and the most of the estimates of its GPU cost (its ceiling), 39 layers
SHARED = {3763: (L_STD, micro * P3_LAYERS, est * P3_LAYERS),
          8008: (L_LONG, long_ninth * P3_LAYERS, long_ninth * P3_LAYERS)}
scalar_ms = 2048 * (CONVERT_IN_US + CONVERT_OUT_US) / 1000
print(f"P3 shared expert through a host step instead (not planned): 2048 rows in and out by the scalar loops "
      f"{scalar_ms:.2f} ms; with the call inside commands {scalar_ms + ANE_INSIDE_COMMANDS_MS[0]:.1f} to "
      f"{scalar_ms + ANE_INSIDE_COMMANDS_MS[1]:.1f} ms; with conversions {H_SLOWER} times as long "
      f"{H_SLOWER * scalar_ms + ANE_INSIDE_COMMANDS_MS[0]:.1f} to {H_SLOWER * scalar_ms + ANE_INSIDE_COMMANDS_MS[1]:.1f} ms; "
      f"L's windows {L_WINDOW_MS[0]} and {L_WINDOW_MS[1]} ms")

rows = []
tot = collections.Counter()
for name, k, n, layers, rate, t_std, t_long, n_std, n_long in classes:
    cells = [SHORT[name]]
    for i, a in enumerate(ANE_RATES):
        cells.append(f"{share(rate, a) * t_std:.0f}")
        tot[f"a{i}"] += share(rate, a) * t_std
    for i, a in enumerate(ANE_RATES):
        cells.append(f"{share(rate, a, C_HIGH) * t_std:.0f}")
        tot[f"c{i}"] += share(rate, a, C_HIGH) * t_std
    cells.append(f"{k * n * 2 * layers / 1e6:.0f}")
    tot["mb"] += k * n * 2 * layers / 1e6
    rows.append(cells)
rows.append(["all four", f"{tot['a0']:.0f}", f"{tot['a1']:.0f}", f"{tot['c0']:.0f}", f"{tot['c1']:.0f}", f"{tot['mb']:.0f}"])
e12 = [f"{a / 1e12:.2f}" for a in ANE_RATES]
table("p3-ane-ceilings", ["ceiling ms at 3763", f"ANE {e12[0]}", f"ANE {e12[1]}", f"{e12[0]} + CPU",
                          f"{e12[1]} + CPU", "FP16 MB"], rows)
FP16_ALL_MB = tot["mb"]
FP16_SHARED_MB = 40 * EXPERT_MAC_A_ROW * 2 / 1e6
print(f"   the rates are the shared expert's 2048-row call inside commands; the three units never ran together, "
      f"and the sums only add their rates. For 8008 tokens: {split(ALL4, 8008, ANE_RATES[0]):.0f} to "
      f"{split(ALL4, 8008, ANE_RATES[1]):.0f}, with the CPU {split(ALL4, 8008, ANE_RATES[0], C_HIGH):.0f} to "
      f"{split(ALL4, 8008, ANE_RATES[1], C_HIGH):.0f} ms")
print(f"   outer bound, the call alone ({ANE_ALONE:.3g}; no hand-off, no conversion; enters no build): all four "
      f"{split(ALL4, 3763, ANE_ALONE):.0f} ms, with the CPU {split(ALL4, 3763, ANE_ALONE, C_HIGH):.0f}")
rate = classes[0][4]
widths = []
for a in ANE_RATES:
    s = share(rate, a)
    widths += [a / (rate + a + C_HIGH) * 2048, s * 2048]
    print(f"   GDN input at {a:.3g}: share {100 * s:.1f} % = {s * 2048:.0f} of 2048 rows "
          f"({s * 1715:.0f} of 1715); with the CPU the ANE's part is {100 * a / (rate + a + C_HIGH):.1f} % "
          f"= {a / (rate + a + C_HIGH) * 2048:.0f} rows")
print(f"   a GDN-input call of {min(widths):.0f} to {max(widths):.0f} rows at the line above, if time followed "
      f"the work: " + " to ".join(f"{icpt + slope * w * 12544 * 2048 / EXPERT_MAC_A_ROW:.1f}"
                                  for w in (min(widths), max(widths))) + " ms")

# Memory by build, in GiB. Weights only: K/V, arenas and state are not counted, nothing here was
# measured, and whether the Metal budget counts the CPU's copies or the ANE's programs is not known.
resident_b = TARGET_FILES_B - PLE_TABLE_B
print(f"memory, MB: fp32 copies for the CPU {FP32_INPUTS_MB:.0f} (inputs) or {FP32_ALL_MB:.0f} (all four); FP16 "
      f"weights of the ANE's programs {FP16_ALL_MB:.0f} (all four) and {FP16_SHARED_MB:.0f} (shared expert); "
      f"target files {TARGET_FILES_B / 1e9:.2f} GB of which the PLE table {PLE_TABLE_B / 1e9:.2f} GB by its "
      f"tensors ({PLE_HELP_GB} GB in the option's text), so {resident_b / 1e9:.2f} GB = {resident_b / GIB:.2f} GiB "
      f"resident; the draft {DRAFT_FILES_B / 1e9:.2f} GB; --max-memory 36G is {MAX_MEMORY_B / 1e9:.2f} GB")
base = (resident_b + DRAFT_FILES_B + PLE_CACHE_B) / GIB
steps = [("B0 and B1", 0.0),
         ("B2: shared expert, FP16", FP16_SHARED_MB * 1e6 / GIB),
         ("B3: P2, fp32 inputs", FP32_INPUTS_MB * 1e6 / GIB),
         ("every row share", (FP32_ALL_MB - FP32_INPUTS_MB + FP16_ALL_MB) * 1e6 / GIB)]
rows, held, at = [], base, {}
for i, (name, add) in enumerate(steps):
    held += add
    at[name[:2]] = held
    rows.append([name, f"{add:.2f}" if i else "", f"{held:.2f}", f"{MAX_MEMORY_B / GIB - held:.2f}"])
whole = (PLE_TABLE_B - PLE_CACHE_B) / GIB       # the table whole in memory, in place of its row cache
for name in ("B0", "B3"):
    rows.append([f"{name}, the PLE table whole", f"{whole:.2f}", f"{at[name] + whole:.2f}",
                 f"{MAX_MEMORY_B / GIB - at[name] - whole:.2f}"])
table("memory-builds", ["weights held, GiB", "adds", "held", "under 36G"], rows)
HELD_GIB = dict(at)             # pps-builds carries the held column by build
print("   load time: the shared expert's 40 programs 2.6 s cold, 0.5 to 0.6 s warm (section L); P2's fp32 "
      "copies and the projection programs not measured")

# =========================================================================================
print("\n== 4. P4, studies (class times, measured)")
att, qsa, scan = "attention itself (sparse split + reduce)", "attention: QSA block index", "GDN mixer: recurrent scan"
for name in (att, qsa, scan):
    print(f"{name}: {cls[name]['ms']:.1f} ms ({cls[name]['pct']:.2f} % of busy) at 3763; "
          f"{lcls[name]['scaled_ms']:.1f} ms ({lcls[name]['pct_of_gpu_busy']:.2f} %) at 8008")
out_std = (g["gpu_busy_ms"] - cls[att]["ms"] - cls[qsa]["ms"]) / N_STD
out_long = (lp["gpu_busy_ms"] - lcls[att]["scaled_ms"] - lcls[qsa]["scaled_ms"]) / N_LONG
print(f"everything but attention itself and QSA: {out_std:.3f} ms a token at 3763, {out_long:.3f} at 8008")

def both(f):
    return f(3763) + f(8008)
rows = [
    ["P1a layer 39"] + both(lambda t: one(dead[t][0] + dead[t][1], TOTAL[t])),
    ["P1b hyper down plan"] + both(lambda t: one(P1B[t], TOTAL[t])),
    ["P1c tile tails *"] + span(TAILS_3TERM_MS, TALL[3763][2], T_STD) + one(TALL[8008][2], T_LONG),
    ["P1c 64-row tiles *"] + both(lambda t: span(TALL[t][0], TALL[t][1], TOTAL[t])),
    ["P2 CPU, two inputs"] + both(lambda t: span(*P2[t]["inputs"], TOTAL[t])),
    ["P2 CPU, all four"] + both(lambda t: span(*P2[t]["all"], TOTAL[t])),
    ["P2 CPU, layer window *"] + both(lambda t: span(*WINDOW[t], TOTAL[t])),
    ["P3 shared expert"] + span(micro, est, T_STD) + one(long_ninth, T_LONG),
    ["P3 ANE + CPU, four"] + both(lambda t: span(split(ALL4, t, ANE_RATES[0], C_HIGH),
                                                      split(ALL4, t, ANE_RATES[1], C_HIGH), TOTAL[t])),
    ["P4 attention, QSA *"] + both(lambda t: one((cls if t == 3763 else lcls)[att]["ms" if t == 3763 else "scaled_ms"] +
                                                         (cls if t == 3763 else lcls)[qsa]["ms" if t == 3763 else "scaled_ms"], TOTAL[t])),
    ["P4 GDN scan *"] + both(lambda t: one((cls if t == 3763 else lcls)[scan]["ms" if t == 3763 else "scaled_ms"], TOTAL[t])),
]
table("pps-levers", ["* = study", "3763: ms", "%", "8008: ms", "%"], rows)

# =========================================================================================
print("== 5. PPS by cumulative build")
# Layer 39's own attention projections leave the classes P2 and P3 share once P1 removes them.
def layer39(tokens, ops):
    title = next(t for t in S if t.startswith(str(tokens)))
    return sum(o["scaled_ms"] for c in S[title].values() if not c.get("small")
               for o in c["operations"] if o["operation"] in ops)
skip = {t: {"attention output 4096>2048": layer39(t, {"attention output projection"}),
            "attention input 2048>9216": layer39(t, {"attention input projection attn-q (8192 columns)"})}
        for t in (3763, 8008)}
# B1 = P1. B2 = B1 + the shared expert on the ANE. B3 = B2 + P2, whose planned figure is a range
# until its probe. The last row has no build: every lever at its ceiling, the ANE's row shares
# among them. Each entry is (planned low, planned high, ceiling low, ceiling high).
builds = {}
for tokens in (3763, 8008):
    a, b, kept = dead[tokens]
    net, gpu_lo, gpu_hi = SHARED[tokens]
    cpu4 = split(ALL4, tokens, C_HIGH, skip=skip[tokens])
    b1 = (kept, kept, a + b + P1B[tokens], a + b + P1B[tokens])
    b2 = (b1[0] + net, b1[1] + net, b1[2] + gpu_lo, b1[3] + gpu_hi)
    b3 = (b2[0] + P2[tokens]["low"], b2[1] + P2[tokens]["planned"], b2[2] + cpu4, b2[3] + cpu4)
    every = (None, None, b1[2] + gpu_lo + split(ALL4, tokens, ANE_RATES[0], C_HIGH, skip=skip[tokens]),
             b1[3] + gpu_hi + split(ALL4, tokens, ANE_RATES[1], C_HIGH, skip=skip[tokens]))
    builds[tokens] = (b1, b2, b3, every)
    if tokens == 3763:
        print(f"ceilings at 3763 tokens are sums of: P1a {a + b:.1f} + P1b {P1B[tokens]:.1f}; the shared expert's GPU "
              f"cost over 39 layers {gpu_lo:.1f} to {gpu_hi:.1f}; the four projections shared with the CPU at "
              f"{C_HIGH:.3g}, less layer 39's query segment and output projection, {cpu4:.1f}; in the last row "
              f"with the ANE inside commands as well, "
              f"{split(ALL4, tokens, ANE_RATES[0], C_HIGH, skip=skip[tokens]):.1f} to "
              f"{split(ALL4, tokens, ANE_RATES[1], C_HIGH, skip=skip[tokens]):.1f}")
def cells(tokens, ms):
    if ms is None:
        return ["", "", ""]
    total = TOTAL[tokens]
    return [f"{ms:.0f}", f"{pps(tokens, total - ms):.0f}", f"{pct(total, total - ms) - 100:+.1f}"]
rows = []
for tokens in (3763, 8008):
    b1, b2, b3, every = builds[tokens]
    gib = {k: f"{v:.2f}" for k, v in HELD_GIB.items()}
    rows.append([f"B0 at {tokens}", "0", f"{pps(tokens, TOTAL[tokens]):.1f}", "", "", "", "", gib["B0"]])
    rows.append(["B1: P1"] + cells(tokens, b1[1]) + cells(tokens, b1[3]) + [gib["B0"]])
    rows.append(["B2: + shared expert"] + cells(tokens, b2[1]) + cells(tokens, b2[3]) + [gib["B2"]])
    rows.append(["B3: + P2, low"] + cells(tokens, b3[0]) + ["", "", "", gib["B3"]])
    rows.append(["B3: + P2, high"] + cells(tokens, b3[1]) + cells(tokens, b3[3]) + [gib["B3"]])
    rows.append(["every row share"] + cells(tokens, None) + cells(tokens, every[3]) + [gib["ev"]])
    print(f"ceilings at {tokens} tokens, lower ends (the least estimate of the shared expert's cost; the ANE at "
          f"{ANE_RATES[0]:.3g}): B2 {b2[2]:.0f}, B3 {b3[2]:.0f}, every row share {every[2]:.0f} ms "
          f"({pps(tokens, TOTAL[tokens] - every[2]):.0f} tokens/s, {pct(TOTAL[tokens], TOTAL[tokens] - every[2]) - 100:+.1f} %)")
table("pps-builds", ["build", "ms", "PPS", "%", "ceiling", "PPS", "%", "GiB"], rows)
STAGE = {t: (builds[t][0][0], SHARED[t][0], (P2[t]["low"], P2[t]["planned"])) for t in (3763, 8008)}
hyper = [cls[f"hyper-connection read: {x}"]["ms"] / 160 for x in ("down projection 8192>256", "up projection 256>8192")]
print(f"left out: a hyper-connection projection lasts {min(hyper):.2f} to {max(hyper):.2f} ms a dispatch, "
      f"against {SLACK_MS + BOUNDARY_MS:.1f} ms of slack and boundary a split operator")

# =========================================================================================
print("\n== 6. TPS")
served = {r[0]: r for r in D["tables"]["tps"]["served_auto"]["table"]["rows"]}
served_all = {r[0]: r for r in D["tables"]["tps"]["all"]["table"]["rows"]}
lb = D["tables"]["pairs"]["layer_breaks"]
pairs = [r for r in lb["rows"] if isinstance(r[1], int)]
sw = lb["same_work_percent"]
BREAK_MS = sum(r[5] - r[6] for r in pairs) / sum(r[2] for r in pairs)
print(f"T1a layer break: {sw['mean']:.2f} % decode time on the same text and cycles ({sw['n']} pairs, "
      f"{sw['max']:.2f} to {sw['min']:.2f}; sd {sw['sd']:.2f}); {BREAK_MS:.2f} ms a cycle over the pairs' "
      f"{sum(r[2] for r in pairs)} cycles")
by = collections.defaultdict(lambda: [0.0, 0])
for r in pairs:
    by[r[0]][0] += r[5] - r[6]; by[r[0]][1] += r[2]
print("    by prompt, ms a cycle: " + ", ".join(f"{k} {v[0] / v[1]:.2f}" for k, v in by.items()) +
      "; think, prose_zh and ctx_short were not run without the break")
def break_mean(sessions, column):
    cols = D["cycles"][sessions[0]]["columns"]
    v = [r[cols.index(column)] for s in sessions for run in D["cycles"][s]["runs"]
         if run["scenario"] != "warmup" for r in run["rows"]]
    return sum(v) / len(v)
WITH, WITHOUT = ("n-break-1", "n-break-2"), ("n-nobreak-1", "n-nobreak-2")
print("    in the same four sessions, ms a cycle with the break and without: " + "; ".join(
    f"{name} {break_mean(WITH, c):.2f} and {break_mean(WITHOUT, c):.2f} ({break_mean(WITHOUT, c) - break_mean(WITH, c):+.2f})"
    for name, c in (("gaps between buffers", "layer_gaps_ms"), ("target GPU", "target_gpu_ms"),
                    ("PLE wait", "ple_wait_ms"), ("draft GPU", "draft_gpu_ms"), ("period", "period_ms"))) +
    f"; target buffers {break_mean(WITH, 'target_buffers'):.0f} and {break_mean(WITHOUT, 'target_buffers'):.0f}")
ple = collections.defaultdict(list)
ple_w = [0.0, 0]
for r in D["tables"]["pairs"]["ple_cold_against_cached"]["rows"]:
    if r[0].startswith("b-all"):
        ple[r[1]].append((r[9], r[10]))
        ple_w[0] += r[9] * r[2]; ple_w[1] += r[2]
ple_mean = {k: (sum(x[0] for x in v) / len(v), sum(x[1] for x in v) / len(v)) for k, v in ple.items()}
allp = [x for v in ple.values() for x in v]
PLE_MS = -sum(x[0] for x in allp) / len(allp)
print(f"T1b PLE rows cached, the same text run again under all: {sum(x[1] for x in allp) / len(allp):.2f} % "
      f"({len(allp)} pairs, {min(x[1] for x in allp):.2f} to {max(x[1] for x in allp):.2f}), {PLE_MS:.3f} ms a "
      f"cycle as the mean of pairs, {-ple_w[0] / ple_w[1]:.2f} weighted by cycles")
bs = D["budgets"]["i-auto"]["by_scenario"]
wait = {k: (v["parts_ms_per_cycle"]["GPU idle: waiting for the PLE host stage"], v["decode_ms"] / v["cycles"])
        for k, v in bs.items()}
ia_all = D["budgets"]["i-all"]["all"]
W_PLE, W_GAP = [], []
for label, b in (("i-auto", ia), ("i-all", ia_all)):
    w = b["parts_ms_per_cycle"]["GPU idle: waiting for the PLE host stage"]
    gaps = b["parts_ms_per_cycle"]["GPU idle: between the target part's buffers"]
    cyc = b["decode_ms"] / b["cycles"]
    W_PLE.append(w); W_GAP.append(gaps)
    print(f"    {label}: PLE wait {w:.3f} ms ({pct(w, cyc):.2f} %), gaps between buffers {gaps:.3f} ms "
          f"({pct(gaps, cyc):.2f} %) of {cyc:.3f}")
for name, tab in (("ple_off", "PLE table in memory"), ("omlx_args", "control, nothing changed about the PLE")):
    print(f"    {tab}: {D['tables']['pairs'][name]['ms_per_cycle_percent_mean']:.2f} % ms a cycle")

cols = D["cycles"]["i-auto"]["columns"]
def cycles(session):
    out = []
    for run in D["cycles"][session]["runs"]:
        if run["scenario"] == "warmup":
            continue
        for r in run["rows"]:
            d = dict(zip(cols, r))
            d["scenario"] = run["scenario"]
            out.append(d)
    return out
auto, every, plain = cycles("i-auto"), cycles("i-all"), cycles("p-plain")
by_prompt = collections.defaultdict(list)
for c in auto:
    by_prompt[c["scenario"]].append(c)

# T1c: steps over 8 rows under auto, with what they return.
wide = collections.Counter()
by = {}
for k, b in by_prompt.items():
    p8 = st.median(c["period_ms"] for c in b if c["rows"] == 8)
    ms_token = sum(c["period_ms"] for c in b) / sum(c["out"] for c in b)
    extra = sum(c["period_ms"] - p8 for c in b if c["rows"] > 8)
    tokens = sum(max(0, c["retained"] - 8) for c in b if c["rows"] > 8)
    n = sum(c["rows"] > 8 for c in b)
    wide["cycles"] += n; wide["extra_ms"] += extra; wide["tokens"] += tokens; wide["token_ms"] += tokens * ms_token
    if n:
        by[k] = (n, len(b), pct(extra - tokens * ms_token, sum(c["period_ms"] for c in b)))
time_auto = sum(c["period_ms"] for c in auto)
WIDE_NET = wide["extra_ms"] - wide["token_ms"]
print(f"T1c steps over 8 rows: {wide['cycles']} of {len(auto)} i-auto cycles; {wide['extra_ms']:.1f} ms above "
      f"their prompts' 8-row median ({pct(wide['extra_ms'], time_auto):.2f} % of decode time, "
      f"{wide['extra_ms'] / len(auto):.3f} ms a cycle); they retained {wide['tokens']} tokens past the eighth "
      f"row, worth {wide['token_ms']:.1f} ms at their prompts' ms a token; net {WIDE_NET:.1f} ms "
      f"({pct(WIDE_NET, time_auto):.2f} %, {WIDE_NET / len(auto):.3f} ms a cycle)")
print("    by prompt, cycles over 8 rows and net share of that prompt's decode time: " +
      ", ".join(f"{k} {by[k][0]} of {by[k][1]} ({by[k][2]:.2f} %)" for k in PROMPTS if k in by))
r16 = [c for c in auto if c["rows"] == 16]
print(f"    16-row cycles: {len(r16)}, of them {sum(c['retained'] > 8 for c in r16)} retained more than 8 rows, "
      f"{sum(max(0, c['retained'] - 8) for c in r16)} tokens past the eighth, "
      f"{sum(max(0, c['retained'] - 8) for c in r16) / len(r16):.2f} a cycle")

# T2: the oracle (every cycle verifies only the rows it retained) on the i-all cycles.
by_rows = collections.defaultdict(list)
for c in auto:
    by_rows[c["rows"]].append(c)
print(f"    a 16-row cycle against an 8-row one, pooled medians: "
      f"{st.median(c['period_ms'] for c in by_rows[16]) - st.median(c['period_ms'] for c in by_rows[8]):+.2f} ms "
      f"(+13.49 with the prompt held, decode-bounds report)")
def corr(xs, ys):
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / (
        sum((x - mx) ** 2 for x in xs) * sum((y - my) ** 2 for y in ys)) ** 0.5
print("T2 rows chosen against rows retained under auto, correlation by prompt: " + ", ".join(
    f"{k} {corr([c['rows'] for c in by_prompt[k]], [c['retained'] for c in by_prompt[k]]):+.2f}" for k in PROMPTS))
curve = {8: 0.0}
for r in range(2, 8):
    num = den = 0.0
    for k, b in by_prompt.items():
        at_r = [c["period_ms"] for c in b if c["rows"] == r]
        at_8 = [c["period_ms"] for c in b if c["rows"] == 8]
        if len(at_r) >= 5 and len(at_8) >= 5:
            num += (st.median(at_r) - st.median(at_8)) * len(at_r)
            den += len(at_r)
    curve[r] = num / den if den else (st.median(c["period_ms"] for c in by_rows[r]) -
                                      st.median(c["period_ms"] for c in by_rows[8]))
t1 = st.median(c["target_gpu_ms"] for c in plain)
t2 = st.median(c["target_gpu_ms"] for c in by_rows[2])
curve[1] = curve[2] - (t2 - (t1 + 0.25))
print("T2 cost of a cycle by rows less its 8-row cost, ms: " +
      ", ".join(f"{r}: {curve[r]:+.2f}" for r in sorted(curve)))
all_by = collections.defaultdict(list)
for c in every:
    all_by[c["scenario"]].append(c)
# Two more bounds on the same cycles. The oracle with the 1-row cost, which is derived, set to the
# 2-row cost. And the device-side floor's: a row not retained stays in the step as a row of no
# lane, which routes no expert, so it saves at most its share of the expert passes; the passes'
# 8-row and 1-row times are measured, the line through them is not, nor is such a row's cost.
flat = dict(curve)
flat[1] = curve[2]
sl = D["derived"]["shared_slice"]
EXPERT_ROW_MS = (sl["i-all-split 8 rows"]["expert_passes_ms"] - sl["one_row_expert_passes_ms"]) / 7
def no_lane(c):
    return -EXPERT_ROW_MS * (8 - min(c["retained"], 8))
rows = []
tot = collections.Counter()
B2_BOUND = {}
for k in PROMPTS:
    b = all_by[k]
    t = sum(c["period_ms"] for c in b)
    to = sum(c["period_ms"] + curve[min(c["retained"], 8)] for c in b)
    tf = sum(c["period_ms"] + flat[min(c["retained"], 8)] for c in b)
    tn = sum(c["period_ms"] + no_lane(c) for c in b)
    n = sum(c["out"] for c in b)
    p8 = t / len(b)
    fixed = {N: sum(min(c["retained"], N) for c in b) / (len(b) * (p8 + curve[N])) * 1000 for N in range(1, 9)}
    best = max(fixed, key=fixed.get)
    rejected = 100 - pct(sum(c["retained"] for c in b), sum(c["rows"] for c in b))
    # with the layer break gone as well, like for like on these cycles: no lane, oracle
    B2_BOUND[k] = (pct(t, tn - len(b) * BREAK_MS) - 100, pct(t, to - len(b) * BREAK_MS) - 100)
    rows.append([k, f"{rejected:.1f}", f"{1000 * n / t:.1f}", f"{1000 * n / to:.1f}", f"{pct(t, to) - 100:+.1f}",
                 f"{pct(t, tf) - 100:+.1f}", f"{pct(t, tn) - 100:+.1f}",
                 f"{best}: {round(pct(fixed[best], 1000 * n / t) - 100, 1) + 0.0:+.1f}"])
    tot["t"] += t; tot["to"] += to; tot["tf"] += tf; tot["tn"] += tn; tot["n"] += n; tot["cycles"] += len(b)
    tot["rows"] += sum(c["rows"] for c in b); tot["retained"] += sum(c["retained"] for c in b)
    tot["out_less_retained"] = max(tot["out_less_retained"], n - sum(c["retained"] for c in b))
ORACLE = (tot["t"] - tot["to"]) / tot["cycles"]
ORACLE_FLAT = (tot["t"] - tot["tf"]) / tot["cycles"]
NO_LANE = (tot["t"] - tot["tn"]) / tot["cycles"]
rows.append(["pooled", f"{100 - pct(tot['retained'], tot['rows']):.1f}", f"{1000 * tot['n'] / tot['t']:.1f}",
             f"{1000 * tot['n'] / tot['to']:.1f}", f"{pct(tot['t'], tot['to']) - 100:+.1f}",
             f"{pct(tot['t'], tot['tf']) - 100:+.1f}", f"{pct(tot['t'], tot['tn']) - 100:+.1f}", ""])
table("tps-policies", ["prompt", "rej. %", "i-all", "oracle", "gain %", "1 as 2", "no lane", "fixed N"], rows)
cyc_all = tot["t"] / tot["cycles"]
print(f"T2 oracle, pooled: {ORACLE:.2f} ms a cycle less ({pct(ORACLE, cyc_all):.1f} % of {cyc_all:.3f}); with the "
      f"1-row cost set to the 2-row cost {ORACLE_FLAT:.2f} ms ({pct(ORACLE_FLAT, cyc_all):.1f} %); rows rejected "
      f"under auto {100 - pct(sum(c['retained'] for c in auto), sum(c['rows'] for c in auto)):.1f} %; retained a "
      f"cycle {tot['retained'] / tot['cycles']:.2f} under all; fixed N counts rows retained, at most "
      f"{tot['out_less_retained']} fewer than the 800 tokens of a prompt")
kept = collections.Counter(min(c["retained"], 8) for c in every)
few = sum(-curve[r] * kept[r] for r in (1, 2, 3)) / len(every)
print(f"    what the oracle rests on: cycles retaining 1, 2 or 3 rows are {pct(kept[1] + kept[2] + kept[3], len(every)):.1f} % "
      f"of cycles ({pct(kept[1], len(every)):.1f} % retain 1) and give {few:.2f} of its {ORACLE:.2f} ms "
      f"({pct(few, ORACLE):.0f} %); their costs are derived (1 row) or medians of {len(by_rows[2])} and "
      f"{len(by_rows[3])} cycles (2 and 3 rows); {pct(kept[8], len(every)):.1f} % of cycles retain all 8")
print(f"T2 rows of no lane, pooled: at most {EXPERT_ROW_MS:.3f} ms a row not retained (the expert passes' "
      f"{sl['i-all-split 8 rows']['expert_passes_ms']:.2f} ms at 8 rows less {sl['one_row_expert_passes_ms']:.2f} at "
      f"1, over 7 rows), {NO_LANE:.2f} ms a cycle ({pct(NO_LANE, cyc_all):.1f} %), {pct(tot['t'], tot['tn']) - 100:+.1f} % "
      f"tokens/s; with the layer break gone too {pct(tot['t'], tot['tn'] - tot['cycles'] * BREAK_MS) - 100:+.1f} %, "
      f"the oracle {pct(tot['t'], tot['to'] - tot['cycles'] * BREAK_MS) - 100:+.1f} %")
rw = D["rejected_work"]
print(f"    target GPU time alone beyond the retained rows: {rw['i-auto']['all']['share_of_target_gpu_percent']:.1f} % "
      f"(auto), {rw['i-all']['all']['share_of_target_gpu_percent']:.1f} % (all) of target GPU time")
av = D["tables"]["pairs"]["auto_vs_all"]
print(f"    served auto against always 8: {av['tps_percent_mean']:+.2f} % tokens/s, mean over prompts; the "
      f"instrumented always-8 session against the served one, by prompt: " + ", ".join(
          f"{k} {pct(1000 * sum(c['out'] for c in all_by[k]) / sum(c['period_ms'] for c in all_by[k]), served_all[k][3]) - 100:+.1f}"
          for k in PROMPTS) + " %")

# T3: time above weight traffic and the dispatch floor, 8-row step (ceilings, no saving claimed).
def above(names):
    """ms of the classes at 8 rows; above their weight traffic; above traffic and the dispatch floor."""
    ms = sum(T3_8ROWS[n][0] * T3_8ROWS[n][1] for n in names) / 1000
    traffic = ms - sum(T3_8ROWS[n][2] for n in names) / T3_TRAFFIC_GB_S
    return ms, traffic, traffic - sum(T3_8ROWS[n][0] for n in names) * T3_FLOOR_US / 1000
dense_ms, dense_traffic, dense_above = above(("GDN input", "GDN output", "attention input", "attention output",
                                              "vocabulary head"))
hd_ms, hd_traffic, hd_above = above(("hyper down",))
ex = D["derived"]["shared_slice"]["i-all-split 8 rows"]["expert_passes_ms"]
ex_traffic = ex - T3_EXPERT_MB / T3_TRAFFIC_GB_S
ex_above = ex_traffic - 80 * T3_FLOOR_US / 1000
floor = T3_DISPATCHES * T3_FLOOR_US / 1000
print(f"T3 above weight traffic alone, then above traffic and the {T3_FLOOR_US:.0f} us floor, ms: expert passes "
      f"{ex_traffic:.2f} and {ex_above:.2f}; dense projections (81 dispatches) {dense_traffic:.2f} and "
      f"{dense_above:.2f}; hyper down {hd_traffic:.2f} and {hd_above:.2f}")

def c1(ms):
    return [f"{ms:.2f}", f"{pct(ms, CYCLE):.1f}"]
def c2(lo, hi):
    return [f"{lo:.2f} to {hi:.2f}", f"{pct(lo, CYCLE):.1f} to {pct(hi, CYCLE):.1f}"]
rows = [
    ["T1a layer break, by accounting"] + c2(min(W_GAP), max(W_GAP)) + ["measured"],
    ["T1a layer break, removed"] + c1(BREAK_MS) + ["derived"],
    ["T1b PLE wait, whole"] + c2(min(W_PLE), max(W_PLE)) + ["measured"],
    ["T1b PLE wait, rows cached"] + c1(PLE_MS) + ["measured"],
    ["T1c steps over 8 rows, gross"] + c1(wide["extra_ms"] / len(auto)) + ["derived"],
    ["T1c steps over 8 rows, net"] + c1(WIDE_NET / len(auto)) + ["derived"],
    ["T2 rows as the oracle picks"] + c2(ORACLE_FLAT, ORACLE) + ["derived"],
    ["T2 rejected rows of no lane"] + c1(NO_LANE) + ["derived"],
    ["T3 expert passes, above both"] + c1(ex_above) + ["inferred"],
    ["T3 dense projections, the same"] + c1(dense_above) + ["derived"],
    ["T3 hyper down, the same"] + c1(hd_above) + ["derived"],
    ["T3 dispatch floor, 1085 x 4 us"] + c1(floor) + ["derived"],
    ["T3 stream norms, whole"] + c1(T3_NORMS_MS) + ["measured"],
    ["T3 table preparation, whole"] + c2(*T3_PREPARE_MS) + ["measured"],
    ["ANE or CPU: the anchor row"] + c2(*ANCHOR_ROW_MS) + ["derived"],
]
table("tps-levers", [f"lever, of a {CYCLE:.1f} ms cycle", "ms a cycle", "%", "basis"], rows)

rows = []
waits = []
cached = []
a_mean, a_lo = sw["mean"] / 100, sw["max"] / 100
mean = collections.Counter()
for k in PROMPTS:
    base = served[k][3]
    lo = base / (1 + a_lo)
    planned = base / (1 + a_mean)
    hi = base / ((1 + a_mean) * (1 + ple_mean[k][1] / 100))
    w, cyc = wait[k]
    rows.append([k, f"{base:.1f}", f"{lo:.1f}", f"{planned:.1f}", f"{hi:.1f}",
                 f"{B2_BOUND[k][0]:+.1f}", f"{B2_BOUND[k][1]:+.1f}"])
    waits.append(f"{k} {pct(w, cyc):.1f}")
    cached.append(f"{k} {ple_mean[k][1]:.1f}")
    for name, v in (("lo", lo / base), ("planned", planned / base), ("hi", hi / base),
                    ("ple", ple_mean[k][1]), ("lane", B2_BOUND[k][0]), ("oracle", B2_BOUND[k][1])):
        mean[name] += v / len(PROMPTS)
rows.append(["mean, %", "", f"{100 * mean['lo'] - 100:+.1f}", f"{100 * mean['planned'] - 100:+.1f}",
             f"{100 * mean['hi'] - 100:+.1f}", f"{mean['lane']:+.1f}", f"{mean['oracle']:+.1f}"])
table("tps-builds", ["prompt", "B0 tok/s", "B1 low", "planned", "+ T1b", "no lane %", "oracle %"], rows)
print("+ T1b applies the decode time measured with the PLE rows cached, %, by prompt: " + ", ".join(cached)
      + f"; mean {mean['ple']:.1f}")
print("PLE wait as a share of the i-auto cycle, %, by prompt (T1b's ceiling): " + ", ".join(waits))
print(f"T1a planned {-sw['mean']:.2f} % of decode time on the same work; stop line at half, {-sw['mean'] / 2:.2f} %")
print(f"T2 gate (this plan's choice): the replay must predict at least +{T2_GATE_POOLED:.0f} % tokens/s pooled "
      f"against always 8 and no prompt kind below {T2_GATE_WORST:.0f} %; the bounds are "
      f"{pct(tot['t'], tot['tn']) - 100:+.1f} % (rows of no lane) and {pct(tot['t'], tot['tf']) - 100:+.1f} to "
      f"{pct(tot['t'], tot['to']) - 100:+.1f} % (the oracle)")

rows = [[f"B{i + 1}, {name}"] + [f"{STAGE[t][i]:.0f}" for t in (3763, 8008)] +
        [f"{STAGE[3763][i] / 2:.0f} / {STAGE[8008][i] / 2:.0f}"] for i, name in enumerate(("P1", "shared expert"))]
rows.append(["B3, P2"] + [f"{STAGE[t][2][0]:.0f} to {STAGE[t][2][1]:.0f}" for t in (3763, 8008)] +
            ["half its probe's figure"])
table("pps-stop-rules", ["build and stage", "planned ms, 3763", "8008", "stop below, ms"], rows)

print("== 7. noise floors for the comparison (measured)")
rp = D["tables"]["pairs"]["repeatability_all"]["same_work_percent"]
cv = [served[k][7] for k in PROMPTS]
print(f"TPS: same text and cycles under all, pair differences mean {rp['mean']:.2f} %, sd {rp['sd']:.2f} "
      f"({rp['n']} pairs, {rp['min']:.2f} to {rp['max']:.2f}), so 8 pairs resolve "
      f"{2 * rp['sd'] / 8 ** 0.5:.1f} %; as served, cv {min(cv):.1f} to {max(cv):.1f} % over 15 runs a prompt, "
      f"so twice the standard error of the difference of two 15-run means is "
      f"{2 * min(cv) * (2 / 15) ** 0.5:.1f} to {2 * max(cv) * (2 / 15) ** 0.5:.1f} %, of two 24-run means "
      f"{2 * min(cv) * (2 / 24) ** 0.5:.1f} to {2 * max(cv) * (2 / 24) ** 0.5:.1f} %")
se = {k: served[k][7] * (2 / 24) ** 0.5 for k in PROMPTS}
pooled_se = sum(v * v for v in se.values()) ** 0.5 / len(PROMPTS)
print("    two 24-run means resolve, %, by prompt: " + ", ".join(f"{k} {2 * se[k]:.1f}" for k in PROMPTS) +
      f"; the mean over the seven prompts of their differences {2 * pooled_se:.1f}; B1 is planned at "
      f"+{100 / (1 + a_mean) - 100:.2f} % and at least +{100 / (1 + a_lo) - 100:.2f} %")
print("PPS: session means of GPU-only within 1.76 ms (unsplit sessions) and 2.38 ms (the unmodified binary), 3.71 ms "
      "for the long prompt (budget report; reproduced by the checker)")
