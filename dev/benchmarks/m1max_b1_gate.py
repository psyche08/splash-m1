#!/usr/bin/env python3
"""Stage B1 gate in section 3.8 of m1max-speed-budget-and-plan.md.

Eight pairs of fresh servers alternate B0/B1 and B1/B0 on the same binary.
GPU-only, DFlash2, fixed verification width, greedy sampling. Each server
gets a warmup, three short-list holdouts, the 8008-token prompt and one of
the budget's 400-output-token decode prompts. Each request has its own cache
salt. The final cumulative B0–B3 as-served comparison is a separate experiment.

The output directory must be new. Each session has a raw log and JSONL rows.
Exit 0 when the gates pass, 1 below a stop line or with divergent outputs,
and 2 for an incomplete run. Concurrent load is recorded per request.
"""

import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import time

import moe_ane_prefill as bench

TREE = Path(__file__).resolve().parents[2]
ARMS = {"B0": ["all", "layer"], "B1": ["read", "lane"]}
DECODE_ORDER = ("code", "prose", "steps", "think", "prose_zh", "ctx_short", "ctx_long", "code")
ESSAY = ("Write a detailed essay of about 900 words on how the printing press changed European society between "
         "1450 and 1600. Use plain paragraphs without headings or lists.")
TANK = ("A water tank has three inlet pipes and two outlet pipes. Pipe A alone fills the tank in 6 hours, pipe B "
        "in 8 hours and pipe C in 12 hours. Outlet D alone empties a full tank in 10 hours and outlet E in 15 "
        "hours. All five are opened together on an empty tank. After 2 hours pipe A is closed, and one hour "
        "later outlet E is closed. How long does it take in total to fill the tank? Reason step by step, show "
        "every calculation with fractions, and check the result at the end.")
DECODE = {
    "code": ("Write a complete Python module that implements a thread-safe LRU cache with time-to-live expiry: a "
             "class with get, put, delete and a cleanup method, with type hints and docstrings, followed by unit "
             "tests that use unittest. Output only the code."),
    "prose": ESSAY, "steps": TANK, "think": TANK, "ctx_short": ESSAY, "ctx_long": ESSAY,
    "prose_zh": "请用中文写一篇约八百字的文章，介绍活字印刷术的发明及其对知识传播的影响。使用自然段落，不要使用标题或列表。",
}
COMPILERS = {"rustc", "cargo", "clang", "clang++", "swift-frontend", "swiftc", "xcodebuild"}
SPOTLIGHT = {"mds", "mds_stores", "mdworker", "mdworker_shared", "corespotlightd", "mdbulkimport"}
LIMITS = {"prefill_3763_ms": 46, "prefill_8008_ms": 124, "decode_pct": 1.11}


def functions(tag, count):
    return (tag + "\nRead the functions below and answer with just the result of 31+11.\n"
            + "".join(f"def f_{i}(x):\n    return (x * {i % 37 + 1} + {i % 19}) % 97\n\n" for i in range(count)))


def body_for(args, label):
    messages = []
    if label in DECODE:
        if label in ("ctx_short", "ctx_long"):
            context = functions("holdout-APPLE", 10 if label == "ctx_short" else 146)
            messages.extend([{"role": "user", "content": context}, {"role": "assistant", "content": "42"}])
        prompt = DECODE[label]
    elif label == "long":
        prompt = functions("holdout-APPLE", 308)
    else:
        prompt = bench.prompt(label)
    messages.append({"role": "user", "content": prompt})
    return dict(model=args.model, messages=messages, temperature=0, max_tokens=400 if label in DECODE else 12,
                cache_salt="b1-" + label, chat_template_kwargs={"enable_thinking": label == "think"})


def load_sample(exclude):
    lines = subprocess.check_output(["ps", "-axo", "pid=,pcpu=,comm="], text=True).splitlines()
    found = []
    foreign = 0.0
    for line in lines:
        pid, cpu, command = line.split(None, 2)
        if int(pid) in exclude:
            continue
        name = Path(command).name
        foreign += float(cpu)
        if name in COMPILERS or (name in SPOTLIGHT and float(cpu) > 20):
            found.append(name)
    return dict(time=time.time(), compilers_spotlight=found, foreign_cpu=round(foreign, 1))


def measure(session, label, proc, *, request=None, verify_rows="all"):
    before = session.http("/status")
    engine = bench.engine_cpu(session.binary)
    if not engine:
        raise RuntimeError("cannot identify the native engine")
    exclude = {os.getpid(), proc.pid, engine["pid"]}
    samples = [load_sample(exclude)]
    body = request if request is not None else body_for(session.args, label)
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
        pending = executor.submit(session.http, "/v1/chat/completions", body)
        while not pending.done():
            concurrent.futures.wait([pending], timeout=2)
            samples.append(load_sample(exclude))
        reply = pending.result()
    after = session.http("/status")
    timing, metrics = reply["timings"], reply["metrics"]
    message = reply["choices"][0]["message"]
    cycles = after["scheduler"]["decode_batches"] - before["scheduler"]["decode_batches"]
    status = {key: after[key] for key in ("thermal_state", "memory_pressure", "memory_actual", "transport",
                                          "verify_rows", "model_timing")}
    expected = {bench.HOLDOUTS[0]: 3763, bench.HOLDOUTS[1]: 3763, bench.HOLDOUTS[2]: 3764, "long": 8008}
    native_ms = {stage: {key: after["model_timing"][stage][key] - before["model_timing"][stage][key]
                         for key in ("total_gpu_ms", "total_wall_ms")} for stage in ("prefill", "decode")}
    checks = dict(cold=timing["cache_n"] == 0, restarts=after["transport"]["restarts"] == 0,
                  verify_mode=after["verify_rows"] == verify_rows, native_prefill=native_ms["prefill"]["total_wall_ms"] > 0,
                  prompt_length=label not in expected or timing["prompt_n"] == expected[label],
                  timed=timing["prompt_ms"] > 0, finished=reply["choices"][0]["finish_reason"] in ("stop", "length"))
    if verify_rows == "all":
        checks["verify_all"] = checks.pop("verify_mode")
    if label in DECODE:
        checks["dflash"] = cycles > 0 and metrics.get("speculation", {}).get("cycles", 0) > 0
        checks["decode_interval"] = timing["predicted_ms"] > 0 and metrics["decode"]["tokens"] > 0
    counters = {key: value - before["qwen4_experiments"][key]
                for key, value in after.get("qwen4_experiments", {}).items()}
    return dict(label=label, timing=timing, metrics=metrics, usage=reply["usage"], cycles=cycles, feature_counts=counters,
                content=message.get("content"), reasoning=message.get("reasoning_content"),
                finish=reply["choices"][0]["finish_reason"], checks=checks, status=status, load=samples,
                native_interval_ms=native_ms,
                disturbed=any(s["compilers_spotlight"] or s["foreign_cpu"] >= 300 for s in samples),
                request_sha256=hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest())


def run_session(args, arm, index):
    name = f"pair-{index + 1:02d}-{arm}"
    session = bench.Session(args, name, "current", "gpu", {}, "", index + 1)
    output_rows, breaks = ARMS[arm]
    command = session.command() + ["--verify-rows", "all", "--prefill-output-rows", output_rows,
                                   "--decode-breaks", breaks]
    record = dict(arm=arm, pair=index + 1, command=command, rows=[], name=name)
    start = time.monotonic()
    # Formal runs use the normal build and zero profiling flags.
    env = {k: v for k, v in os.environ.items() if not k.startswith("SPLASH_")}
    env.update(HF_HUB_OFFLINE="1", SPLASH_API_KEY=session.key)
    with session.log_path.open("xb") as log, (args.log_dir / f"{name}.jsonl").open("x") as raw:
        proc = subprocess.Popen(command, cwd=TREE, env=env, stdout=log, stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL, start_new_session=True)
        try:
            session.wait_ready(proc)
            record["load_seconds"] = time.monotonic() - start
            startup = session.log_path.read_text(errors="replace")
            flags = ["--decode-breaks lane", "--prefill-output-rows read"]
            record["startup_switch_lines"] = [line for line in startup.splitlines() if any(x in line for x in flags)]
            if any((flag in startup) != (arm == "B1") for flag in flags):
                raise RuntimeError(f"{name}: native startup did not match requested switches")
            for label in (bench.WARMUP, *bench.HOLDOUTS, "long", DECODE_ORDER[index]):
                row = measure(session, label, proc)
                raw.write(json.dumps(bench.tilde(row), ensure_ascii=False) + "\n")
                raw.flush()
                if label != bench.WARMUP:
                    record["rows"].append(row)
                bench.log(f"{name} {label}: prompt {row['timing']['prompt_ms']} ms, "
                          f"decode {row['timing']['predicted_per_second']:.2f} tok/s; {row['checks']}")
                if not all(row["checks"].values()):
                    raise RuntimeError(f"{name} {label} failed: {row['checks']}")
        finally:
            shutdown = session.stop(proc)
        if shutdown["leftover_engine_pids"]:
            raise RuntimeError(f"{name} left a running server or engine")
    return record


def describe(values):
    if not values:
        return dict(pairs=0)
    return dict(pairs=len(values), mean=statistics.mean(values), sd=statistics.stdev(values) if len(values) > 1 else None,
                min=min(values), max=max(values), positive=sum(n > 0 for n in values))


def served_rates(pairs, quiet_only):
    rates = {}
    for arm in ARMS:
        groups = {}
        for pair in pairs:
            for row in pair[arm]["rows"]:
                if quiet_only and row["disturbed"]:
                    continue
                label = row["label"]
                group = "holdouts" if label in bench.HOLDOUTS else label
                groups.setdefault(group, []).append(row)
        rates[arm] = {}
        for group, rows in groups.items():
            timings = [r["timing"] for r in rows]
            prompt_ms = sum(t["prompt_ms"] for t in timings)
            decode_ms = sum(t["predicted_ms"] for t in timings)
            rates[arm][group] = dict(
                requests=len(rows), mean_prefill_ms=prompt_ms / len(rows),
                pps=1000 * sum(t["prompt_n"] - t["cache_n"] for t in timings) / prompt_ms,
                tps=(1000 * sum(r["metrics"]["decode"]["tokens"] for r in rows) / decode_ms
                     if decode_ms and group in DECODE else None))
    return rates


def summarize(pairs):
    samples = {scope: {key: [] for key in LIMITS} for scope in ("all", "undisturbed")}
    comparisons = []
    identical = True
    for pair in pairs:
        results = []
        for off, on in zip(pair["B0"]["rows"], pair["B1"]["rows"], strict=True):
            label = off["label"]
            if label != on["label"] or off["request_sha256"] != on["request_sha256"]:
                raise ValueError("pair contains different prompts")
            same_text = all(off[k] == on[k] for k in ("content", "reasoning", "finish"))
            same_cycles = (off["cycles"] == on["cycles"] and off["metrics"]["decode"] == on["metrics"]["decode"]
                           and off["metrics"].get("speculation") == on["metrics"].get("speculation"))
            clean = not (off["disturbed"] or on["disturbed"])
            identical &= same_text
            result = dict(label=label, same_text=same_text, same_cycles=same_cycles, clean=clean)
            if label in DECODE:
                result["kind"] = "decode_pct"
                result["gain"] = 100 * (1 - on["timing"]["predicted_ms"] / off["timing"]["predicted_ms"])
                result["same_work"] = same_text and same_cycles
            else:
                result["kind"] = "prefill_8008_ms" if label == "long" else "prefill_3763_ms"
                result["gain"] = off["timing"]["prompt_ms"] - on["timing"]["prompt_ms"]
                result["same_work"] = same_text
            results.append(result)
            result["arms"] = {
                arm: dict(ttft_ms=row["metrics"]["request_latency"]["ttft_ms"], pps=row["timing"]["prompt_per_second"],
                          tps=row["timing"]["predicted_per_second"], cycles=row["cycles"])
                for arm, row in (("B0", off), ("B1", on))}
        comparisons.append(results)
        for scope, metrics in samples.items():
            for key, values in metrics.items():
                rows = [r for r in results if r["kind"] == key]
                if rows and all(r["same_work"] and (scope == "all" or r["clean"]) for r in rows):
                    values.append(statistics.mean(r["gain"] for r in rows))
    stats = {scope: {key: describe(values) for key, values in metrics.items()} for scope, metrics in samples.items()}
    enough = all(len(values) == 8 for values in samples["all"].values())
    passed = enough and identical and all(stats["all"][key]["mean"] >= floor for key, floor in LIMITS.items())
    return dict(comparisons=comparisons, stats=stats,
                served_rates={"all": served_rates(pairs, False), "undisturbed": served_rates(pairs, True)},
                stop_lines=LIMITS, identical_text=identical,
                eight_same_work_pairs=enough, passed=passed)


def write_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(bench.tilde(data), indent=2, ensure_ascii=False) + "\n")
    temp.replace(path)


def capture_sources(directory):
    patch = subprocess.check_output(["git", "diff", "--no-ext-diff", "--binary", "HEAD"], cwd=TREE)
    (directory / "source.patch").write_bytes(patch)
    # The benchmark itself can be untracked when an experimental binary is built.
    scripts = {}
    for source in (Path(__file__).resolve(), Path(bench.__file__).resolve()):
        destination = directory / source.name
        shutil.copyfile(source, destination)
        scripts[source.name] = bench.sha256(destination)
    return dict(patch_sha256=hashlib.sha256(patch).hexdigest(), scripts=scripts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log-dir", required=True, type=Path)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--python", required=True, type=Path, help="Python with the server dependencies")
    parser.add_argument("--model", default=bench.DEFAULT_MODEL)
    args = parser.parse_args()
    args.weights = args.weights.resolve(strict=True)
    args.python = args.python.expanduser().absolute()  # preserve the virtual environment's interpreter
    args.log_dir = args.log_dir.resolve()
    args.log_dir.mkdir(parents=True, exist_ok=False)
    args.server_args, args.trees = bench.DEFAULT_SERVER_ARGS, {"current": TREE}
    args.ready_timeout, args.cooldown, args.engine_env = 420, 2, {}
    build = bench.tree_provenance("current", TREE)
    if not build["binary_sha256"] or not build["metallib_sha256"]:
        parser.error("build/splash and build/splash.metallib are required")
    data = dict(build=build, source=capture_sources(args.log_dir),
                server_args=args.server_args, weights=str(args.weights), model=args.model,
                workloads=DECODE_ORDER, machine_start=bench.machine_state(), sessions=[])
    binary = Path(build["binary"])
    pairs = []
    try:
        for index in range(8):
            pair = {}
            for arm in (("B0", "B1") if index % 2 == 0 else ("B1", "B0")):
                if bench.engine_pids(binary):
                    raise RuntimeError(f"an engine from {binary} is running")
                if bench.sha256(binary) != build["binary_sha256"] or bench.sha256(binary.with_suffix(".metallib")) != build["metallib_sha256"]:
                    raise RuntimeError("engine or shader library changed during the gate")
                record = run_session(args, arm, index)
                pair[arm] = record
                data["sessions"].append(record)
                write_json(args.log_dir / "result.json", data)
            pairs.append(pair)
    except Exception as exc:
        data["error"] = str(exc)
        print(data["error"], file=sys.stderr)
    finally:
        data["summary"] = summarize(pairs)
        data["machine_end"] = bench.machine_state()
        write_json(args.log_dir / "result.json", data)
    print(json.dumps(data["summary"]["stats"], indent=2))
    if len(pairs) < 8:
        return 2
    return 0 if data["summary"]["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
