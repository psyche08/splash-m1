#!/usr/bin/env python3
"""Publish complete paired feature runs. Usage: m1max_feature_results.py RAW_DIR OUTPUT_JSON."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import statistics as stats

import m1max_b1_gate as b1
import moe_ane_prefill as bench


COUNTERS = ("trimmed_prefill_plans", "full_prefill_fallback_plans", "cpu_input_calls", "cpu_input_rows",
            "shared_expert_ane_evaluations", "shared_expert_ane_reruns", "draft_floor_steps", "verify_cap_steps")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def file_hash(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def summarize(values):
    if not values:
        return {"n": 0}
    return dict(n=len(values), mean=stats.mean(values), median=stats.median(values), min=min(values),
                max=max(values), sd=stats.stdev(values) if len(values) > 1 else None,
                positive=sum(value > 0 for value in values))


def group(label):
    if label in bench.HOLDOUTS:
        return "3763"
    if label in b1.DECODE:
        return "decode"
    return "8008" if label == "long" else label


def expected_labels(arm, n):
    kind = b1.DECODE_ORDER[(n - 1) % len(b1.DECODE_ORDER)]
    if arm in ("lane", "cap", "floor"):
        return {kind}
    return {kind, *bench.HOLDOUTS, "long", "alternate", "short", "idle"}


def side(row):
    timings, status = row["timing"], row["status"]
    message = json.dumps([row[k] for k in ("content", "reasoning", "finish")], ensure_ascii=False,
                         separators=(",", ":")).encode()
    return dict(prompt_ms=timings["prompt_ms"], predicted_ms=timings["predicted_ms"],
                prompt_per_second=timings["prompt_per_second"], predicted_per_second=timings["predicted_per_second"],
                ttft_ms=row["metrics"]["request_latency"]["ttft_ms"], decode_tokens=row["metrics"]["decode"]["tokens"],
                cache_n=timings["cache_n"], cycles=row["cycles"], speculation=row["metrics"].get("speculation"),
                output_sha256=hashlib.sha256(message).hexdigest(), thermal_state=status["thermal_state"],
                memory_pressure=status["memory_pressure"], memory_actual=status["memory_actual"],
                load=dict(samples=len(row["load"]), foreign_cpu_pct=summarize([v["foreign_cpu"] for v in row["load"]]),
                          compiler_or_spotlight_samples=sum(bool(v["compilers_spotlight"]) for v in row["load"])),
                feature_counts=row["feature_counts"], native_interval_ms=row["native_interval_ms"],
                disturbed=row["disturbed"])


def check_counters(arm, row):
    c = row["feature_counts"]
    require(all(isinstance(c.get(k), int) and c[k] >= 0 for k in COUNTERS),
            f"{arm}/{row['label']} has missing, negative or non-integer counter deltas")
    require(bool(c["cpu_input_calls"]) == bool(c["cpu_input_rows"]),
            f"{arm}/{row['label']} inconsistent CPU calls and rows")
    if c["cpu_input_calls"]:
        require(c["cpu_input_rows"] % 64 == 0 and 128*c["cpu_input_calls"] <= c["cpu_input_rows"] <= 256*c["cpu_input_calls"],
                f"{arm}/{row['label']} CPU row share outside supported widths")
    if arm not in ("cpu", "together"):
        require(c["cpu_input_calls"] == 0, f"CPU work on disabled arm {arm}")
    if arm not in ("ane", "together"):
        require(c["shared_expert_ane_evaluations"] == c["shared_expert_ane_reruns"] == 0,
                f"ANE work on disabled arm {arm}")
    if arm not in ("floor", "together"):
        require(c["draft_floor_steps"] == 0, f"probability floor on disabled arm {arm}")
    if arm not in ("cap", "together"):
        require(c["verify_cap_steps"] == 0, f"verify cap on disabled arm {arm}")


def coverage(arm, rows):
    """Keep fallback and zero-execution results visible even when the requested optimization never ran."""
    counts = Counter()
    for row in rows:
        counts.update(row["feature_counts"])
    long = [r for r in rows if r["label"] in (*bench.HOLDOUTS, "long", "alternate")]
    result = dict(feature_counts=dict(counts), eligible_long_requests=len(long),
                  cpu_requested=arm in ("cpu", "together"), ane_requested=arm in ("ane", "together"),
                  long_requests_with_cpu=sum(r["feature_counts"]["cpu_input_calls"] > 0 for r in long),
                  long_requests_with_ane=sum(r["feature_counts"]["shared_expert_ane_evaluations"] > 0 for r in long),
                  requests_with_ane_rerun=sum(r["feature_counts"]["shared_expert_ane_reruns"] > 0 for r in rows))
    result["all_eligible_cpu_observed"] = (result["long_requests_with_cpu"] == len(long)
                                            if long and result["cpu_requested"] else None)
    result["all_eligible_ane_observed"] = (result["long_requests_with_ane"] == len(long)
                                            if long and result["ane_requested"] else None)
    return result


def pair_item(off, on):
    label = on["label"]
    require(off["request_sha256"] == on["request_sha256"] and off["timing"]["prompt_n"] == on["timing"]["prompt_n"],
            f"unmatched request for {label}")
    left, right = side(off), side(on)
    return dict(label=label, request_sha256=on["request_sha256"], input_tokens=on["timing"]["prompt_n"],
                off=left, on=right, feature_counts=right["feature_counts"], clean=not (left["disturbed"] or right["disturbed"]),
                cold=left["cache_n"] == right["cache_n"] == 0, equal_output=left["output_sha256"] == right["output_sha256"],
                equal_cycles=left["cycles"] == right["cycles"],
                equal_decode=left["decode_tokens"] == right["decode_tokens"] and left["speculation"] == right["speculation"])


def same_work(row):
    return row["equal_cycles"] and row["equal_decode"] and row["equal_output"]


def tps_change(row):
    return (row["on"]["predicted_per_second"] / row["off"]["predicted_per_second"] - 1) * 100


def saved_pct(row):
    return 100 * (1 - row["on"]["predicted_ms"] / row["off"]["predicted_ms"])


def seven_classes(rows):
    by_kind = {}
    for kind in b1.DECODE:
        class_rows = [r for r in rows if r["label"] == kind]
        rates = {}
        for arm in ("off", "on"):
            ms = sum(r[arm]["predicted_ms"] for r in class_rows)
            rates[arm] = sum(r[arm]["decode_tokens"] for r in class_rows)*1000/ms if ms else None
        by_kind[kind] = dict(repeats=len(class_rows), pooled_tps=rates,
                             served_tps_change_pct=summarize([tps_change(r) for r in class_rows]),
                             same_work_time_saved_pct=summarize([saved_pct(r) for r in class_rows if same_work(r)]))
    complete = all(k["repeats"] for k in by_kind.values())
    means = [v["served_tps_change_pct"]["mean"] for v in by_kind.values() if v["repeats"]]
    tps = {arm: stats.mean(v["pooled_tps"][arm] for v in by_kind.values()) if complete else None
           for arm in ("off", "on")}
    return dict(by_class=by_kind, complete=complete, equal_weight_tps=tps,
                equal_weight_tps_change_pct=stats.mean(means) if complete else None,
                same_work_time_saved_pct=summarize([saved_pct(r) for r in rows if same_work(r)]))


def per_arm(rows, arm):
    if not rows:
        return {"requests": 0}
    values = [r[arm] for r in rows]
    decode_ms = sum(v["predicted_ms"] for v in values)
    samples = sum(v["load"]["samples"] for v in values)
    memory = {k: max(v["memory_actual"][k] for v in values) for k in ("current_bytes", "allocated_bytes", "peak_bytes")}
    counters = Counter()
    for v in values:
        counters.update(v["feature_counts"])
    return dict(requests=len(rows), pps=sum(r["input_tokens"]-r[arm]["cache_n"] for r in rows)*1000/sum(v["prompt_ms"] for v in values),
                ttft_ms=stats.mean(v["ttft_ms"] for v in values),
                tps=sum(v["decode_tokens"] for v in values)*1000/decode_ms if decode_ms else None,
                thermal_states=dict(Counter(v["thermal_state"] for v in values)),
                memory_pressure=dict(Counter(v["memory_pressure"] for v in values)), highest_reported_memory_bytes=memory,
                feature_counts=dict(counters), requests_with_ane_rerun=sum(v["feature_counts"]["shared_expert_ane_reruns"] > 0 for v in values),
                load=dict(samples=samples, disturbed_requests=sum(v["disturbed"] for v in values),
                          foreign_cpu_pct_mean=sum(v["load"]["samples"]*v["load"]["foreign_cpu_pct"]["mean"] for v in values)/samples,
                          foreign_cpu_pct_peak=max(v["load"]["foreign_cpu_pct"]["max"] for v in values),
                          compiler_or_spotlight_samples=sum(v["load"]["compiler_or_spotlight_samples"] for v in values)))


def publish(src, nrounds, expected_arms=None):
    d = json.loads((src / "result.json").read_text())
    require("error" not in d and d["sessions"], "incomplete or failed run")
    arms = set(expected_arms or (s["arm"] for s in d["sessions"]))
    require("read" in arms and (len(arms) > 1), "a read baseline and at least one comparison are required")
    sessions = {}
    totals = defaultdict(list)
    files = {}
    for session in d["sessions"]:
        arm, n = session["arm"], session["round"]
        key = (n, arm)
        rows = {r["label"]: r for r in session["rows"]}
        require(key not in sessions and len(rows) == len(session["rows"]) and set(rows) == expected_labels(arm, n),
                f"duplicate or missing measured workload for round {n}/{arm}")
        require(not session["shutdown"]["leftover_engine_pids"], f"unclean shutdown for {n}/{arm}")
        for row in rows.values():
            require(row["checks"] and all(row["checks"].values()) and row["timing"]["cache_n"] == 0 and row["load"],
                    f"failed check or missing load samples for {n}/{arm}/{row['label']}")
            check_counters(arm, row)
        sessions[key] = rows
        totals[arm].extend(rows.values())
        for suffix in (".log", ".jsonl"):
            name = f"round-{n:02d}-{arm}{suffix}"
            files[name] = file_hash(src/name)
    require(set(sessions) == {(n,a) for n in range(1,nrounds+1) for a in arms}, "incomplete round/arm matrix")
    comparisons = {}
    for arm in sorted(arms):
        baseline = "default" if arm == "read" else "read"
        if arm == "default" or baseline not in arms:
            continue
        groups = defaultdict(list)
        for n in range(1, nrounds+1):
            pairs = defaultdict(list)
            for label, on in sessions[n, arm].items():
                require(label in sessions[n, baseline], f"missing {baseline} reference for {n}/{label}")
                pairs[group(label)].append(pair_item(sessions[n, baseline][label], on))
            for g, items in pairs.items():
                delta = (stats.mean(tps_change(r) for r in items) if g == "decode" else
                         stats.mean(r["off"]["prompt_ms"]-r["on"]["prompt_ms"] for r in items))
                groups[g].append(dict(round=n, delta=delta, clean=all(r["clean"] for r in items), rows=items))
        comparisons[arm] = {}
        for g, rounds in groups.items():
            rows = [row for r in rounds for row in r["rows"]]
            quiet_rounds = [r for r in rounds if r["clean"]]
            quiet_rows = [row for r in quiet_rounds for row in r["rows"]]
            item = dict(baseline=baseline, rounds=rounds, all=summarize([r["delta"] for r in rounds]),
                        undisturbed=summarize([r["delta"] for r in quiet_rounds]),
                        equal_output=sum(r["equal_output"] for r in rows), same_work=sum(same_work(r) for r in rows),
                        off=per_arm(rows, "off"), on=per_arm(rows, "on"),
                        undisturbed_arms={a:per_arm(quiet_rows,a) for a in ("off","on")})
            if g == "decode":
                item["seven_class"] = seven_classes(rows)
                item["undisturbed_seven_class"] = seven_classes(quiet_rows)
            comparisons[arm][g] = item
    build = d["build"]
    identity = {k:build.get(k) for k in ("head","build_identity","dirty","binary_sha256","metallib_sha256")}
    require(all(isinstance(identity[k], str) and len(identity[k]) == 64 for k in ("binary_sha256", "metallib_sha256")),
            "input lacks executable or metallib SHA-256")
    checks = {arm:coverage(arm, rs) for arm,rs in totals.items()}
    model_args = {s["args"][s["args"].index("--model")+1] for s in d["sessions"]}
    require(len(model_args) == 1, "paired arms used different model identifiers")
    return dict(implementation=identity["head"], build=identity, model=model_args.pop(), rounds=nrounds,
                measure="Prefill ms saved; served decode TPS percent change; same-work decode elapsed percent saved.",
                sha256=file_hash(src/"result.json"), raw_files_sha256=files, floor=d["floor"], fixed=d["server_args"],
                veclib_maximum_threads=d["veclib_maximum_threads"], verify_rows="auto",
                feature_counts={a:v["feature_counts"] for a,v in checks.items()}, producer_validation=checks,
                load_by_arm={a:dict(measured=len(rs), disturbed=sum(r["disturbed"] for r in rs)) for a,rs in totals.items()},
                comparisons=comparisons)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw_dir", type=Path)
    parser.add_argument("output_json", type=Path)
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--arms", nargs="+", help="require this exact measured arm set")
    args = parser.parse_args()
    result = publish(args.raw_dir, args.rounds, args.arms)
    args.output_json.write_text(json.dumps(result, indent=1, ensure_ascii=False, allow_nan=False)+"\n")
