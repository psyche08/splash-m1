#!/usr/bin/env python3
"""Run paired, cold-cache Qwen4 feature comparisons on one build, keeping per-request load and feature receipts."""
import argparse
import json
import os
from pathlib import Path
import statistics
import subprocess
import time

import m1max_b1_gate as b1
import moe_ane_prefill as bench


READ = ["--prefill-output-rows", "read"]
ANE = ["--qwen4-shared-expert-ane", "on"]
CPU = ["--qwen4-cpu-input-projections", "on"]
CAP = ["--single-lane-verify-cap-8", "on"]
LANE = ["--decode-breaks", "lane"]


def flags(arm, floor):
    threshold = ["--draft-probability-floor", str(floor)]
    return {"default": [], "read": READ, "ane": READ + ANE, "cpu": READ + CPU, "cap": READ + CAP,
            "floor": READ + threshold, "lane": READ + LANE, "together": READ + ANE + CPU + CAP + threshold + LANE}[arm]


def request(args, label):
    if label in ("short", "idle", "alternate"):
        prompt = {"short": "What is 31 + 11? Reply with the number only.",
                  "idle": "What is 26 + 16? Reply with the number only.",
                  "alternate": ("A reference catalogue stores each accession number alongside the year "
                                "and language of publication. A librarian checks the index every morning. ") * 140
                               + "What is 31 + 11? Reply with the number only."}[label]
        body = b1.body_for(args, "code")
        body.update(messages=[{"role": "user", "content": prompt}], max_tokens=12)
    else:
        body = b1.body_for(args, label)
    body["cache_salt"] = "qwen4-feature-" + label
    return body


def run_session(args, arm, index):
    name = f"round-{index+1:02d}-{arm}"
    session = bench.Session(args, name, "current", "gpu", {}, "", index + 1)
    if bench.engine_pids(session.binary):
        raise RuntimeError("another engine using this binary is active")
    cmd = session.command() + ["--verify-rows", "auto", *flags(arm, args.floor)]
    env = {k: v for k, v in os.environ.items() if not k.startswith("SPLASH_")}
    env.update(HF_HUB_OFFLINE="1", SPLASH_API_KEY=session.key, VECLIB_MAXIMUM_THREADS="2")
    kind = b1.DECODE_ORDER[index % len(b1.DECODE_ORDER)]
    labels = [bench.WARMUP, kind, *bench.HOLDOUTS, "long"]
    if arm in ("floor", "cap", "lane"):
        labels = [bench.WARMUP, kind]
    else:
        labels.extend(("alternate", "short", "idle"))
    record = {"arm": arm, "round": index + 1, "args": cmd, "rows": []}
    with session.log_path.open("xb") as log, (args.log_dir / f"{name}.jsonl").open("x") as out:
        start = time.monotonic()
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                cwd=session.root, env=env, start_new_session=True)
        try:
            session.wait_ready(proc)
            record["ready_seconds"] = time.monotonic() - start
            for label in labels:
                if label == "idle":
                    time.sleep(20)
                row = b1.measure(session, label, proc, request=request(args, label), verify_rows="auto")
                out.write(json.dumps(bench.tilde(row), ensure_ascii=False) + "\n")
                out.flush()
                if not all(row["checks"].values()):
                    raise RuntimeError(f"{name}/{label}: {row['checks']}")
                if label != bench.WARMUP:
                    record["rows"].append(row)
                bench.log(f"{name} {label}: {row['timing']['prompt_ms']:.1f} ms, {row['feature_counts']}")
            if args.check_release and index == 0 and arm == "together":
                release = session.http("/v1/memory/release", {})
                if not release["released"]:
                    raise RuntimeError("engine did not release its weights while idle")
                label = bench.HOLDOUTS[0]
                original = next(row for row in record["rows"] if row["label"] == label)
                body = request(args, label)
                body["cache_salt"] += "-after-release"
                row = b1.measure(session, label, proc, request=body, verify_rows="auto")
                weights = session.http("/status")["weights"]
                counts = row["feature_counts"]
                row["checks"].update(
                    restored=not weights["released"] and not weights["restoring"]
                    and weights["restores"] == release["weights"]["restores"] + 1
                    and weights["restore_failures"] == release["weights"]["restore_failures"],
                    same_output=all(row[key] == original[key] for key in ("content", "reasoning", "finish")),
                    cpu_restored=counts["cpu_input_calls"] > 0 and counts["cpu_input_rows"] > 0,
                    ane_restored=counts["shared_expert_ane_evaluations"] > 0 and counts["shared_expert_ane_reruns"] == 0,
                )
                record["restored_request"] = row
                record["release"] = release
                record["restored_weights"] = weights
                out.write(json.dumps(bench.tilde(row), ensure_ascii=False) + "\n")
                if not all(row["checks"].values()):
                    raise RuntimeError(f"{name} restoration: {row['checks']}")
        finally:
            record["shutdown"] = session.stop(proc)
    if record["shutdown"]["leftover_engine_pids"]:
        raise RuntimeError(f"{name} left an engine behind")
    return record


def summarize(sessions):
    by_round = {}
    for session in sessions:
        by_round.setdefault(session["round"], {})[session["arm"]] = session["rows"]
    results = {}
    for number, arms in by_round.items():
        for arm, rows in arms.items():
            base = "default" if arm == "read" else "read"
            if arm == "default" or base not in arms:
                continue
            reference = {row["label"]: row for row in arms[base]}
            groups = {}
            for row in rows:
                label = row["label"]
                if label not in reference:
                    continue
                off = reference[label]
                if off["request_sha256"] != row["request_sha256"]:
                    raise RuntimeError("paired requests differ")
                if label in b1.DECODE:
                    group = "decode"
                else:
                    group = "3763" if label in bench.HOLDOUTS else label
                off_t, on_t = off["timing"], row["timing"]
                if group == "decode":
                    delta = (on_t["predicted_per_second"] / off_t["predicted_per_second"] - 1) * 100
                else:
                    delta = off_t["prompt_ms"] - on_t["prompt_ms"]
                output_equal = all(row[k] == off[k] for k in ("content", "reasoning", "finish"))
                groups.setdefault(group, []).append((delta, not (row["disturbed"] or off["disturbed"]), output_equal))
            for group, pairs in groups.items():
                metrics = results.setdefault(arm, {}).setdefault(group, [])
                metrics.append(dict(round=number, mean=statistics.mean(p[0] for p in pairs),
                                    clean=all(p[1] for p in pairs), equal=sum(p[2] for p in pairs), requests=len(pairs)))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log-dir", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--python", type=Path, required=True)
    parser.add_argument("--model", default=bench.DEFAULT_MODEL)
    parser.add_argument("--arms", nargs="+", choices=("default", "read", "ane", "cpu", "cap", "floor", "lane", "together"),
                        default=["default", "read", "ane", "cpu", "floor", "cap", "together"])
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--check-release", action="store_true", help="release and restore the combined arm after timing")
    parser.add_argument("--floor", type=float, default=0.1)
    args = parser.parse_args()
    if len(args.arms) != len(set(args.arms)) or args.rounds < 1 or not 0 < args.floor <= 1:
        parser.error("use distinct arms, at least one round and a floor in (0, 1]")
    args.weights = args.weights.resolve(strict=True)
    args.python = args.python.expanduser().absolute()
    args.log_dir = args.log_dir.resolve()
    args.log_dir.mkdir(parents=True, exist_ok=False)
    args.server_args, args.trees = bench.DEFAULT_SERVER_ARGS, {"current": b1.TREE}
    args.ready_timeout, args.cooldown, args.engine_env = 420, 2, {}
    data = {"build": bench.tree_provenance("current", b1.TREE), "floor": args.floor, "sessions": [],
            "machine_start": bench.machine_state(), "server_args": args.server_args, "veclib_maximum_threads": 2}
    for index in range(args.rounds):
        order = args.arms if index % 2 == 0 else list(reversed(args.arms))
        for arm in order:
            try:
                data["sessions"].append(run_session(args, arm, index))
            except Exception as error:
                data["error"] = {"round": index + 1, "arm": arm, "message": str(error)}
                raise
            finally:
                data["paired"] = summarize(data["sessions"])
                b1.write_json(args.log_dir / "result.json", data)


if __name__ == "__main__":
    main()
