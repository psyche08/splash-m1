#!/usr/bin/env python3
"""Paired prefill benchmark for Qwen4 MoE hot experts on the ANE.

Runs an ordered plan of server sessions, one at a time. Each session starts a
fresh `python -m server.server` (its own process group, cwd = the tree that
owns the binary), sends a warmup prompt and three holdout prompts, and reads
for every request the response timings, the slice of the server log written
during it, the engine's /status prefill counters before and after, and the
CPU time the engine process used through it (engine_cpu, from ps, where the
one engine process is found).

Each row is checked: nothing cached, the engine the server started with still
the one that answers (after a command that failed the server starts another
engine and runs the request again, and answers it: only what the failed run
and the new engine's warmup logged tells its counters from any other's, and
nothing the counters of the requests after it), the ANE counters its mode
expects and the timing lines its session asked for, in which no evaluate step
may start before the gather beside its layer's classify step ended. These
decide the exit code.
Whether the answer holds a standalone 42 is kept per row (answer_42) and
counted in the summary, but decides nothing: twelve output tokens at times end
before the number, after a prefill that was fine.

Modes: gpu (no --moe-ane-experts), serial (the profile verbatim: one ANE
evaluation per expert) and group3 ("group3/" + the profile: up to three
equal-capacity experts of a layer per evaluation).

A session may add environment of its own after its mode. With
SPLASH_MOE_ANE_TIMING=1 the engine writes one moe-ane-timing line per prefill
command (runtime/ops/HotExperts.cpp), which each row keeps and sums per
prompt; the summary gives every part per prompt and per layer or call, and
reconciles each hot mode's wall time with the GPU-only sessions of its tree.
With 2 a tree that merges the ANE's rows on the GPU also runs that merge in a
command buffer of its own and times it (merge_gpu): one more buffer per hot
layer, so such a session's wall and idle times are not its tree's.

Standard library only. Paths are taken as arguments (~ is expanded) and the
home directory is written as ~ in everything stored.

Example:
  python3 dev/benchmarks/moe_ane_prefill.py \
    --tree base=~/src/splash-base --tree exp=~/src/splash-m1 \
    --session gpu-a:base:gpu --session g3-a:base:group3 --session g3-b:exp:group3 \
    --session g3-t:exp:group3:SPLASH_MOE_ANE_TIMING=1 \
    --coverage ~/runs/qwen4-npumoe-coverage-m1max.json --profile-key 3x40 \
    --weights ~/Library/Application\\ Support/Splash/models/.resolved/<digest> \
    --python ~/Library/Application\\ Support/Splash-M1/current/python/bin/python3 \
    --log-dir ~/runs/logs --out ~/runs/result.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import secrets
import signal
import socket
import statistics
import subprocess
import sys
import time
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener

HOME = str(Path.home())
MODES = ("gpu", "serial", "group3")
GROUP_PREFIX = "group3/"
GROUP_WIDTH = 3
PREFILL_TOKEN_BUDGET = 2048  # SPLASH_PREFILL_TOKEN_BUDGET (runtime/metal/abi/ExecutionGeometry.h)
DEFAULT_MODEL = "omlx/Qwen4-35B-A3B-oQ4e-mtp-dccbbf48"
DEFAULT_SERVER_ARGS = (
    "--max-context 8192 --max-memory 36G --max-cache-disk 0 --expert-memory off "
    "--ple-memory 215M --activations bf16 --kv-format int8 --no-webui --idle-release off"
)
WARMUP = "warmup-MANGO"
HOLDOUTS = ("holdout-APPLE", "holdout-PEAR", "holdout-PLUM")

CLIENT = build_opener(ProxyHandler({}))  # no system proxy for 127.0.0.1

RE_EXPERT = re.compile(r"moe-ane layer (\d+) expert (\d+) rows (\d+) capacity (\d+) device (ANE|GPU-fallback)\s*$")
RE_EVAL = re.compile(r"moe-ane evaluation layer (\d+) group (\d+) success (\d+)\s*$")
RE_EXCEPTION = re.compile(r"moe-ane evaluation: ")
RE_STOPPED = re.compile(r"moe-ane layer \d+ group starting at expert \d+: .*; using GPU")
RE_ANSWER = re.compile(r"(?<![0-9])42(?![0-9])")
TIMING_ENV = "SPLASH_MOE_ANE_TIMING"
TIMING_TAG = "moe-ane-timing"
RE_TIMING = re.compile(TIMING_TAG + r" (\{.*\})\s*$")
# The command's own times in a timing line; every other key is a part:
# [count, sum, least, most, times before the most, counts per bucket, sums
# per bucket], in microseconds. A time falls in a bucket by its magnitude;
# these are the buckets' upper bounds but the last's (bucketBounds in
# runtime/ops/HotExperts.cpp).
COMMAND_KEYS = ("wall_us", "gpu_us", "buffers_us")
BUCKET_BOUNDS_US = (50, 100, 200, 400, 800, 1600, 3200, 6400, 12800)


def prompt(tag: str) -> str:
    return (
        tag
        + "\nRead the functions below and answer with just the result of 31+11.\n"
        + "".join(f"def f_{i}(x):\n    return (x * {i % 37 + 1} + {i % 19}) % 97\n\n" for i in range(146))
    )


def tilde(value):
    """Replace the home directory by ~ in every string of a JSON-like value."""
    if isinstance(value, str):
        return value.replace(HOME, "~")
    if isinstance(value, list):
        return [tilde(v) for v in value]
    if isinstance(value, dict):
        return {tilde(k): tilde(v) for k, v in value.items()}
    return value


def expand(path: str) -> Path:
    return Path(os.path.expanduser(path)).resolve()


def log(message: str) -> None:
    print(time.strftime("%H:%M:%S"), tilde(message), flush=True)


def run(cmd, cwd=None, check=False) -> str:
    try:
        result = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=60, check=check)
        return (result.stdout + result.stderr).strip()
    except (OSError, subprocess.SubprocessError) as error:
        return f"error: {error}"


def sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


# ---------------------------------------------------------------- profile

def parse_profile(text: str) -> list[tuple[int, int, int]]:
    body = text[len(GROUP_PREFIX):] if text.startswith(GROUP_PREFIX) else text
    entries = []
    for item in body.split(","):
        layer, expert, capacity = (int(x) for x in item.split(":"))
        entries.append((layer, expert, capacity))
    return entries


def groups_per_step(entries, mode: str) -> list[list[tuple[int, int, int]]]:
    """Mirror HotExperts::create: per layer, the first group with room and the
    same capacity takes the next expert (width 3 for group3, 1 for serial)."""
    width = GROUP_WIDTH if mode == "group3" else 1
    layers: dict[int, list[list[tuple[int, int, int]]]] = {}
    for spec in entries:
        groups = layers.setdefault(spec[0], [])
        for group in groups:
            if len(group) < width and group[0][2] == spec[2]:
                group.append(spec)
                break
        else:
            groups.append([spec])
    return [g for layer in sorted(layers) for g in layers[layer]]


def expected_counters(entries, mode: str, tokens: int, budget: int) -> dict:
    """What a fully routed prompt should produce: every expert job fills its
    capacity in every prefill step. Steps = ceil(tokens / budget)."""
    if mode == "gpu":
        return dict(prefill_steps=None, hot_layers=0, expert_result_lines=0, ane_hardware_calls=0, ane_rows=0,
                    ane_capacity_slots=0, evaluation_lines=0)
    steps = -(-tokens // budget)
    groups = groups_per_step(entries, mode)
    multi = sum(1 for g in groups if len(g) > 1)
    slots = sum(c for _, _, c in entries) * steps
    return dict(
        prefill_steps=steps,
        hot_layers=len({layer for layer, _, _ in entries}) * steps,
        expert_result_lines=len(entries) * steps,
        ane_hardware_calls=len(groups) * steps,
        ane_rows=slots,
        ane_capacity_slots=slots,
        evaluation_lines=multi * steps,
    )


# ---------------------------------------------------------------- log slice

def parse_slice(text: str, mode: str) -> dict:
    lines = text.splitlines()
    experts, evaluations, exceptions, stopped, no_ane, using_gpu, other = [], [], [], [], [], [], []
    timing = []
    for line in lines:
        stripped = line.strip()
        # The server may prefix engine lines; find the moe-ane token anywhere.
        at = stripped.find("moe-ane")
        tail = stripped[at:] if at >= 0 else stripped
        if m := RE_TIMING.match(tail):
            timing.append(json.loads(m[1]))
        elif m := RE_EXPERT.match(tail):
            experts.append((int(m[1]), int(m[2]), int(m[3]), int(m[4]), m[5]))
        elif m := RE_EVAL.match(tail):
            evaluations.append((int(m[1]), int(m[2]), int(m[3])))
        elif RE_EXCEPTION.match(tail):
            exceptions.append(stripped)
        elif RE_STOPPED.match(tail):
            stopped.append(stripped)
        elif at >= 0:
            other.append(stripped)
        if "no ANE resources" in stripped:
            no_ane.append(stripped)
        if "using GPU" in stripped:
            using_gpu.append(stripped)
    ane = [e for e in experts if e[4] == "ANE"]
    fallback = [e for e in experts if e[4] != "ANE"]
    if mode == "group3":
        # One hardware call per evaluation line (groups of 2-3) plus each
        # singleton group's expert line, which logs no evaluation line.
        grouped = sum(n for _, n, _ in evaluations)
        hardware = len(evaluations) + max(0, len(ane) - grouped)
    else:
        hardware = len(ane)
    return dict(
        moe_ane_lines=sum(1 for line in lines if "moe-ane" in line and TIMING_TAG + " {" not in line),
        timing_commands=timing,
        expert_result_lines=len(experts),
        ane_expert_lines=len(ane),
        ane_hardware_calls=hardware,
        evaluation_lines=len(evaluations),
        evaluation_group_sizes=sorted({n for _, n, _ in evaluations}),
        failed_evaluations=sum(1 for *_, ok in evaluations if ok != 1),
        ane_rows=sum(e[2] for e in ane),
        ane_capacity_slots=sum(e[3] for e in ane),
        ane_layers=len({e[0] for e in ane}),
        ane_experts=len({(e[0], e[1]) for e in ane}),
        fallback_events=len(fallback),
        fallback_rows=sum(e[2] for e in fallback),
        exception_lines=exceptions,
        stopped_group_lines=stopped,
        using_gpu_lines=using_gpu,
        no_ane_resources_lines=no_ane,
        other_moe_ane_lines=other,
    )


def prompt_timing(commands: list[dict]) -> dict | None:
    """The timing lines of one prompt's prefill commands as one: the commands'
    times and each part's sum in ms; each part's count, least and most, each
    command's most with the number of times before it, and the part's counts
    and sums (ms) per bucket."""
    if not commands:
        return None
    total = {k.replace("_us", "_ms"): sum(c[k] for c in commands) / 1000 for k in COMMAND_KEYS}
    # The time no buffer of the commands ran: host steps leave the GPU idle.
    total["idle_ms"] = total["gpu_ms"] - total["buffers_ms"]
    parts: dict[str, dict] = {}
    buckets = len(BUCKET_BOUNDS_US) + 1
    for command in commands:
        for name, value in command.items():
            if name in COMMAND_KEYS:
                continue
            count, total_us, least, most, most_at, counts, sums = value
            part = parts.setdefault(name, dict(count=0, ms=0.0, least_us=least, most_us=most, command_most=[],
                                               bucket_counts=[0] * buckets, bucket_ms=[0.0] * buckets))
            part["count"] += count
            part["ms"] += total_us / 1000
            part["least_us"], part["most_us"] = min(part["least_us"], least), max(part["most_us"], most)
            part["command_most"].append(dict(us=most, at=most_at))
            for bucket in range(buckets):
                part["bucket_counts"][bucket] += counts[bucket]
                part["bucket_ms"][bucket] += sums[bucket] / 1000
    for part in parts.values():
        part["mean_us"] = part["ms"] * 1000 / part["count"]
    return dict(commands=len(commands), **total, parts=parts)


def checks_for(row: dict, mode: str, expected: dict, timed: bool) -> dict:
    c = row["counters"]
    checks = {
        "cached_zero": row["cached"] == 0,
        # An engine that failed a command, as a hot layer's classify step
        # does at a stage a merge refused (runtime/ops/HotExperts.cpp), exits,
        # and the server runs the request again on the next one. The count is
        # the session's, the warmup's restarts with it; a /status that did not
        # answer leaves it unknown, as it does the batches below.
        "no_engine_restart": row["status_after"].get("engine_restarts") in (None, 0),
        "no_exceptions": not c["exception_lines"],
        "no_using_gpu": not c["using_gpu_lines"],
        "no_ane_resources_absent": not c["no_ane_resources_lines"],
    }
    # One timing line per prefill command, each hot layer and evaluation of
    # the prompt counted once; none from a session that did not ask for them.
    t = row["timing"]
    batches = row["status"].get("scheduler_prefill_batches_delta")
    checks["timing_lines"] = (t is not None and batches in (None, t["commands"])) if timed else t is None
    if t is not None and mode != "gpu":
        parts = t["parts"]
        checks["timing_layers"] = all(parts.get(k, {}).get("count") == expected["hot_layers"]
                                      for k in ("margin", "merge_gap", "step_engine"))
        checks["timing_calls"] = parts.get("call_engine", {}).get("count") == expected["ane_hardware_calls"]
        # The evaluate step reads on the CPU the rows the gather beside the
        # classify step wrote, and nothing but the order of the queue's
        # buffers holds it behind the gather: one taken up before the later of
        # the classify step's return and the gather's end (evaluate_pickup
        # below zero) may have fed the ANE stale rows, with every counter as
        # expected. A tree from before that gather counts from the classify
        # step's return, which the step never precedes.
        least = parts.get("evaluate_pickup", {}).get("least_us")
        checks["evaluate_after_gather"] = least is not None and least >= 0
    if mode == "gpu":
        checks["no_moe_ane_lines"] = c["moe_ane_lines"] == 0
    else:
        checks.update(
            expert_result_lines=c["expert_result_lines"] == expected["expert_result_lines"],
            ane_hardware_calls=c["ane_hardware_calls"] == expected["ane_hardware_calls"],
            ane_rows=c["ane_rows"] == expected["ane_rows"],
            ane_capacity_slots=c["ane_capacity_slots"] == expected["ane_capacity_slots"],
            evaluation_lines=c["evaluation_lines"] == expected["evaluation_lines"],
            failed_evaluations_zero=c["failed_evaluations"] == 0,
            fallback_events_zero=c["fallback_events"] == 0,
        )
    return checks


# ---------------------------------------------------------------- /status

def find_key(value, key):
    """The first value stored under `key` anywhere in a JSON tree."""
    if isinstance(value, dict):
        if key in value:
            return value[key]
        for child in value.values():
            found = find_key(child, key)
            if found is not None:
                return found
    elif isinstance(value, list):
        for child in value:
            found = find_key(child, key)
            if found is not None:
                return found
    return None


def status_snapshot(status) -> dict:
    """Engine prefill counters from /status (runtime/engine/Status.cpp):
    model_timing.prefill.{total,last}_{gpu,wall}_ms (model lifetime, includes
    warmup) and the request metrics' prefill_* fields; and the server's count
    of the engines it started after the first (server/backend.py,
    transport.restarts)."""
    if status is None:
        return {}
    snap = {}
    timing = find_key(status, "model_timing")
    if isinstance(timing, dict) and isinstance(timing.get("prefill"), dict):
        for k, v in timing["prefill"].items():
            snap[f"model_prefill_{k}"] = v
    metrics = find_key(status, "metrics")
    if isinstance(metrics, dict):
        for k in ("prefill_input_tokens", "prefill_wall_ms", "prefill_tokens_per_second"):
            if k in metrics:
                snap[f"metrics_{k}"] = metrics[k]
    for k in ("prefill_batches", "prefill_rows"):
        v = find_key(status, k)
        if isinstance(v, (int, float)):
            snap[f"scheduler_{k}"] = v
    transport = status.get("transport") if isinstance(status, dict) else None
    if isinstance(transport, dict) and isinstance(transport.get("restarts"), int):
        snap["engine_restarts"] = transport["restarts"]
    return snap


def status_delta(before: dict, after: dict) -> dict:
    delta = {}
    for k in ("model_prefill_total_gpu_ms", "model_prefill_total_wall_ms", "metrics_prefill_input_tokens",
              "metrics_prefill_wall_ms", "scheduler_prefill_batches", "scheduler_prefill_rows"):
        if isinstance(before.get(k), (int, float)) and isinstance(after.get(k), (int, float)):
            delta[k.replace("model_prefill_total_", "prefill_") + "_delta"] = after[k] - before[k]
    for k in ("model_prefill_last_gpu_ms", "model_prefill_last_wall_ms"):
        if k in after:
            delta[k.replace("model_", "")] = after[k]
    return delta


# ---------------------------------------------------------------- machine / provenance

def machine_state() -> dict:
    loads = None
    try:
        loads = list(os.getloadavg())
    except OSError:
        pass
    batt = run(["pmset", "-g", "batt"])
    source = re.search(r"Now drawing from '([^']+)'", batt)
    vm = run(["vm_stat"])
    pages = {m[1]: int(m[2]) for m in re.finditer(r'^"?(Pages [^:"]+)"?:\s+(\d+)\.', vm, re.M)}
    page_size = int(m[1]) if (m := re.search(r"page size of (\d+) bytes", vm)) else 16384
    return dict(
        captured_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        macos=run(["sw_vers"]).replace("\t", " ").splitlines(),
        machine=platform.machine(),
        cpu=run(["sysctl", "-n", "machdep.cpu.brand_string"]),
        pmset_therm=run(["pmset", "-g", "therm"]).splitlines(),
        power_source=source[1] if source else None,
        pmset_batt=batt.splitlines(),
        uptime=run(["uptime"]),
        load_averages=loads,
        memory_gib=dict(
            free=round(pages.get("Pages free", 0) * page_size / 2**30, 2),
            inactive=round(pages.get("Pages inactive", 0) * page_size / 2**30, 2),
            wired=round(pages.get("Pages wired down", 0) * page_size / 2**30, 2),
        ),
        top_cpu=run(["ps", "-Ao", "pid,pcpu,rss,comm", "-r"]).splitlines()[:11],
    )


def tree_provenance(name: str, path: Path) -> dict:
    binary, metallib = path / "build/splash", path / "build/splash.metallib"
    status = run(["git", "status", "--porcelain"], cwd=path)
    identity = path / "build/engine/build-identity.json"
    return dict(
        name=name,
        path=str(path),
        binary=str(binary),
        binary_sha256=sha256(binary),
        metallib_sha256=sha256(metallib),
        build_identity=json.loads(identity.read_text()) if identity.is_file() else None,
        head=run(["git", "rev-parse", "HEAD"], cwd=path),
        dirty=bool(status),
        status_porcelain=status.splitlines(),
    )


# ---------------------------------------------------------------- oMLX guard

class Omlx:
    def __init__(self, url: str, settings: Path):
        self.url = url.rstrip("/")
        self.key = json.loads(settings.read_text())["auth"]["api_key"]

    def api(self, path, body=None, timeout=420):
        req = Request(self.url + path, data=None if body is None else json.dumps(body).encode(),
                      headers={"Authorization": "Bearer " + self.key, "Content-Type": "application/json"})
        try:
            with CLIENT.open(req, timeout=timeout) as r:
                return json.load(r)
        except HTTPError as e:
            raise RuntimeError(f"oMLX {path}: HTTP {e.code}") from None

    def state(self) -> dict:
        health = self.api("/health")
        models = self.api("/admin/api/models")["models"]
        activity = self.api("/admin/api/activity").get("active_models", {})
        return dict(
            default_model=health.get("default_model"),
            pid=health.get("pid"),
            loaded=sorted(m["id"] for m in models if m.get("loaded")),
            active_requests=activity.get("total_active_requests"),
            waiting_requests=activity.get("total_waiting_requests"),
        )

    def wait_idle(self, seconds=300):
        for _ in range(seconds):
            a = self.api("/admin/api/activity").get("active_models", {})
            if not (a.get("total_active_requests") or a.get("total_waiting_requests")):
                return
            time.sleep(1)
        raise RuntimeError("oMLX stayed busy")

    def unload_all(self, ids):
        self.wait_idle()
        for model in ids:
            log(f"oMLX: unloading {model}")
            self.api(f"/admin/api/models/{model}/unload", {})
        if self.state()["loaded"]:
            raise RuntimeError("oMLX models still loaded after unload")

    def restore(self, ids):
        for model in ids:
            for attempt in range(4):
                if model in self.state()["loaded"]:
                    break
                try:
                    log(f"oMLX: loading {model} (attempt {attempt + 1})")
                    self.api(f"/admin/api/models/{model}/load", {})
                except RuntimeError as error:
                    log(f"oMLX restore retry: {error}")
                    if attempt == 3:
                        self.wait_idle()
                        if not self.state()["loaded"]:
                            self.api("/admin/api/reload", {})
                        break
                    time.sleep(8)


# ---------------------------------------------------------------- server session

def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def engine_pids(binary: Path) -> list[int]:
    out = run(["pgrep", "-f", str(binary)])
    return [int(p) for p in out.split() if p.isdigit() and int(p) != os.getpid()]


def cpu_seconds(text: str) -> float | None:
    """A ps CPU time, [[dd-]hh:]mm:ss.cc, in seconds."""
    try:
        days, _, clock = text.rpartition("-")
        seconds = 0.0
        for part in clock.split(":"):
            seconds = seconds * 60 + float(part)
        return int(days or 0) * 86400 + seconds
    except ValueError:
        return None


def engine_cpu(binary: Path) -> dict | None:
    """The user and system CPU time the engine of `binary` has used so far, in
    seconds, as ps gives them to a hundredth: of the process that runs the
    binary, not of the server, whose arguments name it. None unless there is
    one such process."""
    found = []
    for pid in engine_pids(binary):
        fields = run(["ps", "-o", "utime=,stime=,args=", "-p", str(pid)]).split(None, 2)
        if len(fields) == 3 and (fields[2] + " ").startswith(str(binary) + " "):
            found.append(dict(pid=pid, user_s=cpu_seconds(fields[0]), system_s=cpu_seconds(fields[1])))
    if len(found) != 1 or None in found[0].values():
        return None
    return found[0]


def cpu_delta(before: dict | None, after: dict | None) -> dict | None:
    """The CPU time one engine process used between two readings."""
    if not before or not after or before["pid"] != after["pid"]:
        return None
    user, system = after["user_s"] - before["user_s"], after["system_s"] - before["system_s"]
    return dict(pid=after["pid"], user_s=round(user, 2), system_s=round(system, 2), total_s=round(user + system, 2))


class Session:
    def __init__(self, args, name: str, tree: str, mode: str, own_env: dict, profile: str, round_index: int):
        self.args, self.name, self.tree, self.mode, self.round = args, name, tree, mode, round_index
        self.own_env = own_env
        self.env = {**args.engine_env, **own_env}
        self.timed = self.env.get(TIMING_ENV) in ("1", "2")
        self.root = args.trees[tree]
        self.binary = self.root / "build/splash"
        self.key = secrets.token_hex(16)
        self.port = free_port()
        self.profile = profile
        self.log_path = args.log_dir / f"{name}.log"

    def http(self, path, body=None, timeout=900):
        req = Request(f"http://127.0.0.1:{self.port}{path}", data=None if body is None else json.dumps(body).encode(),
                      headers={"Authorization": "Bearer " + self.key, "Content-Type": "application/json"})
        with CLIENT.open(req, timeout=timeout) as r:
            return json.load(r)

    def status(self):
        try:
            return self.http("/status", timeout=60)
        except Exception as error:  # noqa: BLE001 - recorded, not fatal
            log(f"{self.name}: /status failed: {error}")
            return None

    def command(self) -> list[str]:
        cmd = [str(self.args.python), "-m", "server.server", str(self.args.weights), "--model", self.args.model,
               "--host", "127.0.0.1", "--port", str(self.port), "--binary", str(self.binary),
               *self.args.server_args.split()]
        if self.mode == "serial":
            cmd += ["--moe-ane-experts", self.profile]
        elif self.mode == "group3":
            cmd += ["--moe-ane-experts", GROUP_PREFIX + self.profile]
        return cmd

    def run(self) -> dict:
        env = dict(os.environ, SPLASH_API_KEY=self.key, HF_HUB_OFFLINE="1", **self.env)
        cmd = self.command()
        record = dict(name=self.name, tree=self.tree, mode=self.mode, round=self.round, port=self.port,
                      group=group_key(self.tree, self.mode, self.own_env),
                      log=str(self.log_path), engine_env=self.env, own_engine_env=self.own_env,
                      command=[c if not c.startswith(GROUP_PREFIX) and c != self.profile else
                               ("group3/<profile>" if c.startswith(GROUP_PREFIX) else "<profile>") for c in cmd],
                      started_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"), rows=[], warmup=None, error=None)
        log(f"session {self.name}: tree={self.tree} mode={self.mode} port={self.port}")
        start = time.monotonic()
        with self.log_path.open("wb") as out:
            proc = subprocess.Popen(cmd, cwd=self.root, env=env, stdout=out, stderr=subprocess.STDOUT,
                                    stdin=subprocess.DEVNULL, start_new_session=True)
            try:
                self.wait_ready(proc)
                record["ready_seconds"] = round(time.monotonic() - start, 1)
                for label in (WARMUP, *HOLDOUTS):
                    row = self.request(label)
                    if label == WARMUP:
                        record["warmup"] = row
                    else:
                        record["rows"].append(row)
            except Exception as error:  # noqa: BLE001 - keep going with the next session
                record["error"] = f"{type(error).__name__}: {error}"
                log(f"session {self.name} failed: {record['error']}")
            finally:
                record["shutdown"] = self.stop(proc)
        text = self.log_path.read_bytes().decode(errors="replace")
        record["log_tail"] = text[-2000:] if record["error"] else None
        # The engine says once, as it starts, that its timing probes are on.
        record["timing_switch_lines"] = sum(1 for line in text.splitlines()
                                            if line.strip().endswith(TIMING_TAG + " on"))
        record["timing_switch_ok"] = (record["timing_switch_lines"] > 0) == self.timed
        return record

    def wait_ready(self, proc):
        deadline = time.monotonic() + self.args.ready_timeout
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                raise RuntimeError(f"server exited with {proc.returncode} before ready")
            try:
                if self.http("/ready", timeout=5).get("status") == "ready":
                    return
            except Exception:  # noqa: BLE001 - not up yet
                pass
            time.sleep(1)
        raise RuntimeError("server not ready in time")

    def request(self, label: str) -> dict:
        body = {"model": self.args.model, "messages": [{"role": "user", "content": prompt(label)}],
                "temperature": 0, "max_tokens": 12, "chat_template_kwargs": {"enable_thinking": False}}
        before = status_snapshot(self.status())
        offset = self.log_path.stat().st_size
        cpu_before = engine_cpu(self.binary)
        t0 = time.monotonic()
        response = self.http("/v1/chat/completions", body)
        elapsed = time.monotonic() - t0
        cpu = cpu_delta(cpu_before, engine_cpu(self.binary))
        time.sleep(0.3)  # let the engine's stderr reach the log
        after = status_snapshot(self.status())
        excerpt = self.log_path.read_bytes()[offset:].decode(errors="replace")
        timings = response.get("timings", {})
        answer = response["choices"][0]["message"].get("content") or ""
        tokens = timings.get("prompt_n")
        row = dict(
            session=self.name, tree=self.tree, mode=self.mode, round=self.round, label=label,
            tokens=tokens, seconds=(timings.get("prompt_ms") or 0) / 1000, prefill_ms=timings.get("prompt_ms"),
            pps=timings.get("prompt_per_second"), cached=timings.get("cache_n"), answer=answer,
            request_wall_seconds=round(elapsed, 3), engine_cpu=cpu, timings=timings,
            status_before=before, status_after=after, status=status_delta(before, after),
            counters=parse_slice(excerpt, self.mode), log_slice=excerpt,
        )
        row["timing"] = prompt_timing(row["counters"]["timing_commands"])
        expected = expected_counters(self.args.entries, self.mode, tokens or 0, self.args.prefill_budget)
        row["expected"] = expected
        row["checks"] = checks_for(row, self.mode, expected, self.timed)
        row["pass"] = all(row["checks"].values())
        row["answer_42"] = bool(RE_ANSWER.search(answer))
        c = row["counters"]
        t = row["timing"]
        log(f"{self.name} {label}: tokens={tokens} s={row['seconds']:.3f} pps={row['pps']:.1f} cached={row['cached']} "
            f"calls={c['ane_hardware_calls']} rows={c['ane_rows']} fallback={c['fallback_events']} "
            f"status={row['status']} pass={row['pass']} answer_42={row['answer_42']} answer={answer!r}"
            + (f" engine cpu: {cpu['total_s']:.2f} s (user {cpu['user_s']:.2f}, system {cpu['system_s']:.2f})"
               if cpu else "")
            + (f" timing: wall={t['wall_ms']:.1f} buffers={t['buffers_ms']:.1f} idle={t['idle_ms']:.1f} ms"
               if t else ""))
        return row

    def stop(self, proc) -> dict:
        result = dict(returncode=None, leftover_engine_pids=[], forced=False)
        if proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                proc.wait(30)
            except subprocess.TimeoutExpired:
                result["forced"] = True
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
        result["returncode"] = proc.returncode
        try:  # the group may outlive the server process
            os.killpg(proc.pid, 0)
            os.killpg(proc.pid, signal.SIGKILL)
            result["forced"] = True
        except (ProcessLookupError, PermissionError):
            pass
        for _ in range(60):
            if not engine_pids(self.binary):
                break
            time.sleep(1)
        result["leftover_engine_pids"] = engine_pids(self.binary)
        time.sleep(self.args.cooldown)
        result["memory_after_gib"] = machine_state()["memory_gib"]
        log(f"session {self.name} stopped: {result}")
        return result


# ---------------------------------------------------------------- statistics

def describe(values) -> dict | None:
    values = [v for v in values if isinstance(v, (int, float))]
    if not values:
        return None
    return dict(n=len(values), mean=statistics.fmean(values), median=statistics.median(values),
                min=min(values), max=max(values), stdev=statistics.stdev(values) if len(values) > 1 else None)


def session_pps(rows) -> float | None:
    seconds = sum(r["seconds"] for r in rows)
    return sum(r["tokens"] for r in rows) / seconds if seconds else None


def group_key(tree: str, mode: str, own_env: dict) -> str:
    """Sessions of one tree, mode and environment of their own are one group."""
    return ":".join([tree, mode] + ([",".join(f"{k}={v}" for k, v in sorted(own_env.items()))] if own_env else []))


def summarize_timing(rows) -> dict | None:
    """The prompts' timing as one: per prompt, each time and part in ms (mean,
    least and most prompt); per layer or call, each part's mean, least and
    most in microseconds; per bucket, its count and ms per prompt; and how
    often a command's most came after how many times (its first layer: 0)."""
    timings = [r["timing"] for r in rows if r.get("timing")]
    if not timings:
        return None
    result = dict(prompts=len(timings), commands_per_prompt=describe([t["commands"] for t in timings])["mean"])
    for k in ("wall_ms", "gpu_ms", "buffers_ms", "idle_ms"):
        result[k] = describe([t[k] for t in timings])
    parts = {}
    for name in dict.fromkeys(name for t in timings for name in t["parts"]):
        seen = [t["parts"][name] for t in timings if name in t["parts"]]
        count = sum(p["count"] for p in seen)
        ms = [t["parts"].get(name, {}).get("ms", 0.0) for t in timings]
        most_at: dict[int, int] = {}
        for p in seen:
            for m in p["command_most"]:
                most_at[m["at"]] = most_at.get(m["at"], 0) + 1
        parts[name] = dict(
            count_per_prompt=count / len(timings),
            ms_per_prompt=dict(mean=statistics.fmean(ms), min=min(ms), max=max(ms)),
            us_each=dict(mean=sum(ms) * 1000 / count, min=min(p["least_us"] for p in seen),
                         max=max(p["most_us"] for p in seen)),
            bucket_count_per_prompt=[sum(p["bucket_counts"][b] for p in seen) / len(timings)
                                     for b in range(len(BUCKET_BOUNDS_US) + 1)],
            bucket_ms_per_prompt=[sum(p["bucket_ms"][b] for p in seen) / len(timings)
                                  for b in range(len(BUCKET_BOUNDS_US) + 1)],
            command_most_at={str(at): n for at, n in sorted(most_at.items())},
        )
    result["parts"] = parts
    if parts:
        result["bucket_upper_bounds_us"] = list(BUCKET_BOUNDS_US)
    return result


def reconcile(by_mode: dict) -> list[dict]:
    """Each timed hot group against the timed GPU-only group of its tree, in
    ms per prompt. The wall difference is the difference of the buffers' GPU
    time (negative: GPU time the hot path saves) plus the difference of the
    time no buffer ran, which the hot layers' two idle gaps should explain:
    around the classify step and from the cold passes' end to the start of the
    buffer after them (the merge), the latter counting the positive margins
    (the ANE side ending after the cold passes)."""
    result = []
    for key, group in by_mode.items():
        hot = group.get("timing")
        if not hot or not hot.get("parts"):
            continue
        base_key = next((k for k, g in by_mode.items() if g["tree"] == group["tree"] and g["mode"] == "gpu"
                         and g["own_env"] == group["own_env"] and g.get("timing")), None)
        if base_key is None:
            continue
        gpu = by_mode[base_key]["timing"]
        mean = lambda t, k: t[k]["mean"]  # noqa: E731
        part = lambda k: hot["parts"][k]["ms_per_prompt"]["mean"]  # noqa: E731
        wall = mean(hot, "wall_ms") - mean(gpu, "wall_ms")
        buffers = mean(hot, "buffers_ms") - mean(gpu, "buffers_ms")
        idle = mean(hot, "idle_ms") - mean(gpu, "idle_ms")
        gaps = part("classify_gap") + part("merge_gap")
        result.append(dict(
            hot=key, gpu=base_key,
            wall_ms=dict(hot=mean(hot, "wall_ms"), gpu=mean(gpu, "wall_ms"), delta=wall),
            gpu_ms=dict(hot=mean(hot, "gpu_ms"), gpu=mean(gpu, "gpu_ms"),
                        delta=mean(hot, "gpu_ms") - mean(gpu, "gpu_ms")),
            buffers_ms=dict(hot=mean(hot, "buffers_ms"), gpu=mean(gpu, "buffers_ms"), delta=buffers),
            idle_ms=dict(hot=mean(hot, "idle_ms"), gpu=mean(gpu, "idle_ms"), delta=idle),
            gpu_time_saved_ms=-buffers,
            classify_gap_ms=part("classify_gap"), merge_gap_ms=part("merge_gap"),
            ane_late_ms=hot["parts"].get("ane_late", {}).get("ms_per_prompt", {}).get("mean", 0.0),
            hot_gaps_ms=gaps,
            explained_ms=gaps + buffers,
            unexplained_ms=wall - (gaps + buffers),
            idle_not_in_gaps_ms=idle - gaps,
        ))
    return result


def summarize(sessions) -> dict:
    by_mode: dict[str, dict] = {}
    for s in sessions:
        if s["rows"]:
            s["pps"] = session_pps(s["rows"])
    groups = {}
    for s in sessions:
        groups.setdefault(s["group"], []).append(s)
    for key, group in groups.items():
        rows = [r for s in group for r in s["rows"]]
        if not rows:
            continue
        pps = [s["pps"] for s in group if s.get("pps")]
        pooled = session_pps(rows)
        gpu = [r["status"].get("prefill_gpu_ms_delta") for r in rows]
        wall = [r["status"].get("prefill_wall_ms_delta") for r in rows]
        cpu = [r.get("engine_cpu") or {} for r in rows]
        by_mode[key] = dict(
            tree=group[0]["tree"], mode=group[0]["mode"], own_env=group[0]["own_engine_env"],
            sessions=[s["name"] for s in group], rows=len(rows), pooled_pps=pooled,
            prefill_ms=describe([r["prefill_ms"] for r in rows]), session_pps=describe(pps),
            session_pps_range=(max(pps) - min(pps)) if pps else None,
            session_pps_range_pct=((max(pps) - min(pps)) / pooled * 100) if pps and pooled else None,
            status_prefill_gpu_ms=describe(gpu), status_prefill_wall_ms=describe(wall),
            # Per request, of the rows whose engine process was read: the CPU
            # time it used from the request's start to its answer.
            engine_cpu_s={k: describe([c.get(f"{k}_s") for c in cpu]) for k in ("total", "user", "system")},
            session_prefill_ms={s["name"]: statistics.fmean(r["prefill_ms"] for r in s["rows"]) for s in group},
            timing=summarize_timing(rows),
            all_checks_pass=all(r["pass"] for r in rows),
            answer_42_failures=sum(1 for r in rows if not r["answer_42"]),
        )
    deltas = []
    keys = list(by_mode)
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            pa, pb = by_mode[a]["pooled_pps"], by_mode[b]["pooled_pps"]
            delta_pct = (pb - pa) / pa * 100
            noise = max(by_mode[a]["session_pps_range_pct"] or 0, by_mode[b]["session_pps_range_pct"] or 0)
            single = len(by_mode[a]["sessions"]) < 2 and len(by_mode[b]["sessions"]) < 2
            inside = abs(delta_pct) <= noise
            ma, mb = by_mode[a]["prefill_ms"]["mean"], by_mode[b]["prefill_ms"]["mean"]
            statement = (
                f"{b} vs {a}: pooled PPS {delta_pct:+.2f}% "
                + ("(no within-mode session range: one session per mode, noise unknown)" if single else
                   f"is {'inside' if inside else 'outside'} the larger within-mode session range ({noise:.2f}%)")
            )
            deltas.append(dict(a=a, b=b, pooled_pps_a=pa, pooled_pps_b=pb, pps_delta_pct=delta_pct,
                               prefill_ms_mean_delta_pct=(mb - ma) / ma * 100, noise_pct=noise,
                               inside_noise=None if single else inside, statement=statement))
    # The answers without a standalone 42, which fail no check.
    answered = [r for s in sessions for r in s["rows"]]
    answers = dict(rows=len(answered), failures=sum(1 for r in answered if not r["answer_42"]),
                   failed=[dict(session=r["session"], label=r["label"], answer=r["answer"])
                           for r in answered if not r["answer_42"]])
    return dict(by_tree_mode=by_mode, pairwise=deltas, reconciliation=reconcile(by_mode), answer_42=answers)


# ---------------------------------------------------------------- main

def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    p.add_argument("--tree", action="append", required=True, metavar="NAME=PATH",
                   help="source tree with build/splash; the server runs with cwd=PATH (repeatable)")
    p.add_argument("--session", action="append", required=True, metavar="NAME:TREE:MODE[:KEY=VALUE,...]",
                   help=f"session spec in run order; MODE is one of {', '.join(MODES)}; the optional last part is "
                        "environment of this session's own, over --engine-env (repeatable)")
    p.add_argument("--rounds", type=int, default=1, help="repeat the whole session plan N times (default 1)")
    p.add_argument("--coverage", required=True, help="coverage JSON holding profiles[KEY]")
    p.add_argument("--profile-key", default="3x40", help="key in the coverage JSON's profiles (default 3x40)")
    p.add_argument("--weights", required=True, help="model weights directory")
    p.add_argument("--python", required=True, help="python interpreter of the installed package")
    p.add_argument("--model", default=DEFAULT_MODEL, help=f"--model passed to the server (default {DEFAULT_MODEL})")
    p.add_argument("--server-args", default=DEFAULT_SERVER_ARGS, help="remaining server flags (one string)")
    p.add_argument("--engine-env", action="append", default=[], metavar="KEY=VALUE",
                   help="extra environment for the server and its engine child (repeatable)")
    p.add_argument("--prefill-budget", type=int, default=PREFILL_TOKEN_BUDGET,
                   help="engine prefill chunk in tokens, for expected counters (default 2048)")
    p.add_argument("--ready-timeout", type=float, default=270)
    p.add_argument("--cooldown", type=float, default=5, help="seconds to wait after each session (default 5)")
    p.add_argument("--omlx-url", default="http://127.0.0.1:1234")
    p.add_argument("--omlx-settings", default="~/.omlx/settings.json")
    p.add_argument("--no-omlx", action="store_true", help="skip the oMLX unload/restore guard")
    p.add_argument("--log-dir", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)

    args.trees = {}
    for item in args.tree:
        name, _, path = item.partition("=")
        if not name or not path:
            p.error(f"--tree {item!r}: expected NAME=PATH")
        args.trees[name] = expand(path)
        if not (args.trees[name] / "build/splash").is_file():
            p.error(f"--tree {name}: no build/splash under {tilde(str(args.trees[name]))}")
    args.plan = []
    for item in args.session:
        parts = item.split(":", 3)
        own = parts[3].split(",") if len(parts) == 4 else []
        if len(parts) < 3 or parts[1] not in args.trees or parts[2] not in MODES or not all("=" in e for e in own):
            p.error(f"--session {item!r}: expected NAME:TREE:MODE[:KEY=VALUE,...] "
                    f"with a known tree and mode in {MODES}")
        args.plan.append((*parts[:3], dict(e.split("=", 1) for e in own)))
    if len({n for n, *_ in args.plan}) != len(args.plan):
        p.error("session names must be unique")
    args.engine_env = dict(e.split("=", 1) for e in args.engine_env)
    args.coverage, args.weights, args.python = expand(args.coverage), expand(args.weights), expand(args.python)
    args.log_dir, args.out = expand(args.log_dir), expand(args.out)
    args.omlx_settings = expand(args.omlx_settings)
    return args


def main(argv=None) -> int:
    args = parse_args(argv)
    args.log_dir.mkdir(parents=True, exist_ok=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    profile = json.loads(args.coverage.read_text())["profiles"][args.profile_key]
    args.entries = parse_profile(profile)
    for tree, path in args.trees.items():
        if engine_pids(path / "build/splash"):
            raise SystemExit(f"a splash engine from tree {tree} is already running")

    data = dict(
        harness="dev/benchmarks/moe_ane_prefill.py",
        argv=sys.argv[1:],
        model=args.model, weights=str(args.weights), python=str(args.python), server_args=args.server_args,
        engine_env=args.engine_env, rounds=args.rounds,
        plan=[dict(name=n, tree=t, mode=m, engine_env=e) for n, t, m, e in args.plan],
        profile=dict(coverage=str(args.coverage), key=args.profile_key, text=profile,
                     sha256=hashlib.sha256(profile.encode()).hexdigest(), entries=len(args.entries),
                     capacities=sorted({c for *_, c in args.entries}),
                     serial_calls_per_step=len(groups_per_step(args.entries, "serial")),
                     group3_calls_per_step=len(groups_per_step(args.entries, "group3"))),
        prompts={label: dict(chars=len(prompt(label)), sha256=hashlib.sha256(prompt(label).encode()).hexdigest())
                 for label in (WARMUP, *HOLDOUTS)},
        trees={name: tree_provenance(name, path) for name, path in args.trees.items()},
        machine_start=machine_state(), sessions=[],
    )

    def save():
        args.out.write_text(json.dumps(tilde(data), indent=2) + "\n")

    omlx = None
    initially_loaded: list[str] = []
    if not args.no_omlx:
        omlx = Omlx(args.omlx_url, args.omlx_settings)
        data["omlx_before"] = omlx.state()
        initially_loaded = data["omlx_before"]["loaded"]
        log(f"oMLX before: {data['omlx_before']}")
        if initially_loaded:
            omlx.unload_all(initially_loaded)
        data["omlx_unloaded"] = initially_loaded
    save()
    try:
        for round_index in range(args.rounds):
            for name, tree, mode, own_env in args.plan:
                label = name if args.rounds == 1 else f"{name}-r{round_index + 1}"
                data["sessions"].append(Session(args, label, tree, mode, own_env, profile, round_index + 1).run())
                data["summary"] = summarize(data["sessions"])
                save()
    finally:
        if omlx is not None:
            if initially_loaded:
                omlx.restore(initially_loaded)
            after = omlx.state()
            before = data["omlx_before"]
            data["omlx_after"] = after
            data["omlx_restored"] = (after["loaded"] == before["loaded"] and after["default_model"] == before["default_model"]
                                     and after["pid"] == before["pid"])
            log(f"oMLX after: {after} restored={data['omlx_restored']}")
        data["machine_end"] = machine_state()
        data["summary"] = summarize(data["sessions"])
        rows = [r for s in data["sessions"] for r in s["rows"]]
        data["all_checks_pass"] = bool(rows) and all(r["pass"] for r in rows) and not any(
            s["error"] or s["shutdown"]["leftover_engine_pids"] or not s["timing_switch_ok"] for s in data["sessions"])
        save()
    for d in data["summary"]["pairwise"]:
        log(d["statement"])
    answers = data["summary"]["answer_42"]
    log(f"answers without a standalone 42: {answers['failures']} of {answers['rows']} (no check)")
    log(f"all checks pass: {data['all_checks_pass']}; wrote {args.out}")
    return 0 if data["all_checks_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
