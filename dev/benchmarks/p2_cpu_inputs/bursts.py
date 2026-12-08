"""Sleeping SGEMM bursts next to genuine AF8G64 MMA; needs the R6 prof build with SPLASH_R6_BUFFER_LOG."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import random
import statistics as st
import subprocess
import time

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('profile_build', type=Path)
parser.add_argument('cpu_bursts', type=Path)
parser.add_argument('budget', type=Path)
parser.add_argument('out', type=Path)
args = parser.parse_args()
out = args.out
out.mkdir(parents=True, exist_ok=False)
gpu = args.profile_build / 'build/engine-tests/gguf-projection-benchmark'
metal = args.profile_build / 'build/splash.metallib'
env = {**os.environ, 'VECLIB_MAXIMUM_THREADS': '2'}
randomizer = random.Random(22)
samples = {}
gpu_stats = {}
diagnostics = {}


def timing_log(path):
    if not path.exists():
        return []
    result = []
    for line in path.read_bytes().splitlines(keepends=True):
        if not line.endswith(b'\n'):
            continue
        row = json.loads(line)
        for b in row['buffers']:
            if any(p.startswith('gguf_prefill_mma') and 'af8g64' in p for p in b['p']):
                result.append((round(b['gs'] * 1e9), round(b['ge'] * 1e9)))
    return result


def wait_log(process, predicate, trace):
    until = time.monotonic() + 90
    while time.monotonic() < until:
        if process.poll() is not None:
            raise RuntimeError(f'GPU unexpectedly exited {process.returncode}; see GPU log')
        data = timing_log(trace)
        if predicate(data):
            return data
        time.sleep(0.03)
    raise RuntimeError(f'no qualifying GPU command history in {trace.name} within 90 s')


def quantiles(values):
    return dict(n=len(values), median=st.median(values), p90=sorted(values)[math.ceil(0.9*len(values))-1],
                minimum=min(values), maximum=max(values))


def cpu(kind, n, m):
    path = out / f'{kind}-{n}-{m}.csv'
    with path.open('w') as stream:
        subprocess.run([args.cpu_bursts, str(m), str(n)], env=env, stdout=stream, check=True, timeout=65)
    with path.open() as stream:
        rows = [{k:int(v) for k,v in row.items()} for row in csv.DictReader(stream)]
    if [r['trial'] for r in rows] != list(range(-3,30)) or len(set(r['checksum'] for r in rows)) != 1:
        raise ValueError(f'incomplete or unstable sample {path.name}')
    rows = [r for r in rows if r['trial'] >= 0]
    samples[f'{kind}/{n}/{m}'] = {key: quantiles([(r[b]-r[a])/1e6 for r in rows])
                                  for key,a,b in [('pickup','wake_ns','start_ns'),('pack','start_ns','packed_ns'),
                                                  ('gemm','packed_ns','gemm_ns'),('round_store','gemm_ns','end_ns'),
                                                  ('total','wake_ns','end_ns')]}
    return rows


for n in (12544,9216):
    for m in randomizer.sample([192,256,320], 3):
        cpu('alone', n, m)
    trace = out / f'gpu-{n}.jsonl'
    widths = '8192+4096+256' if n == 12544 else '8192+512+512'
    command = [gpu, metal, 'af8g64+af8g64+af8g64', widths, '2048', 'none', '4000', 'prefill=2048']
    # Keep only the device-selected case. A long single process avoids setup gaps.
    gpu_env = {**env, 'GGUF_PROJECTION_CASES':'policy-only', 'SPLASH_R6_BUFFER_LOG': str(trace)}
    with (out / f'gpu-{n}.log').open('w') as log:
        process = subprocess.Popen(command, env=gpu_env, stdout=log, stderr=subprocess.STDOUT)
        try:
            baseline = wait_log(process, lambda data: len(data) >= 15, trace)[3:]
            baseline_ms = [(b-a)/1e6 for a,b in baseline]
            gpu_stats[f'alone/{n}'] = quantiles(baseline_ms)
            for m in randomizer.sample([192,256,320], 3):
                rows = cpu('beside', n, m)
                intervals = wait_log(process, lambda data: data and data[-1][1] >= rows[-1]['end_ns'], trace)
                # Keep both complete and boundary-straddling bursts. Trace rounding is 0.1 us.
                cover = []
                for r in rows:
                    a,b = r['start_ns'],r['end_ns']
                    overlap = sum(max(0, min(b,y) - max(a,x)) for x,y in intervals)
                    cover.append(min(1, overlap/(b-a)))
                competing = [(b-a)/1e6 for a,b in intervals if a >= rows[0]['start_ns'] and b <= rows[-1]['end_ns']]
                if not competing:
                    raise ValueError('no full GPU command in CPU burst window')
                gpu_stats[f'beside/{n}/{m}'] = quantiles(competing)
                diagnostics[f'{n}/{m}'] = dict(overlap=quantiles(cover), fractions=cover,
                       median_gpu_slowdown=st.median(competing)/st.median(baseline_ms),
                       bursts_fully_inside=sum(x >= 0.99999 for x in cover))
                if st.median(cover) < 0.95:
                    raise ValueError('median CPU burst has less than 95% proven GPU overlap')
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=6)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()

budget = json.loads(args.budget.read_text())
gdn = 'GDN mixer: input projection 2048>12544'
att = 'attention projections (in 2048>9216, out 4096>2048)'
prediction = {}
for tokens,chunks in [(3763, [2048,1715]),(8008, [2048,2048,2048,1856])]:
    totals = {}
    scoped = budget['summary']['classes']['table'] if tokens==3763 else budget['long_prompt']['by_class']
    key = 'ms' if tokens==3763 else 'scaled_ms'
    for statistic in ('median','p90'):
        saved = 0
        for n,layers,full_time in [(12544,30,scoped[gdn][key]), (9216,10,scoped[att][key] * (9216/(9216+4096)))]:
            tile_ms = full_time / (layers * sum(math.ceil(r/64) for r in chunks))
            for rows in chunks:
                m = min(256,rows//512 * 64)
                gpu_alone = math.ceil(rows/64)*tile_ms
                gpu_beside = (math.ceil(rows/64) - m/64) * tile_ms * diagnostics[f'{n}/{m}']['median_gpu_slowdown']
                fork_ms = samples[f'beside/{n}/{m}']['total'][statistic]
                saved += layers * (gpu_alone - max(gpu_beside, fork_ms+1.0) - 0.2)
        totals[statistic+'_predicted_ms'] = saved
    totals['half_median_prediction_ms'] = totals['median_predicted_ms'] / 2
    totals['tested_gate_ms'] = max(0,totals['half_median_prediction_ms'])
    prediction[str(tokens)] = totals

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
result = dict(units='CPU and GPU ms; overlap and slowdown are ratios', warmups=3, trials=30,
    projected_model='R6 per-class normalized tile cost; multiply GPU prefix by measured beside/alone command time ratio; max(GPU prefix, CPU burst incl pickup+conversion + 1ms slack), +0.2ms boundary. 8008 leaves final 8-row step on GPU. Nonpositive predicted gains require positive actual savings.',
    veclib_threads=2, gpu_shape='AF8G64 default MMA policy, R=2048 K=2048; GDN 8192+4096+256 padded, attention 8192+512+512',
    measurement='GPU command medians during 30 bursts include sleeping gaps. GDN burst multiplication uses 12544 columns as in original design, including its padded output. Full-overlap and straddling CPU bursts all retained.',
    provenance={p.name:sha(p) for p in (gpu, metal, args.cpu_bursts, args.budget, Path(__file__),
                                              Path(__file__).with_name("cpu_projection_bursts.c"))},
    cpu=samples,gpu_command_ms=gpu_stats,coverage=diagnostics,prediction=prediction)
(out/'result.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(prediction,indent=2), flush=True)
