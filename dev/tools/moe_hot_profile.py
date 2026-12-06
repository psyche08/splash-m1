"""Choose fixed per-layer expert capacities from Splash --moe-ane-experts trace output."""
import argparse
from collections import defaultdict
from pathlib import Path


def profile(lines, budget):
    samples = defaultdict(list)
    for line in lines:
        if "moe-route-counts " in line:
            fields = list(map(int, line.split("moe-route-counts ", 1)[1].split()))
            layer, counts = fields[0], fields[1:]
            if not counts or min(counts) < 0 or (samples[layer] and len(counts) != len(samples[layer][0])):
                raise ValueError(f"inconsistent expert counts for layer {layer}")
            samples[layer].append(counts)

    choices = []
    for layer, chunks in samples.items():
        for expert, counts in enumerate(zip(*chunks)):
            # Half-full is the serving cutoff. Penalize padding when choosing
            # a tier; overflow remains valuable GPU work. Ties use less memory.
            def score(capacity):
                return sum(2 * min(n, capacity) - capacity for n in counts if 2 * n >= capacity)
            capacity = max((32, 64, 128), key=score)
            benefit = score(capacity)
            if benefit > 0:
                choices.append((-benefit, layer, expert, capacity))
    return ",".join(f"{layer}:{expert}:{capacity}" for _, layer, expert, capacity in sorted(choices)[:budget])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--budget", type=int, default=4, help="maximum resident expert programs across all layers")
    args = parser.parse_args()
    if args.budget < 1:
        parser.error("--budget must be positive")
    with args.trace.open() as stream:
        result = profile(stream, args.budget)
    if not result:
        parser.error("no eligible routed expert rows in trace")
    print(result)
