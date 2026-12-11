"""Compare equivalent spellings of the time mean on the same CUDA inputs."""

import argparse
from functools import partial
import json
import math
from pathlib import Path
from statistics import median

import torch
from torch._dynamo import config as dynamo_config

from backend import make_backend
from bench import positive_int
from policy import load_rules
from smoke import cuda_environment
from workload import example_inputs, sensor_features, sensor_features_keepdim


VARIANTS = {"direct": sensor_features, "keepdim_squeeze": sensor_features_keepdim}
SEED = 2026


def compile_variant(reference, rules, log):
    backend = make_backend("auto", rules=rules, on_decision=log["decisions"].append)

    def capture_graph(graph_module, inputs):
        log["graphs"].append(str(graph_module.graph))
        return backend(graph_module, inputs)

    return torch.compile(reference, backend=capture_graph, fullgraph=True, dynamic=False)


def measure_round(calls, repeats, round_index):
    names = tuple(calls)
    timings = {name: [] for name in names}
    events = []
    for index in range(repeats):
        # Each spelling goes first in half of the pairs across two rounds.
        order = names if (index + round_index) % 2 == 0 else names[::-1]
        for name in order:
            start = torch.cuda.Event(enable_timing=True)
            stop = torch.cuda.Event(enable_timing=True)
            start.record()
            stop.record()
            events.append((name, start, stop))
    torch.cuda.synchronize()

    for name, start, stop in events:
        start.record()
        calls[name]()
        stop.record()
    torch.cuda.synchronize()

    for name, start, stop in events:
        timings[name].append(start.elapsed_time(stop) * 1000)
    return timings


def summarize(samples):
    samples = sorted(samples)
    return {"median_us": median(samples), "p95_us": samples[math.ceil(0.95 * len(samples)) - 1]}


def compare(shape, rules, warmup, repeats, rounds):
    logs = {name: {"decisions": [], "graphs": []} for name in VARIANTS}
    samples = {name: [] for name in VARIANTS}
    with torch.inference_mode(), dynamo_config.patch(suppress_errors=False, disable=False):
        inputs = example_inputs(shape, seed=SEED)
        expected = sensor_features(*inputs)
        torch.testing.assert_close(sensor_features_keepdim(*inputs), expected, rtol=0, atol=0)
        calls = {
            name: partial(compile_variant(reference, rules, logs[name]), *inputs)
            for name, reference in VARIANTS.items()
        }
        for call in calls.values():
            torch.testing.assert_close(call(), expected, atol=2e-6, rtol=2e-5)
        for _ in range(warmup):
            for call in calls.values():
                call()
        for index in range(rounds):
            for name, timings in measure_round(calls, repeats, index).items():
                samples[name].append(timings)

    for name, log in logs.items():
        if len(log["decisions"]) != 1 or len(log["graphs"]) != 1:
            raise RuntimeError(f"Expected a single compile and backend decision for {name}")
        decision = log["decisions"][0]
        yield name, {
            "path": decision.plan,
            "reason": decision.reason,
            "graph": log["graphs"][0],
            **summarize([value for group in samples[name] for value in group]),
            "rounds": [summarize(group) for group in samples[name]],
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shape", type=positive_int, nargs=3, default=(8, 512, 128), metavar="N")
    parser.add_argument("--warmup", type=positive_int, default=50)
    parser.add_argument("--repeats", type=positive_int, default=200, help="samples per spelling per round")
    parser.add_argument("--rounds", type=positive_int, default=5)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    rules = load_rules(Path(__file__).with_name("evaluation") / "policy.json")
    report = {
        "environment": cuda_environment(),
        "shape": args.shape,
        "seed": SEED,
        "policy": "auto, using evaluation/policy.json",
        "warmup": args.warmup,
        "repeats": args.repeats,
        "rounds": args.rounds,
        "variants": dict(compare(args.shape, rules, args.warmup, args.repeats, args.rounds)),
    }
    output = json.dumps(report, indent=2)
    if args.output:
        args.output.write_text(output + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
