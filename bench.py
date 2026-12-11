"""Calibrate on a fixed split, time held-out cases, and generate a heatmap."""

import argparse
from contextlib import ExitStack
import csv
from functools import partial
from itertools import product
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

from policy import ACTIVATIONS, PLANS, calibrate, load_rules, save_rules


BATCHES = (1, 8, 32)
TIMES = (32, 127, 512, 1024)
CHANNELS = (16, 33, 128)
METHODS = ("eager", "inductor", *PLANS, "auto")
RESULT_FIELDS = ("activation", "B", "T", "C", "method", "path", "reason", "median_us", "p95_us", "cold_wall_ms")
CACHE_STATE = "fresh process, empty local Triton/Inductor caches, remote caches and CUDA driver cache disabled"


def shape_split(quick=False):
    if quick:
        return [(1, 32, 16), (8, 127, 33)], [(1, 127, 33), (8, 512, 128)]
    calibration, evaluation = [], []
    for b, t, c in product(range(len(BATCHES)), range(len(TIMES)), range(len(CHANNELS))):
        split = evaluation if (b + t + c) % 3 == 0 else calibration
        split.append((BATCHES[b], TIMES[t], CHANNELS[c]))
    return calibration, evaluation


def build_callable(method, reference, rules, decisions):
    import torch

    from backend import make_backend

    if method == "eager":
        return reference
    if method == "inductor":
        return torch.compile(
            reference, backend="inductor", fullgraph=True, dynamic=False,
            options={"triton.cudagraphs": False},
        )
    backend = make_backend(method, rules=rules, on_decision=decisions.append)
    return torch.compile(reference, backend=backend, fullgraph=True, dynamic=False)


def executed_path(method, decisions):
    if method in ("eager", "inductor"):
        return method, ""
    if len(decisions) != 1 or decisions[0].plan not in PLANS:
        raise RuntimeError(f"Expected one optimized {method} compile, saw {decisions}")
    decision = decisions[0]
    if method in PLANS and decision.plan != method:
        raise RuntimeError(f"Expected {method}, got {decision}")
    return decision.plan, decision.reason


def measure_case(shape, activation, method, rules, warmup, repeats):
    import torch
    from torch._dynamo import config as dynamo_config
    from torch._dynamo.utils import counters

    from workload import WORKLOADS, example_inputs

    reference = WORKLOADS[activation]
    decisions = []
    graphs_before = counters["stats"]["unique_graphs"]
    with torch.inference_mode(), dynamo_config.patch(suppress_errors=False, disable=False):
        inputs = example_inputs(shape)
        call = partial(build_callable(method, reference, rules, decisions), *inputs)
        torch.cuda.synchronize()
        started = perf_counter()
        first = call()
        torch.cuda.synchronize()
        cold_ms = (perf_counter() - started) * 1000

        if method != "eager":
            torch.testing.assert_close(first, reference(*inputs), atol=2e-6, rtol=2e-5, equal_nan=True)
        del first
        for _ in range(warmup):
            call()

        events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(repeats)]
        for start, stop in events:
            start.record()
            stop.record()
        torch.cuda.synchronize()

        for start, stop in events:
            start.record()
            call()
            stop.record()
        torch.cuda.synchronize()
        timings = sorted(start.elapsed_time(stop) * 1000 for start, stop in events)

    path, reason = executed_path(method, decisions)
    if method != "eager" and counters["stats"]["unique_graphs"] - graphs_before != 1:
        raise RuntimeError(f"Expected exactly one Dynamo graph for {method}")
    return dict(
        zip(("B", "T", "C"), shape), activation=activation, method=method, path=path,
        reason=reason, median_us=statistics.median(timings),
        p95_us=timings[math.ceil(0.95 * repeats) - 1], cold_wall_ms=cold_ms,
    )


def worker_result(shape, activation, method, rules_path, warmup, repeats):
    with TemporaryDirectory(prefix="gpu-fusion-") as tmp:
        env = {
            **os.environ,
            "TRITON_CACHE_DIR": str(Path(tmp) / "triton"),
            "TORCHINDUCTOR_CACHE_DIR": str(Path(tmp) / "inductor"),
            "TORCHINDUCTOR_FX_GRAPH_REMOTE_CACHE": "0",
            "TORCHINDUCTOR_AUTOTUNE_REMOTE_CACHE": "0",
            "TORCHINDUCTOR_BUNDLED_AUTOTUNE_REMOTE_CACHE": "0",
            "CUDA_CACHE_DISABLE": "1",
        }
        command = [
            sys.executable, str(Path(__file__).resolve()), "worker", *map(str, shape), activation, method,
            "--warmup", str(warmup), "--repeats", str(repeats),
        ]
        if rules_path is not None:
            command.extend(("--rules", str(rules_path.resolve())))
        result = subprocess.run(command, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if result.returncode:
        raise RuntimeError(f"{activation} {shape} {method} worker failed:\n{result.stdout}{result.stderr}")
    return json.loads(result.stdout.splitlines()[-1])


def write_csv(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def evaluation_summary(rows):
    cases = {}
    for row in rows:
        case = tuple(row[key] for key in ("activation", "B", "T", "C"))
        cases.setdefault(case, {})[row["method"]] = row
    summary = []
    for case, measurements in cases.items():
        medians = {method: measurements[method]["median_us"] for method in METHODS}
        best = min(PLANS, key=medians.__getitem__)
        summary.append({
            **dict(zip(("activation", "B", "T", "C"), case)),
            **{f"{method}_us": value for method, value in medians.items()},
            "auto_plan": measurements["auto"]["path"],
            "best_forced_plan": best,
            "auto_over_best_forced": medians["auto"] / medians[best],
        })
    return summary


def plot_heatmap(rows, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm
    import numpy as np

    batches, times, channels = (sorted({row[key] for row in rows}) for key in ("B", "T", "C"))
    ratios = {
        (row["activation"], row["B"], row["T"], row["C"]): row["auto_over_best_forced"] for row in rows
    }
    norm = TwoSlopeNorm(vcenter=1, vmin=min(0.95, min(ratios.values())), vmax=max(1.05, max(ratios.values())))
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad("#e9ebee")
    figure, axes = plt.subplots(2, len(batches), figsize=(3.35 * len(batches) + 1.5, 6), squeeze=False, layout="constrained")
    for activation, axis_row in zip(ACTIVATIONS, axes):
        for batch, axis in zip(batches, axis_row):
            grid = np.array([[ratios.get((activation, batch, t, c), np.nan) for c in channels] for t in times])
            image = axis.imshow(grid, cmap=cmap, norm=norm, aspect="auto")
            axis.set(title=f"{activation.upper()} · B = {batch}", xlabel="Channels (C)", ylabel="Time steps (T)")
            axis.set_xticks(range(len(channels)), channels)
            axis.set_yticks(range(len(times)), times)
            for (i, j), value in np.ndenumerate(grid):
                if np.isfinite(value):
                    color = "white" if abs(norm(value) - 0.5) > 0.29 else "#17212e"
                    axis.text(j, i, f"{value:.2f}", ha="center", va="center", color=color, fontweight="bold")
    figure.colorbar(image, ax=axes.ravel().tolist(), label="Auto / fastest forced plan", shrink=0.85)
    figure.suptitle("Held-out CUDA latency ratios")
    figure.savefig(path, dpi=150)
    plt.close(figure)


def _check_destination(output_dir, calibrate_only):
    if calibrate_only and any(
        (output_dir / name).exists() for name in ("timings.csv", "heldout.csv", "heatmap.png")
    ):
        raise ValueError("This directory contains held-out results. Use a separate --output-dir for calibration.")


def _publish_sweep(staging, output_dir, calibrate_only):
    # The exclusive directory also keeps two publishers from interleaving file replacements.
    backup = output_dir / ".sweep-backup"
    backup.mkdir()
    try:
        _check_destination(output_dir, calibrate_only)
        with ExitStack() as rollback:
            for artifact in sorted(staging.iterdir()):
                target = output_dir / artifact.name
                if target.is_file():
                    previous = target.replace(backup / target.name)
                    rollback.callback(previous.replace, target)
                artifact.replace(target)
                rollback.callback(target.replace, artifact)
            rollback.pop_all()
        for previous in backup.iterdir():
            previous.unlink()
    finally:
        if not any(backup.iterdir()):
            backup.rmdir()


def benchmark(args):
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    _check_destination(output_dir, args.calibrate_only)
    # Each worker reads this run's frozen policy. A failed sweep leaves prior results intact.
    with TemporaryDirectory(dir=output_dir, prefix=".sweep-") as tmp:
        staging = Path(tmp)
        _run_sweep(args, staging)
        _publish_sweep(staging, output_dir, args.calibrate_only)
    print(f"Saved benchmark results in {output_dir}")


def _run_sweep(args, output_dir):
    from smoke import cuda_environment

    hardware = cuda_environment()
    calibration, evaluation = shape_split(args.quick)
    print(json.dumps(hardware), flush=True)

    def collect(shapes, methods, rules_path=None):
        cases = list(product(shapes, ACTIVATIONS, methods))
        rows = []
        for index, (shape, activation, method) in enumerate(cases, 1):
            row = worker_result(shape, activation, method, rules_path, args.warmup, args.repeats)
            print(f"[{index}/{len(cases)}] {activation} {shape} {method} -> {row['path']} {row['median_us']:.2f} us", flush=True)
            rows.append(row)
        return rows

    training = collect(calibration, PLANS)
    write_csv(output_dir / "calibration.csv", RESULT_FIELDS, training)
    rules = {}
    for activation in ACTIVATIONS:
        rows = [row for row in training if row["activation"] == activation]
        medians = {(row["B"], row["T"], row["C"], row["method"]): row["median_us"] for row in rows}
        rules[activation] = calibrate(
            (math.prod(shape), medians[(*shape, "store")], medians[(*shape, "recompute")])
            for shape in calibration
        )
    rules_path = output_dir / "policy.json"
    save_rules(rules_path, rules)
    (output_dir / "environment.json").write_text(json.dumps({
        **hardware, "cuda_graphs": False, "cache_state": CACHE_STATE, "seed": 2026,
        "warmup": args.warmup, "repeats": args.repeats,
        "calibration_shapes": calibration, "evaluation_shapes": [] if args.calibrate_only else evaluation,
    }, indent=2) + "\n", encoding="utf-8")
    if args.calibrate_only:
        return
    measurements = collect(evaluation, METHODS, rules_path)
    write_csv(output_dir / "timings.csv", RESULT_FIELDS, measurements)
    summary = evaluation_summary(measurements)
    write_csv(output_dir / "heldout.csv", list(summary[0]), summary)
    plot_heatmap(summary, output_dir / "heatmap.png")


def profile_case(args):
    import torch

    from workload import WORKLOADS, example_inputs

    reference = WORKLOADS[args.activation]
    rules = load_rules(args.rules) if args.rules else None
    with torch.inference_mode():
        inputs = example_inputs(tuple(args.shape))
        calls = []
        for method in args.methods:
            decisions = []
            call = partial(build_callable(method, reference, rules, decisions), *inputs)
            for _ in range(args.warmup):
                call()
            path, _ = executed_path(method, decisions)
            calls.append((f"{method} / {path}", call))
        torch.cuda.synchronize()
        if args.chrome_trace:
            profiler = torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
            )
            mark = torch.profiler.record_function
        else:
            profiler = torch.cuda.profiler.profile()
            mark = torch.cuda.nvtx.range
        with profiler:
            for name, call in calls:
                with mark(name):
                    for _ in range(args.repeats):
                        call()
                    torch.cuda.synchronize()
        if args.chrome_trace:
            profiler.export_chrome_trace(str(args.chrome_trace))


def positive_int(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    sweep = commands.add_parser("sweep", help="calibrate and benchmark the held-out grid")
    sweep.add_argument("--quick", action="store_true", help="use the smaller predefined split")
    sweep.add_argument("--output-dir", type=Path, default=Path("results"))
    sweep.add_argument("--calibrate-only", action="store_true")
    for name in ("case", "profile", "worker"):
        command = commands.add_parser(name)
        command.add_argument("shape", nargs=3, type=positive_int, metavar="N")
        command.add_argument("activation", choices=ACTIVATIONS)
        command.add_argument("--rules", type=Path)
        if name != "profile":
            command.add_argument("method", choices=METHODS)
        else:
            command.add_argument("--methods", choices=METHODS, nargs="+", default=["auto", *PLANS, "inductor"])
            command.add_argument("--chrome-trace", type=Path, help="capture with PyTorch Profiler")
    for command in commands.choices.values():
        command.add_argument("--warmup", type=positive_int, default=30)
        command.add_argument("--repeats", type=positive_int, default=100)
    args = parser.parse_args()

    if args.command == "sweep":
        benchmark(args)
    elif args.command == "profile":
        profile_case(args)
    elif args.command == "case":
        print(json.dumps(worker_result(args.shape, args.activation, args.method, args.rules, args.warmup, args.repeats), indent=2))
    else:
        rules = load_rules(args.rules) if args.rules else None
        print(json.dumps(measure_case(args.shape, args.activation, args.method, rules, args.warmup, args.repeats)))


if __name__ == "__main__":
    main()
