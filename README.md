# PyTorch-to-Triton sensor fusion

This `torch.compile` backend recognizes one activation shared by two reductions. Given contiguous FP32 sensor windows `x` of shape `[B, T, C]` and channel vectors `gain` and `bias`, it computes `z = activation(x * gain + bias)`. The first output contains the time mean for each channel, `[B, C]`. The second contains the channel maximum at each time step, `[B, T]`. The activations are ReLU and tanh.

| Policy | Peak kernel | Mean kernel | Temporary storage |
| --- | --- | --- | --- |
| `store` | Compute `z`, save it, and reduce across channels | Read `z` in time tiles and reduce across time | `4 × B × T × C` bytes |
| `recompute` | Compute `z` and reduce across channels | Compute `z` again in time tiles and reduce across time | None |

Both plans launch two kernels. Store reads `x`, writes `z`, and reads `z`. Recompute reads `x` twice. These are logical full-tensor accesses. Cache behavior, channel vector loads, and output writes also affect device traffic. The shared Triton kernels use FP32 sums, mask padded values after activation, and propagate NaNs in both reductions. The multiply and add round separately as in eager PyTorch.

## Setup

Use Python 3.11 and an NVIDIA GPU. For the Linux setup, install the CUDA-enabled PyTorch wheel, which brings the corresponding Triton version. The CUDA 12.6 wheel is used below. [PyTorch wheel versions](https://pytorch.org/get-started/previous-versions/)

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu126
python -m pip install pytest matplotlib
python smoke.py
```

For native Windows, activate with `.venv\Scripts\Activate.ps1` and also install `triton-windows==3.4.0.post21`. The smoke test prints the runtime versions and checks a masked vector-add launch. [Triton Windows setup](https://github.com/triton-lang/triton-windows) · [Triton vector-add tutorial](https://triton-lang.org/main/getting-started/tutorials/01-vector-add.html)

The CPU reference and fallback tests also run with CPU-only PyTorch.

```console
python workload.py
python -m pytest -q
```

## Run the demos and benchmark

```console
python demo.py forced
python demo.py auto --activation tanh
python bench.py sweep
```

The forced demo checks both activations by default. Add `--activation tanh` or `--activation relu` to check one. The auto demo accepts a saved calibration via `--rules results/policy.json`.

Add `--quick` to the sweep for two calibration shapes and two held-out shapes. Use `--calibrate-only --output-dir results/calibration` to fit a policy separately from an existing evaluation. The benchmark publishes the run's files after all requested measurements finish.

The benchmark writes calibration medians to `calibration.csv`, the frozen decisions to `policy.json`, and held-out per-method measurements to `timings.csv`. `heldout.csv` puts all five medians and the auto-to-best-forced ratio on the same row. `environment.json` records the hardware, software, cache state, sampling settings, and shape split. `heatmap.png` shows held-out ratios. A ratio of `1.05` means auto took 5% longer than the faster forced plan.

## Use from Python

```python
import torch

from backend import make_backend
from workload import example_inputs, sensor_features

compiled = torch.compile(
    sensor_features,
    backend=make_backend(policy="auto", on_decision=print),
    fullgraph=True,
    dynamic=False,
)

with torch.inference_mode():
    channel_means, time_peaks = compiled(*example_inputs((8, 127, 33)))
```

`make_backend` logs the activation, shape, plan, and reason at compile time. Pass `policy="store"` or `policy="recompute"` to force a plan. Pass `rules=load_rules("results/policy.json")` from `policy` to use your frozen calibration. Auto without a policy file uses a built-in heuristic based on activation cost.

The backend accepts `torch.inference_mode()` and `torch.no_grad()`. It uses the original FX graph for training, forward-mode derivatives, unsupported inputs, and unavailable Triton imports. Direct calls to `run_store` and `run_recompute` raise `ValueError` when inputs require gradient recording or carry active forward derivatives. [PyTorch custom backend API](https://docs.pytorch.org/docs/main/user_guide/torch_compiler/torch.compiler_custom_backends.html)

## Evaluation method

The full grid uses `B ∈ {1, 8, 32}`, `T ∈ {32, 127, 512, 1024}`, and `C ∈ {16, 33, 128}`. It reserves 12 complete triples for evaluation and keeps both activations on the same side of the split. For each activation, calibration starts with the better constant plan and searches one threshold on `B × T × C`. It retains a threshold only if it improves the geometric mean latency relative to the faster forced plan per calibration case by more than 2% over the constant. The policy is saved before any held-out case is timed.

Every measurement runs in a separate process with static shapes and uses identical seeded inputs, inference mode, separate output allocations, and CUDA Graphs disabled. The benchmark records the first synchronized call in wall-clock milliseconds with empty on-disk compiler caches and the CUDA driver cache disabled. CUDA context and input setup happen before this clock starts. After warmup it records one CUDA event pair per forward pass, synchronizes, and reports median and p95 in microseconds. Each compiled result is checked against eager before sampling. [NVIDIA benchmarking guide](https://docs.nvidia.com/deeplearning/tensorrt/latest/performance/benchmarking.html)

### Measured quick sweep

The included run used an RTX 3060 Laptop GPU on native Windows with driver `617.42`, PyTorch `2.8.0+cu126`, and Triton Windows `3.4.0.post21`. Both constant rules won calibration. Auto picked recompute for ReLU and store for tanh. [Environment](evaluation/environment.json) · [Calibration timings](evaluation/calibration.csv) · [Frozen policy](evaluation/policy.json)

| Activation | Shape `[B, T, C]` | Eager µs | Inductor µs | Store µs | Recompute µs | Auto µs | Auto / best forced |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ReLU | `[1, 127, 33]` | 340.43 | 405.04 | 517.07 | 550.85 | 523.22 | 1.01 |
| tanh | `[1, 127, 33]` | 297.39 | 345.09 | 473.09 | 476.16 | 481.28 | 1.02 |
| ReLU | `[8, 512, 128]` | 245.82 | 665.60 | 621.06 | 610.77 | 526.30 | 0.86 |
| tanh | `[8, 512, 128]` | 235.46 | 515.01 | 504.34 | 679.42 | 654.85 | 1.30 |

![Held-out latency ratios for the quick sweep, with unmeasured shapes shaded gray](evaluation/heatmap.png)

Eager had the lowest median in all four cases. Inductor beat the custom backend's auto path in three, including both activations at `[1, 127, 33]`. Auto and the corresponding forced plan ran in separate processes. The `1.30` and `0.86` ratios both occurred where auto chose the faster forced plan in the sweep, showing how much the observed latency can vary even with the same plan. [Held-out medians and ratios](evaluation/heldout.csv) · [Per-method medians, p95, and cold times](evaluation/timings.csv)

### Fusion across equivalent rewrites

Equivalent expressions can produce different compiler graphs and trigger different optimizations. This experiment uses the same ReLU workload and inputs with two spellings of the time mean.

| Time mean | Original path | Original median / p95 (µs) | Updated path | Updated median / p95 (µs) |
| --- | --- | ---: | --- | ---: |
| `z.mean(dim=1)` | Recompute | 378.32 / 629.76 | Recompute | 374.78 / 618.50 |
| `z.mean(dim=1, keepdim=True).squeeze(1)` | PyTorch fallback | 326.66 / 704.51 | Recompute | 374.35 / 619.52 |

Dynamo emitted a separate `squeeze` node for the second form, which the original matcher rejected. The updated matcher recognizes a mean that retains the time axis followed by a squeeze of that same axis. Both forms now use the same two Triton kernels. The rewritten form's original fallback had the lowest median in this run. With both forms fused, their medians were 0.43 µs apart. [Original FX graphs and timings](evaluation/rewrite-before.json) · [Updated FX graphs and timings](evaluation/rewrite-after.json)

The test used one `[8, 512, 128]` FP32 input set on the RTX 3060 Laptop GPU. Both eager expressions matched exactly, and both compiled outputs matched the eager reference within FP32 tolerances. Each matcher version ran in its own process with the frozen auto policy. After 50 warmups per spelling, five rounds collected 200 CUDA event samples per spelling, alternating which spelling ran first in each pair.

```console
python rewrite_bench.py --output evaluation/rewrite-after.json
```

To rerun the original matcher, check out commit `2001e3e` in a separate worktree and copy `rewrite_bench.py` and `workload.py` into it. Run the same command there with `--output evaluation/rewrite-before.json`.

### Trace a held-out miss

For tanh at `[8, 512, 128]`, auto ran store in the sweep and both fresh-process rechecks. The two recheck ratios were `0.95` and `1.30`. The apparent slowdown varied between runs. [Recheck timings](evaluation/recheck.csv)

The installed Nsight Systems CLI produced no report and flagged an administrator requirement for its Windows trace provider. PyTorch Profiler captured 20 forward passes per method for the same case. Auto and forced store each launched one `_peak_rows` and one `_mean_columns` kernel per pass. Their median kernel durations were nearly identical at `18.18` and `5.41` µs for auto and `18.13` and `5.41` µs for forced store. The median gap from the peak kernel finishing to the mean kernel starting was roughly `80` µs for both, and the median interval from the mean kernel finishing to the next pass starting was roughly `295` µs. The measured gaps were much larger than the kernel durations. [PyTorch Profiler trace](evaluation/largest-observed-trace.json)

Use `case` to repeat an individual shape and method in a fresh process. `profile` warms up the requested methods before the CUDA profiler capture range and labels each method in NVTX. To capture with PyTorch Profiler, pass `--chrome-trace` and a destination JSON path.

```console
python bench.py case 8 512 128 tanh auto --rules evaluation/policy.json
nsys profile --trace=cuda,nvtx --sample=none --capture-range=cudaProfilerApi --output=evaluation/miss python bench.py profile 8 512 128 tanh --rules evaluation/policy.json --methods auto store recompute
```

The Systems trace lists the kernel launches and kernel timings. To investigate cache or memory traffic, capture the same case with Nsight Compute using `ncu --profile-from-start off` before the `python bench.py profile` command. [Nsight Systems guide](https://docs.nvidia.com/nsight-systems/UserGuide/index.html) · [Nsight Compute guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)
