"""Two shared Triton reductions with store and recompute specializations."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from policy import ACTIVATIONS
from workload import input_error


@triton.jit
def _activate(x, gain, bias, activation: tl.constexpr):
    value = x * gain + bias
    if activation == "relu":
        return tl.where(value < 0.0, 0.0, value)
    else:
        return libdevice.tanh(value)


@triton.jit
def _maximum(a, b):
    return tl.maximum(a, b, propagate_nan=tl.PropagateNan.ALL)


@triton.jit
def _peak_rows(
    x, gain, bias, intermediate, peaks, channels: tl.constexpr,
    block_channels: tl.constexpr, activation: tl.constexpr, store: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    lanes = tl.arange(0, block_channels)
    maxima = tl.full((block_channels,), -float("inf"), tl.float32)
    for tile in range(tl.cdiv(channels, block_channels)):
        channel = tile.to(tl.int64) * block_channels + lanes
        valid = channel < channels
        offsets = row * channels + channel
        values = _activate(
            tl.load(x + offsets, valid, other=0.0),
            tl.load(gain + channel, valid, other=0.0),
            tl.load(bias + channel, valid, other=0.0),
            activation,
        )
        if store:
            tl.store(intermediate + offsets, values, valid)
        maxima = _maximum(maxima, tl.where(valid, values, -float("inf")))
    tl.store(peaks + row, tl.reduce(maxima, 0, _maximum))


@triton.jit
def _mean_columns(
    source, gain, bias, means, time: tl.constexpr, channels: tl.constexpr,
    block_time: tl.constexpr, block_channels: tl.constexpr, activation: tl.constexpr,
    recompute: tl.constexpr,
):
    blocks_per_batch = tl.cdiv(channels, block_channels)
    program = tl.program_id(0)
    batch = (program // blocks_per_batch).to(tl.int64)
    column_block = (program % blocks_per_batch).to(tl.int64)
    channel = column_block * block_channels + tl.arange(0, block_channels)
    valid_channel = channel < channels
    if recompute:
        gains = tl.load(gain + channel, valid_channel, other=0.0)
        biases = tl.load(bias + channel, valid_channel, other=0.0)

    accumulator = tl.full((block_time, block_channels), 0.0, tl.float32)
    time_lanes = tl.arange(0, block_time)
    for tile in range(tl.cdiv(time, block_time)):
        step = tile.to(tl.int64) * block_time + time_lanes
        valid = (step[:, None] < time) & valid_channel[None, :]
        offsets = (batch * time + step[:, None]) * channels + channel[None, :]
        values = tl.load(source + offsets, valid, other=0.0)
        if recompute:
            values = _activate(values, gains[None, :], biases[None, :], activation)
        accumulator += tl.where(valid, values, 0.0)

    means_per_channel = tl.sum(accumulator, axis=0) / time
    tl.store(means + batch * channels + channel, means_per_channel, valid_channel)


def _run(x, gain, bias, activation, store):
    if activation not in ACTIVATIONS:
        raise ValueError(f"Unknown activation {activation!r}")
    if error := input_error(x, gain, bias):
        raise ValueError(error)
    if torch.version.hip is not None:
        raise ValueError("requires NVIDIA CUDA")

    batch, time, channels = x.shape
    with torch.cuda.device(x.device):
        means = torch.empty((batch, channels), device=x.device, dtype=torch.float32)
        peaks = torch.empty((batch, time), device=x.device, dtype=torch.float32)
        # Recompute specializes away all accesses through the intermediate pointer.
        intermediate = torch.empty_like(x) if store else x
        _peak_rows[(batch * time,)](
            x, gain, bias, intermediate, peaks, channels,
            triton.next_power_of_2(min(channels, 1024)), activation, store,
            enable_fp_fusion=False,
        )
        _mean_columns[(batch * triton.cdiv(channels, 16),)](
            intermediate, gain, bias, means, time, channels, 32, 16, activation, not store,
            enable_fp_fusion=False,
        )
    return means, peaks


def run_store(x, gain, bias, activation="relu"):
    """Write z during the peak reduction, then read it for the mean."""
    return _run(x, gain, bias, activation, store=True)


def run_recompute(x, gain, bias, activation="relu"):
    """Evaluate z in both reductions without allocating a temporary tensor."""
    return _run(x, gain, bias, activation, store=False)
