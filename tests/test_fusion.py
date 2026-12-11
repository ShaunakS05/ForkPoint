from importlib.util import find_spec

import pytest
import torch
from torch.fx import symbolic_trace

import backend
from backend import make_backend, match_graph
from policy import Rule, calibrate, choose_plan, load_rules, save_rules
from workload import WORKLOADS, example_inputs, sensor_features, sensor_features_keepdim


CUDA = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.cuda is None or find_spec("triton") is None,
    reason="requires NVIDIA CUDA and Triton",
)


def wrong_axis(x, gain, bias):
    z = torch.relu(x * gain + bias)
    return z.mean(dim=0), z.amax(dim=2)


def reversed_outputs(bias, x, gain):
    z = torch.tanh(x * gain + bias)
    return torch.amax(z, dim=-1), torch.mean(z, dim=-2)


def extra_output(x, gain, bias):
    z = torch.relu(x * gain + bias)
    return z.mean(dim=1), z.amax(dim=2), z


def reversed_squeeze(x, gain, bias):
    z = torch.relu(x * gain + bias)
    return z.amax(dim=2), torch.squeeze(torch.mean(z, dim=-2, keepdim=True), dim=-2)


def positional_reductions(x, gain, bias):
    z = torch.relu(x * gain + bias)
    return z.mean(1, True).squeeze(1), z.amax(2, False)


def keyword_reductions(x, gain, bias):
    z = torch.relu(x * gain + bias)
    mean = torch.mean(input=z, dim=1, keepdim=True)
    return torch.squeeze(input=mean, dim=1), torch.amax(input=z, dim=2)


def wrong_squeeze_axis(x, gain, bias):
    z = torch.relu(x * gain + bias)
    return z.mean(dim=1, keepdim=True).squeeze(2), z.amax(dim=2)


def squeeze_all_axes(x, gain, bias):
    z = torch.relu(x * gain + bias)
    return z.mean(dim=1, keepdim=True).squeeze(), z.amax(dim=2)


def squeeze_after_direct_mean(x, gain, bias):
    z = torch.relu(x * gain + bias)
    return z.mean(dim=1).squeeze(1), z.amax(dim=2)


def assert_close(actual, expected):
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5, equal_nan=True)


def test_reference_and_bindings():
    x = torch.tensor([[[1.0, 0.0], [-2.0, 5.0]]])
    gain = torch.tensor([2.0, 1.0])
    bias = torch.tensor([1.0, -1.0])
    assert_close(sensor_features(x, gain, bias), (torch.tensor([[1.5, 2.0]]), torch.tensor([[3.0, 4.0]])))
    match = match_graph(symbolic_trace(reversed_outputs).graph)
    assert match.inputs == (1, 2, 0)
    assert match.outputs == (1, 0)
    assert match.activation == "tanh"
    assert match_graph(symbolic_trace(wrong_axis).graph) is None
    assert match_graph(symbolic_trace(extra_output).graph) is None


def test_keepdim_squeeze_pattern():
    direct = match_graph(symbolic_trace(sensor_features).graph)
    assert direct is not None
    for reference in (sensor_features_keepdim, positional_reductions, keyword_reductions):
        assert match_graph(symbolic_trace(reference).graph) == direct
    reversed_match = match_graph(symbolic_trace(reversed_squeeze).graph)
    assert reversed_match.outputs == (1, 0)
    assert reversed_match.activation == direct.activation
    for reference in (wrong_squeeze_axis, squeeze_all_axes, squeeze_after_direct_mean):
        assert match_graph(symbolic_trace(reference).graph) is None


def test_positional_keepdim_requires_matching_squeeze():
    def retained_mean(x, gain, bias):
        z = torch.relu(x * gain + bias)
        return z.mean(1, True), z.amax(2, False)

    def retained_peak(x, gain, bias):
        z = torch.relu(x * gain + bias)
        return z.mean(1, False), z.amax(2, True)

    for reference in (retained_mean, retained_peak):
        assert match_graph(symbolic_trace(reference).graph) is None


@pytest.mark.parametrize("reference, reason", [(sensor_features, "CUDA"), (wrong_axis, "sensor pattern")])
def test_cpu_fallback(reference, reason):
    decisions = []
    inputs = example_inputs((2, 7, 3), device="cpu")
    compiled = torch.compile(reference, backend=make_backend("store", on_decision=decisions.append), fullgraph=True, dynamic=False)
    with torch.inference_mode():
        expected = reference(*inputs)
        for _ in range(2):
            assert_close(compiled(*inputs), expected)
    assert len(decisions) == 1
    assert decisions[0].plan == "fallback"
    assert reason in decisions[0].reason


def test_calibrated_rules(tmp_path):
    assert calibrate([(1, 2, 1), (8, 2, 1)]) == Rule("recompute")
    assert calibrate([(1, 1.01, 1), (8, 1, 1.01)]) == Rule("store")
    threshold = calibrate([(20, 4, 2), (100, 1, 4)])
    assert threshold == Rule("recompute", 60, "store")
    filename = tmp_path / "policy.json"
    rules = {"relu": Rule("recompute"), "tanh": threshold}
    save_rules(filename, rules)
    assert load_rules(filename) == rules
    assert choose_plan("auto", "tanh", (1, 6, 10), rules)[0] == "recompute"
    assert choose_plan("auto", "tanh", (1, 7, 10), rules)[0] == "store"
    with pytest.raises(ValueError, match="Unknown policy"):
        make_backend("invalid")


@CUDA
def test_materialized_intermediate():
    import triton

    from kernels import _peak_rows

    shape = (2, 11, 33)
    x, gain, bias = example_inputs(shape)
    intermediate = torch.empty_like(x)
    peaks = torch.empty(shape[:2], device=x.device, dtype=x.dtype)
    _peak_rows[(shape[0] * shape[1],)](
        x, gain, bias, intermediate, peaks, shape[2], triton.next_power_of_2(shape[2]),
        "relu", True, enable_fp_fusion=False,
    )
    assert_close(intermediate, torch.relu(x * gain + bias))


@CUDA
@pytest.mark.parametrize("shape", [(1, 1, 1), (1, 127, 33), (3, 96, 65), (8, 512, 128), (2, 3, 1025)])
@pytest.mark.parametrize("activation", WORKLOADS)
def test_forced_kernels(shape, activation):
    from kernels import run_recompute, run_store

    inputs = example_inputs(shape, seed=sum(shape))
    with torch.inference_mode():
        expected = WORKLOADS[activation](*inputs)
        for run in (run_store, run_recompute):
            assert_close(run(*inputs, activation=activation), expected)


@CUDA
def test_padding_and_nan():
    from kernels import run_recompute, run_store

    shape = (2, 127, 33)
    x = torch.full(shape, -4.0, device="cuda")
    gain = torch.linspace(0.5, 1.0, shape[2], device="cuda")
    bias = torch.linspace(0.25, 0.75, shape[2], device="cuda")
    x[1, 32, 9] = float("nan")
    for activation, reference in WORKLOADS.items():
        expected = reference(x, gain, bias)
        if activation == "tanh":
            assert torch.all(expected[1][0] < 0)
        for run in (run_store, run_recompute):
            means, peaks = actual = run(x, gain, bias, activation=activation)
            assert_close(actual, expected)
            assert torch.isnan(means).sum().item() == 1
            assert torch.isnan(peaks).sum().item() == 1


@CUDA
def test_store_on_independent_streams():
    from kernels import run_store

    inputs = [example_inputs((2, 127, 33), seed=seed) for seed in (4, 5)]
    streams = [torch.cuda.Stream(), torch.cuda.Stream()]
    current = torch.cuda.current_stream()
    actual = []
    with torch.inference_mode():
        for stream, operands in zip(streams, inputs):
            stream.wait_stream(current)
            with torch.cuda.stream(stream):
                actual.append(run_store(*operands, activation="tanh"))
        for stream, outputs, operands in zip(streams, actual, inputs):
            current.wait_stream(stream)
            assert_close(outputs, WORKLOADS["tanh"](*operands))


@CUDA
@pytest.mark.parametrize("policy, expected_plan", [("store", "store"), ("recompute", "recompute"), ("auto", "recompute")])
def test_compiled_launch_and_output_order(monkeypatch, policy, expected_plan):
    launch = backend._get_launcher
    executed = []

    def get_spy(plan):
        original = launch(plan)

        def spy(*args, **kwargs):
            executed.append(plan)
            return original(*args, **kwargs)

        return spy

    monkeypatch.setattr(backend, "_get_launcher", get_spy)
    x, gain, bias = example_inputs((2, 7, 6))
    rules = {activation: Rule("recompute") for activation in WORKLOADS}
    decisions = []
    compiled = torch.compile(reversed_outputs, backend=make_backend(policy, rules=rules, on_decision=decisions.append), fullgraph=True, dynamic=False)
    with torch.inference_mode():
        for _ in range(2):
            assert_close(compiled(bias, x, gain), reversed_outputs(bias, x, gain))
    assert executed == [expected_plan, expected_plan]
    assert len(decisions) == 1
    assert decisions[0].shape == (2, 7, 6)
    assert decisions[0].activation == "tanh"
    assert decisions[0].plan == expected_plan


@CUDA
def test_rewrite_launches_same_plan(monkeypatch):
    from kernels import run_recompute

    launches = []

    def spy(*args, **kwargs):
        launches.append(kwargs["activation"])
        return run_recompute(*args, **kwargs)

    monkeypatch.setattr("kernels.run_recompute", spy)
    decisions = []
    inputs = example_inputs((1, 7, 1))
    with torch.inference_mode():
        expected = sensor_features(*inputs)
        assert expected[0].shape == (1, 1)
        variants = (sensor_features, sensor_features_keepdim, positional_reductions, keyword_reductions)
        for reference in variants:
            compiled = torch.compile(
                reference, backend=make_backend(on_decision=decisions.append), fullgraph=True, dynamic=False,
            )
            assert_close(compiled(*inputs), expected)
    assert launches == ["relu"] * len(variants)
    assert [decision.plan for decision in decisions] == ["recompute"] * len(variants)


@CUDA
@pytest.mark.parametrize("reference, layout, reason", [
    (wrong_axis, "contiguous", "sensor pattern"),
    (sensor_features, "noncontiguous", "contiguous"),
])
def test_gpu_fallback(monkeypatch, reference, layout, reason):
    def unexpected_launch(plan):
        pytest.fail(f"Fallback unexpectedly selected {plan}")

    monkeypatch.setattr(backend, "_get_launcher", unexpected_launch)
    x, gain, bias = example_inputs((2, 7, 3))
    if layout == "noncontiguous":
        x = x.transpose(1, 2).contiguous().transpose(1, 2)
        assert not x.is_contiguous()
    decisions = []
    compiled = torch.compile(reference, backend=make_backend(on_decision=decisions.append), fullgraph=True, dynamic=False)
    with torch.inference_mode():
        assert_close(compiled(x, gain, bias), reference(x, gain, bias))
    assert len(decisions) == 1
    assert decisions[0].plan == "fallback"
    assert reason in decisions[0].reason


@CUDA
def test_training_fallback_preserves_autograd():
    x, gain, bias = example_inputs((2, 7, 3))
    x.requires_grad_()
    decisions = []
    compiled = torch.compile(sensor_features, backend=make_backend(on_decision=decisions.append), fullgraph=True, dynamic=False)
    means, peaks = compiled(x, gain, bias)
    (means.sum() + peaks.sum()).backward()
    assert x.grad is not None
    assert len(decisions) == 1
    assert decisions[0].plan == "fallback"
    assert "gradients disabled" in decisions[0].reason


@CUDA
def test_direct_kernels_reject_gradient_recording():
    from kernels import run_recompute, run_store

    x, gain, bias = example_inputs((2, 7, 3))
    gain.requires_grad_()
    for run in (run_store, run_recompute):
        with pytest.raises(ValueError, match="gradient recording"):
            run(x, gain, bias)
        with torch.no_grad():
            assert_close(run(x, gain, bias), sensor_features(x, gain, bias))


@CUDA
def test_cached_inference_preserves_forward_derivatives():
    from torch.autograd import forward_ad

    x, gain, bias = example_inputs((2, 7, 3))
    decisions = []
    compiled = torch.compile(
        sensor_features, backend=make_backend(on_decision=decisions.append), fullgraph=True, dynamic=False,
    )
    with torch.no_grad():
        assert_close(compiled(x, gain, bias), sensor_features(x, gain, bias))
        assert decisions[0].plan == "recompute"
        with forward_ad.dual_level():
            dual = forward_ad.make_dual(bias, torch.ones_like(bias))
            expected = sensor_features(x, gain, dual)
            actual = compiled(x, gain, dual)
            for output, reference in zip(actual, expected):
                assert_close(forward_ad.unpack_dual(output), forward_ad.unpack_dual(reference))


@CUDA
def test_kernel_import_failure_uses_fx_fallback(monkeypatch):
    def unavailable(plan):
        raise ImportError("missing Triton dependency")

    monkeypatch.setattr(backend, "_get_launcher", unavailable)
    decisions = []
    inputs = example_inputs((1, 7, 3))
    with torch.inference_mode():
        run = make_backend(on_decision=decisions.append)(symbolic_trace(sensor_features), inputs)
        assert_close(run(*inputs), sensor_features(*inputs))
    assert decisions[0].plan == "fallback"
    assert "missing Triton dependency" in decisions[0].reason
