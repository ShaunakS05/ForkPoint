"""Eager reference and a CPU example that prints the Dynamo graph."""

import torch


def sensor_features(x, gain, bias):
    z = torch.relu(x * gain + bias)
    return z.mean(dim=1), z.amax(dim=2)


def sensor_features_keepdim(x, gain, bias):
    z = torch.relu(x * gain + bias)
    return z.mean(dim=1, keepdim=True).squeeze(1), z.amax(dim=2)


def sensor_features_tanh(x, gain, bias):
    z = torch.tanh(x * gain + bias)
    return z.mean(dim=1), z.amax(dim=2)


WORKLOADS = {"relu": sensor_features, "tanh": sensor_features_tanh}


def example_inputs(shape, device="cuda", seed=2026):
    """Use the same synthetic inputs in every benchmark worker for a shape."""
    generator = torch.Generator(device=device).manual_seed(seed)
    return tuple(
        torch.randn(size, generator=generator, dtype=torch.float32, device=device)
        for size in (shape, (shape[2],), (shape[2],))
    )


def has_forward_grad(inputs):
    # no_grad disables reverse-mode recording but a dual tensor can still carry a tangent.
    return not torch.is_inference_mode_enabled() and any(
        torch.autograd.forward_ad.unpack_dual(tensor).tangent is not None for tensor in inputs
    )


def input_error(x, gain, bias):
    inputs = (x, gain, bias)
    if any(not isinstance(tensor, torch.Tensor) for tensor in inputs):
        return "expected three tensor inputs"
    if any(type(size) is not int for tensor in inputs for size in tensor.shape):
        return "expected static dimensions"
    if x.ndim != 3 or any(size == 0 for size in x.shape):
        return "expected a nonempty [B, T, C] input"
    batch, time, channels = x.shape
    if gain.shape != (channels,) or bias.shape != (channels,):
        return "gain and bias must each have shape [C]"
    if any(tensor.device != x.device for tensor in inputs) or not x.is_cuda:
        return "expected all inputs on the same CUDA device"
    if any(tensor.layout != torch.strided or not tensor.is_contiguous() for tensor in inputs):
        return "expected contiguous strided tensors"
    if any(tensor.dtype != torch.float32 for tensor in inputs):
        return "expected float32 inputs"
    if any(tensor.is_neg() or tensor.is_conj() for tensor in inputs):
        return "expected tensors without lazy negation or conjugation"
    if torch.is_grad_enabled() and any(tensor.requires_grad for tensor in inputs):
        return "the Triton kernels require inference inputs with gradient recording disabled"
    if has_forward_grad(inputs):
        return "the Triton kernels do not support forward-mode derivatives"
    if max(batch * time, batch * channels) >= 2**31:
        return "shape exceeds the supported launch size"
    return None


def inspect_backend(graph_module, example_inputs):
    print(graph_module.graph)
    return graph_module.forward


if __name__ == "__main__":
    x = torch.tensor([[[1.0, 0.0], [-2.0, 5.0]]])
    gain = torch.tensor([2.0, 1.0])
    bias = torch.tensor([1.0, -1.0])
    inspect = torch.compile(sensor_features, backend=inspect_backend, fullgraph=True, dynamic=False)
    with torch.inference_mode():
        means, peaks = inspect(x, gain, bias)
    torch.testing.assert_close(means, torch.tensor([[1.5, 2.0]]))
    torch.testing.assert_close(peaks, torch.tensor([[3.0, 4.0]]))
    print(f"Means {means.tolist()}, peaks {peaks.tolist()}")
