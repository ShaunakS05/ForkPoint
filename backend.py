"""A strict FX matcher and torch.compile backend for the sensor workload."""

from dataclasses import dataclass
import logging
import operator

import torch
from torch.fx import Node

from policy import ACTIVATIONS, PLANS, Rule, choose_plan
from workload import has_forward_grad, input_error


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Match:
    activation: str
    inputs: tuple[int, int, int]
    outputs: tuple[int, int]
    output_type: type


@dataclass(frozen=True)
class Decision:
    activation: str | None
    shape: tuple[int, int, int] | None
    plan: str
    reason: str

    def __str__(self):
        return f"{self.activation or 'unmatched'} {self.shape or ''} -> {self.plan} ({self.reason})"


def _is_call(node, method, *functions):
    return isinstance(node, Node) and (
        (node.op == "call_method" and node.target == method)
        or (node.op == "call_function" and node.target in functions)
    )


def _axis_input(node, method, function, axis, *, keepdim=False):
    if not _is_call(node, method, function):
        return None
    # FX preserves the caller's choice of positional and keyword arguments.
    names = ("input", "dim") if method == "squeeze" else ("input", "dim", "keepdim")
    if len(node.args) > len(names):
        return None
    arguments = dict(zip(names, node.args))
    if arguments.keys() & node.kwargs.keys():
        return None
    arguments.update(node.kwargs)
    source = arguments.pop("input", None)
    dim = arguments.pop("dim", None)
    if type(dim) is not int or dim not in (axis, axis - 3):
        return None
    if method != "squeeze" and arguments.pop("keepdim", False) is not keepdim:
        return None
    if method == "mean" and arguments.pop("dtype", None) not in (None, torch.float32):
        return None
    return source if isinstance(source, Node) and not arguments else None


def match_graph(graph):
    """Return the operand bindings and the graph's result order, if fully matched."""
    nodes = list(graph.nodes)
    if not nodes or nodes[-1].op != "output":
        return None
    results = nodes[-1].args[0]
    if not isinstance(results, (list, tuple)) or len(results) != 2:
        return None
    outputs = (1, 0) if _is_call(results[0], "amax", torch.amax) else (0, 1)
    mean, peak = (results[index] for index in outputs)
    keepdim = _is_call(mean, "squeeze", torch.squeeze)
    if len(nodes) != (10 if keepdim else 9):
        return None
    if keepdim:
        # Removing only the retained time axis gives the same [B, C] output.
        mean = _axis_input(mean, "squeeze", torch.squeeze, 1)
    z = _axis_input(mean, "mean", torch.mean, 1, keepdim=keepdim)
    if z is None or z is not _axis_input(peak, "amax", torch.amax, 2):
        return None
    activation = next((name for name in ACTIVATIONS if _is_call(z, name, getattr(torch, name))), None)
    if activation is None or len(z.args) != 1 or z.kwargs:
        return None
    add = z.args[0]
    if not _is_call(add, "add", operator.add, torch.add) or len(add.args) != 2 or add.kwargs:
        return None
    mul, bias = add.args
    if not _is_call(mul, "mul", operator.mul, torch.mul) or len(mul.args) != 2 or mul.kwargs:
        return None
    placeholders = [node for node in nodes if node.op == "placeholder"]
    operands = (*mul.args, bias)
    if len(placeholders) != 3 or any(operand not in placeholders for operand in operands):
        return None
    if len(set(operands)) != 3:
        return None
    # FX represents list outputs as immutable_list. Return an ordinary list to Dynamo.
    output_type = list if isinstance(results, list) else tuple
    return Match(activation, tuple(placeholders.index(operand) for operand in operands), outputs, output_type)


def _get_launcher(plan):
    from kernels import run_recompute, run_store

    return run_store if plan == "store" else run_recompute


def _inference_error():
    # Dynamo may replace inference_mode with no_grad while invoking the backend.
    if torch.is_grad_enabled():
        return "requires an inference context with gradients disabled"
    if torch.is_autocast_enabled():
        return "requires CUDA autocast to be disabled"
    return None


def make_backend(policy="auto", *, rules=None, on_decision=None):
    """Select a fusion plan, or run the original graph if it is outside the supported subset."""
    if policy not in (*PLANS, "auto"):
        raise ValueError(f"Unknown policy {policy!r}")
    if rules is not None:
        rules = dict(rules)
        if set(rules) != set(ACTIVATIONS) or any(not isinstance(rule, Rule) for rule in rules.values()):
            raise ValueError("Expected one Rule for each of relu and tanh")

    def report(activation, shape, plan, reason):
        decision = Decision(activation, shape, plan, reason)
        logger.info("%s", decision)
        if on_decision is not None:
            on_decision(decision)

    def compile_graph(graph_module, example_inputs):
        match = match_graph(graph_module.graph)
        if match is None or len(example_inputs) != 3:
            report(None, None, "fallback", "graph is outside the supported sensor pattern")
            return graph_module.forward

        x, gain, bias = (example_inputs[index] for index in match.inputs)
        shape = tuple(x.shape) if isinstance(x, torch.Tensor) and x.ndim == 3 else None
        error = _inference_error() or input_error(x, gain, bias)
        if error is None and torch.version.hip is not None:
            error = "requires NVIDIA CUDA"
        if error is not None:
            report(match.activation, shape, "fallback", error)
            return graph_module.forward

        plan, reason = choose_plan(policy, match.activation, shape, rules)
        try:
            launch = _get_launcher(plan)
        except (ImportError, OSError) as error:
            report(match.activation, shape, "fallback", f"Triton kernels unavailable ({error})")
            return graph_module.forward
        report(match.activation, shape, plan, reason)

        def run(*args):
            # Dynamo can reuse a graph compiled with ordinary tensors for a dual input.
            if _inference_error() is not None or has_forward_grad(args):
                return graph_module.forward(*args)
            result = launch(*(args[index] for index in match.inputs), activation=match.activation)
            return match.output_type(result[index] for index in match.outputs)

        return run

    return compile_graph
