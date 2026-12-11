"""Check both forced kernels or display the decision from torch.compile."""

import argparse
from pathlib import Path

import torch

from backend import make_backend
from policy import ACTIVATIONS, load_rules
from smoke import cuda_environment
from workload import WORKLOADS, example_inputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("forced", "auto"))
    parser.add_argument("--activation", choices=ACTIVATIONS, help="defaults to both for forced and relu for auto")
    parser.add_argument("--rules", type=Path, help="frozen calibration policy for auto")
    args = parser.parse_args()
    try:
        cuda_environment()
    except RuntimeError as error:
        parser.exit(1, f"{error}\n")

    with torch.inference_mode():
        inputs = example_inputs((2, 127, 33))
        if args.mode == "forced":
            from kernels import run_recompute, run_store

            activations = (args.activation,) if args.activation else ACTIVATIONS
            for activation in activations:
                expected = WORKLOADS[activation](*inputs)
                for run in (run_store, run_recompute):
                    torch.testing.assert_close(run(*inputs, activation=activation), expected, atol=2e-6, rtol=2e-5)
                    print(f"{activation} {run.__name__} matched eager PyTorch")
        else:
            reference = WORKLOADS[args.activation or "relu"]
            rules = load_rules(args.rules) if args.rules else None
            decisions = []
            compile_backend = make_backend("auto", rules=rules, on_decision=decisions.append)
            compiled = torch.compile(reference, backend=compile_backend, fullgraph=True, dynamic=False)
            torch.testing.assert_close(compiled(*inputs), reference(*inputs), atol=2e-6, rtol=2e-5)
            if len(decisions) != 1 or decisions[0].plan == "fallback":
                raise RuntimeError(f"Expected an optimized plan, got {decisions}")
            print(decisions[0])


if __name__ == "__main__":
    main()
