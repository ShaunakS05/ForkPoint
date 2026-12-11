"""Verify a real Triton launch and report the CUDA environment."""

import json
import platform
import subprocess

import torch


def cuda_environment():
    if not torch.cuda.is_available() or torch.version.cuda is None:
        raise RuntimeError("A CUDA-enabled PyTorch build and an NVIDIA GPU are required")
    try:
        import triton
    except ImportError as error:
        raise RuntimeError(f"Triton failed to import ({error}). See the setup instructions in README.md.") from error

    properties = torch.cuda.get_device_properties(torch.cuda.current_device())
    try:
        driver = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            text=True, stderr=subprocess.DEVNULL,
        ).splitlines()[0].strip()
    except (OSError, subprocess.CalledProcessError, IndexError):
        driver = "unknown"
    return {
        "gpu": properties.name,
        "compute_capability": f"{properties.major}.{properties.minor}",
        "driver": driver,
        "pytorch": torch.__version__,
        "cuda": torch.version.cuda,
        "triton": triton.__version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
    }


def vector_add():
    import triton
    import triton.language as tl

    @triton.jit
    def add_kernel(x, y, output, size, block: tl.constexpr):
        offsets = tl.program_id(0) * block + tl.arange(0, block)
        mask = offsets < size
        tl.store(output + offsets, tl.load(x + offsets, mask) + tl.load(y + offsets, mask), mask)

    x = torch.arange(259, device="cuda", dtype=torch.float32)
    y = x.square()
    output = torch.empty_like(x)
    add_kernel[(triton.cdiv(x.numel(), 128),)](x, y, output, x.numel(), 128)
    torch.testing.assert_close(output, x + y, rtol=0, atol=0)


if __name__ == "__main__":
    print(json.dumps(cuda_environment(), indent=2))
    vector_add()
    print("Triton vector add passed")
