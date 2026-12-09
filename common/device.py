"""Device selection, timing, and hardware description.

Why this file exists: every lesson needs to (1) pick where tensors live, (2) time
things *correctly*, and (3) record what hardware produced the numbers. Benchmark numbers
without the hardware attached are meaningless.

Timing gotcha (matters once we're on a GPU): CUDA kernels are launched *asynchronously*.
`time.perf_counter()` right after `model(x)` measures how long it took to *queue* the work,
not to do it. `sync()` blocks until the GPU is actually done. On CPU it's a no-op.
"""
from __future__ import annotations

import os
import platform
import sys

import psutil
import torch


def pick_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def default_dtype(device: torch.device) -> torch.dtype:
    # GPUs: bf16 halves memory and uses tensor cores.
    # CPUs: most laptop CPUs have no native bf16 matmul, so bf16 is often *slower* than
    # fp32 there (it gets converted under the hood). 0.6B params * 4 bytes = 2.4 GB, fits fine.
    if device.type == "cuda":
        # Native bf16 needs compute capability >= 8.0 (Ampere+). Our T4 is 7.5 (Turing): its tensor
        # cores do fp16 only. (torch.cuda.is_bf16_supported() can say True via slow emulation.)
        major, _ = torch.cuda.get_device_capability(device)
        return torch.bfloat16 if major >= 8 else torch.float16
    return torch.float32


def sync(device: torch.device) -> None:
    """Wait for all queued device work to finish so wall-clock timing is honest."""
    if device.type == "cuda":
        torch.cuda.synchronize()


def hardware_summary(device: torch.device) -> dict:
    info = {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "platform": platform.platform(),
        "cpu": platform.processor(),
        "cpu_physical_cores": psutil.cpu_count(logical=False),
        "cpu_logical_cores": psutil.cpu_count(logical=True),
        "torch_threads": torch.get_num_threads(),
        "ram_total_gb": round(psutil.virtual_memory().total / 1e9, 1),
        "device": str(device),
    }
    if device.type == "cuda":
        p = torch.cuda.get_device_properties(device)
        info.update(gpu=p.name, gpu_mem_gb=round(p.total_memory / 1e9, 1), cuda=torch.version.cuda,
                    compute_capability=f"{p.major}.{p.minor}", gpu_sm_count=p.multi_processor_count)
    try:
        import transformers
        info["transformers"] = transformers.__version__
    except ImportError:
        pass
    info["hostname"] = os.environ.get("COMPUTERNAME") or platform.node()
    return info
