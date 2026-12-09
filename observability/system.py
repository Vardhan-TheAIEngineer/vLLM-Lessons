"""System resource snapshots: GPU via pynvml when available, CPU/RAM via psutil otherwise.

Why both: we're developing on a CPU-only laptop now and will re-run on a GPU box later.
The same code path should produce comparable fields on both, so every snapshot always
has the same keys (GPU fields are None when there's no GPU).
"""
from __future__ import annotations

import os

import psutil

try:
    import pynvml
    pynvml.nvmlInit()
    _NVML_HANDLE = pynvml.nvmlDeviceGetHandleByIndex(0)
except Exception:  # no NVIDIA driver / no GPU: degrade gracefully
    _NVML_HANDLE = None

_PROC = psutil.Process(os.getpid())


def gpu_available() -> bool:
    return _NVML_HANDLE is not None


def snapshot() -> dict:
    vm = psutil.virtual_memory()
    snap = {
        "proc_rss_mb": round(_PROC.memory_info().rss / 2**20, 1),   # memory THIS process holds
        "ram_used_mb": round((vm.total - vm.available) / 2**20, 1),
        "ram_total_mb": round(vm.total / 2**20, 1),
        "cpu_percent": psutil.cpu_percent(interval=None),
        "gpu_mem_used_mb": None, "gpu_mem_total_mb": None, "gpu_util_percent": None,
    }
    if _NVML_HANDLE is not None:
        mem = pynvml.nvmlDeviceGetMemoryInfo(_NVML_HANDLE)
        util = pynvml.nvmlDeviceGetUtilizationRates(_NVML_HANDLE)
        snap.update(gpu_mem_used_mb=round(mem.used / 2**20, 1), gpu_mem_total_mb=round(mem.total / 2**20, 1),
                    gpu_util_percent=util.gpu)
    return snap
