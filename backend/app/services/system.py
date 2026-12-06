"""Host monitoring: CPU, RAM, storage, GPUs (via NVML)."""
from __future__ import annotations

import shutil
from typing import Any

import psutil

from ..core.config import get_settings

_nvml_ready: bool | None = None


def _nvml():
    global _nvml_ready
    import pynvml
    if _nvml_ready is None:
        try:
            pynvml.nvmlInit()
            _nvml_ready = True
        except Exception:
            _nvml_ready = False
    return pynvml if _nvml_ready else None


def gpu_info() -> dict[str, Any]:
    try:
        nv = _nvml()
    except ImportError:
        nv = None
    if nv is None:
        return {"available": False, "gpus": [], "reason": "NVML is not available (no NVIDIA driver visible to this process)"}
    gpus = []
    for i in range(nv.nvmlDeviceGetCount()):
        h = nv.nvmlDeviceGetHandleByIndex(i)
        mem = nv.nvmlDeviceGetMemoryInfo(h)
        util = nv.nvmlDeviceGetUtilizationRates(h)
        name = nv.nvmlDeviceGetName(h)
        try:
            temp = nv.nvmlDeviceGetTemperature(h, nv.NVML_TEMPERATURE_GPU)
        except Exception:
            temp = None
        gpus.append({"index": i, "name": name.decode() if isinstance(name, bytes) else name,
                     "utilization": util.gpu, "memory_used_mb": round(mem.used / 2 ** 20),
                     "memory_total_mb": round(mem.total / 2 ** 20), "temperature_c": temp})
    return {"available": bool(gpus), "gpus": gpus}


def resources() -> dict[str, Any]:
    vm = psutil.virtual_memory()
    disk = shutil.disk_usage(get_settings().storage_dir)
    return {
        "cpu_percent": psutil.cpu_percent(interval=None), "cpu_count": psutil.cpu_count(),
        "ram_used_mb": round((vm.total - vm.available) / 2 ** 20), "ram_total_mb": round(vm.total / 2 ** 20),
        "ram_percent": vm.percent,
        "disk_used_gb": round(disk.used / 2 ** 30, 1), "disk_total_gb": round(disk.total / 2 ** 30, 1),
        "disk_percent": round(disk.used / disk.total * 100, 1),
    }


def storage_usage() -> dict[str, float]:
    """Size in MB of each area of the platform's storage directory."""
    root = get_settings().storage_dir
    out = {}
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        out[d.name] = round(sum(f.stat().st_size for f in d.rglob("*") if f.is_file()) / 2 ** 20, 1)
    return out
