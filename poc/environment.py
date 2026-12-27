"""What the numbers were measured on, and which device the models run on."""

import os
import platform
import subprocess
import time
from functools import cache
from importlib.metadata import version

import psutil

THREADS = min(4, os.cpu_count() or 1)
LIBRARIES = ("torch", "numpy", "matplotlib", "psutil", "scikit-learn", "scipy")


def pick_device() -> str:
    """Apple's GPU (MPS) when PyTorch can use it, otherwise the CPU. Override with LEJEPA_DEVICE."""
    forced = os.environ.get("LEJEPA_DEVICE")
    if forced:
        return forced
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


@cache
def device() -> str:
    return pick_device()


def synchronize(dev: str) -> None:
    import torch

    if dev == "mps":
        torch.mps.synchronize()
    elif dev == "cuda":
        torch.cuda.synchronize()


def describe_machine() -> dict[str, object]:
    return {
        "cpu": _cpu_name(),
        "memory_gb": round(psutil.virtual_memory().total / 1e9, 1),
        "threads_used": THREADS,
        "os": platform.system(),
        "os_version": platform.mac_ver()[0] or platform.release(),
        "python": platform.python_version(),
        "device": device(),
        **{name: version(name) for name in LIBRARIES},
        "device_check": compare_devices(),
    }


def compare_devices() -> dict[str, object]:
    """Time the same LeJEPA training steps of a small conv encoder on the CPU and on Apple's GPU."""
    import torch

    from .jepa.data import DigitData
    from .jepa.trainers import DigitJepaTrainer, JepaConfig

    torch.set_num_threads(THREADS)
    steps, batch = 60, 256
    devices = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else [])
    report: dict[str, object] = {
        "model": "LeJEPA conv encoder on 8x8 digits, SIGReg with 64 slices",
        "steps": steps,
        "batch": batch,
    }
    data = DigitData()
    for dev in devices:
        DigitJepaTrainer(data, dev, JepaConfig(steps=10, batch=batch)).fit("lejepa")  # warm-up
        synchronize(dev)
        start = time.perf_counter()
        DigitJepaTrainer(data, dev, JepaConfig(steps=steps, batch=batch)).fit("lejepa")
        synchronize(dev)
        report[f"{dev}_seconds"] = round(time.perf_counter() - start, 2)
    if "mps_seconds" in report:
        cpu_s = float(report["cpu_seconds"])  # type: ignore[arg-type]
        mps_s = float(report["mps_seconds"])  # type: ignore[arg-type]
        report["mps_speedup"] = round(cpu_s / mps_s, 2)
    return report


def _cpu_name() -> str:
    if platform.system() == "Darwin":
        try:
            out = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
            ).strip()
            if out:
                return out
        except OSError:
            pass
    return platform.processor() or platform.machine()
