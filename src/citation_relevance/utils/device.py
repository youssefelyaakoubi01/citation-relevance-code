"""Device selection and GPU report."""

from __future__ import annotations

import os
import subprocess
from typing import Any

import torch

CUDA_CONTEXT_GIB = 0.5   # memory the CUDA context takes outside of PyTorch's allocator


def get_device(preference: str = "auto") -> torch.device:
    """``auto`` gives the GPU when one is available and the CPU otherwise; any other value is used as is."""
    if preference == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(preference)


def gpu_info() -> dict[str, Any]:
    """Availability, name and memory (GiB) of the first GPU."""
    if not torch.cuda.is_available():
        return {"available": False}
    free, total = torch.cuda.mem_get_info(0)
    return {
        "available": True,
        "count": torch.cuda.device_count(),
        "name": torch.cuda.get_device_name(0),
        "cuda_build": torch.version.cuda,
        "total_gib": round(total / 2**30, 1),
        "free_gib": round(free / 2**30, 1),
    }


def gpu_processes() -> str:
    """Other processes holding GPU memory, as reported by nvidia-smi (best effort)."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"],
                             capture_output=True, text=True, check=False, timeout=10).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "inconnus"
    others = [line.strip() for line in out.splitlines() if line.split(",")[0].strip() != str(os.getpid())]
    return "; ".join(others) or "aucun"


def require_gpu_memory(needed_gib: float, purpose: str) -> float:
    """Free GPU memory in GiB; stops with a clear message, before anything is started, when it is not enough."""
    if not torch.cuda.is_available():
        raise SystemExit(f"{purpose} : aucun GPU disponible. Rien n'a été lancé.")
    free = torch.cuda.mem_get_info(0)[0] / 2**30
    if free < needed_gib:
        raise SystemExit(
            f"{purpose} : {free:.1f} Gio de mémoire GPU libres, {needed_gib:g} Gio requis. "
            f"Processus qui occupent le GPU : {gpu_processes()}. Rien n'a été lancé ; relancer quand la mémoire est libre."
        )
    return free


def prepare_gpu(cap_gib: float, purpose: str) -> float:
    """To call before every training: check that ``cap_gib`` is free, then never use more than that.

    Returns the free memory found. PyTorch is limited to ``cap_gib`` minus the CUDA context, so the
    process as a whole stays under the cap.
    """
    free = require_gpu_memory(cap_gib, purpose)
    total = torch.cuda.mem_get_info(0)[1] / 2**30
    torch.cuda.set_per_process_memory_fraction(min(1.0, (cap_gib - CUDA_CONTEXT_GIB) / total))
    return free
