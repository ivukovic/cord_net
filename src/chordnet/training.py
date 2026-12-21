"""Training utilities: seeding, device and precision selection, run metadata, TBPTT forward."""

from __future__ import annotations

import contextlib
import json
import platform
import random
import subprocess
import sys
import time
from datetime import datetime
from importlib import metadata as importlib_metadata
from pathlib import Path

import numpy as np
import torch

from chordnet.state import State, detach_state

TRACKED_PACKAGES = ("torch", "numpy", "PyYAML", "pytest", "tqdm", "matplotlib", "psutil")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def resolve_device(choice: str) -> torch.device:
    if choice == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if choice == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("device=cuda requested but CUDA is not available")
    return torch.device(choice)


def resolve_precision(choice: str, device: torch.device) -> str:
    """bf16 autocast only where supported; otherwise fall back to fp32 (recorded in metadata)."""
    if choice == "bf16":
        if device.type == "cuda" and torch.cuda.is_bf16_supported():
            return "bf16"
        return "fp32"
    return choice


def autocast_context(precision: str, device: torch.device):
    if precision == "bf16":
        return torch.autocast(device_type=device.type, dtype=torch.bfloat16)
    return contextlib.nullcontext()


def _git_commit() -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def run_metadata(device: torch.device, precision: str, seed: int) -> dict:
    meta: dict = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "python": sys.version,
        "platform": platform.platform(),
        "cpu": platform.processor(),
        "device": str(device),
        "precision": precision,
        "seed": seed,
        "git_commit": _git_commit(),
        "packages": {},
        "torch_cuda": torch.version.cuda,
        # cudnn.version() raises when no CUDA device is visible (CPU workers hide the GPU)
        "cudnn": torch.backends.cudnn.version() if torch.cuda.device_count() and torch.backends.cudnn.is_available() else None,
    }
    for pkg in TRACKED_PACKAGES:
        with contextlib.suppress(importlib_metadata.PackageNotFoundError):
            meta["packages"][pkg] = importlib_metadata.version(pkg)
    try:
        import psutil

        meta["ram_total_bytes"] = psutil.virtual_memory().total
    except ImportError:
        meta["ram_total_bytes"] = None
    if device.type == "cuda":
        free, total = torch.cuda.mem_get_info(device)
        meta.update(
            gpu_name=torch.cuda.get_device_name(device),
            gpu_capability=list(torch.cuda.get_device_capability(device)),
            vram_total_bytes=total,
            vram_free_bytes=free,
        )
    return meta


def make_run_dir(root: str | Path, name: str) -> Path:
    """Create a new, unique run directory; never reuse an existing one."""
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    base = Path(root) / f"{name}_{stamp}"
    path, n = base, 1
    while path.exists():
        path = base.with_name(f"{base.name}_{n}")
        n += 1
    path.mkdir(parents=True)
    return path


class JsonlLogger:
    def __init__(self, path: Path):
        self.path = path

    def log(self, record: dict) -> None:
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")


def forward_tbptt(model, tokens: torch.Tensor, state: State, chunk_len: int) -> tuple[torch.Tensor, State]:
    """Run tokens through the model in chunks, detaching the carried state between chunks.

    Gradients flow within a chunk only. All chunk graphs stay alive until backward, so
    this suits short synthetic sequences; long documents need per-chunk backward.
    """
    logits = []
    for start in range(0, tokens.shape[1], chunk_len):
        if start > 0:
            state = detach_state(state)
        out, state = model.forward_chunk(tokens[:, start : start + chunk_len], state)
        logits.append(out)
    return torch.cat(logits, dim=1), state


class Timer:
    def __init__(self, device: torch.device):
        self.device = device

    def __enter__(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        self.start = time.perf_counter()
        return self

    def __exit__(self, *exc):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        self.elapsed = time.perf_counter() - self.start


def peak_rss_bytes() -> int | None:
    """Peak resident memory of this process, for CPU runs (peak_vram covers CUDA)."""
    if sys.platform == "win32":
        try:
            import psutil
        except ImportError:
            return None
        return psutil.Process().memory_info().peak_wset
    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)


def peak_vram(device: torch.device) -> dict[str, int | None]:
    if device.type != "cuda":
        return {"peak_allocated_bytes": None, "peak_reserved_bytes": None}
    return {
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
    }
