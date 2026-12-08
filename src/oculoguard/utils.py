from __future__ import annotations

import json
import os
import random
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
RUNS_DIR = Path(os.environ.get("OCULOGUARD_RUNS_DIR", ROOT / "runs"))


def set_seed(seed: int, deterministic: bool = True) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.backends.cudnn.benchmark = not deterministic
    torch.backends.cudnn.deterministic = deterministic


def load_config(path: str | Path, overrides: list[str] | None = None) -> dict:
    """YAML config with single inheritance via `_base_` and `key=value` CLI overrides."""
    path = Path(path)
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    if "_base_" in cfg:
        base = load_config(path.parent / cfg.pop("_base_"))
        base.update(cfg)
        cfg = base
    for ov in overrides or []:
        k, v = ov.split("=", 1)
        cfg[k] = yaml.safe_load(v)
    return cfg


def save_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(encoding="utf-8", data=json.dumps(obj, indent=2, default=float))


def device() -> torch.device:
    """CUDA if available, with the PyTorch allocator capped at a fraction of GPU memory.

    On Windows (WDDM) the NVIDIA driver silently spills allocations past physical VRAM
    into shared system RAM instead of raising out-of-memory, which made training ~3x
    slower once PyTorch's cache grew to ~6 GB on a 6 GB card. With a cap, the allocator
    frees cached blocks first. Override with OCULOGUARD_GPU_MEM_FRACTION (e.g. 1.0).
    """
    if not torch.cuda.is_available():
        return torch.device("cpu")
    frac = float(os.environ.get("OCULOGUARD_GPU_MEM_FRACTION", "0.85"))
    if frac < 1.0:
        torch.cuda.set_per_process_memory_fraction(frac)
    return torch.device("cuda")
