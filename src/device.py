"""Device and reproducibility helpers.

The project prefers CUDA, then Apple Silicon MPS, then CPU. Keeping this in one
module makes the behavior consistent across experiments and tests.
"""

from __future__ import annotations

import os
import random

import numpy as np
import torch


def get_device() -> torch.device:
    """Return the best available PyTorch device in CUDA, MPS, CPU order."""

    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def device_name(device: torch.device | None = None) -> str:
    """Return a readable device name for logs and README examples."""

    device = device or get_device()
    if device.type == "cuda":
        return torch.cuda.get_device_name(device)
    if device.type == "mps":
        return "Apple Metal Performance Shaders (MPS)"
    return "CPU"


def seed_everything(seed: int = 42) -> None:
    """Seed Python, NumPy, and PyTorch for reproducible lightweight runs."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # A stable hash seed helps make dataloader and set ordering deterministic.
    os.environ["PYTHONHASHSEED"] = str(seed)
