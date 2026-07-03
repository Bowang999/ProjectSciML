"""Training and evaluation utilities for the Black-Scholes PINN."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml
from tqdm import trange

from src.black_scholes import call_price
from src.device import get_device, seed_everything
from src.pinn.losses import total_pinn_loss
from src.pinn.model import PINN


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML config file."""

    with Path(path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_model(config: dict[str, Any]) -> PINN:
    """Construct a PINN from a configuration dictionary."""

    ranges = config["ranges"]
    maturity = float(config["problem"]["maturity"])
    model_cfg = config["model"]
    input_low = [ranges["S"][0], 0.0, ranges["K"][0], ranges["r"][0], ranges["sigma"][0]]
    input_high = [ranges["S"][1], maturity, ranges["K"][1], ranges["r"][1], ranges["sigma"][1]]
    return PINN(
        hidden_dim=int(model_cfg.get("hidden_dim", 64)),
        num_layers=int(model_cfg.get("num_layers", 4)),
        activation=str(model_cfg.get("activation", "tanh")),
        input_low=input_low,
        input_high=input_high,
        output_scale=float(model_cfg.get("output_scale", ranges["S"][1])),
    )


def _uniform(
    n: int,
    low: float,
    high: float,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    return low + (high - low) * torch.rand(n, 1, device=device, dtype=dtype)


def sample_batches(config: dict[str, Any], device: torch.device) -> dict[str, torch.Tensor]:
    """Sample fresh collocation, terminal, boundary, and data batches."""

    ranges = config["ranges"]
    maturity = float(config["problem"]["maturity"])
    train_cfg = config["training"]

    def sample_x(n: int, terminal: bool = False) -> torch.Tensor:
        S = _uniform(n, *ranges["S"], device=device)
        t = torch.full((n, 1), maturity, device=device) if terminal else _uniform(n, 0.0, maturity, device=device)
        K = _uniform(n, *ranges["K"], device=device)
        r = _uniform(n, *ranges["r"], device=device)
        sigma = _uniform(n, *ranges["sigma"], device=device)
        return torch.cat([S, t, K, r, sigma], dim=1)

    return {
        "collocation": sample_x(int(train_cfg["batch_collocation"])),
        "terminal": sample_x(int(train_cfg["batch_terminal"]), terminal=True),
        "boundary": sample_x(int(train_cfg["batch_boundary"])),
        "data": sample_x(int(train_cfg["batch_supervised"])),
    }


def train_pinn(
    config: dict[str, Any],
    output_dir: str | Path | None = None,
    epochs: int | None = None,
) -> tuple[PINN, dict[str, list[float]], Path]:
    """Train a small PINN and save a checkpoint plus loss history."""

    seed_everything(int(config.get("seed", 42)))
    device = get_device()
    model = build_model(config).to(device)
    train_cfg = config["training"]
    maturity = float(config["problem"]["maturity"])
    S_max = float(config["ranges"]["S"][1])
    weights = {key: float(value) for key, value in config["loss_weights"].items()}
    output_dir = Path(output_dir or config.get("output_dir", "outputs"))
    output_dir.mkdir(parents=True, exist_ok=True)

    optimizer = torch.optim.Adam(model.parameters(), lr=float(train_cfg.get("learning_rate", 1e-3)))
    n_epochs = int(epochs or train_cfg.get("epochs", 300))
    history: dict[str, list[float]] = {"total": [], "pde": [], "terminal": [], "boundary": [], "data": []}

    progress = trange(n_epochs, desc="PINN", leave=False)
    for epoch in progress:
        optimizer.zero_grad(set_to_none=True)
        batches = sample_batches(config, device)
        loss, components = total_pinn_loss(model, batches, maturity, S_max, weights)
        loss.backward()
        optimizer.step()

        history["total"].append(float(loss.detach().cpu()))
        for name, value in components.items():
            history[name].append(float(value.detach().cpu()))
        if epoch % int(train_cfg.get("log_every", 25)) == 0:
            progress.set_postfix(loss=f"{history['total'][-1]:.3e}")

    history_path = output_dir / "pinn_loss_history.csv"
    pd.DataFrame(history).to_csv(history_path, index_label="epoch")

    model_kwargs = {
        "hidden_dim": int(config["model"].get("hidden_dim", 64)),
        "num_layers": int(config["model"].get("num_layers", 4)),
        "activation": str(config["model"].get("activation", "tanh")),
        "input_low": model.input_low.detach().cpu().tolist(),
        "input_high": model.input_high.detach().cpu().tolist(),
        "output_scale": float(model.output_scale),
    }
    checkpoint_path = output_dir / "pinn_model.pt"
    torch.save(
        {
            "model_state": model.state_dict(),
            "model_kwargs": model_kwargs,
            "config": config,
        },
        checkpoint_path,
    )
    return model, history, checkpoint_path


def load_pinn_checkpoint(path: str | Path, map_location: torch.device | str | None = None) -> PINN:
    """Load a saved PINN checkpoint."""

    map_location = map_location or get_device()
    checkpoint = torch.load(Path(path), map_location=map_location)
    model = PINN(**checkpoint["model_kwargs"])
    model.load_state_dict(checkpoint["model_state"])
    model.to(map_location)
    model.eval()
    return model


@torch.no_grad()
def evaluate_pinn_surface(
    model: PINN,
    S_grid: np.ndarray,
    t_grid: np.ndarray,
    K: float,
    r: float,
    sigma: float,
    maturity: float,
    device: torch.device | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate a PINN and analytical reference over an S-by-t grid."""

    device = device or next(model.parameters()).device
    S_mesh, t_mesh = np.meshgrid(S_grid, t_grid, indexing="ij")
    x = np.stack(
        [
            S_mesh.ravel(),
            t_mesh.ravel(),
            np.full(S_mesh.size, K),
            np.full(S_mesh.size, r),
            np.full(S_mesh.size, sigma),
        ],
        axis=1,
    ).astype(np.float32)
    x_tensor = torch.from_numpy(x).to(device)
    pred = model(x_tensor).detach().cpu().numpy().reshape(S_mesh.shape)
    true = call_price(S_mesh, K, np.maximum(maturity - t_mesh, 0.0), r, sigma)
    return pred, true
