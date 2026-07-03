"""Training and evaluation utilities for the Fourier Neural Operator."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader, TensorDataset
from tqdm import trange

from src.data_generation import generate_surface_dataset
from src.device import get_device, seed_everything
from src.fno.model import FNO2d


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML config file."""

    with Path(path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _fno_device() -> torch.device:
    """Choose a device, falling back to CPU if FFT kernels are unavailable."""

    device = get_device()
    if device.type == "mps":
        try:
            x = torch.randn(1, 2, 8, 8, device=device)
            _ = torch.fft.rfft2(x)
        except RuntimeError:
            return torch.device("cpu")
    return device


def build_model(config: dict[str, Any]) -> FNO2d:
    """Construct an FNO model from config."""

    model_cfg = config["model"]
    return FNO2d(
        input_channels=int(model_cfg.get("input_channels", 5)),
        output_channels=int(model_cfg.get("output_channels", 1)),
        modes1=int(model_cfg.get("modes1", model_cfg.get("modes", 12))),
        modes2=int(model_cfg.get("modes2", model_cfg.get("modes", 12))),
        width=int(model_cfg.get("width", 32)),
        depth=int(model_cfg.get("depth", 4)),
    )


def _make_loaders(config: dict[str, Any]) -> tuple[DataLoader, DataLoader, dict[str, Any], float]:
    data_cfg = config["data"]
    dataset = generate_surface_dataset(
        n_surfaces=int(data_cfg["n_train"]) + int(data_cfg["n_test"]),
        n_S=int(data_cfg["n_S"]),
        n_t=int(data_cfg["n_t"]),
        ranges=config["ranges"],
        seed=int(config.get("seed", 42)),
    )
    price_scale = float(config.get("price_scale", config["ranges"]["S"][1]))
    features = torch.from_numpy(dataset["features"]).float()
    prices = torch.from_numpy(dataset["prices"]).float() / price_scale

    n_train = int(data_cfg["n_train"])
    batch_size = int(config["training"].get("batch_size", 8))
    train_ds = TensorDataset(features[:n_train], prices[:n_train])
    test_ds = TensorDataset(features[n_train:], prices[n_train:])
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)
    return train_loader, test_loader, dataset, price_scale


def train_fno(
    config: dict[str, Any],
    output_dir: str | Path | None = None,
    epochs: int | None = None,
) -> tuple[FNO2d, dict[str, list[float]], dict[str, Any], Path]:
    """Train a lightweight FNO on synthetic Black-Scholes surfaces."""

    seed_everything(int(config.get("seed", 42)))
    device = _fno_device()
    model = build_model(config).to(device)
    train_loader, test_loader, dataset, price_scale = _make_loaders(config)
    output_dir = Path(output_dir or config.get("output_dir", "outputs"))
    output_dir.mkdir(parents=True, exist_ok=True)

    optimizer = torch.optim.Adam(model.parameters(), lr=float(config["training"].get("learning_rate", 1e-3)))
    criterion = torch.nn.MSELoss()
    n_epochs = int(epochs or config["training"].get("epochs", 80))
    history: dict[str, list[float]] = {"train": [], "test": []}

    progress = trange(n_epochs, desc="FNO", leave=False)
    for epoch in progress:
        model.train()
        train_losses: list[float] = []
        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            train_losses.append(float(loss.detach().cpu()))

        model.eval()
        test_losses: list[float] = []
        with torch.no_grad():
            for x, y in test_loader:
                x = x.to(device)
                y = y.to(device)
                test_losses.append(float(criterion(model(x), y).detach().cpu()))

        history["train"].append(float(np.mean(train_losses)))
        history["test"].append(float(np.mean(test_losses)))
        if epoch % int(config["training"].get("log_every", 10)) == 0:
            progress.set_postfix(train=f"{history['train'][-1]:.3e}", test=f"{history['test'][-1]:.3e}")

    pd.DataFrame(history).to_csv(output_dir / "fno_loss_history.csv", index_label="epoch")
    model_kwargs = {
        "input_channels": model.input_channels,
        "output_channels": model.output_channels,
        "modes1": model.modes1,
        "modes2": model.modes2,
        "width": model.width,
        "depth": model.depth,
    }
    checkpoint_path = output_dir / "fno_model.pt"
    torch.save(
        {
            "model_state": model.state_dict(),
            "model_kwargs": model_kwargs,
            "config": config,
            "price_scale": price_scale,
        },
        checkpoint_path,
    )
    dataset["price_scale"] = price_scale
    return model, history, dataset, checkpoint_path


def load_fno_checkpoint(
    path: str | Path,
    map_location: torch.device | str | None = None,
) -> tuple[FNO2d, dict[str, Any]]:
    """Load a saved FNO model and checkpoint metadata."""

    map_location = map_location or _fno_device()
    checkpoint = torch.load(Path(path), map_location=map_location)
    model = FNO2d(**checkpoint["model_kwargs"])
    model.load_state_dict(checkpoint["model_state"])
    model.to(map_location)
    model.eval()
    return model, checkpoint


@torch.no_grad()
def predict_surface(
    model: FNO2d,
    features: np.ndarray,
    price_scale: float,
    device: torch.device | None = None,
) -> np.ndarray:
    """Predict a raw-price surface from a single feature tensor."""

    device = device or next(model.parameters()).device
    x = torch.from_numpy(features[None]).float().to(device)
    pred = model(x).detach().cpu().numpy()[0, 0] * price_scale
    return pred
