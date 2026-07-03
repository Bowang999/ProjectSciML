"""Synthetic data generation from the analytical Black-Scholes formula."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.black_scholes import call_delta, call_gamma, call_price, call_vega, put_price


DEFAULT_RANGES: dict[str, tuple[float, float]] = {
    "S": (20.0, 200.0),
    "K": (80.0, 120.0),
    "T": (0.05, 2.0),
    "r": (0.0, 0.08),
    "sigma": (0.05, 0.6),
}


def _rng(seed: int | None = 42) -> np.random.Generator:
    return np.random.default_rng(seed)


def generate_scattered_data(
    n_samples: int = 10_000,
    ranges: dict[str, tuple[float, float]] | None = None,
    seed: int | None = 42,
    option_type: str = "call",
) -> pd.DataFrame:
    """Generate scattered option observations over S, K, T, r, and sigma."""

    ranges = ranges or DEFAULT_RANGES
    rng = _rng(seed)
    data = {
        name: rng.uniform(low, high, size=n_samples)
        for name, (low, high) in ranges.items()
    }
    df = pd.DataFrame(data)

    if option_type == "call":
        df["price"] = call_price(df.S.values, df.K.values, df.T.values, df.r.values, df.sigma.values)
        df["delta"] = call_delta(df.S.values, df.K.values, df.T.values, df.r.values, df.sigma.values)
        df["gamma"] = call_gamma(df.S.values, df.K.values, df.T.values, df.r.values, df.sigma.values)
        df["vega"] = call_vega(df.S.values, df.K.values, df.T.values, df.r.values, df.sigma.values)
    elif option_type == "put":
        df["price"] = put_price(df.S.values, df.K.values, df.T.values, df.r.values, df.sigma.values)
    else:
        raise ValueError("option_type must be 'call' or 'put'")

    return df


def save_scattered_data(df: pd.DataFrame, path: str | Path) -> Path:
    """Save scattered data to CSV or NPZ depending on the file suffix."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".csv":
        df.to_csv(path, index=False)
    elif path.suffix == ".npz":
        np.savez_compressed(path, **{col: df[col].values for col in df.columns})
    else:
        raise ValueError("Supported scattered data formats are .csv and .npz")
    return path


def generate_surface_dataset(
    n_surfaces: int = 64,
    n_S: int = 64,
    n_t: int = 64,
    ranges: dict[str, tuple[float, float]] | None = None,
    seed: int | None = 42,
) -> dict[str, Any]:
    """Generate parameterized Black-Scholes pricing surfaces for FNO training.

    The output feature tensor has shape ``(n_surfaces, 5, n_S, n_t)`` with
    channels for normalized S-grid, normalized time-to-maturity, normalized K,
    r, and sigma. Prices are returned as ``(n_surfaces, 1, n_S, n_t)``.
    """

    ranges = ranges or DEFAULT_RANGES
    rng = _rng(seed)

    S_min, S_max = ranges["S"]
    tau_min, tau_max = ranges["T"]
    S_grid = np.linspace(S_min, S_max, n_S, dtype=np.float32)
    tau_grid = np.linspace(tau_min, tau_max, n_t, dtype=np.float32)
    S_mesh, tau_mesh = np.meshgrid(S_grid, tau_grid, indexing="ij")

    features = np.zeros((n_surfaces, 5, n_S, n_t), dtype=np.float32)
    prices = np.zeros((n_surfaces, 1, n_S, n_t), dtype=np.float32)
    params: list[dict[str, float]] = []

    for idx in range(n_surfaces):
        K = float(rng.uniform(*ranges["K"]))
        r = float(rng.uniform(*ranges["r"]))
        sigma = float(rng.uniform(*ranges["sigma"]))
        params.append({"K": K, "r": r, "sigma": sigma})

        features[idx, 0] = S_mesh / S_max
        features[idx, 1] = tau_mesh / tau_max
        features[idx, 2] = K / S_max
        features[idx, 3] = r
        features[idx, 4] = sigma
        prices[idx, 0] = call_price(S_mesh, K, tau_mesh, r, sigma).astype(np.float32)

    return {
        "features": features,
        "prices": prices,
        "params": pd.DataFrame(params),
        "S_grid": S_grid,
        "tau_grid": tau_grid,
        "ranges": ranges,
    }


def save_surface_dataset(dataset: dict[str, Any], path: str | Path) -> Path:
    """Save a grid-based surface dataset to a compressed NPZ file."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        features=dataset["features"],
        prices=dataset["prices"],
        S_grid=dataset["S_grid"],
        tau_grid=dataset["tau_grid"],
        params=dataset["params"].to_records(index=False),
    )
    return path
