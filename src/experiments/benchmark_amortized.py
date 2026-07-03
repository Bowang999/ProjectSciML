"""Benchmark amortized pricing across many Black-Scholes parameter scenarios.

Finite difference solvers are excellent for a single low-dimensional European
option. Neural methods become interesting when a trained model is reused for
many parameter queries. This script compares accuracy and pricing throughput
after PINN/FNO checkpoints already exist.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from src.black_scholes import call_price
from src.finite_difference import solve_european_call_implicit
from src.fno.train import load_config as load_fno_config
from src.fno.train import load_fno_checkpoint, train_fno
from src.metrics import summarize_errors
from src.pinn.train import load_config as load_pinn_config
from src.pinn.train import load_pinn_checkpoint, train_pinn
from src.plotting import plot_metric_bars


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-scenarios", type=int, default=64)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--T", type=float, default=1.0, help="Time-to-maturity for all benchmark queries.")
    parser.add_argument("--fd-n-S", type=int, default=240)
    parser.add_argument("--fd-n-t", type=int, default=480)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs")
    parser.add_argument("--pinn-config", type=Path, default=PROJECT_ROOT / "configs" / "pinn_config.yaml")
    parser.add_argument("--fno-config", type=Path, default=PROJECT_ROOT / "configs" / "fno_config.yaml")
    parser.add_argument("--train-missing", action="store_true", help="Train quick checkpoints if PINN/FNO are missing.")
    parser.add_argument("--quick-pinn-epochs", type=int, default=100)
    parser.add_argument("--quick-fno-epochs", type=int, default=20)
    return parser.parse_args()


def _sample_scenarios(n_scenarios: int, ranges: dict[str, list[float]], T: float, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "S0": rng.uniform(ranges["S"][0], ranges["S"][1], n_scenarios),
            "K": rng.uniform(ranges["K"][0], ranges["K"][1], n_scenarios),
            "T": np.full(n_scenarios, T),
            "r": rng.uniform(ranges["r"][0], ranges["r"][1], n_scenarios),
            "sigma": rng.uniform(ranges["sigma"][0], ranges["sigma"][1], n_scenarios),
        }
    )


def _build_fno_feature_batch(
    scenarios: pd.DataFrame,
    S_grid: np.ndarray,
    tau_grid: np.ndarray,
    S_scale: float,
) -> np.ndarray:
    S_mesh, tau_mesh = np.meshgrid(S_grid, tau_grid, indexing="ij")
    tau_scale = float(max(tau_grid.max(), 1e-8))
    features = np.zeros((len(scenarios), 5, len(S_grid), len(tau_grid)), dtype=np.float32)
    features[:, 0] = S_mesh / S_scale
    features[:, 1] = tau_mesh / tau_scale
    features[:, 2] = scenarios["K"].to_numpy()[:, None, None] / S_scale
    features[:, 3] = scenarios["r"].to_numpy()[:, None, None]
    features[:, 4] = scenarios["sigma"].to_numpy()[:, None, None]
    return features


def _plot_prediction_scatter(
    scenarios: pd.DataFrame,
    methods: list[str],
    path: Path,
) -> None:
    true = scenarios["analytical"].to_numpy()
    low = float(true.min())
    high = float(true.max())
    fig, axes = plt.subplots(1, len(methods), figsize=(5 * len(methods), 4), sharex=True, sharey=True)
    axes_arr = np.atleast_1d(axes)
    for ax, method in zip(axes_arr, methods):
        pred = scenarios[method].to_numpy()
        ax.scatter(true, pred, s=18, alpha=0.7)
        ax.plot([low, high], [low, high], "k--", linewidth=1)
        ax.set_title(method)
        ax.set_xlabel("Analytical price")
        ax.grid(True, alpha=0.3)
    axes_arr[0].set_ylabel("Predicted price")
    fig.suptitle("Amortized benchmark predictions")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _append_metrics(
    rows: list[dict[str, float | str]],
    method: str,
    true: np.ndarray,
    pred: np.ndarray,
    seconds: float,
) -> None:
    n_prices = len(true)
    rows.append(
        {
            "method": method,
            "n_prices": n_prices,
            "runtime_seconds": seconds,
            "runtime_per_price_ms": 1000.0 * seconds / max(n_prices, 1),
            "prices_per_second": n_prices / max(seconds, 1e-12),
            **summarize_errors(true, pred),
        }
    )


def _synchronize_device(device: torch.device) -> None:
    """Synchronize accelerator kernels before timing, when needed."""

    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps" and hasattr(torch, "mps"):
        torch.mps.synchronize()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    pinn_cfg = load_pinn_config(args.pinn_config)
    fno_cfg = load_fno_config(args.fno_config)
    scenarios = _sample_scenarios(args.n_scenarios, pinn_cfg["ranges"], args.T, args.seed)

    true_start = time.perf_counter()
    scenarios["analytical"] = call_price(
        scenarios["S0"].to_numpy(),
        scenarios["K"].to_numpy(),
        scenarios["T"].to_numpy(),
        scenarios["r"].to_numpy(),
        scenarios["sigma"].to_numpy(),
    )
    analytical_seconds = time.perf_counter() - true_start

    true = scenarios["analytical"].to_numpy()
    rows: list[dict[str, float | str]] = []
    _append_metrics(rows, "analytical_vectorized", true, true, analytical_seconds)

    fd_prices: list[float] = []
    fd_start = time.perf_counter()
    for row in scenarios.itertuples(index=False):
        fd = solve_european_call_implicit(
            K=float(row.K),
            T=float(row.T),
            r=float(row.r),
            sigma=float(row.sigma),
            S_max=max(4.0 * float(row.K), 220.0),
            n_S=args.fd_n_S,
            n_t=args.fd_n_t,
        )
        fd_prices.append(fd.price_at(float(row.S0), float(row.T)))
    fd_seconds = time.perf_counter() - fd_start
    scenarios["finite_difference"] = fd_prices
    _append_metrics(rows, "finite_difference_loop", true, scenarios["finite_difference"].to_numpy(), fd_seconds)

    pinn_path = args.output_dir / "pinn_model.pt"
    if not pinn_path.exists() and args.train_missing:
        train_pinn(pinn_cfg, args.output_dir, epochs=args.quick_pinn_epochs)
    if pinn_path.exists():
        maturity = float(pinn_cfg["problem"]["maturity"])
        if args.T <= maturity:
            pinn_model = load_pinn_checkpoint(pinn_path)
            device = next(pinn_model.parameters()).device
            x = np.stack(
                [
                    scenarios["S0"].to_numpy(),
                    np.full(len(scenarios), maturity - args.T),
                    scenarios["K"].to_numpy(),
                    scenarios["r"].to_numpy(),
                    scenarios["sigma"].to_numpy(),
                ],
                axis=1,
            ).astype(np.float32)
            x_tensor = torch.from_numpy(x).to(device)
            with torch.no_grad():
                _ = pinn_model(x_tensor[: min(4, len(x_tensor))])
            _synchronize_device(device)
            pinn_start = time.perf_counter()
            with torch.no_grad():
                pinn_pred = pinn_model(x_tensor).detach().cpu().numpy().ravel()
            _synchronize_device(device)
            pinn_seconds = time.perf_counter() - pinn_start
            scenarios["PINN"] = pinn_pred
            _append_metrics(rows, "PINN_batched", true, pinn_pred, pinn_seconds)
        else:
            print(f"Skipping PINN: benchmark T={args.T} exceeds PINN maturity={maturity}.")
    else:
        print("Skipping PINN: checkpoint not found. Run run_pinn.py or pass --train-missing.")

    fno_path = args.output_dir / "fno_model.pt"
    if not fno_path.exists() and args.train_missing:
        train_fno(fno_cfg, args.output_dir, epochs=args.quick_fno_epochs)
    if fno_path.exists():
        fno_model, checkpoint = load_fno_checkpoint(fno_path)
        fno_cfg = checkpoint.get("config", fno_cfg)
        n_S = int(fno_cfg["data"]["n_S"])
        n_t = int(fno_cfg["data"]["n_t"])
        S_grid = np.linspace(fno_cfg["ranges"]["S"][0], fno_cfg["ranges"]["S"][1], n_S)
        tau_grid = np.linspace(fno_cfg["ranges"]["T"][0], fno_cfg["ranges"]["T"][1], n_t)
        if tau_grid.min() <= args.T <= tau_grid.max():
            features = _build_fno_feature_batch(scenarios, S_grid, tau_grid, fno_cfg["ranges"]["S"][1])
            tau_idx = int(np.argmin(np.abs(tau_grid - args.T)))
            device = next(fno_model.parameters()).device
            x_tensor = torch.from_numpy(features).to(device)
            with torch.no_grad():
                _ = fno_model(x_tensor[: min(2, len(x_tensor))])
            _synchronize_device(device)
            fno_start = time.perf_counter()
            with torch.no_grad():
                surfaces = (
                    fno_model(x_tensor).detach().cpu().numpy()[:, 0]
                    * float(checkpoint.get("price_scale", fno_cfg["ranges"]["S"][1]))
                )
            _synchronize_device(device)
            fno_pred = np.array(
                [
                    np.interp(float(scenarios.iloc[idx]["S0"]), S_grid, surfaces[idx, :, tau_idx])
                    for idx in range(len(scenarios))
                ]
            )
            fno_seconds = time.perf_counter() - fno_start
            scenarios["FNO"] = fno_pred
            _append_metrics(rows, "FNO_batched_surfaces", true, fno_pred, fno_seconds)
        else:
            print(f"Skipping FNO: benchmark T={args.T} is outside FNO tau grid.")
    else:
        print("Skipping FNO: checkpoint not found. Run run_fno.py or pass --train-missing.")

    metrics = pd.DataFrame(rows)
    scenario_path = args.output_dir / "amortized_benchmark_predictions.csv"
    metrics_path = args.output_dir / "amortized_benchmark_metrics.csv"
    scenarios.to_csv(scenario_path, index=False)
    metrics.to_csv(metrics_path, index=False)

    neural_and_fd = [col for col in ["finite_difference", "PINN", "FNO"] if col in scenarios.columns]
    _plot_prediction_scatter(scenarios, neural_and_fd, args.output_dir / "amortized_prediction_scatter.png")
    plot_metric_bars(
        metrics["method"].tolist(),
        metrics["runtime_per_price_ms"].tolist(),
        args.output_dir / "amortized_runtime_per_price.png",
        title="Amortized pricing runtime",
        ylabel="Milliseconds per price",
        log_scale=True,
    )
    plot_metric_bars(
        metrics["method"].tolist(),
        metrics["relative_L2"].tolist(),
        args.output_dir / "amortized_relative_l2.png",
        title="Amortized benchmark relative L2 error",
        ylabel="Relative L2 error",
        log_scale=True,
    )

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(metrics.to_string(index=False))
    print(f"Saved amortized benchmark metrics to {metrics_path}")
    print(f"Saved scenario predictions to {scenario_path}")


if __name__ == "__main__":
    main()
