"""Compare analytical, finite difference, PINN, and FNO prices."""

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
from src.fno.train import load_fno_checkpoint, predict_surface, train_fno
from src.metrics import summarize_errors
from src.pinn.train import evaluate_pinn_surface, load_config as load_pinn_config
from src.pinn.train import load_pinn_checkpoint, train_pinn
from src.plotting import plot_metric_bars


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--S-min", type=float, default=20.0)
    parser.add_argument("--S-max", type=float, default=200.0)
    parser.add_argument("--n-points", type=int, default=128)
    parser.add_argument("--K", type=float, default=100.0)
    parser.add_argument("--T", type=float, default=1.0)
    parser.add_argument("--r", type=float, default=0.05)
    parser.add_argument("--sigma", type=float, default=0.2)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs")
    parser.add_argument("--pinn-config", type=Path, default=PROJECT_ROOT / "configs" / "pinn_config.yaml")
    parser.add_argument("--fno-config", type=Path, default=PROJECT_ROOT / "configs" / "fno_config.yaml")
    parser.add_argument("--train-missing", action="store_true", help="Train quick checkpoints if PINN/FNO are missing.")
    parser.add_argument("--quick-pinn-epochs", type=int, default=100)
    parser.add_argument("--quick-fno-epochs", type=int, default=20)
    return parser.parse_args()


def _build_fno_features(
    S_grid: np.ndarray,
    tau_grid: np.ndarray,
    K: float,
    r: float,
    sigma: float,
    S_scale: float,
) -> np.ndarray:
    S_mesh, tau_mesh = np.meshgrid(S_grid, tau_grid, indexing="ij")
    tau_scale = float(max(tau_grid.max(), 1e-8))
    features = np.zeros((5, len(S_grid), len(tau_grid)), dtype=np.float32)
    features[0] = S_mesh / S_scale
    features[1] = tau_mesh / tau_scale
    features[2] = K / S_scale
    features[3] = r
    features[4] = sigma
    return features


def _plot_curves(S_grid: np.ndarray, true: np.ndarray, predictions: dict[str, np.ndarray], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(S_grid, true, label="Analytical", color="black", linewidth=2)
    for name, pred in predictions.items():
        ax.plot(S_grid, pred, label=name, alpha=0.85)
    ax.set_xlabel("S")
    ax.set_ylabel("Call price")
    ax.set_title("Method comparison at fixed maturity")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _plot_error_curves(S_grid: np.ndarray, true: np.ndarray, predictions: dict[str, np.ndarray], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.axhline(0.0, color="black", linewidth=1, alpha=0.8)
    for name, pred in predictions.items():
        ax.plot(S_grid, pred - true, label=name, alpha=0.9)
    ax.set_xlabel("S")
    ax.set_ylabel("Pricing error")
    ax.set_title("Error curves at fixed maturity")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    S_grid = np.linspace(args.S_min, args.S_max, args.n_points)
    true = call_price(S_grid, args.K, args.T, args.r, args.sigma)
    rows: list[dict[str, float | str]] = []
    predictions: dict[str, np.ndarray] = {}

    start = time.perf_counter()
    rows.append({"method": "analytical", "runtime_seconds": time.perf_counter() - start, **summarize_errors(true, true)})

    start = time.perf_counter()
    fd = solve_european_call_implicit(
        K=args.K,
        T=args.T,
        r=args.r,
        sigma=args.sigma,
        S_max=max(4.0 * args.K, args.S_max * 1.5),
        n_S=240,
        n_t=480,
    )
    fd_pred = np.interp(S_grid, fd.S_grid, fd.values[-1])
    rows.append({"method": "finite_difference", "runtime_seconds": time.perf_counter() - start, **summarize_errors(true, fd_pred)})
    predictions["Finite difference"] = fd_pred

    pinn_path = args.output_dir / "pinn_model.pt"
    if not pinn_path.exists() and args.train_missing:
        train_pinn(load_pinn_config(args.pinn_config), args.output_dir, epochs=args.quick_pinn_epochs)
    if pinn_path.exists():
        start = time.perf_counter()
        model = load_pinn_checkpoint(pinn_path)
        pinn_cfg = load_pinn_config(args.pinn_config)
        maturity = float(pinn_cfg["problem"]["maturity"])
        t_grid = np.array([max(maturity - args.T, 0.0)])
        pinn_pred, _ = evaluate_pinn_surface(model, S_grid, t_grid, args.K, args.r, args.sigma, maturity)
        pinn_pred = pinn_pred[:, 0]
        rows.append({"method": "PINN", "runtime_seconds": time.perf_counter() - start, **summarize_errors(true, pinn_pred)})
        predictions["PINN"] = pinn_pred
    else:
        print("Skipping PINN: checkpoint not found. Run run_pinn.py or pass --train-missing.")

    fno_path = args.output_dir / "fno_model.pt"
    if not fno_path.exists() and args.train_missing:
        train_fno(load_fno_config(args.fno_config), args.output_dir, epochs=args.quick_fno_epochs)
    if fno_path.exists():
        start = time.perf_counter()
        fno_model, checkpoint = load_fno_checkpoint(fno_path)
        fno_cfg = checkpoint.get("config", load_fno_config(args.fno_config))
        n_S = int(fno_cfg["data"]["n_S"])
        n_t = int(fno_cfg["data"]["n_t"])
        fno_S = np.linspace(fno_cfg["ranges"]["S"][0], fno_cfg["ranges"]["S"][1], n_S)
        fno_tau = np.linspace(fno_cfg["ranges"]["T"][0], fno_cfg["ranges"]["T"][1], n_t)
        features = _build_fno_features(fno_S, fno_tau, args.K, args.r, args.sigma, fno_cfg["ranges"]["S"][1])
        fno_surface = predict_surface(fno_model, features, float(checkpoint.get("price_scale", fno_cfg["ranges"]["S"][1])))
        tau_idx = int(np.argmin(np.abs(fno_tau - args.T)))
        fno_pred = np.interp(S_grid, fno_S, fno_surface[:, tau_idx])
        rows.append({"method": "FNO", "runtime_seconds": time.perf_counter() - start, **summarize_errors(true, fno_pred)})
        predictions["FNO"] = fno_pred
    else:
        print("Skipping FNO: checkpoint not found. Run run_fno.py or pass --train-missing.")

    metrics = pd.DataFrame(rows)
    metrics_path = args.output_dir / "comparison_metrics.csv"
    metrics.to_csv(metrics_path, index=False)
    _plot_curves(S_grid, true, predictions, args.output_dir / "comparison_curves.png")
    _plot_error_curves(S_grid, true, predictions, args.output_dir / "comparison_error_curves.png")
    plot_metric_bars(
        metrics["method"].tolist(),
        metrics["runtime_seconds"].tolist(),
        args.output_dir / "comparison_runtime_bars.png",
        title="Runtime by method",
        ylabel="Seconds",
        log_scale=True,
    )
    plot_metric_bars(
        metrics["method"].tolist(),
        metrics["relative_L2"].tolist(),
        args.output_dir / "comparison_relative_l2_bars.png",
        title="Relative L2 error by method",
        ylabel="Relative L2 error",
        log_scale=True,
    )
    torch.cuda.empty_cache() if torch.cuda.is_available() else None

    print(metrics.to_string(index=False))
    print(f"Saved comparison metrics to {metrics_path}")


if __name__ == "__main__":
    main()
