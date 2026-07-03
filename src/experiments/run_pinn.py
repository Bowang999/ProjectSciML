"""Train the Black-Scholes PINN and save diagnostic plots."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.metrics import summarize_errors
from src.pinn.train import evaluate_pinn_surface, load_config, train_pinn
from src.plotting import (
    plot_error_heatmap,
    plot_error_slices,
    plot_loss_curve,
    plot_predicted_vs_true,
    plot_price_slices,
    plot_surface,
    plot_surface_3d,
    plot_surface_comparison_3d,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "pinn_config.yaml")
    parser.add_argument("--epochs", type=int, default=None, help="Override config epochs for quick tests.")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    model, history, checkpoint_path = train_pinn(config, args.output_dir, args.epochs)

    maturity = float(config["problem"]["maturity"])
    S_grid = np.linspace(config["ranges"]["S"][0], config["ranges"]["S"][1], 64)
    tau_grid = np.linspace(0.0, maturity, 64)
    t_grid = maturity - tau_grid
    K = 100.0
    r = 0.05
    sigma = 0.2
    pred, true = evaluate_pinn_surface(model, S_grid, t_grid, K, r, sigma, maturity)
    errors = summarize_errors(true, pred)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{"method": "PINN", **errors}]).to_csv(args.output_dir / "pinn_metrics.csv", index=False)
    plot_loss_curve(history, args.output_dir / "pinn_loss_curve.png", title="PINN training loss")
    plot_surface(S_grid, tau_grid, true, args.output_dir / "pinn_true_surface.png", title="Analytical call surface")
    plot_surface(S_grid, tau_grid, pred, args.output_dir / "pinn_pred_surface.png", title="PINN predicted surface")
    plot_surface_3d(S_grid, tau_grid, true, args.output_dir / "pinn_true_surface_3d.png", title="Analytical call surface")
    plot_surface_3d(S_grid, tau_grid, pred, args.output_dir / "pinn_pred_surface_3d.png", title="PINN predicted surface")
    plot_surface_comparison_3d(
        S_grid,
        tau_grid,
        true,
        pred,
        args.output_dir / "pinn_surface_comparison_3d.png",
        title="PINN vs analytical surface",
    )
    plot_price_slices(
        S_grid,
        tau_grid,
        {"Analytical": true, "PINN": pred},
        args.output_dir / "pinn_price_slices.png",
        tau_values=(0.25, 0.5, 1.0),
        title="PINN price slices",
    )
    plot_error_slices(
        S_grid,
        tau_grid,
        {"PINN error": pred - true},
        args.output_dir / "pinn_error_slices.png",
        tau_values=(0.25, 0.5, 1.0),
        title="PINN error slices",
    )
    plot_error_heatmap(S_grid, tau_grid, pred - true, args.output_dir / "pinn_error_heatmap.png")
    plot_predicted_vs_true(true, pred, args.output_dir / "pinn_predicted_vs_true.png")

    print(f"Saved PINN checkpoint to {checkpoint_path}")
    print(f"PINN relative L2 error on diagnostic grid: {errors['relative_L2']:.4f}")


if __name__ == "__main__":
    main()
