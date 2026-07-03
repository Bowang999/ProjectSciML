"""Train the Fourier Neural Operator and save diagnostic plots."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.fno.train import load_config, predict_surface, train_fno
from src.metrics import summarize_errors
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
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "fno_config.yaml")
    parser.add_argument("--epochs", type=int, default=None, help="Override config epochs for quick tests.")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    model, history, dataset, checkpoint_path = train_fno(config, args.output_dir, args.epochs)

    sample_idx = int(config["data"]["n_train"])
    features = dataset["features"][sample_idx]
    true = dataset["prices"][sample_idx, 0]
    pred = predict_surface(model, features, dataset["price_scale"])
    errors = summarize_errors(true, pred)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{"method": "FNO", **errors}]).to_csv(args.output_dir / "fno_metrics.csv", index=False)
    plot_loss_curve(history, args.output_dir / "fno_loss_curve.png", title="FNO training loss")
    plot_surface(dataset["S_grid"], dataset["tau_grid"], true, args.output_dir / "fno_true_surface.png")
    plot_surface(dataset["S_grid"], dataset["tau_grid"], pred, args.output_dir / "fno_pred_surface.png")
    plot_surface_3d(dataset["S_grid"], dataset["tau_grid"], true, args.output_dir / "fno_true_surface_3d.png")
    plot_surface_3d(dataset["S_grid"], dataset["tau_grid"], pred, args.output_dir / "fno_pred_surface_3d.png")
    plot_surface_comparison_3d(
        dataset["S_grid"],
        dataset["tau_grid"],
        true,
        pred,
        args.output_dir / "fno_surface_comparison_3d.png",
        title="FNO vs analytical surface",
    )
    plot_price_slices(
        dataset["S_grid"],
        dataset["tau_grid"],
        {"Analytical": true, "FNO": pred},
        args.output_dir / "fno_price_slices.png",
        tau_values=(0.25, 0.5, 1.0),
        title="FNO price slices",
    )
    plot_error_slices(
        dataset["S_grid"],
        dataset["tau_grid"],
        {"FNO error": pred - true},
        args.output_dir / "fno_error_slices.png",
        tau_values=(0.25, 0.5, 1.0),
        title="FNO error slices",
    )
    plot_error_heatmap(dataset["S_grid"], dataset["tau_grid"], pred - true, args.output_dir / "fno_error_heatmap.png")
    plot_predicted_vs_true(true, pred, args.output_dir / "fno_predicted_vs_true.png")

    print(f"Saved FNO checkpoint to {checkpoint_path}")
    print(f"FNO relative L2 error on held-out surface: {errors['relative_L2']:.4f}")


if __name__ == "__main__":
    main()
