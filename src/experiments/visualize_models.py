"""Generate richer diagnostics from existing PINN and FNO checkpoints."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from src.data_generation import generate_surface_dataset
from src.fno.train import load_config as load_fno_config
from src.fno.train import load_fno_checkpoint, predict_surface
from src.pinn.train import evaluate_pinn_surface, load_config as load_pinn_config
from src.pinn.train import load_pinn_checkpoint
from src.plotting import (
    plot_error_heatmap,
    plot_error_slices,
    plot_price_slices,
    plot_surface,
    plot_surface_3d,
    plot_surface_comparison_3d,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs")
    parser.add_argument("--pinn-config", type=Path, default=PROJECT_ROOT / "configs" / "pinn_config.yaml")
    parser.add_argument("--fno-config", type=Path, default=PROJECT_ROOT / "configs" / "fno_config.yaml")
    parser.add_argument("--K", type=float, default=100.0)
    parser.add_argument("--r", type=float, default=0.05)
    parser.add_argument("--sigma", type=float, default=0.2)
    return parser.parse_args()


def _visualize_pinn(args: argparse.Namespace) -> None:
    pinn_path = args.output_dir / "pinn_model.pt"
    if not pinn_path.exists():
        print("Skipping PINN visualizations: outputs/pinn_model.pt not found.")
        return

    config = load_pinn_config(args.pinn_config)
    maturity = float(config["problem"]["maturity"])
    S_grid = np.linspace(config["ranges"]["S"][0], config["ranges"]["S"][1], 64)
    tau_grid = np.linspace(0.0, maturity, 64)
    t_grid = maturity - tau_grid
    model = load_pinn_checkpoint(pinn_path)
    pred, true = evaluate_pinn_surface(model, S_grid, t_grid, args.K, args.r, args.sigma, maturity)

    plot_surface(S_grid, tau_grid, pred, args.output_dir / "pinn_pred_surface.png", title="PINN predicted surface")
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
    print("Saved PINN visualizations.")


def _visualize_fno(args: argparse.Namespace) -> None:
    fno_path = args.output_dir / "fno_model.pt"
    if not fno_path.exists():
        print("Skipping FNO visualizations: outputs/fno_model.pt not found.")
        return

    model, checkpoint = load_fno_checkpoint(fno_path)
    config = checkpoint.get("config", load_fno_config(args.fno_config))
    dataset = generate_surface_dataset(
        n_surfaces=int(config["data"]["n_train"]) + int(config["data"]["n_test"]),
        n_S=int(config["data"]["n_S"]),
        n_t=int(config["data"]["n_t"]),
        ranges=config["ranges"],
        seed=int(config.get("seed", 42)),
    )
    sample_idx = int(config["data"]["n_train"])
    true = dataset["prices"][sample_idx, 0]
    pred = predict_surface(model, dataset["features"][sample_idx], float(checkpoint.get("price_scale", config["ranges"]["S"][1])))

    plot_surface(dataset["S_grid"], dataset["tau_grid"], pred, args.output_dir / "fno_pred_surface.png")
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
    print("Saved FNO visualizations.")


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    _visualize_pinn(args)
    _visualize_fno(args)
    print(f"Saved visualizations to {args.output_dir}")


if __name__ == "__main__":
    main()
