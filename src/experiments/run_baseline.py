"""Run analytical and finite difference Black-Scholes baselines."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from src.black_scholes import call_price
from src.finite_difference import solve_european_call_implicit
from src.metrics import summarize_errors, timer
from src.plotting import plot_error_heatmap, plot_surface


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--S0", type=float, default=100.0)
    parser.add_argument("--K", type=float, default=100.0)
    parser.add_argument("--T", type=float, default=1.0)
    parser.add_argument("--r", type=float, default=0.05)
    parser.add_argument("--sigma", type=float, default=0.2)
    parser.add_argument("--S-max", type=float, default=400.0)
    parser.add_argument("--n-S", type=int, default=200)
    parser.add_argument("--n-t", type=int, default=400)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    with timer() as fd_time:
        fd = solve_european_call_implicit(
            K=args.K,
            T=args.T,
            r=args.r,
            sigma=args.sigma,
            S_max=args.S_max,
            n_S=args.n_S,
            n_t=args.n_t,
        )

    S_mesh, tau_mesh = np.meshgrid(fd.S_grid, fd.tau_grid, indexing="ij")
    analytical_surface = call_price(S_mesh, args.K, tau_mesh, args.r, args.sigma)
    fd_surface = fd.values.T
    errors = summarize_errors(analytical_surface, fd_surface)

    analytical_price = float(call_price(args.S0, args.K, args.T, args.r, args.sigma))
    fd_price = fd.price_at(args.S0, args.T)
    rows = [
        {
            "method": "finite_difference",
            "S0": args.S0,
            "analytical_price": analytical_price,
            "estimated_price": fd_price,
            "runtime_seconds": fd_time["seconds"],
            **errors,
        }
    ]
    metrics_path = args.output_dir / "baseline_metrics.csv"
    with metrics_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    plot_surface(fd.S_grid, fd.tau_grid, analytical_surface, args.output_dir / "analytical_surface.png")
    plot_surface(fd.S_grid, fd.tau_grid, fd_surface, args.output_dir / "finite_difference_surface.png")
    plot_error_heatmap(
        fd.S_grid,
        fd.tau_grid,
        fd_surface - analytical_surface,
        args.output_dir / "finite_difference_error.png",
    )

    print(f"Analytical call price: {analytical_price:.6f}")
    print(f"Finite difference price: {fd_price:.6f}")
    print(f"Saved baseline metrics to {metrics_path}")


if __name__ == "__main__":
    main()
