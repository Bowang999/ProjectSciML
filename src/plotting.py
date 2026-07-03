"""Plotting helpers for experiment scripts."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import ScalarFormatter


def _prepare_path(path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def plot_loss_curve(history: dict[str, list[float]], path: str | Path, title: str = "Training loss") -> Path:
    """Plot one or more loss curves from a history dictionary."""

    path = _prepare_path(path)
    fig, ax = plt.subplots(figsize=(7, 4))
    for name, values in history.items():
        if values:
            ax.plot(values, label=name)
    ax.set_yscale("log")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def plot_predicted_vs_true(y_true: np.ndarray, y_pred: np.ndarray, path: str | Path) -> Path:
    """Scatter plot comparing predicted and analytical prices."""

    path = _prepare_path(path)
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    low = float(min(y_true.min(), y_pred.min()))
    high = float(max(y_true.max(), y_pred.max()))

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(y_true, y_pred, s=12, alpha=0.65)
    ax.plot([low, high], [low, high], "k--", linewidth=1)
    ax.set_xlabel("Analytical price")
    ax.set_ylabel("Predicted price")
    ax.set_title("Predicted vs analytical")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def plot_error_heatmap(
    S_grid: np.ndarray,
    tau_grid: np.ndarray,
    error: np.ndarray,
    path: str | Path,
    title: str = "Pricing error",
) -> Path:
    """Plot a heatmap over asset price and time-to-maturity."""

    path = _prepare_path(path)
    fig, ax = plt.subplots(figsize=(7, 5))
    image = ax.imshow(
        np.asarray(error).T,
        origin="lower",
        aspect="auto",
        extent=[S_grid.min(), S_grid.max(), tau_grid.min(), tau_grid.max()],
        cmap="coolwarm",
    )
    ax.set_xlabel("S")
    ax.set_ylabel("Time to maturity")
    ax.set_title(title)
    fig.colorbar(image, ax=ax, label="Error")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def plot_surface(
    S_grid: np.ndarray,
    tau_grid: np.ndarray,
    values: np.ndarray,
    path: str | Path,
    title: str = "Option price surface",
) -> Path:
    """Plot a 2D color surface for option prices."""

    path = _prepare_path(path)
    fig, ax = plt.subplots(figsize=(7, 5))
    image = ax.imshow(
        np.asarray(values).T,
        origin="lower",
        aspect="auto",
        extent=[S_grid.min(), S_grid.max(), tau_grid.min(), tau_grid.max()],
        cmap="viridis",
    )
    ax.set_xlabel("S")
    ax.set_ylabel("Time to maturity")
    ax.set_title(title)
    fig.colorbar(image, ax=ax, label="Price")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def plot_surface_3d(
    S_grid: np.ndarray,
    tau_grid: np.ndarray,
    values: np.ndarray,
    path: str | Path,
    title: str = "Option price surface",
) -> Path:
    """Plot a 3D option price surface over asset price and time-to-maturity."""

    path = _prepare_path(path)
    S_mesh, tau_mesh = np.meshgrid(S_grid, tau_grid, indexing="ij")
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection="3d")
    surface = ax.plot_surface(
        S_mesh,
        tau_mesh,
        np.asarray(values),
        cmap="viridis",
        linewidth=0,
        antialiased=True,
        alpha=0.92,
    )
    ax.set_xlabel("S")
    ax.set_ylabel("Time to maturity")
    ax.set_zlabel("Price")
    ax.set_title(title)
    ax.view_init(elev=24, azim=-132)
    fig.colorbar(surface, ax=ax, shrink=0.65, label="Price")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def plot_surface_comparison_3d(
    S_grid: np.ndarray,
    tau_grid: np.ndarray,
    true_values: np.ndarray,
    pred_values: np.ndarray,
    path: str | Path,
    title: str = "Surface comparison",
) -> Path:
    """Plot true, predicted, and error surfaces side by side."""

    path = _prepare_path(path)
    S_mesh, tau_mesh = np.meshgrid(S_grid, tau_grid, indexing="ij")
    panels = [
        ("Analytical", np.asarray(true_values), "viridis"),
        ("Predicted", np.asarray(pred_values), "viridis"),
        ("Prediction error", np.asarray(pred_values) - np.asarray(true_values), "coolwarm"),
    ]

    fig = plt.figure(figsize=(15, 5))
    for idx, (panel_title, surface_values, cmap) in enumerate(panels, start=1):
        ax = fig.add_subplot(1, 3, idx, projection="3d")
        surf = ax.plot_surface(S_mesh, tau_mesh, surface_values, cmap=cmap, linewidth=0, alpha=0.92)
        ax.set_xlabel("S")
        ax.set_ylabel("Tau")
        ax.set_zlabel("Price" if idx < 3 else "Error")
        ax.set_title(panel_title)
        ax.view_init(elev=24, azim=-132)
        fig.colorbar(surf, ax=ax, shrink=0.55)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def plot_price_slices(
    S_grid: np.ndarray,
    tau_grid: np.ndarray,
    surfaces: dict[str, np.ndarray],
    path: str | Path,
    tau_values: tuple[float, ...] = (0.25, 0.5, 1.0),
    title: str = "Price slices by maturity",
) -> Path:
    """Plot S-direction price curves at selected maturities."""

    path = _prepare_path(path)
    fig, axes = plt.subplots(1, len(tau_values), figsize=(5 * len(tau_values), 4), sharey=True)
    axes_arr = np.atleast_1d(axes)

    for ax, tau in zip(axes_arr, tau_values):
        tau_idx = int(np.argmin(np.abs(tau_grid - tau)))
        actual_tau = float(tau_grid[tau_idx])
        for name, values in surfaces.items():
            ax.plot(S_grid, np.asarray(values)[:, tau_idx], label=name, linewidth=2 if name == "Analytical" else 1.6)
        ax.set_title(f"tau = {actual_tau:.2f}")
        ax.set_xlabel("S")
        ax.grid(True, alpha=0.3)
    axes_arr[0].set_ylabel("Call price")
    axes_arr[-1].legend(loc="best")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def plot_error_slices(
    S_grid: np.ndarray,
    tau_grid: np.ndarray,
    errors: dict[str, np.ndarray],
    path: str | Path,
    tau_values: tuple[float, ...] = (0.25, 0.5, 1.0),
    title: str = "Error slices by maturity",
) -> Path:
    """Plot S-direction error curves at selected maturities."""

    path = _prepare_path(path)
    fig, axes = plt.subplots(1, len(tau_values), figsize=(5 * len(tau_values), 4), sharey=True)
    axes_arr = np.atleast_1d(axes)

    for ax, tau in zip(axes_arr, tau_values):
        tau_idx = int(np.argmin(np.abs(tau_grid - tau)))
        actual_tau = float(tau_grid[tau_idx])
        ax.axhline(0.0, color="black", linewidth=1, alpha=0.7)
        for name, values in errors.items():
            ax.plot(S_grid, np.asarray(values)[:, tau_idx], label=name)
        ax.set_title(f"tau = {actual_tau:.2f}")
        ax.set_xlabel("S")
        ax.grid(True, alpha=0.3)
    axes_arr[0].set_ylabel("Prediction error")
    axes_arr[-1].legend(loc="best")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def plot_metric_bars(
    labels: list[str],
    values: list[float],
    path: str | Path,
    title: str,
    ylabel: str,
    log_scale: bool = False,
) -> Path:
    """Plot a compact bar chart for method-level metrics."""

    path = _prepare_path(path)
    fig, ax = plt.subplots(figsize=(7, 4))
    colors = ["#4c78a8", "#59a14f", "#f28e2b", "#e15759", "#b07aa1"]
    ax.bar(labels, values, color=colors[: len(labels)])
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    if log_scale:
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(ScalarFormatter())
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path
