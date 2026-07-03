"""Metrics and timing utilities for pricing experiments."""

from __future__ import annotations

import time
from contextlib import contextmanager
from typing import Iterator

import numpy as np


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean absolute error."""

    return float(np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred))))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Root mean squared error."""

    err = np.asarray(y_true) - np.asarray(y_pred)
    return float(np.sqrt(np.mean(err**2)))


def mape(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-8) -> float:
    """Mean absolute percentage error in percent."""

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    return float(100.0 * np.mean(np.abs((y_true - y_pred) / np.maximum(np.abs(y_true), eps))))


def relative_l2(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-12) -> float:
    """Relative L2 error."""

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    return float(np.linalg.norm(y_true - y_pred) / max(np.linalg.norm(y_true), eps))


def summarize_errors(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Return a compact dictionary of common pricing errors."""

    return {
        "MAE": mae(y_true, y_pred),
        "RMSE": rmse(y_true, y_pred),
        "MAPE_pct": mape(y_true, y_pred),
        "relative_L2": relative_l2(y_true, y_pred),
    }


@contextmanager
def timer() -> Iterator[dict[str, float]]:
    """Context manager that records elapsed wall time into a dictionary."""

    record: dict[str, float] = {}
    start = time.perf_counter()
    try:
        yield record
    finally:
        record["seconds"] = time.perf_counter() - start
