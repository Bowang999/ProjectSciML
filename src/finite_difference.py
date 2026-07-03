"""Finite difference solver for the Black-Scholes PDE.

The Black-Scholes PDE for an option value V(S, t) is

    dV/dt + 0.5*sigma^2*S^2*d2V/dS2 + r*S*dV/dS - r*V = 0.

For numerical convenience this module solves the equivalent equation in
time-to-maturity tau = T - t:

    dV/dtau = 0.5*sigma^2*S^2*d2V/dS2 + r*S*dV/dS - r*V,

with terminal payoff V(S, 0) = max(S - K, 0).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve_banded


@dataclass(frozen=True)
class FiniteDifferenceResult:
    """Container for a finite difference pricing surface."""

    S_grid: np.ndarray
    tau_grid: np.ndarray
    values: np.ndarray

    def price_at(self, S0: float, tau: float | None = None) -> float:
        """Interpolate the price at an asset value and time-to-maturity."""

        tau_idx = -1 if tau is None else int(np.argmin(np.abs(self.tau_grid - tau)))
        return float(np.interp(S0, self.S_grid, self.values[tau_idx]))


def solve_european_call_implicit(
    K: float = 100.0,
    T: float = 1.0,
    r: float = 0.05,
    sigma: float = 0.2,
    S_max: float | None = None,
    n_S: int = 200,
    n_t: int = 400,
) -> FiniteDifferenceResult:
    """Solve the European call PDE using a backward Euler implicit scheme.

    The implicit scheme is first-order in time but stable for the small research
    grids used here. Spatial derivatives use centered finite differences.
    """

    if n_S < 4 or n_t < 1:
        raise ValueError("n_S must be >= 4 and n_t must be >= 1")
    if K <= 0 or T <= 0 or sigma < 0:
        raise ValueError("K and T must be positive, sigma must be non-negative")

    S_max = float(S_max or max(4.0 * K, 220.0))
    d_tau = T / n_t
    S_grid = np.linspace(0.0, S_max, n_S + 1)
    tau_grid = np.linspace(0.0, T, n_t + 1)
    values = np.zeros((n_t + 1, n_S + 1), dtype=float)
    values[0] = np.maximum(S_grid - K, 0.0)

    i = np.arange(1, n_S, dtype=float)
    lower_L = 0.5 * sigma**2 * i**2 - 0.5 * r * i
    diag_L = -(sigma**2 * i**2 + r)
    upper_L = 0.5 * sigma**2 * i**2 + 0.5 * r * i

    lower = -d_tau * lower_L[1:]
    diag = 1.0 - d_tau * diag_L
    upper = -d_tau * upper_L[:-1]

    banded = np.zeros((3, n_S - 1), dtype=float)
    banded[0, 1:] = upper
    banded[1] = diag
    banded[2, :-1] = lower

    for step in range(n_t):
        next_tau = tau_grid[step + 1]
        rhs = values[step, 1:n_S].copy()

        lower_boundary = 0.0
        upper_boundary = S_max - K * np.exp(-r * next_tau)
        rhs[0] += d_tau * lower_L[0] * lower_boundary
        rhs[-1] += d_tau * upper_L[-1] * upper_boundary

        values[step + 1, 0] = lower_boundary
        values[step + 1, n_S] = upper_boundary
        values[step + 1, 1:n_S] = solve_banded((1, 1), banded, rhs)

    return FiniteDifferenceResult(S_grid=S_grid, tau_grid=tau_grid, values=values)


def finite_difference_price(
    S0: float,
    K: float = 100.0,
    T: float = 1.0,
    r: float = 0.05,
    sigma: float = 0.2,
    S_max: float | None = None,
    n_S: int = 200,
    n_t: int = 400,
) -> float:
    """Convenience wrapper returning only the interpolated call price."""

    result = solve_european_call_implicit(K, T, r, sigma, S_max, n_S, n_t)
    return result.price_at(S0, T)
