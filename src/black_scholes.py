"""Analytical Black-Scholes formulas for European options.

All NumPy functions are vectorized over scalar or array-like inputs. The torch
function is used by the PINN loss so gradients can flow through the analytical
supervision target where needed.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from scipy.stats import norm

if TYPE_CHECKING:
    import torch


ArrayLike = float | np.ndarray


def _as_float_array(x: ArrayLike) -> np.ndarray:
    return np.asarray(x, dtype=float)


def _deterministic_call(S: np.ndarray, K: np.ndarray, T: np.ndarray, r: np.ndarray) -> np.ndarray:
    """No-volatility limit for a European call."""

    return np.maximum(S - K * np.exp(-r * np.maximum(T, 0.0)), 0.0)


def _d1_d2(
    S: ArrayLike, K: ArrayLike, T: ArrayLike, r: ArrayLike, sigma: ArrayLike
) -> tuple[np.ndarray, np.ndarray]:
    """Compute Black-Scholes d1 and d2 using safe positive inputs."""

    S_arr, K_arr, T_arr, r_arr, sigma_arr = np.broadcast_arrays(
        _as_float_array(S),
        _as_float_array(K),
        _as_float_array(T),
        _as_float_array(r),
        _as_float_array(sigma),
    )
    safe_T = np.maximum(T_arr, 1e-12)
    safe_sigma = np.maximum(sigma_arr, 1e-12)
    safe_S = np.maximum(S_arr, 1e-12)
    safe_K = np.maximum(K_arr, 1e-12)
    vol_sqrt_T = safe_sigma * np.sqrt(safe_T)
    d1 = (np.log(safe_S / safe_K) + (r_arr + 0.5 * safe_sigma**2) * safe_T) / vol_sqrt_T
    d2 = d1 - vol_sqrt_T
    return d1, d2


def call_price(S: ArrayLike, K: ArrayLike, T: ArrayLike, r: ArrayLike, sigma: ArrayLike) -> np.ndarray:
    """Return European call prices under the Black-Scholes model."""

    S_arr, K_arr, T_arr, r_arr, sigma_arr = np.broadcast_arrays(
        _as_float_array(S),
        _as_float_array(K),
        _as_float_array(T),
        _as_float_array(r),
        _as_float_array(sigma),
    )
    payoff = np.maximum(S_arr - K_arr, 0.0)
    deterministic = _deterministic_call(S_arr, K_arr, T_arr, r_arr)
    d1, d2 = _d1_d2(S_arr, K_arr, T_arr, r_arr, sigma_arr)
    price = S_arr * norm.cdf(d1) - K_arr * np.exp(-r_arr * T_arr) * norm.cdf(d2)
    return np.where(T_arr <= 0.0, payoff, np.where(sigma_arr <= 0.0, deterministic, price))


def put_price(S: ArrayLike, K: ArrayLike, T: ArrayLike, r: ArrayLike, sigma: ArrayLike) -> np.ndarray:
    """Return European put prices under the Black-Scholes model."""

    S_arr, K_arr, T_arr, r_arr, sigma_arr = np.broadcast_arrays(
        _as_float_array(S),
        _as_float_array(K),
        _as_float_array(T),
        _as_float_array(r),
        _as_float_array(sigma),
    )
    call = call_price(S_arr, K_arr, T_arr, r_arr, sigma_arr)
    return call - S_arr + K_arr * np.exp(-r_arr * np.maximum(T_arr, 0.0))


def call_delta(S: ArrayLike, K: ArrayLike, T: ArrayLike, r: ArrayLike, sigma: ArrayLike) -> np.ndarray:
    """Return the Black-Scholes Delta for a European call."""

    S_arr, K_arr, T_arr, r_arr, sigma_arr = np.broadcast_arrays(
        _as_float_array(S),
        _as_float_array(K),
        _as_float_array(T),
        _as_float_array(r),
        _as_float_array(sigma),
    )
    d1, _ = _d1_d2(S_arr, K_arr, T_arr, r_arr, sigma_arr)
    terminal_delta = (S_arr > K_arr).astype(float)
    return np.where((T_arr <= 0.0) | (sigma_arr <= 0.0), terminal_delta, norm.cdf(d1))


def call_gamma(S: ArrayLike, K: ArrayLike, T: ArrayLike, r: ArrayLike, sigma: ArrayLike) -> np.ndarray:
    """Return the Black-Scholes Gamma for a European call."""

    S_arr, K_arr, T_arr, r_arr, sigma_arr = np.broadcast_arrays(
        _as_float_array(S),
        _as_float_array(K),
        _as_float_array(T),
        _as_float_array(r),
        _as_float_array(sigma),
    )
    d1, _ = _d1_d2(S_arr, K_arr, T_arr, r_arr, sigma_arr)
    denom = np.maximum(S_arr, 1e-12) * np.maximum(sigma_arr, 1e-12) * np.sqrt(np.maximum(T_arr, 1e-12))
    gamma = norm.pdf(d1) / denom
    return np.where((T_arr <= 0.0) | (sigma_arr <= 0.0), 0.0, gamma)


def call_vega(S: ArrayLike, K: ArrayLike, T: ArrayLike, r: ArrayLike, sigma: ArrayLike) -> np.ndarray:
    """Return the Black-Scholes Vega for a European call."""

    S_arr, K_arr, T_arr, r_arr, sigma_arr = np.broadcast_arrays(
        _as_float_array(S),
        _as_float_array(K),
        _as_float_array(T),
        _as_float_array(r),
        _as_float_array(sigma),
    )
    d1, _ = _d1_d2(S_arr, K_arr, T_arr, r_arr, sigma_arr)
    vega = S_arr * norm.pdf(d1) * np.sqrt(np.maximum(T_arr, 1e-12))
    return np.where((T_arr <= 0.0) | (sigma_arr <= 0.0), 0.0, vega)


def call_price_torch(
    S: "torch.Tensor",
    K: "torch.Tensor",
    T: "torch.Tensor",
    r: "torch.Tensor",
    sigma: "torch.Tensor",
) -> "torch.Tensor":
    """Differentiable European call formula implemented with PyTorch tensors."""

    import torch

    safe_T = torch.clamp(T, min=1e-8)
    safe_sigma = torch.clamp(sigma, min=1e-8)
    safe_S = torch.clamp(S, min=1e-8)
    safe_K = torch.clamp(K, min=1e-8)
    vol_sqrt_T = safe_sigma * torch.sqrt(safe_T)
    d1 = (torch.log(safe_S / safe_K) + (r + 0.5 * safe_sigma**2) * safe_T) / vol_sqrt_T
    d2 = d1 - vol_sqrt_T
    sqrt_two = torch.sqrt(torch.as_tensor(2.0, device=S.device, dtype=S.dtype))
    normal_cdf = lambda x: 0.5 * (1.0 + torch.erf(x / sqrt_two))
    price = S * normal_cdf(d1) - K * torch.exp(-r * T) * normal_cdf(d2)
    payoff = torch.clamp(S - K, min=0.0)
    deterministic = torch.clamp(S - K * torch.exp(-r * torch.clamp(T, min=0.0)), min=0.0)
    return torch.where(T <= 0.0, payoff, torch.where(sigma <= 0.0, deterministic, price))
