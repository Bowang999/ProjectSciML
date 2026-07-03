import numpy as np

from src.black_scholes import call_price
from src.finite_difference import solve_european_call_implicit


def test_finite_difference_close_to_analytical_price() -> None:
    S0, K, T, r, sigma = 100.0, 100.0, 1.0, 0.05, 0.2

    result = solve_european_call_implicit(K=K, T=T, r=r, sigma=sigma, n_S=140, n_t=280)
    fd_price = result.price_at(S0)
    analytical = float(call_price(S0, K, T, r, sigma))

    assert abs(fd_price - analytical) < 0.35


def test_terminal_payoff_is_initialized() -> None:
    K = 100.0
    result = solve_european_call_implicit(K=K, T=1.0, r=0.05, sigma=0.2, n_S=40, n_t=20)

    assert np.allclose(result.values[0], np.maximum(result.S_grid - K, 0.0))
    assert result.values.shape == (21, 41)
