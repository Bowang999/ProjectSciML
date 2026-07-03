import numpy as np

from src.black_scholes import call_delta, call_gamma, call_price, call_vega, put_price


def test_call_and_put_match_known_values() -> None:
    S, K, T, r, sigma = 100.0, 100.0, 1.0, 0.05, 0.2

    assert np.isclose(call_price(S, K, T, r, sigma), 10.45058, atol=1e-4)
    assert np.isclose(put_price(S, K, T, r, sigma), 5.57353, atol=1e-4)


def test_call_greeks_match_known_values() -> None:
    S, K, T, r, sigma = 100.0, 100.0, 1.0, 0.05, 0.2

    assert np.isclose(call_delta(S, K, T, r, sigma), 0.63683, atol=1e-4)
    assert np.isclose(call_gamma(S, K, T, r, sigma), 0.01876, atol=1e-4)
    assert np.isclose(call_vega(S, K, T, r, sigma), 37.52403, atol=1e-4)


def test_vectorized_prices_and_put_call_parity() -> None:
    S = np.array([80.0, 100.0, 120.0])
    K, T, r, sigma = 100.0, 1.0, 0.05, 0.2

    calls = call_price(S, K, T, r, sigma)
    puts = put_price(S, K, T, r, sigma)

    assert calls.shape == S.shape
    assert np.allclose(calls - puts, S - K * np.exp(-r * T), atol=1e-8)
