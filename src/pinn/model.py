"""PINN model definition."""

from __future__ import annotations

import torch
from torch import nn


class PINN(nn.Module):
    """Small multilayer perceptron for Black-Scholes PINN experiments.

    Inputs are ordered as ``S, t, K, r, sigma`` where ``t`` is calendar time in
    ``[0, maturity]``. The model normalizes inputs internally to improve
    conditioning for laptop-sized training runs.
    """

    def __init__(
        self,
        input_dim: int = 5,
        hidden_dim: int = 64,
        num_layers: int = 4,
        activation: str = "tanh",
        input_low: list[float] | None = None,
        input_high: list[float] | None = None,
        output_scale: float = 200.0,
    ) -> None:
        super().__init__()
        if num_layers < 2:
            raise ValueError("num_layers must be at least 2")

        activations = {
            "tanh": nn.Tanh,
            "gelu": nn.GELU,
            "silu": nn.SiLU,
            "relu": nn.ReLU,
        }
        if activation not in activations:
            raise ValueError(f"Unsupported activation '{activation}'")

        layers: list[nn.Module] = [nn.Linear(input_dim, hidden_dim), activations[activation]()]
        for _ in range(num_layers - 2):
            layers.extend([nn.Linear(hidden_dim, hidden_dim), activations[activation]()])
        layers.append(nn.Linear(hidden_dim, 1))

        self.net = nn.Sequential(*layers)
        self.output_scale = float(output_scale)
        low = input_low or [20.0, 0.0, 80.0, 0.0, 0.05]
        high = input_high or [200.0, 1.0, 120.0, 0.08, 0.6]
        self.register_buffer("input_low", torch.tensor(low, dtype=torch.float32))
        self.register_buffer("input_high", torch.tensor(high, dtype=torch.float32))

    def normalize_inputs(self, x: torch.Tensor) -> torch.Tensor:
        """Map physical inputs into roughly [-1, 1]."""

        span = torch.clamp(self.input_high - self.input_low, min=1e-8)
        return 2.0 * (x - self.input_low) / span - 1.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Predict option value V(S, t, K, r, sigma)."""

        return self.output_scale * self.net(self.normalize_inputs(x))
