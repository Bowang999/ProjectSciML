"""Loss functions for the Black-Scholes PINN."""

from __future__ import annotations

import torch
from torch import nn

from src.black_scholes import call_price_torch


def pde_residual_loss(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Mean squared Black-Scholes PDE residual.

    The residual is computed for calendar time t:

        dV/dt + 0.5*sigma^2*S^2*d2V/dS2 + r*S*dV/dS - r*V = 0.
    """

    x = x.clone().detach().requires_grad_(True)
    S = x[:, 0:1]
    r = x[:, 3:4]
    sigma = x[:, 4:5]

    V = model(x)
    grads = torch.autograd.grad(V.sum(), x, create_graph=True)[0]
    dV_dS = grads[:, 0:1]
    dV_dt = grads[:, 1:2]
    d2V_dS2 = torch.autograd.grad(dV_dS.sum(), x, create_graph=True)[0][:, 0:1]

    residual = dV_dt + 0.5 * sigma**2 * S**2 * d2V_dS2 + r * S * dV_dS - r * V
    return torch.mean(residual**2)


def terminal_payoff_loss(model: nn.Module, x_terminal: torch.Tensor) -> torch.Tensor:
    """Terminal condition V(S, T) = max(S - K, 0)."""

    S = x_terminal[:, 0:1]
    K = x_terminal[:, 2:3]
    payoff = torch.clamp(S - K, min=0.0)
    return torch.mean((model(x_terminal) - payoff) ** 2)


def boundary_condition_loss(
    model: nn.Module,
    x_boundary: torch.Tensor,
    maturity: float,
    S_max: float,
) -> torch.Tensor:
    """Boundary loss at S=0 and S=S_max for European calls."""

    lower = x_boundary.clone()
    upper = x_boundary.clone()
    lower[:, 0:1] = 0.0
    upper[:, 0:1] = S_max

    t = upper[:, 1:2]
    K = upper[:, 2:3]
    r = upper[:, 3:4]
    tau = torch.clamp(torch.as_tensor(maturity, device=t.device, dtype=t.dtype) - t, min=0.0)
    lower_target = torch.zeros_like(t)
    upper_target = torch.clamp(S_max - K * torch.exp(-r * tau), min=0.0)

    lower_loss = torch.mean((model(lower) - lower_target) ** 2)
    upper_loss = torch.mean((model(upper) - upper_target) ** 2)
    return lower_loss + upper_loss


def supervised_data_loss(model: nn.Module, x_data: torch.Tensor, maturity: float) -> torch.Tensor:
    """Optional analytical supervision using Black-Scholes call prices."""

    S = x_data[:, 0:1]
    t = x_data[:, 1:2]
    K = x_data[:, 2:3]
    r = x_data[:, 3:4]
    sigma = x_data[:, 4:5]
    tau = torch.clamp(torch.as_tensor(maturity, device=t.device, dtype=t.dtype) - t, min=0.0)
    target = call_price_torch(S, K, tau, r, sigma).detach()
    return torch.mean((model(x_data) - target) ** 2)


def total_pinn_loss(
    model: nn.Module,
    batches: dict[str, torch.Tensor],
    maturity: float,
    S_max: float,
    weights: dict[str, float],
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Combine PDE, terminal, boundary, and supervised loss components."""

    components = {
        "pde": pde_residual_loss(model, batches["collocation"]),
        "terminal": terminal_payoff_loss(model, batches["terminal"]),
        "boundary": boundary_condition_loss(model, batches["boundary"], maturity, S_max),
        "data": supervised_data_loss(model, batches["data"], maturity),
    }
    total = sum(weights.get(name, 1.0) * value for name, value in components.items())
    return total, components
