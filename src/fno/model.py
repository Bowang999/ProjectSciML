"""A lightweight 2D Fourier Neural Operator for option price surfaces."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from src.fno.spectral_conv import SpectralConv2d


class FNO2d(nn.Module):
    """Compact 2D FNO mapping parameter channels to V(S, tau) surfaces."""

    def __init__(
        self,
        input_channels: int = 5,
        output_channels: int = 1,
        modes1: int = 12,
        modes2: int = 12,
        width: int = 32,
        depth: int = 4,
    ) -> None:
        super().__init__()
        self.input_channels = input_channels
        self.output_channels = output_channels
        self.modes1 = modes1
        self.modes2 = modes2
        self.width = width
        self.depth = depth

        self.lift = nn.Conv2d(input_channels, width, kernel_size=1)
        self.spectral_layers = nn.ModuleList(
            [SpectralConv2d(width, width, modes1, modes2) for _ in range(depth)]
        )
        self.pointwise_layers = nn.ModuleList(
            [nn.Conv2d(width, width, kernel_size=1) for _ in range(depth)]
        )
        self.project = nn.Sequential(
            nn.Conv2d(width, 64, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(64, output_channels, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Predict a normalized price surface from input parameter channels."""

        x = self.lift(x)
        for spectral, pointwise in zip(self.spectral_layers, self.pointwise_layers):
            x = F.gelu(spectral(x) + pointwise(x))
        return self.project(x)
