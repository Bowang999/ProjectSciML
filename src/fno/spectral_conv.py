"""Spectral convolution layers for a compact 2D FNO."""

from __future__ import annotations

import torch
from torch import nn


class SpectralConv2d(nn.Module):
    """2D Fourier convolution retaining a fixed number of low-frequency modes."""

    def __init__(self, in_channels: int, out_channels: int, modes1: int, modes2: int) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes1 = modes1
        self.modes2 = modes2

        scale = 1.0 / (in_channels * out_channels)
        self.weights1 = nn.Parameter(
            scale * torch.randn(in_channels, out_channels, modes1, modes2, dtype=torch.cfloat)
        )
        self.weights2 = nn.Parameter(
            scale * torch.randn(in_channels, out_channels, modes1, modes2, dtype=torch.cfloat)
        )

    @staticmethod
    def complex_mul2d(x: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        """Multiply Fourier coefficients by learned complex weights."""

        return torch.einsum("bixy,ioxy->boxy", x, weights)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, _, height, width = x.shape
        x_ft = torch.fft.rfft2(x)

        out_ft = torch.zeros(
            batch_size,
            self.out_channels,
            height,
            width // 2 + 1,
            dtype=torch.cfloat,
            device=x.device,
        )
        modes1 = min(self.modes1, height)
        modes2 = min(self.modes2, width // 2 + 1)
        out_ft[:, :, :modes1, :modes2] = self.complex_mul2d(
            x_ft[:, :, :modes1, :modes2],
            self.weights1[:, :, :modes1, :modes2],
        )
        out_ft[:, :, -modes1:, :modes2] = self.complex_mul2d(
            x_ft[:, :, -modes1:, :modes2],
            self.weights2[:, :, :modes1, :modes2],
        )
        return torch.fft.irfft2(out_ft, s=(height, width))
