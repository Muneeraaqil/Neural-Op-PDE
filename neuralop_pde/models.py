"""FNO, periodic CNN, identity and linear spectral controls."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from neuralop_pde.config import (
    CNN_KERNEL,
    CNN_LAYERS,
    CNN_WIDTH,
    FNO_BLOCKS,
    FNO_WIDTH,
    LINEAR_MAX_MODE,
)


class SpectralConv1d(nn.Module):
    def __init__(self, width: int, modes: int) -> None:
        super().__init__()
        self.width = width
        self.modes = modes
        scale = 1.0 / (width * width)
        self.weight = nn.Parameter(scale * torch.randn(width, width, modes, dtype=torch.cfloat))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, width, n)
        batch, _, n = x.shape
        x_ft = torch.fft.rfft(x, dim=-1)
        modes = min(self.modes, x_ft.shape[-1])
        out_ft = torch.zeros(batch, self.width, x_ft.shape[-1], dtype=torch.cfloat, device=x.device)
        out_ft[:, :, :modes] = torch.einsum("bix,iox->box", x_ft[:, :, :modes], self.weight[:, :, :modes])
        return torch.fft.irfft(out_ft, n=n, dim=-1)


class FNO1d(nn.Module):
    def __init__(self, modes: int, width: int = FNO_WIDTH, blocks: int = FNO_BLOCKS) -> None:
        super().__init__()
        self.modes = modes
        self.width = width
        self.lift = nn.Linear(1, width)
        self.spectral = nn.ModuleList(SpectralConv1d(width, modes) for _ in range(blocks))
        self.pointwise = nn.ModuleList(nn.Conv1d(width, width, kernel_size=1) for _ in range(blocks))
        self.project = nn.Sequential(
            nn.Linear(width, width * 2),
            nn.GELU(),
            nn.Linear(width * 2, 1),
        )

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        # u: (batch, n)
        x = self.lift(u.unsqueeze(-1)).permute(0, 2, 1)
        for spectral, pointwise in zip(self.spectral, self.pointwise):
            x = torch.nn.functional.gelu(spectral(x) + pointwise(x))
        x = self.project(x.permute(0, 2, 1)).squeeze(-1)
        return x


class PeriodicConv1d(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int) -> None:
        super().__init__()
        self.pad = kernel_size // 2
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size=kernel_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = nn.functional.pad(x, (self.pad, self.pad), mode="circular")
        return self.conv(x)


class PeriodicCNN(nn.Module):
    def __init__(
        self,
        width: int = CNN_WIDTH,
        kernel_size: int = CNN_KERNEL,
        layers: int = CNN_LAYERS,
    ) -> None:
        super().__init__()
        convs: list[nn.Module] = [PeriodicConv1d(1, width, kernel_size)]
        for _ in range(layers - 2):
            convs.append(PeriodicConv1d(width, width, kernel_size))
        convs.append(PeriodicConv1d(width, 1, kernel_size))
        self.convs = nn.ModuleList(convs)

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        x = u.unsqueeze(1)
        for i, conv in enumerate(self.convs):
            x = conv(x)
            if i < len(self.convs) - 1:
                x = torch.nn.functional.gelu(x)
        return x.squeeze(1)


def build_neural_model(name: str) -> nn.Module:
    if name == "fno12":
        return FNO1d(modes=13)  # frequencies 0-12
    if name == "fno24":
        return FNO1d(modes=25)  # frequencies 0-24
    if name == "cnn":
        return PeriodicCNN()
    raise ValueError(f"Unknown neural model: {name}")


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


@dataclass
class LinearSpectralModel:
    """One complex multiplier per frequency 1..24. Higher modes are zeroed."""

    multipliers: np.ndarray  # shape (LINEAR_MAX_MODE + 1,), index 0 unused

    @property
    def n_params(self) -> int:
        return 2 * LINEAR_MAX_MODE  # real and imaginary parts

    def predict(self, u: np.ndarray) -> np.ndarray:
        arr = np.asarray(u, dtype=np.float64)
        squeezed = arr.ndim == 1
        if squeezed:
            arr = arr[None, :]
        n = arr.shape[-1]
        spec = np.fft.rfft(arr, axis=-1)
        out = np.zeros_like(spec)
        max_mode = min(LINEAR_MAX_MODE, spec.shape[-1] - 1)
        for k in range(1, max_mode + 1):
            out[:, k] = self.multipliers[k] * spec[:, k]
        pred = np.fft.irfft(out, n=n, axis=-1)
        return pred[0] if squeezed else pred


def fit_linear_spectral(inputs: np.ndarray, targets: np.ndarray) -> LinearSpectralModel:
    x = np.fft.rfft(np.asarray(inputs, dtype=np.float64), axis=-1)
    y = np.fft.rfft(np.asarray(targets, dtype=np.float64), axis=-1)
    multipliers = np.zeros(LINEAR_MAX_MODE + 1, dtype=np.complex128)
    max_mode = min(LINEAR_MAX_MODE, x.shape[-1] - 1)
    for k in range(1, max_mode + 1):
        denom = np.vdot(x[:, k], x[:, k]).real
        multipliers[k] = 0.0 if denom == 0 else np.vdot(x[:, k], y[:, k]) / denom
    return LinearSpectralModel(multipliers=multipliers)


class IdentityModel:
    n_params = 0

    def predict(self, u: np.ndarray) -> np.ndarray:
        return np.asarray(u, dtype=np.float64).copy()
