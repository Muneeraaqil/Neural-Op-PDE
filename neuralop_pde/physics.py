"""Reference solvers on the periodic unit interval."""

from __future__ import annotations

import numpy as np

from neuralop_pde.config import (
    ADVECTION_SHIFT,
    BURGERS_TIME,
    BURGERS_VISCOSITY,
    HEAT_NU_T,
)
from neuralop_pde.spectral import integer_frequencies, periodic_antiderivative, spectral_derivative


def heat_multipliers(n: int, nu_t: float = HEAT_NU_T) -> np.ndarray:
    k = integer_frequencies(n)
    return np.exp(-nu_t * (2.0 * np.pi * k) ** 2)


def advection_multipliers(n: int, shift: float = ADVECTION_SHIFT) -> np.ndarray:
    k = integer_frequencies(n)
    return np.exp(-1j * 2.0 * np.pi * k * shift)


def solve_heat(u0: np.ndarray, nu_t: float = HEAT_NU_T) -> np.ndarray:
    n = u0.shape[-1]
    return np.fft.ifft(np.fft.fft(u0, axis=-1) * heat_multipliers(n, nu_t), axis=-1).real


def solve_advection(u0: np.ndarray, shift: float = ADVECTION_SHIFT) -> np.ndarray:
    n = u0.shape[-1]
    evolved = np.fft.ifft(
        np.fft.fft(u0, axis=-1) * advection_multipliers(n, shift), axis=-1
    ).real
    return evolved


def solve_burgers(
    u0: np.ndarray,
    viscosity: float = BURGERS_VISCOSITY,
    time: float = BURGERS_TIME,
) -> np.ndarray:
    """Viscous Burgers via Cole-Hopf. Inputs are zero-mean and periodic."""
    u0 = np.asarray(u0, dtype=np.float64)
    integral = periodic_antiderivative(u0)
    phi0 = np.exp(-integral / (2.0 * viscosity))
    n = u0.shape[-1]
    k = integer_frequencies(n)
    heat = np.exp(-viscosity * (2.0 * np.pi * k) ** 2 * time)
    phi = np.fft.ifft(np.fft.fft(phi0, axis=-1) * heat, axis=-1).real
    # Guard against tiny negative roundoff.
    phi = np.maximum(phi, np.finfo(np.float64).tiny)
    phi_x = spectral_derivative(phi)
    return -2.0 * viscosity * phi_x / phi


def solve(equation: str, u0: np.ndarray) -> np.ndarray:
    if equation == "heat":
        return solve_heat(u0)
    if equation == "advection":
        return solve_advection(u0)
    if equation == "burgers":
        return solve_burgers(u0)
    raise ValueError(f"Unknown equation: {equation}")
