"""Periodic Fourier resampling, projection and differentiation."""

from __future__ import annotations

import numpy as np


def _as_batch(u: np.ndarray) -> tuple[np.ndarray, bool]:
    arr = np.asarray(u, dtype=np.float64)
    if arr.ndim == 1:
        return arr[None, :], True
    return arr, False


def integer_frequencies(n: int) -> np.ndarray:
    """Integer Fourier modes for an n-point periodic grid on [0, 1)."""
    return np.fft.fftfreq(n, d=1.0 / n)


def rfft_frequencies(n: int) -> np.ndarray:
    # With sample spacing 1/n on the unit interval, rfftfreq already returns integer modes.
    return np.fft.rfftfreq(n, d=1.0 / n)


def project_below(u: np.ndarray, cutoff: float) -> np.ndarray:
    """Zero every Fourier mode with |k| >= cutoff. Drops the 64-point Nyquist mode."""
    arr, squeezed = _as_batch(u)
    n = arr.shape[-1]
    spec = np.fft.rfft(arr, axis=-1)
    freqs = rfft_frequencies(n)
    spec[..., freqs >= cutoff] = 0
    out = np.fft.irfft(spec, n=n, axis=-1)
    return out[0] if squeezed else out


def fourier_resample(u: np.ndarray, n_out: int) -> np.ndarray:
    """Band-limited Fourier interpolation or truncation, with Nyquist splitting."""
    arr, squeezed = _as_batch(u)
    n_in = arr.shape[-1]
    if n_in == n_out:
        out = arr.copy()
        return out[0] if squeezed else out

    spec = np.fft.rfft(arr, axis=-1)
    spec_out = np.zeros(arr.shape[:-1] + (n_out // 2 + 1,), dtype=np.complex128)

    if n_out > n_in:
        spec_out[..., : spec.shape[-1]] = spec
        # A coarse Nyquist bin is a real cosine. On a longer grid it becomes an
        # ordinary mode, so the stored rFFT coefficient must be halved.
        if n_in % 2 == 0:
            spec_out[..., n_in // 2] *= 0.5
    else:
        n_keep = spec_out.shape[-1]
        spec_out[:] = spec[..., :n_keep]
        if n_out % 2 == 0:
            spec_out[..., -1] = spec_out[..., -1].real

    out = np.fft.irfft(spec_out, n=n_out, axis=-1) * (n_out / n_in)
    return out[0] if squeezed else out


def spectral_derivative(u: np.ndarray) -> np.ndarray:
    arr, squeezed = _as_batch(u)
    n = arr.shape[-1]
    k = integer_frequencies(n)
    deriv = np.fft.ifft(1j * 2.0 * np.pi * k * np.fft.fft(arr, axis=-1), axis=-1).real
    return deriv[0] if squeezed else deriv


def periodic_antiderivative(u: np.ndarray) -> np.ndarray:
    """Antiderivative of a zero-mean periodic field, shifted so I(x[0]) = 0."""
    arr, squeezed = _as_batch(u)
    n = arr.shape[-1]
    k = integer_frequencies(n)
    u_hat = np.fft.fft(arr, axis=-1)
    integ_hat = np.zeros_like(u_hat)
    mask = k != 0
    integ_hat[..., mask] = u_hat[..., mask] / (1j * 2.0 * np.pi * k[mask])
    integ = np.fft.ifft(integ_hat, axis=-1).real
    integ = integ - integ[..., :1]
    return integ[0] if squeezed else integ


def subsample(u: np.ndarray, n_out: int) -> np.ndarray:
    n_in = u.shape[-1]
    if n_in % n_out != 0:
        raise ValueError(f"Cannot stride from {n_in} to {n_out}")
    return np.asarray(u)[..., :: n_in // n_out]


def rms(u: np.ndarray) -> np.ndarray:
    arr = np.asarray(u, dtype=np.float64)
    return np.sqrt(np.mean(np.square(arr), axis=-1))
