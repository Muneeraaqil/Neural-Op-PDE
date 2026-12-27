"""Five observation routes from a fine grid onto a model and back."""

from __future__ import annotations

import numpy as np

from neuralop_pde.config import FILTER_CUTOFF, TRAIN_GRID
from neuralop_pde.spectral import fourier_resample, project_below


def stride_keep(u: np.ndarray, train_grid: int = TRAIN_GRID) -> np.ndarray:
    n = u.shape[-1]
    if n % train_grid != 0:
        raise ValueError(f"Grid {n} is not a multiple of {train_grid}")
    return u[..., :: n // train_grid]


def prepare_route(u_fine: np.ndarray, route: str, train_grid: int = TRAIN_GRID) -> tuple[np.ndarray, int]:
    """Return the array presented to the model and the execution grid."""
    n = u_fine.shape[-1]
    if route == "stride":
        return stride_keep(u_fine, train_grid), train_grid
    if route == "filtered":
        filtered = project_below(u_fine, FILTER_CUTOFF)
        return fourier_resample(filtered, train_grid), train_grid
    if route == "lifted":
        coarse = stride_keep(u_fine, train_grid)
        return fourier_resample(coarse, n), n
    if route == "matched":
        filtered = project_below(u_fine, FILTER_CUTOFF)
        coarse = fourier_resample(filtered, train_grid)
        return fourier_resample(coarse, n), n
    if route == "native":
        return np.asarray(u_fine, dtype=np.float64), n
    raise ValueError(f"Unknown route: {route}")


def score_prediction(pred: np.ndarray, route: str, n_score: int) -> np.ndarray:
    if pred.shape[-1] == n_score:
        return pred
    if route in {"stride", "filtered"}:
        return fourier_resample(pred, n_score)
    raise ValueError(f"Prediction length {pred.shape[-1]} does not match score grid {n_score}")
