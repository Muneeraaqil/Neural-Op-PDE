"""Relative L2 errors, paired contrasts and bootstrap intervals."""

from __future__ import annotations

import numpy as np


def _stable_l2(arr: np.ndarray) -> np.ndarray:
    """L2 norm that rescales each field to avoid overflow on huge values."""
    arr = np.asarray(arr, dtype=np.float64)
    scale = np.max(np.abs(arr), axis=-1, keepdims=True)
    scale = np.maximum(scale, np.finfo(np.float64).tiny)
    scaled = arr / scale
    return np.squeeze(scale, axis=-1) * np.sqrt(np.sum(np.square(scaled), axis=-1))


# Targets whose L2 norm falls below this are treated as numerically zero.
# Relative error is then undefined; callers should use absolute L2 instead.
RELATIVE_L2_TARGET_FLOOR = 1e-12


def relative_l2(pred: np.ndarray, target: np.ndarray) -> np.ndarray:
    pred = np.asarray(pred, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    err = _stable_l2(pred - target)
    denom = _stable_l2(target)
    out = np.full(err.shape, np.nan, dtype=np.float64)
    defined = denom >= RELATIVE_L2_TARGET_FLOOR
    out[defined] = err[defined] / denom[defined]
    # A vanishing target with a vanishing error is an exact match.
    exact = (~defined) & (err < RELATIVE_L2_TARGET_FLOOR)
    out[exact] = 0.0
    return out


def absolute_l2(pred: np.ndarray, target: np.ndarray) -> np.ndarray:
    return _stable_l2(np.asarray(pred, dtype=np.float64) - np.asarray(target, dtype=np.float64))


def spatial_mean_abs_error(pred: np.ndarray, target: np.ndarray) -> np.ndarray:
    return np.abs(np.mean(pred, axis=-1) - np.mean(target, axis=-1))


def summarise_errors(errors: np.ndarray) -> dict[str, float]:
    """errors: (n_fits, n_fields) or (n_fields,)."""
    arr = np.asarray(errors, dtype=np.float64)
    if arr.ndim == 1:
        per_fit_mean = arr[None, :]
        field_mean = arr
    else:
        per_fit_mean = arr
        field_mean = arr.mean(axis=0)
    fit_means = per_fit_mean.mean(axis=1)
    return {
        "mean_rel_l2": float(fit_means.mean()),
        "std_rel_l2": float(fit_means.std(ddof=1)) if fit_means.size > 1 else 0.0,
        "p95_rel_l2": float(np.percentile(field_mean, 95)),
        "n_fits": int(fit_means.size),
        "n_fields": int(field_mean.size),
    }


def paired_bootstrap_interval(
    field_diffs: np.ndarray,
    n_samples: int,
    seed: int,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    diffs = np.asarray(field_diffs, dtype=np.float64)
    mean = float(diffs.mean())
    rng = np.random.default_rng(seed)
    n = diffs.size
    idx = rng.integers(0, n, size=(n_samples, n))
    means = diffs[idx].mean(axis=1)
    lo = float(np.quantile(means, alpha / 2.0))
    hi = float(np.quantile(means, 1.0 - alpha / 2.0))
    return mean, lo, hi
