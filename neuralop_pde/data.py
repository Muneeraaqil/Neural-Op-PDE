"""Synthetic periodic fields, datasets and the cosine aliasing sweep."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from neuralop_pde.config import (
    DATA_SEED,
    FAMILY_BANDS,
    FIELD_RMS,
    NOISE_STD,
    REFERENCE_GRID,
    SWEEP_AMPLITUDE,
    TRAIN_GRID,
    RunConfig,
)
from neuralop_pde.physics import solve
from neuralop_pde.spectral import rms, subsample


def sample_field(
    rng: np.random.Generator,
    n: int,
    kmin: int,
    kmax: int,
    target_rms: float = FIELD_RMS,
) -> np.ndarray:
    """Real field with complex Gaussian modes scaled by 1/sqrt(k), then RMS-normalised."""
    spec = np.zeros(n // 2 + 1, dtype=np.complex128)
    for k in range(kmin, kmax + 1):
        scale = 1.0 / np.sqrt(k)
        spec[k] = scale * (rng.normal() + 1j * rng.normal()) / np.sqrt(2.0)
    field = np.fft.irfft(spec, n=n)
    field = field - field.mean()
    scale = target_rms / float(rms(field))
    return field * scale


def sample_fields(
    rng: np.random.Generator,
    n_fields: int,
    n: int,
    kmin: int,
    kmax: int,
) -> np.ndarray:
    return np.stack([sample_field(rng, n, kmin, kmax) for _ in range(n_fields)], axis=0)


def cosine_fields(
    rng: np.random.Generator,
    n_fields: int,
    n: int,
    frequency: int,
    amplitude: float = SWEEP_AMPLITUDE,
) -> np.ndarray:
    phases = rng.uniform(0.0, 2.0 * np.pi, size=n_fields)
    x = np.arange(n, dtype=np.float64) / n
    return amplitude * np.cos(2.0 * np.pi * frequency * x[None, :] + phases[:, None])


def _family_seed(base: int, equation: str, split: str) -> int:
    key = f"{base}:{equation}:{split}".encode()
    return int.from_bytes(key.ljust(8, b"\0")[:8], "little") % (2**32 - 1)


def build_split(
    equation: str,
    n_fields: int,
    kmin: int,
    kmax: int,
    seed: int,
    noisy: bool = False,
    n_ref: int = REFERENCE_GRID,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    clean = sample_fields(rng, n_fields, n_ref, kmin, kmax)
    targets = solve(equation, clean)
    inputs = clean.copy()
    if noisy:
        noise = rng.normal(0.0, NOISE_STD, size=clean.shape)
        inputs = clean + noise
    return {
        "inputs_ref": inputs.astype(np.float64),
        "targets_ref": targets.astype(np.float64),
        "clean_inputs_ref": clean.astype(np.float64),
    }


def generate_dataset(cfg: RunConfig) -> dict[str, np.ndarray]:
    arrays: dict[str, np.ndarray] = {}
    for equation in cfg.equations:
        train = build_split(
            equation, cfg.n_train, 1, 24, _family_seed(DATA_SEED, equation, "train")
        )
        val = build_split(
            equation, cfg.n_val, 1, 24, _family_seed(DATA_SEED, equation, "val")
        )
        for key, payload in (("train", train), ("val", val)):
            for name, value in payload.items():
                arrays[f"{equation}/{key}/{name}"] = value
        for family in cfg.families:
            kmin, kmax = FAMILY_BANDS[family]
            split = build_split(
                equation,
                cfg.n_test,
                kmin,
                kmax,
                _family_seed(DATA_SEED, equation, f"test-{family}"),
                noisy=(family == "noisy"),
            )
            for name, value in split.items():
                arrays[f"{equation}/test-{family}/{name}"] = value
    return arrays


def save_dataset(path: Path, arrays: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)


def load_dataset(path: Path) -> dict[str, np.ndarray]:
    with np.load(path) as handle:
        return {key: handle[key] for key in handle.files}


def grid_view(array_ref: np.ndarray, n: int) -> np.ndarray:
    return subsample(array_ref, n)


def training_pairs(dataset: dict[str, np.ndarray], equation: str, split: str) -> tuple[np.ndarray, np.ndarray]:
    inputs = grid_view(dataset[f"{equation}/{split}/inputs_ref"], TRAIN_GRID)
    targets = grid_view(dataset[f"{equation}/{split}/targets_ref"], TRAIN_GRID)
    return inputs, targets
