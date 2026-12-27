"""Full evaluation, paired contrasts, latency and CSV export."""

from __future__ import annotations

import csv
import platform
import time
from pathlib import Path

import numpy as np
import torch

from neuralop_pde.config import (
    LATENCY_BATCH,
    LATENCY_GRID,
    LATENCY_SEED,
    ROUTES,
    RunConfig,
)
from neuralop_pde.data import grid_view, load_dataset
from neuralop_pde.metrics import (
    paired_bootstrap_interval,
    relative_l2,
    spatial_mean_abs_error,
    summarise_errors,
)
from neuralop_pde.predict import Predictor, load_predictors


def environment_text() -> str:
    lines = [
        f"python: {platform.python_version()}",
        f"numpy: {np.__version__}",
        f"torch: {torch.__version__}",
        f"platform: {platform.platform()}",
        f"machine: {platform.machine()}",
        f"processor: {platform.processor()}",
        f"torch_threads: {torch.get_num_threads()}",
    ]
    return "\n".join(lines) + "\n"


def _write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def evaluate_suite(cfg: RunConfig) -> dict[str, Path]:
    dataset = load_dataset(cfg.data_path)
    results_dir = cfg.results_dir
    results_dir.mkdir(parents=True, exist_ok=True)

    score_rows: list[dict] = []
    contrast_rows: list[dict] = []
    observations: dict[str, np.ndarray] = {}

    models = list(cfg.neural_models) + ["identity", "linear"]
    for equation in cfg.equations:
        predictors = {name: load_predictors(cfg, equation, name) for name in models}
        for family in cfg.families:
            inputs_ref = dataset[f"{equation}/test-{family}/inputs_ref"]
            targets_ref = dataset[f"{equation}/test-{family}/targets_ref"]
            for grid in cfg.grids:
                inputs = grid_view(inputs_ref, grid)
                targets = grid_view(targets_ref, grid)
                route_errors: dict[tuple[str, str], np.ndarray] = {}
                for model_name, preds in predictors.items():
                    for route in ROUTES:
                        fit_errors = []
                        fit_means = []
                        for pred in preds:
                            yhat = pred.predict_route(inputs, route)
                            err = relative_l2(yhat, targets)
                            fit_errors.append(err)
                            fit_means.append(spatial_mean_abs_error(yhat, targets))
                        err_arr = np.stack(fit_errors, axis=0)
                        mean_arr = np.stack(fit_means, axis=0)
                        key = f"{equation}|{model_name}|{family}|{grid}|{route}"
                        observations[f"rel_l2/{key}"] = err_arr
                        observations[f"spatial_mean/{key}"] = mean_arr
                        summary = summarise_errors(err_arr)
                        score_rows.append(
                            {
                                "equation": equation,
                                "model": model_name,
                                "family": family,
                                "grid": grid,
                                "route": route,
                                "n_fits": summary["n_fits"],
                                "n_fields": summary["n_fields"],
                                "mean_rel_l2": f"{summary['mean_rel_l2']:.10f}",
                                "std_rel_l2": f"{summary['std_rel_l2']:.10f}",
                                "p95_rel_l2": f"{summary['p95_rel_l2']:.10f}",
                                "mean_spatial_mean_abs": f"{float(mean_arr.mean()):.10f}",
                            }
                        )
                        route_errors[(model_name, route)] = err_arr

                for model_name in cfg.neural_models:
                    for i, route_a in enumerate(ROUTES):
                        for route_b in ROUTES[i + 1 :]:
                            err_a = route_errors[(model_name, route_a)].mean(axis=0)
                            err_b = route_errors[(model_name, route_b)].mean(axis=0)
                            diffs = err_a - err_b
                            mean, lo, hi = paired_bootstrap_interval(
                                diffs, cfg.bootstrap_samples, BOOTSTRAP_SEED_FOR(equation, model_name, family, grid, route_a, route_b)
                            )
                            wins = int(np.sum(err_a < err_b))
                            contrast_rows.append(
                                {
                                    "equation": equation,
                                    "model": model_name,
                                    "family": family,
                                    "grid": grid,
                                    "route_a": route_a,
                                    "route_b": route_b,
                                    "mean_diff": f"{mean:.10f}",
                                    "ci95_low": f"{lo:.10f}",
                                    "ci95_high": f"{hi:.10f}",
                                    "field_wins_a": wins,
                                    "n_fields": int(diffs.size),
                                }
                            )

    scores_path = results_dir / "scores.csv"
    contrasts_path = results_dir / "contrasts.csv"
    _write_csv(
        scores_path,
        score_rows,
        [
            "equation",
            "model",
            "family",
            "grid",
            "route",
            "n_fits",
            "n_fields",
            "mean_rel_l2",
            "std_rel_l2",
            "p95_rel_l2",
            "mean_spatial_mean_abs",
        ],
    )
    _write_csv(
        contrasts_path,
        contrast_rows,
        [
            "equation",
            "model",
            "family",
            "grid",
            "route_a",
            "route_b",
            "mean_diff",
            "ci95_low",
            "ci95_high",
            "field_wins_a",
            "n_fields",
        ],
    )
    obs_path = results_dir / "observations.npz"
    np.savez_compressed(obs_path, **observations)
    latency_path = measure_latency(cfg, dataset, predictors_cache=None)
    env_path = results_dir / "environment.txt"
    env_path.write_text(
        environment_text()
        + "latency_torch_threads: 1\n"
        + f"run: {cfg.name}\n"
    )
    return {
        "scores": scores_path,
        "contrasts": contrasts_path,
        "observations": obs_path,
        "environment": env_path,
        "latency": latency_path,
    }


def BOOTSTRAP_SEED_FOR(*parts: object) -> int:
    text = "|".join(str(p) for p in parts)
    return 10007 + sum((i + 1) * ord(ch) for i, ch in enumerate(text))


def _time_route(predictor: Predictor, batch: np.ndarray, route: str, warmup: int, reps: int) -> np.ndarray:
    for _ in range(warmup):
        predictor.predict_route(batch, route)
    timings = []
    for _ in range(reps):
        t0 = time.perf_counter()
        predictor.predict_route(batch, route)
        timings.append((time.perf_counter() - t0) * 1000.0)
    return np.asarray(timings, dtype=np.float64)


def measure_latency(cfg: RunConfig, dataset: dict[str, np.ndarray] | None = None, predictors_cache=None) -> Path:
    if dataset is None:
        dataset = load_dataset(cfg.data_path)
    torch.set_num_threads(1)
    rows = []
    raw = {}
    grid = LATENCY_GRID if LATENCY_GRID in cfg.grids or not cfg.quick else cfg.grids[0]
    if LATENCY_GRID in cfg.grids:
        grid = LATENCY_GRID
    models = list(cfg.neural_models) + ["identity", "linear"]
    for equation in cfg.equations:
        inputs = grid_view(dataset[f"{equation}/test-trainlike/inputs_ref"], grid)[:LATENCY_BATCH]
        if inputs.shape[0] < LATENCY_BATCH:
            reps_needed = int(np.ceil(LATENCY_BATCH / inputs.shape[0]))
            inputs = np.concatenate([inputs] * reps_needed, axis=0)[:LATENCY_BATCH]
        for model_name in models:
            predictor = load_predictors(cfg, equation, model_name)[0]
            # Interleave routes across repetitions after per-route warmup.
            for route in ROUTES:
                for _ in range(cfg.latency_warmup):
                    predictor.predict_route(inputs, route)
            timings = {route: [] for route in ROUTES}
            rng = np.random.default_rng(LATENCY_SEED)
            for _ in range(cfg.latency_reps):
                order = list(ROUTES)
                rng.shuffle(order)
                for route in order:
                    t0 = time.perf_counter()
                    predictor.predict_route(inputs, route)
                    timings[route].append((time.perf_counter() - t0) * 1000.0)
            for route in ROUTES:
                arr = np.asarray(timings[route], dtype=np.float64)
                raw[f"{equation}|{model_name}|{route}"] = arr
                rows.append(
                    {
                        "equation": equation,
                        "model": model_name,
                        "route": route,
                        "grid": grid,
                        "batch_size": int(inputs.shape[0]),
                        "median_ms": f"{float(np.median(arr)):.6f}",
                        "p90_ms": f"{float(np.percentile(arr, 90)):.6f}",
                        "n_reps": cfg.latency_reps,
                    }
                )
    path = cfg.results_dir / "latency.csv"
    _write_csv(
        path,
        rows,
        ["equation", "model", "route", "grid", "batch_size", "median_ms", "p90_ms", "n_reps"],
    )
    raw_path = cfg.results_dir / "latency_raw.npz"
    np.savez_compressed(raw_path, **raw)
    return path


def write_fits_csv(cfg: RunConfig, rows: list[dict]) -> Path:
    path = cfg.results_dir / "fits.csv"
    cfg.results_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(
        path,
        [
            {
                "equation": r["equation"],
                "model": r["model"],
                "seed": r["seed"],
                "n_params": r["n_params"],
                "best_epoch": r["best_epoch"],
                "val_rel_l2": f"{r['val_rel_l2']:.10f}",
                "train_seconds": f"{r['train_seconds']:.4f}",
            }
            for r in rows
        ],
        ["equation", "model", "seed", "n_params", "best_epoch", "val_rel_l2", "train_seconds"],
    )
    return path
