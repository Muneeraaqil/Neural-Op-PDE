#!/usr/bin/env python3
"""Frequency sweep with a single cosine above the training band."""

from __future__ import annotations

import argparse
import csv

import numpy as np

from neuralop_pde.config import (
    DATA_SEED,
    REFERENCE_GRID,
    SWEEP_FREQS,
    SWEEP_MODEL,
    SWEEP_ROUTES,
    get_config,
)
from neuralop_pde.data import cosine_fields, load_dataset
from neuralop_pde.metrics import absolute_l2, relative_l2
from neuralop_pde.physics import solve
from neuralop_pde.predict import load_predictors
from neuralop_pde.spectral import subsample


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = get_config(quick=args.quick)
    if not cfg.data_path.exists():
        raise SystemExit(f"Missing {cfg.data_path}. Run train.py first.")
    load_dataset(cfg.data_path)  # fail early if the training dataset is unreadable
    cfg.results_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    grid = 256
    models = [SWEEP_MODEL, "linear"]
    for equation in cfg.equations:
        predictors = {name: load_predictors(cfg, equation, name) for name in models}
        for frequency in SWEEP_FREQS:
            rng = np.random.default_rng(DATA_SEED + 1000 * frequency + (0 if equation == "heat" else 17 if equation == "advection" else 31))
            inputs_ref = cosine_fields(rng, cfg.sweep_fields, REFERENCE_GRID, frequency)
            targets_ref = solve(equation, inputs_ref)
            inputs = subsample(inputs_ref, grid)
            targets = subsample(targets_ref, grid)
            for model_name, preds in predictors.items():
                for route in SWEEP_ROUTES:
                    rel_means = []
                    abs_means = []
                    target_norms = []
                    n_defined = []
                    for pred in preds:
                        yhat = pred.predict_route(inputs, route)
                        rel = relative_l2(yhat, targets)
                        defined = np.isfinite(rel)
                        n_defined.append(int(defined.sum()))
                        rel_means.append(float(rel[defined].mean()) if defined.any() else float("nan"))
                        abs_means.append(float(absolute_l2(yhat, targets).mean()))
                        target_norms.append(float(np.linalg.norm(targets, axis=-1).mean()))
                    rel_finite = [v for v in rel_means if np.isfinite(v)]
                    rows.append(
                        {
                            "equation": equation,
                            "frequency": frequency,
                            "model": model_name,
                            "route": route,
                            "n_fields": cfg.sweep_fields,
                            "n_fits": len(preds),
                            "n_rel_defined": int(np.min(n_defined)),
                            "mean_rel_l2": f"{float(np.mean(rel_finite)):.10f}" if rel_finite else "",
                            "std_rel_l2": f"{float(np.std(rel_finite, ddof=1) if len(rel_finite) > 1 else 0.0):.10f}" if rel_finite else "",
                            "mean_abs_l2": f"{float(np.mean(abs_means)):.10f}",
                            "mean_target_l2": f"{float(np.mean(target_norms)):.10f}",
                        }
                    )

    path = cfg.results_dir / "sweep.csv"
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "equation",
                "frequency",
                "model",
                "route",
                "n_fields",
                "n_fits",
                "n_rel_defined",
                "mean_rel_l2",
                "std_rel_l2",
                "mean_abs_l2",
                "mean_target_l2",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {path} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
