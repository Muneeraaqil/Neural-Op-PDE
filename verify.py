#!/usr/bin/env python3
"""Sanity checks for solvers, aliasing, datasets and optional result files."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from neuralop_pde.config import FILTER_CUTOFF, REFERENCE_GRID, TRAIN_GRID, get_config
from neuralop_pde.data import sample_field
from neuralop_pde.physics import solve, solve_advection, solve_burgers, solve_heat
from neuralop_pde.spectral import fourier_resample, project_below, rms, subsample


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true")
    return parser.parse_args()


def check(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(f"VERIFY FAIL: {message}")
    print(f"ok  {message}")


def aliasing_counterexample() -> None:
    x = np.arange(TRAIN_GRID) / TRAIN_GRID
    a = np.cos(2.0 * np.pi * 59 * x)
    b = np.cos(2.0 * np.pi * 5 * x)
    check(np.max(np.abs(a - b)) < 1e-12, "cos(2π·59x) and cos(2π·5x) match on the 64-point grid")


def solver_checks() -> None:
    rng = np.random.default_rng(0)
    u0 = sample_field(rng, REFERENCE_GRID, 1, 24)
    heat = solve_heat(u0)
    check(heat.shape == u0.shape, "heat solver preserves shape")
    check(np.isfinite(heat).all(), "heat solution is finite")
    check(abs(heat.mean()) < 1e-12, "heat preserves the zero mean")

    shift = solve_advection(u0)
    check(np.isfinite(shift).all(), "advection solution is finite")
    # Translating right by 0.173 then left by 0.173 recovers the field.
    recovered = solve_advection(shift, shift=-0.173)
    rel = np.linalg.norm(recovered - u0) / np.linalg.norm(u0)
    check(rel < 1e-12, f"advection is invertible (rel L2 {rel:.3e})")

    burgers = solve_burgers(u0)
    check(np.isfinite(burgers).all(), "Burgers solution is finite")
    check(abs(burgers.mean()) < 1e-10, "Burgers preserves the zero mean")

    # Same trigonometric polynomial on 1024 and 2048 points.
    fine = fourier_resample(u0, 2048)
    burgers_1024 = solve_burgers(u0)
    burgers_2048 = subsample(solve_burgers(fine), 1024)
    rel_b = np.linalg.norm(burgers_1024 - burgers_2048) / np.linalg.norm(burgers_2048)
    print(f"    Burgers 1024 vs 2048 relative L2: {rel_b:.3e}")
    check(rel_b < 1e-10, "Burgers reference is stable under grid doubling")


def filter_checks() -> None:
    rng = np.random.default_rng(1)
    u = sample_field(rng, 256, 1, 55)
    filtered = project_below(u, FILTER_CUTOFF)
    spec = np.fft.rfft(filtered)
    freqs = np.fft.rfftfreq(256, d=1.0 / 256)
    check(np.max(np.abs(spec[freqs >= FILTER_CUTOFF])) < 1e-10, "projection removes modes at and above 32")
    coarse = fourier_resample(filtered, 64)
    lifted = fourier_resample(coarse, 256)
    rel = np.linalg.norm(lifted - filtered) / np.linalg.norm(filtered)
    check(rel < 1e-12, f"filtered 64-point samples interpolate back to the projection (rel L2 {rel:.3e})")


def data_checks() -> None:
    rng = np.random.default_rng(2)
    field = sample_field(rng, 1024, 1, 24)
    check(abs(field.mean()) < 1e-12, "generated fields are zero-mean")
    check(abs(float(rms(field)) - 0.5) < 1e-12, "generated fields have RMS 0.5")
    spec = np.fft.rfft(field)
    freqs = np.fft.rfftfreq(1024, d=1.0 / 1024)
    check(np.max(np.abs(spec[freqs > 24])) < 1e-10, "training-band fields contain no modes above 24")


def result_checks(quick: bool) -> None:
    cfg = get_config(quick=quick)
    results = cfg.results_dir
    if not results.exists():
        print(f"skip result files; {results} is absent")
        return
    scores = results / "scores.csv"
    if scores.exists():
        with scores.open() as handle:
            rows = list(csv.DictReader(handle))
        check(len(rows) > 0, f"scores.csv has {len(rows)} rows")
        bad = []
        for row in rows:
            raw = row["mean_rel_l2"]
            if raw == "":
                bad.append(row)
                continue
            value = float(raw)
            if (not np.isfinite(value)) or value < 0.0:
                bad.append(row)
        check(len(bad) == 0, f"scores.csv errors are finite and non-negative ({len(rows)} rows)")
    sweep = results / "sweep.csv"
    if sweep.exists():
        with sweep.open() as handle:
            rows = list(csv.DictReader(handle))
        check(len(rows) > 0, f"sweep.csv has {len(rows)} rows")
        if rows and "mean_abs_l2" in rows[0]:
            bad_abs = [row for row in rows if not np.isfinite(float(row["mean_abs_l2"]))]
            check(len(bad_abs) == 0, "sweep.csv absolute errors are finite")


def main() -> None:
    args = parse_args()
    aliasing_counterexample()
    solver_checks()
    filter_checks()
    data_checks()
    result_checks(args.quick)
    print("verify.py: all checks passed")


if __name__ == "__main__":
    main()
