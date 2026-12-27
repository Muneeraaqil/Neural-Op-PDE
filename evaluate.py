#!/usr/bin/env python3
"""Evaluate trained models on the five observation routes."""

from __future__ import annotations

import argparse

from neuralop_pde.config import get_config
from neuralop_pde.evaluation import evaluate_suite
from neuralop_pde.predict import checkpoint_exists


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="Evaluate the quick smoke run")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = get_config(quick=args.quick)
    if not cfg.data_path.exists():
        raise SystemExit(f"Missing {cfg.data_path}. Run train.py first.")
    missing = []
    for equation in cfg.equations:
        for model in list(cfg.neural_models) + ["identity", "linear"]:
            if not checkpoint_exists(cfg, equation, model):
                missing.append(f"{equation}/{model}")
    if missing:
        raise SystemExit("Missing fits: " + ", ".join(missing))
    paths = evaluate_suite(cfg)
    for name, path in paths.items():
        print(f"Wrote {name}: {path}")


if __name__ == "__main__":
    main()
