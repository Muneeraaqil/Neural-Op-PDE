#!/usr/bin/env python3
"""Train neural operators and fit the linear / identity controls."""

from __future__ import annotations

import argparse
import json

import torch

from neuralop_pde.config import get_config
from neuralop_pde.data import generate_dataset, save_dataset
from neuralop_pde.evaluation import write_fits_csv
from neuralop_pde.training import fit_controls, train_neural


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="Small CPU smoke run")
    parser.add_argument("--equation", choices=["heat", "advection", "burgers"], default=None)
    parser.add_argument("--seed", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = get_config(quick=args.quick)
    torch.set_num_threads(max(1, torch.get_num_threads()))
    cfg.run_dir.mkdir(parents=True, exist_ok=True)

    print(f"Generating {cfg.name} dataset -> {cfg.data_path}")
    dataset = generate_dataset(cfg)
    save_dataset(cfg.data_path, dataset)

    equations = (args.equation,) if args.equation else cfg.equations
    seeds = (args.seed,) if args.seed is not None else cfg.seeds
    fit_rows = []
    for equation in equations:
        print(f"Fitting controls for {equation}")
        fit_rows.extend(fit_controls(cfg, dataset, equation))
        for model_name in cfg.neural_models:
            for seed in seeds:
                print(f"Training {equation} {model_name} seed {seed}")
                row = train_neural(cfg, dataset, equation, model_name, seed)
                fit_rows.append(row)
                print(
                    f"  best epoch {row['best_epoch']}  "
                    f"val rel L2 {row['val_rel_l2']:.4%}  "
                    f"{row['train_seconds']:.1f}s"
                )

    fits_path = write_fits_csv(cfg, fit_rows)
    meta = {
        "config": cfg.name,
        "equations": list(equations),
        "seeds": list(seeds),
        "n_fits": len(fit_rows),
    }
    (cfg.run_dir / "train_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"Wrote {fits_path}")


if __name__ == "__main__":
    main()
