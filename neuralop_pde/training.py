"""Training loop, checkpointing and control-model fitting."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
from neuralop_pde.config import (
    ADAMW_LR,
    ADAMW_LR_MIN,
    ADAMW_WEIGHT_DECAY,
    BATCH_SIZE,
    RunConfig,
)
from neuralop_pde.data import training_pairs
from neuralop_pde.metrics import relative_l2
from neuralop_pde.models import (
    IdentityModel,
    build_neural_model,
    count_parameters,
    fit_linear_spectral,
)


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def fit_dir(cfg: RunConfig, equation: str, model: str, seed: int | None = None) -> Path:
    if seed is None:
        return cfg.run_dir / equation / model
    return cfg.run_dir / equation / model / f"seed{seed}"


@torch.no_grad()
def evaluate_torch(model: torch.nn.Module, inputs: np.ndarray, targets: np.ndarray) -> float:
    model.eval()
    pred = model(torch.tensor(inputs, dtype=torch.float32)).cpu().numpy()
    return float(relative_l2(pred, targets).mean())


def train_neural(
    cfg: RunConfig,
    dataset: dict[str, np.ndarray],
    equation: str,
    model_name: str,
    seed: int,
) -> dict:
    set_seed(seed)
    train_x, train_y = training_pairs(dataset, equation, "train")
    val_x, val_y = training_pairs(dataset, equation, "val")
    model = build_neural_model(model_name)
    opt = torch.optim.AdamW(model.parameters(), lr=ADAMW_LR, weight_decay=ADAMW_WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs, eta_min=ADAMW_LR_MIN)
    train_x_t = torch.tensor(train_x, dtype=torch.float32)
    train_y_t = torch.tensor(train_y, dtype=torch.float32)
    generator = torch.Generator()
    generator.manual_seed(seed)
    n_train = train_x_t.shape[0]

    history = []
    best_val = float("inf")
    best_epoch = 0
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    t0 = time.perf_counter()
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        losses = []
        perm = torch.randperm(n_train, generator=generator)
        for start in range(0, n_train, BATCH_SIZE):
            idx = perm[start : start + BATCH_SIZE]
            xb = train_x_t[idx]
            yb = train_y_t[idx]
            opt.zero_grad(set_to_none=True)
            pred = model(xb)
            loss = torch.mean((pred - yb) ** 2)
            loss.backward()
            opt.step()
            losses.append(float(loss.item()))
        sched.step()
        val_err = evaluate_torch(model, val_x, val_y)
        row = {
            "epoch": epoch,
            "train_mse": float(np.mean(losses)),
            "val_rel_l2": val_err,
            "lr": float(sched.get_last_lr()[0]),
        }
        history.append(row)
        if val_err < best_val:
            best_val = val_err
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    elapsed = time.perf_counter() - t0

    out = fit_dir(cfg, equation, model_name, seed)
    out.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_name": model_name,
            "equation": equation,
            "seed": seed,
            "state_dict": best_state,
            "best_epoch": best_epoch,
            "val_rel_l2": best_val,
            "n_params": count_parameters(model),
            "train_seconds": elapsed,
        },
        out / "best.pt",
    )
    (out / "history.json").write_text(json.dumps(history, indent=2))
    return {
        "equation": equation,
        "model": model_name,
        "seed": seed,
        "n_params": count_parameters(model),
        "best_epoch": best_epoch,
        "val_rel_l2": best_val,
        "train_seconds": elapsed,
    }


def fit_controls(cfg: RunConfig, dataset: dict[str, np.ndarray], equation: str) -> list[dict]:
    train_x, train_y = training_pairs(dataset, equation, "train")
    val_x, val_y = training_pairs(dataset, equation, "val")
    rows = []

    t0 = time.perf_counter()
    linear = fit_linear_spectral(train_x, train_y)
    linear_time = time.perf_counter() - t0
    linear_val = float(relative_l2(linear.predict(val_x), val_y).mean())
    out = fit_dir(cfg, equation, "linear")
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "multipliers.npz", multipliers=linear.multipliers)
    rows.append(
        {
            "equation": equation,
            "model": "linear",
            "seed": 0,
            "n_params": linear.n_params,
            "best_epoch": 0,
            "val_rel_l2": linear_val,
            "train_seconds": linear_time,
        }
    )

    identity = IdentityModel()
    ident_val = float(relative_l2(identity.predict(val_x), val_y).mean())
    ident_dir = fit_dir(cfg, equation, "identity")
    ident_dir.mkdir(parents=True, exist_ok=True)
    (ident_dir / "identity.json").write_text(json.dumps({"model": "identity"}))
    rows.append(
        {
            "equation": equation,
            "model": "identity",
            "seed": 0,
            "n_params": 0,
            "best_epoch": 0,
            "val_rel_l2": ident_val,
            "train_seconds": 0.0,
        }
    )
    return rows


def load_torch_model(path: Path) -> tuple[torch.nn.Module, dict]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    model = build_neural_model(payload["model_name"])
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model, payload
