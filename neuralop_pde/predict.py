"""Unified prediction for neural and control models."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from neuralop_pde.config import RunConfig
from neuralop_pde.models import IdentityModel, LinearSpectralModel
from neuralop_pde.routes import prepare_route, score_prediction
from neuralop_pde.training import fit_dir, load_torch_model


class Predictor:
    def __init__(self, kind: str, model, seed: int) -> None:
        self.kind = kind
        self.model = model
        self.seed = seed

    def predict_array(self, u: np.ndarray) -> np.ndarray:
        if self.kind == "neural":
            with torch.no_grad():
                tensor = torch.tensor(np.asarray(u, dtype=np.float32), dtype=torch.float32)
                if tensor.ndim == 1:
                    tensor = tensor.unsqueeze(0)
                    out = self.model(tensor).cpu().numpy()[0]
                else:
                    out = self.model(tensor).cpu().numpy()
            return np.asarray(out, dtype=np.float64)
        return self.model.predict(u)

    def predict_route(self, u_fine: np.ndarray, route: str) -> np.ndarray:
        prepared, _ = prepare_route(u_fine, route)
        pred = self.predict_array(prepared)
        return score_prediction(pred, route, u_fine.shape[-1])


def load_predictors(cfg: RunConfig, equation: str, model_name: str) -> list[Predictor]:
    if model_name == "identity":
        return [Predictor("control", IdentityModel(), 0)]
    if model_name == "linear":
        path = fit_dir(cfg, equation, "linear") / "multipliers.npz"
        multipliers = np.load(path)["multipliers"]
        return [Predictor("control", LinearSpectralModel(multipliers), 0)]
    predictors = []
    for seed in cfg.seeds:
        path = fit_dir(cfg, equation, model_name, seed) / "best.pt"
        model, _ = load_torch_model(path)
        predictors.append(Predictor("neural", model, seed))
    return predictors


def checkpoint_exists(cfg: RunConfig, equation: str, model_name: str) -> bool:
    if model_name == "identity":
        return (fit_dir(cfg, equation, "identity") / "identity.json").exists()
    if model_name == "linear":
        return (fit_dir(cfg, equation, "linear") / "multipliers.npz").exists()
    return all((fit_dir(cfg, equation, model_name, seed) / "best.pt").exists() for seed in cfg.seeds)
