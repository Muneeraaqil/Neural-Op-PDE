"""Shared experiment constants and quick/full run presets."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


EQUATIONS = ("heat", "advection", "burgers")
NEURAL_MODELS = ("fno12", "fno24", "cnn")
CONTROL_MODELS = ("identity", "linear")
ALL_MODELS = NEURAL_MODELS + CONTROL_MODELS
ROUTES = ("stride", "filtered", "lifted", "matched", "native")
FAMILIES = ("smooth", "trainlike", "rough", "noisy")
FAMILY_BANDS = {
    "smooth": (1, 12),
    "trainlike": (1, 24),
    "rough": (1, 55),
    "noisy": (1, 24),
}

TRAIN_GRID = 64
REFERENCE_GRID = 1024
EVAL_GRIDS = (128, 256, 512)
FILTER_CUTOFF = 32  # keep |k| < 32; drops the 64-point Nyquist mode

HEAT_NU_T = 0.00018
ADVECTION_SHIFT = 0.173
BURGERS_VISCOSITY = 0.02
BURGERS_TIME = 0.08

FIELD_RMS = 0.5
NOISE_STD = 0.025
DATA_SEED = 20261227

FULL_SEEDS = (11, 23, 37, 41, 59)
FNO_WIDTH = 12
FNO_BLOCKS = 3
CNN_WIDTH = 32
CNN_KERNEL = 7
CNN_LAYERS = 5
LINEAR_MAX_MODE = 24

ADAMW_LR = 0.004
ADAMW_LR_MIN = 0.00015
ADAMW_WEIGHT_DECAY = 1e-4
BATCH_SIZE = 32
FULL_EPOCHS = 60

BOOTSTRAP_SAMPLES = 2000
BOOTSTRAP_SEED = 12345

LATENCY_GRID = 256
LATENCY_BATCH = 16
LATENCY_WARMUP = 4
LATENCY_REPS = 31
LATENCY_SEED = 11

SWEEP_FREQS = tuple(range(25, 64))
SWEEP_AMPLITUDE = 0.25
SWEEP_FIELDS = 32
SWEEP_ROUTES = ("stride", "filtered", "native")
SWEEP_MODEL = "fno24"


@dataclass(frozen=True)
class RunConfig:
    """Sizes and output locations for a full or quick run."""

    name: str
    quick: bool
    n_train: int
    n_val: int
    n_test: int
    epochs: int
    seeds: tuple[int, ...]
    grids: tuple[int, ...]
    families: tuple[str, ...]
    equations: tuple[str, ...]
    neural_models: tuple[str, ...]
    bootstrap_samples: int
    sweep_fields: int
    latency_reps: int
    latency_warmup: int
    root: Path

    @property
    def run_dir(self) -> Path:
        return self.root / ("smoke" if self.quick else "runs")

    @property
    def data_path(self) -> Path:
        return self.run_dir / "data.npz"

    @property
    def results_dir(self) -> Path:
        return self.run_dir / "results"


FULL = RunConfig(
    name="full",
    quick=False,
    n_train=256,
    n_val=64,
    n_test=64,
    epochs=FULL_EPOCHS,
    seeds=FULL_SEEDS,
    grids=EVAL_GRIDS,
    families=FAMILIES,
    equations=EQUATIONS,
    neural_models=NEURAL_MODELS,
    bootstrap_samples=BOOTSTRAP_SAMPLES,
    sweep_fields=SWEEP_FIELDS,
    latency_reps=LATENCY_REPS,
    latency_warmup=LATENCY_WARMUP,
    root=Path("."),
)

QUICK = RunConfig(
    name="quick",
    quick=True,
    n_train=64,
    n_val=16,
    n_test=16,
    epochs=2,
    seeds=(11,),
    grids=EVAL_GRIDS,
    families=FAMILIES,
    equations=EQUATIONS,
    neural_models=NEURAL_MODELS,
    bootstrap_samples=200,
    sweep_fields=8,
    latency_reps=7,
    latency_warmup=2,
    root=Path("."),
)


def get_config(quick: bool = False, root: Path | str | None = None) -> RunConfig:
    cfg = QUICK if quick else FULL
    if root is None:
        return cfg
    return RunConfig(**{**cfg.__dict__, "root": Path(root)})
