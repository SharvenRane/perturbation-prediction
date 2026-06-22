"""Perturbation prediction package.

Predict cellular expression response to perturbations from a baseline
expression profile and a perturbation embedding.
"""

from .data import (
    PerturbationDataset,
    make_synthetic_dataset,
    split_dataset,
)
from .model import PerturbationModel
from .train import train_model, evaluate
from .metrics import (
    mean_squared_error,
    no_change_baseline_mse,
    response_correlation,
)

__all__ = [
    "PerturbationDataset",
    "make_synthetic_dataset",
    "split_dataset",
    "PerturbationModel",
    "train_model",
    "evaluate",
    "mean_squared_error",
    "no_change_baseline_mse",
    "response_correlation",
]
