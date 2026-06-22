"""Training and evaluation loops for the perturbation model."""

from dataclasses import dataclass
from typing import Optional

import torch
from torch.utils.data import DataLoader

from .data import PerturbationDataset
from .metrics import (
    mean_squared_error,
    no_change_baseline_mse,
    response_correlation,
)
from .model import PerturbationModel


@dataclass
class EvalResult:
    """Container for evaluation outputs.

    Attributes
    ----------
    mse:
        Mean squared error of the model on perturbed expression.
    baseline_mse:
        Mean squared error of the no change baseline.
    correlation:
        Pearson correlation between predicted and true response shift.
    """

    mse: float
    baseline_mse: float
    correlation: float

    @property
    def beats_baseline(self) -> bool:
        return self.mse < self.baseline_mse


def train_model(
    model: PerturbationModel,
    dataset: PerturbationDataset,
    epochs: int = 80,
    batch_size: int = 64,
    lr: float = 1e-2,
    weight_decay: float = 0.0,
    seed: int = 0,
    verbose: bool = False,
) -> PerturbationModel:
    """Train ``model`` on ``dataset`` to predict perturbed expression.

    The loss is the mean squared error between the predicted perturbed
    expression and the ground truth. Training is fully deterministic given
    the seed so tests are stable.
    """
    torch.manual_seed(seed)

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=lr, weight_decay=weight_decay
    )
    loss_fn = torch.nn.MSELoss()

    model.train()
    for epoch in range(epochs):
        epoch_loss = 0.0
        n_batches = 0
        for baseline, embedding, perturbed, _ in loader:
            optimizer.zero_grad()
            pred = model(baseline, embedding)
            loss = loss_fn(pred, perturbed)
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.item())
            n_batches += 1
        if verbose and (epoch % 10 == 0 or epoch == epochs - 1):
            print(f"epoch {epoch:3d}  loss {epoch_loss / max(1, n_batches):.5f}")

    return model


@torch.no_grad()
def evaluate(
    model: PerturbationModel, dataset: PerturbationDataset
) -> EvalResult:
    """Evaluate a trained model on a dataset.

    Returns the model MSE, the no change baseline MSE, and the correlation
    between the predicted and true response shifts.
    """
    model.eval()
    pred = model(dataset.baseline, dataset.pert_embedding)

    mse = mean_squared_error(pred, dataset.perturbed)
    baseline_mse = no_change_baseline_mse(dataset.baseline, dataset.perturbed)

    pred_shift = pred - dataset.baseline
    true_shift = dataset.perturbed - dataset.baseline
    corr = response_correlation(pred_shift, true_shift)

    return EvalResult(mse=mse, baseline_mse=baseline_mse, correlation=corr)
