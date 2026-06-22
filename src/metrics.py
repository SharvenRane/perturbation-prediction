"""Evaluation metrics for perturbation prediction.

These are deliberately simple and dependency light so the tests can assert
clear behavioural properties:

* ``mean_squared_error``: prediction error against ground truth.
* ``no_change_baseline_mse``: the error of predicting no response at all
  (perturbed == baseline). A useful model must beat this.
* ``response_correlation``: Pearson correlation between the predicted shift
  and the true shift, pooled over all genes and samples.
"""

import torch


def mean_squared_error(pred: torch.Tensor, target: torch.Tensor) -> float:
    """Mean squared error over all elements."""
    return float(torch.mean((pred - target) ** 2).item())


def no_change_baseline_mse(
    baseline: torch.Tensor, perturbed: torch.Tensor
) -> float:
    """MSE of the trivial predictor that copies the baseline.

    This is the error you get if you assume the perturbation does nothing.
    """
    return mean_squared_error(baseline, perturbed)


def response_correlation(
    pred_shift: torch.Tensor, true_shift: torch.Tensor
) -> float:
    """Pearson correlation between predicted and true response shifts.

    Both tensors are flattened so the correlation is computed over every
    gene and every sample jointly. Returns a value in [-1, 1].
    """
    p = pred_shift.reshape(-1).double()
    t = true_shift.reshape(-1).double()
    p = p - p.mean()
    t = t - t.mean()
    denom = torch.sqrt(torch.sum(p**2) * torch.sum(t**2))
    if denom.item() == 0.0:
        return 0.0
    return float((torch.sum(p * t) / denom).item())
