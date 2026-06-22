"""Behavioural tests for training and evaluation.

These are the core claims of the project:

* On held out perturbations the trained model beats the no change baseline.
* The predicted response correlates with the ground truth response.
* This holds for both linear and nonlinear response functions.
"""

import torch

from src.data import make_synthetic_dataset, split_dataset
from src.metrics import (
    mean_squared_error,
    no_change_baseline_mse,
    response_correlation,
)
from src.model import PerturbationModel
from src.train import evaluate, train_model


def _build_and_train(nonlinear: bool, seed: int = 0):
    ds = make_synthetic_dataset(
        n_perturbations=40,
        cells_per_perturbation=30,
        n_genes=24,
        embed_dim=8,
        nonlinear=nonlinear,
        noise_std=0.05,
        seed=seed,
    )
    train, test = split_dataset(
        ds, holdout_frac=0.25, group_by_perturbation=True, seed=seed
    )
    model = PerturbationModel(n_genes=ds.n_genes, embed_dim=ds.embed_dim)
    model = train_model(model, train, epochs=80, lr=1e-2, seed=seed)
    return train, test, model


def test_beats_no_change_baseline_on_heldout_linear():
    train, test, model = _build_and_train(nonlinear=False, seed=0)
    res = evaluate(model, test)
    assert res.beats_baseline
    # Beating the baseline by a clear margin, not a rounding error.
    assert res.mse < 0.5 * res.baseline_mse


def test_response_correlates_with_truth_linear():
    train, test, model = _build_and_train(nonlinear=False, seed=0)
    res = evaluate(model, test)
    assert res.correlation > 0.6


def test_beats_no_change_baseline_on_heldout_nonlinear():
    train, test, model = _build_and_train(nonlinear=True, seed=1)
    res = evaluate(model, test)
    assert res.beats_baseline


def test_response_correlates_with_truth_nonlinear():
    train, test, model = _build_and_train(nonlinear=True, seed=1)
    res = evaluate(model, test)
    assert res.correlation > 0.4


def test_baseline_mse_is_the_no_change_error():
    # Sanity check that EvalResult.baseline_mse equals the explicit
    # no change baseline computed from the raw tensors.
    train, test, model = _build_and_train(nonlinear=False, seed=2)
    res = evaluate(model, test)
    explicit = no_change_baseline_mse(test.baseline, test.perturbed)
    assert abs(res.baseline_mse - explicit) < 1e-6


def test_training_reduces_train_error():
    ds = make_synthetic_dataset(
        n_perturbations=30, cells_per_perturbation=20, seed=3
    )
    train, _ = split_dataset(ds, group_by_perturbation=True, seed=3)
    model = PerturbationModel(n_genes=ds.n_genes, embed_dim=ds.embed_dim)

    before = evaluate(model, train).mse
    model = train_model(model, train, epochs=60, lr=1e-2, seed=3)
    after = evaluate(model, train).mse
    assert after < before


def test_correlation_is_bounded():
    a = torch.randn(50)
    assert -1.0 - 1e-9 <= response_correlation(a, a) <= 1.0 + 1e-9
    assert abs(response_correlation(a, a) - 1.0) < 1e-6
    assert abs(response_correlation(a, -a) + 1.0) < 1e-6


def test_zero_variance_correlation_is_zero():
    a = torch.zeros(10)
    b = torch.randn(10)
    assert response_correlation(a, b) == 0.0
