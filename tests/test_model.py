"""Tests for the perturbation model architecture."""

import torch

from src.model import PerturbationModel


def test_forward_output_shape():
    model = PerturbationModel(n_genes=16, embed_dim=6)
    baseline = torch.randn(5, 16)
    emb = torch.randn(5, 6)
    out = model(baseline, emb)
    assert out.shape == (5, 16)


def test_untrained_model_is_near_no_change():
    # The final layer is initialised tiny, so an untrained model predicts a
    # shift close to zero and therefore stays close to the baseline.
    torch.manual_seed(0)
    model = PerturbationModel(n_genes=20, embed_dim=8)
    baseline = torch.randn(7, 20)
    emb = torch.randn(7, 8)
    out = model(baseline, emb)
    shift = out - baseline
    assert torch.mean(torch.abs(shift)).item() < 1e-2


def test_predict_shift_matches_forward():
    model = PerturbationModel(n_genes=12, embed_dim=4)
    baseline = torch.randn(3, 12)
    emb = torch.randn(3, 4)
    shift = model.predict_shift(baseline, emb)
    out = model(baseline, emb)
    assert torch.allclose(out, baseline + shift, atol=1e-6)


def test_gradients_flow():
    model = PerturbationModel(n_genes=10, embed_dim=4)
    baseline = torch.randn(4, 10)
    emb = torch.randn(4, 4)
    target = torch.randn(4, 10)
    out = model(baseline, emb)
    loss = torch.mean((out - target) ** 2)
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert len(grads) > 0
    assert any(torch.any(g != 0) for g in grads)
