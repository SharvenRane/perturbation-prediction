"""Tests for synthetic data generation and splitting."""

import torch

from src.data import make_synthetic_dataset, split_dataset


def test_dataset_shapes_are_consistent():
    ds = make_synthetic_dataset(
        n_perturbations=10,
        cells_per_perturbation=12,
        n_genes=16,
        embed_dim=6,
        seed=1,
    )
    n = 10 * 12
    assert len(ds) == n
    assert ds.baseline.shape == (n, 16)
    assert ds.pert_embedding.shape == (n, 6)
    assert ds.perturbed.shape == (n, 16)
    assert ds.pert_id.shape == (n,)
    assert ds.n_genes == 16
    assert ds.embed_dim == 6


def test_perturbation_actually_changes_expression():
    # If the perturbation did nothing the response would be ~0. The linear
    # response operator should move expression by a non trivial amount.
    ds = make_synthetic_dataset(noise_std=0.0, seed=2)
    shift = ds.response
    assert torch.mean(torch.abs(shift)).item() > 0.05


def test_same_perturbation_has_same_embedding():
    ds = make_synthetic_dataset(
        n_perturbations=5, cells_per_perturbation=8, seed=3
    )
    for p in torch.unique(ds.pert_id):
        mask = ds.pert_id == p
        emb = ds.pert_embedding[mask]
        # All embeddings for one perturbation must be identical.
        assert torch.allclose(emb, emb[0:1].expand_as(emb))


def test_determinism_with_seed():
    a = make_synthetic_dataset(seed=7)
    b = make_synthetic_dataset(seed=7)
    assert torch.allclose(a.baseline, b.baseline)
    assert torch.allclose(a.perturbed, b.perturbed)


def test_grouped_split_holds_out_whole_perturbations():
    ds = make_synthetic_dataset(
        n_perturbations=20, cells_per_perturbation=10, seed=4
    )
    train, test = split_dataset(
        ds, holdout_frac=0.25, group_by_perturbation=True, seed=4
    )
    train_perts = set(train.pert_id.tolist())
    test_perts = set(test.pert_id.tolist())
    # No perturbation appears in both splits.
    assert train_perts.isdisjoint(test_perts)
    assert len(test_perts) >= 1
    assert len(train) + len(test) == len(ds)


def test_random_split_partitions_all_samples():
    ds = make_synthetic_dataset(
        n_perturbations=8, cells_per_perturbation=10, seed=5
    )
    train, test = split_dataset(
        ds, holdout_frac=0.3, group_by_perturbation=False, seed=5
    )
    assert len(train) + len(test) == len(ds)
    assert len(test) > 0
    assert len(train) > 0
