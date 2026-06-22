"""Synthetic perturbation data generation.

We model a population of cells. Each cell has a baseline gene expression
vector. A perturbation (for example a gene knockout or a small molecule)
acts on the cell and shifts its expression to a perturbed state. Every
perturbation is represented by a fixed embedding vector. The ground truth
response is a function of both the baseline expression and the perturbation
embedding.

The response can be linear or nonlinear in the inputs, controlled by the
``nonlinear`` flag. Because we generate the data from a known function we
can later check that a trained model recovers the response and beats a
trivial no change baseline.
"""

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset


@dataclass
class PerturbationDataset(Dataset):
    """A dataset of (baseline, perturbation embedding) -> perturbed pairs.

    Attributes
    ----------
    baseline:
        Baseline expression, shape (n_samples, n_genes).
    pert_embedding:
        Perturbation embedding for each sample, shape (n_samples, embed_dim).
    perturbed:
        Ground truth perturbed expression, shape (n_samples, n_genes).
    pert_id:
        Integer id of the perturbation applied to each sample, shape
        (n_samples,). Useful for grouped train/test splits so that a
        perturbation seen at test time is genuinely held out.
    """

    baseline: torch.Tensor
    pert_embedding: torch.Tensor
    perturbed: torch.Tensor
    pert_id: torch.Tensor

    def __post_init__(self) -> None:
        n = self.baseline.shape[0]
        assert self.pert_embedding.shape[0] == n
        assert self.perturbed.shape[0] == n
        assert self.pert_id.shape[0] == n

    def __len__(self) -> int:
        return self.baseline.shape[0]

    def __getitem__(self, idx: int):
        return (
            self.baseline[idx],
            self.pert_embedding[idx],
            self.perturbed[idx],
            self.pert_id[idx],
        )

    @property
    def n_genes(self) -> int:
        return self.baseline.shape[1]

    @property
    def embed_dim(self) -> int:
        return self.pert_embedding.shape[1]

    @property
    def response(self) -> torch.Tensor:
        """The true shift perturbed - baseline."""
        return self.perturbed - self.baseline


def make_synthetic_dataset(
    n_perturbations: int = 40,
    cells_per_perturbation: int = 30,
    n_genes: int = 24,
    embed_dim: int = 8,
    nonlinear: bool = False,
    noise_std: float = 0.05,
    seed: int = 0,
) -> PerturbationDataset:
    """Generate a synthetic perturbation response dataset.

    Each perturbation ``p`` has an embedding ``e_p``. The response shift
    applied to a baseline ``x`` is

        linear:     delta = W @ e_p
        nonlinear:  delta = W @ e_p + V @ tanh(U @ x) * g(e_p)

    where the linear part depends only on the perturbation and the
    nonlinear part couples baseline state with the perturbation. The
    perturbed expression is ``x + delta + noise``. The matrices are fixed
    for a given seed so the mapping is deterministic and learnable.

    Parameters
    ----------
    n_perturbations:
        Number of distinct perturbations.
    cells_per_perturbation:
        Number of cells (baseline draws) per perturbation.
    n_genes:
        Dimension of the expression vector.
    embed_dim:
        Dimension of the perturbation embedding.
    nonlinear:
        If True the response also depends on the baseline state.
    noise_std:
        Standard deviation of additive Gaussian observation noise.
    seed:
        Random seed for reproducibility.
    """
    rng = np.random.default_rng(seed)

    # Fixed perturbation embeddings, one per perturbation.
    pert_table = rng.normal(0.0, 1.0, size=(n_perturbations, embed_dim))

    # Ground truth response operators.
    W = rng.normal(0.0, 1.0, size=(n_genes, embed_dim)) / np.sqrt(embed_dim)
    U = rng.normal(0.0, 1.0, size=(n_genes, n_genes)) / np.sqrt(n_genes)
    V = rng.normal(0.0, 1.0, size=(n_genes, n_genes)) / np.sqrt(n_genes)
    gate = rng.normal(0.0, 1.0, size=(embed_dim,)) / np.sqrt(embed_dim)

    baselines = []
    embeddings = []
    perturbed = []
    pert_ids = []

    for p in range(n_perturbations):
        e = pert_table[p]
        # Baseline expression per cell: a shared cell-state mean plus per
        # cell variation. Baselines are independent of the perturbation.
        x = rng.normal(0.0, 1.0, size=(cells_per_perturbation, n_genes))

        linear_delta = x * 0.0 + (W @ e)  # broadcast (n_genes,)
        if nonlinear:
            # Scalar gate that depends on the perturbation embedding.
            g = np.tanh(e @ gate)
            hidden = np.tanh(x @ U.T)  # (cells, n_genes)
            nonlinear_delta = g * (hidden @ V.T)
            delta = linear_delta + nonlinear_delta
        else:
            delta = linear_delta

        noise = rng.normal(0.0, noise_std, size=x.shape)
        y = x + delta + noise

        baselines.append(x)
        embeddings.append(np.repeat(e[None, :], cells_per_perturbation, axis=0))
        perturbed.append(y)
        pert_ids.append(np.full(cells_per_perturbation, p, dtype=np.int64))

    baseline = np.concatenate(baselines, axis=0).astype(np.float32)
    embedding = np.concatenate(embeddings, axis=0).astype(np.float32)
    perturbed_arr = np.concatenate(perturbed, axis=0).astype(np.float32)
    pert_id = np.concatenate(pert_ids, axis=0)

    return PerturbationDataset(
        baseline=torch.from_numpy(baseline),
        pert_embedding=torch.from_numpy(embedding),
        perturbed=torch.from_numpy(perturbed_arr),
        pert_id=torch.from_numpy(pert_id),
    )


def split_dataset(
    dataset: PerturbationDataset,
    holdout_frac: float = 0.25,
    group_by_perturbation: bool = True,
    seed: int = 0,
) -> Tuple[PerturbationDataset, PerturbationDataset]:
    """Split a dataset into train and test parts.

    When ``group_by_perturbation`` is True the split holds out whole
    perturbations, so test perturbations are never seen during training.
    This is the meaningful generalization test for this problem. When
    False the split is a plain random split over cells.
    """
    n = len(dataset)
    rng = np.random.default_rng(seed)

    if group_by_perturbation:
        unique_perts = torch.unique(dataset.pert_id).numpy()
        rng.shuffle(unique_perts)
        n_holdout = max(1, int(round(len(unique_perts) * holdout_frac)))
        holdout_perts = set(unique_perts[:n_holdout].tolist())
        ids = dataset.pert_id.numpy()
        test_mask = np.array([i in holdout_perts for i in ids])
    else:
        perm = rng.permutation(n)
        n_holdout = max(1, int(round(n * holdout_frac)))
        test_idx = set(perm[:n_holdout].tolist())
        test_mask = np.array([i in test_idx for i in range(n)])

    train_mask = ~test_mask

    def subset(mask: np.ndarray) -> PerturbationDataset:
        idx = torch.from_numpy(np.nonzero(mask)[0])
        return PerturbationDataset(
            baseline=dataset.baseline[idx],
            pert_embedding=dataset.pert_embedding[idx],
            perturbed=dataset.perturbed[idx],
            pert_id=dataset.pert_id[idx],
        )

    return subset(train_mask), subset(test_mask)
