"""Perturbation response model.

The model takes a baseline expression vector and a perturbation embedding
and predicts the perturbed expression. We parameterise it as a residual
predictor: the network predicts the response shift ``delta`` and adds it
back to the baseline. Predicting the shift rather than the absolute state
makes the no change baseline (delta = 0) the natural starting point, which
matches how the data is generated.
"""

from typing import Sequence

import torch
import torch.nn as nn


class PerturbationModel(nn.Module):
    """Residual MLP that maps (baseline, perturbation embedding) -> perturbed.

    The baseline and the perturbation embedding are concatenated and passed
    through a small multilayer perceptron that outputs a shift over genes.
    The forward pass returns ``baseline + shift``.
    """

    def __init__(
        self,
        n_genes: int,
        embed_dim: int,
        hidden_dims: Sequence[int] = (64, 64),
    ) -> None:
        super().__init__()
        self.n_genes = n_genes
        self.embed_dim = embed_dim

        in_dim = n_genes + embed_dim
        layers = []
        prev = in_dim
        for h in hidden_dims:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.ReLU())
            prev = h
        layers.append(nn.Linear(prev, n_genes))
        self.net = nn.Sequential(*layers)

        # Start near zero shift so the untrained model behaves like the
        # no change baseline. The final layer is initialised small.
        last = self.net[-1]
        nn.init.zeros_(last.bias)
        nn.init.normal_(last.weight, std=1e-3)

    def predict_shift(
        self, baseline: torch.Tensor, pert_embedding: torch.Tensor
    ) -> torch.Tensor:
        """Predict the response shift delta only."""
        x = torch.cat([baseline, pert_embedding], dim=-1)
        return self.net(x)

    def forward(
        self, baseline: torch.Tensor, pert_embedding: torch.Tensor
    ) -> torch.Tensor:
        """Predict the perturbed expression ``baseline + shift``."""
        return baseline + self.predict_shift(baseline, pert_embedding)
