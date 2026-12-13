"""Early Fusion MLP baseline (feature concatenation)."""

from __future__ import annotations
import torch
import torch.nn as nn


class EarlyFusionMLP(nn.Module):
    def __init__(self, input_dims: dict[str, int], num_classes: int = 4, hidden_dim: int = 128, latent_dim: int = 64) -> None:
        super().__init__()
        self.modalities = list(input_dims.keys())
        total_dim = sum(input_dims.values())
        self.net = nn.Sequential(
            nn.Linear(total_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(latent_dim, num_classes),
        )

    def forward(self, x_dict: dict[str, torch.Tensor], mask: torch.Tensor) -> torch.Tensor:
        parts = [x_dict[m] * mask[:, i].unsqueeze(-1) for i, m in enumerate(self.modalities)]
        return self.net(torch.cat(parts, dim=1))
