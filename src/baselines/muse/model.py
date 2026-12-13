"""MUSE-style Bipartite Patient-Modality Graph baseline."""

from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F


class MUSEBaseline(nn.Module):
    def __init__(self, input_dims: dict[str, int], num_classes: int = 4, latent_dim: int = 64) -> None:
        super().__init__()
        self.modalities = list(input_dims.keys())
        self.encoders = nn.ModuleDict({
            m: nn.Sequential(
                nn.Linear(d, 128), nn.LayerNorm(128), nn.ReLU(), nn.Dropout(0.3),
                nn.Linear(128, latent_dim), nn.LayerNorm(latent_dim), nn.ReLU(),
            )
            for m, d in input_dims.items()
        })
        self.msg_proj = nn.Linear(latent_dim, latent_dim)
        self.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(latent_dim, num_classes))

    def forward(self, x_dict: dict[str, torch.Tensor], mask: torch.Tensor) -> torch.Tensor:
        # Bipartite aggregation: patient node aggregates only connected (available) modality nodes
        msgs = torch.stack([F.relu(self.msg_proj(self.encoders[m](x_dict[m]))) for m in self.modalities], dim=1)
        m_exp = mask.unsqueeze(-1)
        patient_repr = (msgs * m_exp).sum(dim=1) / m_exp.sum(dim=1).clamp(min=1.0)
        return self.classifier(patient_repr)
