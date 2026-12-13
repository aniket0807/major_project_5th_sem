"""M3Care-style Missing-Modality Latent Imputation baseline."""

from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F


class M3CareBaseline(nn.Module):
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
        self.classifier = nn.Sequential(
            nn.Linear(latent_dim * len(self.modalities), 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, num_classes),
        )

    def forward(self, x_dict: dict[str, torch.Tensor], mask: torch.Tensor) -> torch.Tensor:
        latents = [self.encoders[m](x_dict[m]) for m in self.modalities]
        # Compute batch similarity from mean available representation
        avail_sum = sum(z * mask[:, i].unsqueeze(-1) for i, z in enumerate(latents))
        avail_mean = avail_sum / mask.sum(dim=1, keepdim=True).clamp(min=1.0)
        sim = F.softmax(torch.mm(F.normalize(avail_mean, dim=1), F.normalize(avail_mean, dim=1).t()), dim=1)

        imputed = []
        for i, z in enumerate(latents):
            m_i = mask[:, i].unsqueeze(-1)
            z_imp = torch.mm(sim, z * m_i)
            imputed.append(m_i * z + (1.0 - m_i) * z_imp)
        return self.classifier(torch.cat(imputed, dim=1))
