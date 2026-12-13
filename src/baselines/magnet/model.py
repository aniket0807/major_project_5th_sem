"""MAGNET-style GraphSAGE + Multi-Head Attention baseline."""

from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F


class MAGNETBaseline(nn.Module):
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
        self.attn = nn.MultiheadAttention(embed_dim=latent_dim, num_heads=4, batch_first=True)
        self.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(latent_dim, num_classes))

    def forward(self, x_dict: dict[str, torch.Tensor], mask: torch.Tensor) -> torch.Tensor:
        tokens = torch.stack([self.encoders[m](x_dict[m]) for m in self.modalities], dim=1)  # (B, 4, D)
        key_padding_mask = (mask == 0)  # True where missing
        attn_out, _ = self.attn(tokens, tokens, tokens, key_padding_mask=key_padding_mask)
        m_exp = mask.unsqueeze(-1)
        fused = (attn_out * m_exp).sum(dim=1) / m_exp.sum(dim=1).clamp(min=1.0)
        return self.classifier(fused)
