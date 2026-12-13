"""Phase 5: Missing-Aware Multimodal Fusion Network (MAMF-Net) in PyTorch.

Modular components:
- ModalityEncoder: MLP encoder mapping each omics modality to a shared latent space.
- ModalityReliabilityEstimator: Estimates modality-level confidence/reliability.
- ConfidenceGatedFusion: Masks out unavailable modalities and fuses available ones.
- MAMFNet: End-to-end missing-modality-aware multimodal classifier.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ModalityEncoder(nn.Module):
    """MLP encoder for a single molecular modality."""

    def __init__(self, in_dim: int, hidden_dim: int = 128, latent_dim: int = 64, dropout: float = 0.3) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.ReLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ModalityReliabilityEstimator(nn.Module):
    """Estimates a scalar reliability/confidence logit from a modality latent vector."""

    def __init__(self, latent_dim: int = 64) -> None:
        super().__init__()
        self.scorer = nn.Sequential(
            nn.Linear(latent_dim, latent_dim // 2),
            nn.ReLU(),
            nn.Linear(latent_dim // 2, 1),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.scorer(z)  # (B, 1)


class ConfidenceGatedFusion(nn.Module):
    """Fuses available modality representations using masked confidence weights."""

    def __init__(self, latent_dim: int = 64, num_modalities: int = 4) -> None:
        super().__init__()
        self.reliability = nn.ModuleList([ModalityReliabilityEstimator(latent_dim) for _ in range(num_modalities)])

    def forward(self, latents: list[torch.Tensor], mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            latents: List of M tensors, each of shape (B, D).
            mask: Binary availability tensor of shape (B, M), 1=available, 0=missing.
        Returns:
            fused: (B, D) fused representation.
            weights: (B, M) normalized fusion weights (0 for missing modalities).
        """
        stacked = torch.stack(latents, dim=1)  # (B, M, D)
        scores = torch.cat([est(z) for est, z in zip(self.reliability, latents)], dim=1)  # (B, M)

        # Zero out missing modalities before softmax
        scores = scores.masked_fill(mask == 0, -1e9)
        weights = F.softmax(scores, dim=1) * mask
        weights = weights / weights.sum(dim=1, keepdim=True).clamp(min=1e-8)

        fused = torch.sum(stacked * weights.unsqueeze(-1), dim=1)  # (B, D)
        return fused, weights


class MAMFNet(nn.Module):
    """Missing-Aware Multimodal Fusion Network."""

    def __init__(
        self,
        input_dims: dict[str, int],
        num_classes: int = 4,
        hidden_dim: int = 128,
        latent_dim: int = 64,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.modalities = list(input_dims.keys())
        self.encoders = nn.ModuleDict({
            m: ModalityEncoder(dim, hidden_dim=hidden_dim, latent_dim=latent_dim, dropout=dropout)
            for m, dim in input_dims.items()
        })
        self.fusion = ConfidenceGatedFusion(latent_dim=latent_dim, num_modalities=len(self.modalities))
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(latent_dim, num_classes),
        )

    def forward(self, x_dict: dict[str, torch.Tensor], mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        latents = []
        for i, m in enumerate(self.modalities):
            z = self.encoders[m](x_dict[m])
            # Explicitly zero out latent representation if modality is missing
            z = z * mask[:, i].unsqueeze(-1)
            latents.append(z)

        fused, weights = self.fusion(latents, mask)
        logits = self.classifier(fused)
        return logits, weights
