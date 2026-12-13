"""MOGONET-style Graph Convolutional Network baseline (adapted for 4 omics views)."""

from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F


def build_cosine_adj(x: torch.Tensor, top_k: int = 10) -> torch.Tensor:
    """Build row-normalized k-NN cosine similarity adjacency matrix."""
    x_norm = F.normalize(x, p=2, dim=1)
    sim = torch.mm(x_norm, x_norm.t())
    _, idx = torch.topk(sim, k=min(top_k, sim.size(1)), dim=1)
    adj = torch.zeros_like(sim)
    adj.scatter_(1, idx, 1.0)
    adj = adj / adj.sum(dim=1, keepdim=True).clamp(min=1e-8)
    return adj


class MOGONETBaseline(nn.Module):
    def __init__(self, input_dims: dict[str, int], num_classes: int = 4, hidden_dim: int = 64) -> None:
        super().__init__()
        self.modalities = list(input_dims.keys())
        self.gcn1 = nn.ModuleDict({m: nn.Linear(d, hidden_dim) for m, d in input_dims.items()})
        self.gcn2 = nn.ModuleDict({m: nn.Linear(hidden_dim, hidden_dim) for m in self.modalities})
        self.vcdn = nn.Sequential(
            nn.Linear(hidden_dim * len(self.modalities), 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, num_classes),
        )

    def forward(self, x_dict: dict[str, torch.Tensor], mask: torch.Tensor) -> torch.Tensor:
        views = []
        for i, m in enumerate(self.modalities):
            x_m = x_dict[m] * mask[:, i].unsqueeze(-1)
            adj = build_cosine_adj(x_m)
            h = F.relu(torch.mm(adj, self.gcn1[m](x_m)))
            h = F.dropout(h, p=0.3, training=self.training)
            h = F.relu(torch.mm(adj, self.gcn2[m](h)))
            views.append(h * mask[:, i].unsqueeze(-1))
        return self.vcdn(torch.cat(views, dim=1))
