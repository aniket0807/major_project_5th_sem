+"""Phase 8: Ablation Study for MAMF-Net.

Compares:
1. No Mask / No Confidence (naive equal average over all 4 encoders)
2. Masked Equal Average (uses modality mask, no learned reliability weights)
3. Complete MAMF-Net (modality mask + learned ConfidenceGatedFusion)
"""

from __future__ import annotations

import logging
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef

from src.models.mamf_net import MAMFNet, ModalityEncoder
from src.training.train_mamf import MODALITIES, METRICS_DIR, load_split, set_seed
from src.evaluation.missing_modality_eval import make_random_mask

SEED = 42

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("ablation_study")


class AblatedFusionNet(nn.Module):
    """Configurable ablated version of MAMF-Net."""

    def __init__(self, input_dims: dict[str, int], use_mask: bool = True, num_classes: int = 4) -> None:
        super().__init__()
        self.modalities = list(input_dims.keys())
        self.use_mask = use_mask
        self.encoders = nn.ModuleDict({
            m: ModalityEncoder(dim, hidden_dim=128, latent_dim=64, dropout=0.3)
            for m, dim in input_dims.items()
        })
        self.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(64, num_classes))

    def forward(self, x_dict: dict[str, torch.Tensor], mask: torch.Tensor) -> tuple[torch.Tensor, None]:
        latents = [self.encoders[m](x_dict[m]) for m in self.modalities]
        stacked = torch.stack(latents, dim=1)  # (B, M, D)
        if self.use_mask:
            m_exp = mask.unsqueeze(-1)
            fused = (stacked * m_exp).sum(dim=1) / m_exp.sum(dim=1).clamp(min=1.0)
        else:
            fused = stacked.mean(dim=1)
        return self.classifier(fused), None


def train_and_eval(model: nn.Module, name: str, x_tr, m_tr, y_tr, x_te, y_te, device: torch.device) -> list[dict]:
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()
    ds = TensorDataset(x_tr["CNV"], x_tr["Methy"], x_tr["miRNA"], x_tr["mRNA"], m_tr, y_tr)
    loader = DataLoader(ds, batch_size=64, shuffle=True)

    for _ in range(25):
        model.train()
        for cnv, methy, mirna, mrna, mask_b, y_b in loader:
            x_b = {"CNV": cnv.to(device), "Methy": methy.to(device), "miRNA": mirna.to(device), "mRNA": mrna.to(device)}
            optimizer.zero_grad()
            logits, _ = model(x_b, mask_b.to(device))
            loss = criterion(logits, y_b.to(device))
            loss.backward()
            optimizer.step()

    rng = np.random.default_rng(SEED)
    n = len(y_te)
    scenarios = {
        "Complete": torch.ones((n, 4), dtype=torch.float32),
        "50% Random Missing": make_random_mask(n, 4, 0.5, rng),
        "CNV only": torch.tensor([[1, 0, 0, 0]], dtype=torch.float32).repeat(n, 1),
    }

    rows = []
    model.eval()
    for sc_name, mask in scenarios.items():
        x_masked = {m: (x_te[m] * mask[:, i].unsqueeze(-1)).to(device) for i, m in enumerate(MODALITIES)}
        with torch.no_grad():
            logits, _ = model(x_masked, mask.to(device))
            preds = torch.argmax(logits, dim=1).cpu().numpy()
        y_np = y_te.numpy()
        row = {
            "variant": name,
            "scenario": sc_name,
            "accuracy": float(accuracy_score(y_np, preds)),
            "macro_f1": float(f1_score(y_np, preds, average="macro", zero_division=0)),
            "mcc": float(matthews_corrcoef(y_np, preds)),
        }
        rows.append(row)
        logger.info("[%s | %s] Acc=%.4f Macro-F1=%.4f MCC=%.4f", name, sc_name, row["accuracy"], row["macro_f1"], row["mcc"])
    return rows


def main() -> None:
    set_seed(SEED)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    x_tr, m_tr, y_tr = load_split("train")
    x_te, _, y_te = load_split("test")
    input_dims = {m: x_tr[m].shape[1] for m in MODALITIES}

    all_rows = []
    variants = [
        ("1. No Mask / No Confidence", AblatedFusionNet(input_dims, use_mask=False).to(device)),
        ("2. Masked Equal Average", AblatedFusionNet(input_dims, use_mask=True).to(device)),
        ("3. Complete MAMF-Net", MAMFNet(input_dims=input_dims, num_classes=4).to(device)),
    ]
    for name, model in variants:
        set_seed(SEED)
        all_rows.extend(train_and_eval(model, name, x_tr, m_tr, y_tr, x_te, y_te, device))

    out_path = METRICS_DIR / "ablation_results.csv"
    pd.DataFrame(all_rows).to_csv(out_path, index=False)
    logger.info("Saved ablation results to %s", out_path)


if __name__ == "__main__":
    main()
