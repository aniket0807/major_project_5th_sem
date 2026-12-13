"""Phase 5: Training and Evaluation Script for MAMF-Net."""

from __future__ import annotations

import logging
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef

from src.models.mamf_net import MAMFNet

PROC_DIR = Path("data/processed")
CKPT_DIR = Path("results/checkpoints")
METRICS_DIR = Path("results/metrics")
MODALITIES = ["CNV", "Methy", "miRNA", "mRNA"]
SEED = 42

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("train_mamf")


def set_seed(seed: int = SEED) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_split(split: str) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
    x = {
        m: torch.tensor(pd.read_csv(PROC_DIR / f"{m}_{split}.csv", index_col=0).values, dtype=torch.float32)
        for m in MODALITIES
    }
    mask = torch.tensor(pd.read_csv(PROC_DIR / f"modality_mask_{split}.csv", index_col=0)[MODALITIES].values, dtype=torch.float32)
    y = torch.tensor(pd.read_csv(PROC_DIR / f"labels_{split}.csv", index_col=0)["label_num"].values, dtype=torch.long)
    return x, mask, y


def evaluate(model: MAMFNet, x: dict[str, torch.Tensor], mask: torch.Tensor, y: torch.Tensor, device: torch.device) -> dict:
    model.eval()
    with torch.no_grad():
        x_dev = {m: t.to(device) for m, t in x.items()}
        logits, _ = model(x_dev, mask.to(device))
        preds = torch.argmax(logits, dim=1).cpu().numpy()
    y_np = y.numpy()
    return {
        "accuracy": float(accuracy_score(y_np, preds)),
        "macro_f1": float(f1_score(y_np, preds, average="macro", zero_division=0)),
        "mcc": float(matthews_corrcoef(y_np, preds)),
    }


def main(epochs: int = 30, batch_size: int = 64, lr: float = 1e-3) -> None:
    set_seed()
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Using device: %s", device)

    x_tr, m_tr, y_tr = load_split("train")
    x_va, m_va, y_va = load_split("val")
    x_te, m_te, y_te = load_split("test")

    input_dims = {m: x_tr[m].shape[1] for m in MODALITIES}
    model = MAMFNet(input_dims=input_dims, num_classes=4).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    ds = TensorDataset(x_tr["CNV"], x_tr["Methy"], x_tr["miRNA"], x_tr["mRNA"], m_tr, y_tr)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True)

    best_val_f1 = -1.0
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for cnv, methy, mirna, mrna, mask_b, y_b in loader:
            x_b = {
                "CNV": cnv.to(device),
                "Methy": methy.to(device),
                "miRNA": mirna.to(device),
                "mRNA": mrna.to(device),
            }
            optimizer.zero_grad()
            logits, _ = model(x_b, mask_b.to(device))
            loss = criterion(logits, y_b.to(device))
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(y_b)

        val_metrics = evaluate(model, x_va, m_va, y_va, device)
        if val_metrics["macro_f1"] > best_val_f1:
            best_val_f1 = val_metrics["macro_f1"]
            torch.save(model.state_dict(), CKPT_DIR / "mamf_net_best.pt")

        if epoch % 5 == 0 or epoch == 1:
            logger.info(
                "Epoch %02d/%02d | Loss=%.4f | Val Acc=%.4f Macro-F1=%.4f",
                epoch, epochs, total_loss / len(y_tr), val_metrics["accuracy"], val_metrics["macro_f1"],
            )

    model.load_state_dict(torch.load(CKPT_DIR / "mamf_net_best.pt", map_location=device))
    test_metrics = evaluate(model, x_te, m_te, y_te, device)
    logger.info(
        "[MAMF-Net | Test] Acc=%.4f Macro-F1=%.4f MCC=%.4f",
        test_metrics["accuracy"], test_metrics["macro_f1"], test_metrics["mcc"],
    )
    pd.DataFrame([{"model": "MAMF-Net", "split": "test", **test_metrics}]).to_csv(
        METRICS_DIR / "mamf_net_results.csv", index=False
    )


if __name__ == "__main__":
    main()
