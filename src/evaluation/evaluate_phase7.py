"""Phase 7: Detailed Model Evaluation for MAMF-Net.

Generates per-class classification reports, AUROC, MCC, and confusion matrices
for both complete modalities and 50% random missingness on the unseen test set.
"""

from __future__ import annotations

import logging
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    matthews_corrcoef,
    roc_auc_score,
)

from src.models.mamf_net import MAMFNet
from src.training.train_mamf import MODALITIES, CKPT_DIR, METRICS_DIR, load_split
from src.evaluation.missing_modality_eval import make_random_mask

FIG_DIR = Path("results/figures")
CLASS_NAMES = ["BRCA", "HNSC", "LGG", "THCA"]
SEED = 42

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("evaluate_phase7")


def plot_confusion(y_true: np.ndarray, y_pred: np.ndarray, title: str, out_path: Path) -> None:
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
    plt.title(title)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def evaluate_scenario(
    model: MAMFNet,
    x_te: dict[str, torch.Tensor],
    mask: torch.Tensor,
    y_te: torch.Tensor,
    device: torch.device,
    name: str,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    x_masked = {m: (x_te[m] * mask[:, i].unsqueeze(-1)).to(device) for i, m in enumerate(MODALITIES)}
    with torch.no_grad():
        logits, _ = model(x_masked, mask.to(device))
        probs = F.softmax(logits, dim=1).cpu().numpy()
    preds = np.argmax(probs, axis=1)
    y_np = y_te.numpy()

    auroc = roc_auc_score(y_np, probs, multi_class="ovr", average="macro")
    mcc = matthews_corrcoef(y_np, preds)
    logger.info("[%s] Macro-AUROC=%.4f | MCC=%.4f", name, auroc, mcc)
    return y_np, preds


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    x_te, m_te, y_te = load_split("test")
    input_dims = {m: x_te[m].shape[1] for m in MODALITIES}
    model = MAMFNet(input_dims=input_dims, num_classes=4).to(device)
    model.load_state_dict(torch.load(CKPT_DIR / "mamf_net_best.pt", map_location=device))

    # 1. Complete modalities
    y_true, y_pred_full = evaluate_scenario(model, x_te, m_te, y_te, device, "Complete Modalities")
    plot_confusion(y_true, y_pred_full, "Confusion Matrix (Complete Modalities)", FIG_DIR / "confusion_matrix_complete.png")

    report = classification_report(y_true, y_pred_full, target_names=CLASS_NAMES, output_dict=True)
    pd.DataFrame(report).transpose().to_csv(METRICS_DIR / "phase7_classification_report.csv")

    # 2. 50% Random Missingness
    rng = np.random.default_rng(SEED)
    mask_50 = make_random_mask(len(y_te), len(MODALITIES), 0.5, rng)
    _, y_pred_50 = evaluate_scenario(model, x_te, mask_50, y_te, device, "50% Random Missingness")
    plot_confusion(y_true, y_pred_50, "Confusion Matrix (50% Random Missingness)", FIG_DIR / "confusion_matrix_50pct_missing.png")

    logger.info("Phase 7 evaluation complete.")


if __name__ == "__main__":
    main()
