"""Phase 6: Missing-Modality Experiments for MAMF-Net.

Evaluates the trained MAMF-Net on the unseen test set under:
1. Complete modalities
2. Single modality missing (leave-one-out)
3. Two modalities missing
4. Single modality only (three missing)
5. Random missingness rates (10%, 20%, 30%, 40%, 50%)
"""

from __future__ import annotations

import logging
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef

from src.models.mamf_net import MAMFNet
from src.training.train_mamf import MODALITIES, PROC_DIR, CKPT_DIR, METRICS_DIR, load_split

FIG_DIR = Path("results/figures")
SEED = 42

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("missing_modality_eval")


def eval_with_mask(
    model: MAMFNet,
    x: dict[str, torch.Tensor],
    mask: torch.Tensor,
    y: torch.Tensor,
    device: torch.device,
) -> dict:
    """Evaluate MAMF-Net with a given binary modality mask."""
    model.eval()
    x_masked = {}
    for i, m in enumerate(MODALITIES):
        x_masked[m] = (x[m] * mask[:, i].unsqueeze(-1)).to(device)
    with torch.no_grad():
        logits, _ = model(x_masked, mask.to(device))
        preds = torch.argmax(logits, dim=1).cpu().numpy()
    y_np = y.numpy()
    return {
        "accuracy": float(accuracy_score(y_np, preds)),
        "macro_f1": float(f1_score(y_np, preds, average="macro", zero_division=0)),
        "mcc": float(matthews_corrcoef(y_np, preds)),
    }


def make_random_mask(n_samples: int, n_mod: int, missing_rate: float, rng: np.random.Generator) -> torch.Tensor:
    """Generate random binary mask with given missingness rate, keeping >=1 modality per sample."""
    mask = (rng.random((n_samples, n_mod)) >= missing_rate).astype(np.float32)
    for i in range(n_samples):
        if mask[i].sum() == 0:
            mask[i, rng.integers(0, n_mod)] = 1.0
    return torch.tensor(mask, dtype=torch.float32)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    x_te, _, y_te = load_split("test")
    n_samples = len(y_te)
    input_dims = {m: x_te[m].shape[1] for m in MODALITIES}

    model = MAMFNet(input_dims=input_dims, num_classes=4).to(device)
    model.load_state_dict(torch.load(CKPT_DIR / "mamf_net_best.pt", map_location=device))

    results = []

    # 1. Fixed modality-combination scenarios
    scenarios = {
        "All 4 Modalities": [1, 1, 1, 1],
        "Missing CNV": [0, 1, 1, 1],
        "Missing Methy": [1, 0, 1, 1],
        "Missing miRNA": [1, 1, 0, 1],
        "Missing mRNA": [1, 1, 1, 0],
        "CNV + Methy only": [1, 1, 0, 0],
        "miRNA + mRNA only": [0, 0, 1, 1],
        "CNV only": [1, 0, 0, 0],
        "Methy only": [0, 1, 0, 0],
        "miRNA only": [0, 0, 1, 0],
        "mRNA only": [0, 0, 0, 1],
    }

    for name, pattern in scenarios.items():
        mask = torch.tensor(pattern, dtype=torch.float32).unsqueeze(0).repeat(n_samples, 1)
        metrics = eval_with_mask(model, x_te, mask, y_te, device)
        results.append({"scenario": name, "missing_rate": 1.0 - sum(pattern) / 4.0, **metrics})
        logger.info("[%s] Acc=%.4f Macro-F1=%.4f MCC=%.4f", name, metrics["accuracy"], metrics["macro_f1"], metrics["mcc"])

    # 2. Random missingness rates
    rng = np.random.default_rng(SEED)
    rate_results = [{"rate": 0.0, **results[0]}]
    for rate in [0.1, 0.2, 0.3, 0.4, 0.5]:
        mask = make_random_mask(n_samples, len(MODALITIES), rate, rng)
        metrics = eval_with_mask(model, x_te, mask, y_te, device)
        results.append({"scenario": f"Random {int(rate*100)}% Missing", "missing_rate": rate, **metrics})
        rate_results.append({"rate": rate, **metrics})
        logger.info("[Random %d%% Missing] Acc=%.4f Macro-F1=%.4f MCC=%.4f", int(rate * 100), metrics["accuracy"], metrics["macro_f1"], metrics["mcc"])

    out_csv = METRICS_DIR / "missing_modality_results.csv"
    pd.DataFrame(results).to_csv(out_csv, index=False)
    logger.info("Saved missing-modality results to %s", out_csv)

    # Plot missingness rate vs performance
    rate_df = pd.DataFrame(rate_results)
    plt.figure(figsize=(7, 4.5))
    plt.plot(rate_df["rate"] * 100, rate_df["accuracy"], marker="o", label="Accuracy")
    plt.plot(rate_df["rate"] * 100, rate_df["macro_f1"], marker="s", label="Macro-F1")
    plt.title("MAMF-Net Performance Under Random Missing-Modality Rates")
    plt.xlabel("Missingness Rate (%)")
    plt.ylabel("Score")
    plt.ylim(0.5, 1.02)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIG_DIR / "missingness_vs_performance.png", dpi=150)
    plt.close()
    logger.info("Saved plot to %s", FIG_DIR / "missingness_vs_performance.png")


if __name__ == "__main__":
    main()
