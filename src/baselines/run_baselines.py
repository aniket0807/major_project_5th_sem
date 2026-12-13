"""Phase 4: Baseline Models for Multi-Omics Cancer Classification.

Implements and evaluates:
1. Single-Modality MLPs (CNV, Methy, miRNA, mRNA)
2. Early Fusion MLP (concatenated modalities)
3. Late Fusion (probability averaging across all 4 modalities)
4. Masked Multimodal Fusion Baseline (probability averaging over available modalities)
"""

from __future__ import annotations

import logging
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
)
from sklearn.neural_network import MLPClassifier

PROC_DIR = Path("data/processed")
METRICS_DIR = Path("results/metrics")
MODALITIES = ["CNV", "Methy", "miRNA", "mRNA"]
SEED = 42

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("baselines")


def evaluate_predictions(name: str, split: str, y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Compute standard classification metrics."""
    return {
        "model": name,
        "split": split,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
    }


def make_mlp() -> MLPClassifier:
    """Create a reproducible MLP baseline."""
    return MLPClassifier(
        hidden_layer_sizes=(128, 64),
        max_iter=200,
        early_stopping=True,
        validation_fraction=0.1,
        random_state=SEED,
    )


def main() -> None:
    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    y = {
        s: pd.read_csv(PROC_DIR / f"labels_{s}.csv", index_col=0)["label_num"].values
        for s in ["train", "val", "test"]
    }
    masks = {
        s: pd.read_csv(PROC_DIR / f"modality_mask_{s}.csv", index_col=0)[MODALITIES].values
        for s in ["train", "val", "test"]
    }
    data = {
        s: {m: pd.read_csv(PROC_DIR / f"{m}_{s}.csv", index_col=0).values for m in MODALITIES}
        for s in ["train", "val", "test"]
    }

    results = []
    single_probs = {s: [] for s in ["val", "test"]}

    # 1. Single-Modality MLPs
    for m in MODALITIES:
        clf = make_mlp()
        clf.fit(data["train"][m], y["train"])
        for s in ["val", "test"]:
            probs = clf.predict_proba(data[s][m])
            single_probs[s].append(probs)
            preds = np.argmax(probs, axis=1)
            res = evaluate_predictions(f"Single-MLP ({m})", s, y[s], preds)
            results.append(res)
            logger.info("[%s | %s] Acc=%.4f Macro-F1=%.4f MCC=%.4f", res["model"], s, res["accuracy"], res["macro_f1"], res["mcc"])

    # 2. Early Fusion MLP
    x_early = {s: np.hstack([data[s][m] for m in MODALITIES]) for s in ["train", "val", "test"]}
    early_clf = make_mlp()
    early_clf.fit(x_early["train"], y["train"])
    for s in ["val", "test"]:
        preds = early_clf.predict(x_early[s])
        res = evaluate_predictions("Early-Fusion MLP", s, y[s], preds)
        results.append(res)
        logger.info("[%s | %s] Acc=%.4f Macro-F1=%.4f MCC=%.4f", res["model"], s, res["accuracy"], res["macro_f1"], res["mcc"])

    # 3. Late Fusion (equal average)
    for s in ["val", "test"]:
        avg_probs = np.mean(single_probs[s], axis=0)
        preds = np.argmax(avg_probs, axis=1)
        res = evaluate_predictions("Late-Fusion (Avg)", s, y[s], preds)
        results.append(res)
        logger.info("[%s | %s] Acc=%.4f Macro-F1=%.4f MCC=%.4f", res["model"], s, res["accuracy"], res["macro_f1"], res["mcc"])

    # 4. Masked Multimodal Fusion Baseline
    for s in ["val", "test"]:
        stacked = np.stack(single_probs[s], axis=1)  # (N, 4, C)
        m_mask = masks[s][:, :, None]  # (N, 4, 1)
        denom = np.clip(m_mask.sum(axis=1), 1, None)
        masked_probs = (stacked * m_mask).sum(axis=1) / denom
        preds = np.argmax(masked_probs, axis=1)
        res = evaluate_predictions("Masked-Fusion Baseline", s, y[s], preds)
        results.append(res)
        logger.info("[%s | %s] Acc=%.4f Macro-F1=%.4f MCC=%.4f", res["model"], s, res["accuracy"], res["macro_f1"], res["mcc"])

    out_path = METRICS_DIR / "baseline_results.csv"
    pd.DataFrame(results).to_csv(out_path, index=False)
    logger.info("Saved baseline results to %s", out_path)


if __name__ == "__main__":
    main()
