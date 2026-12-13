"""Comparative Evaluation of MAMF-Net vs. Early Fusion, MOGONET, M3Care, MUSE, and MAGNET."""

from __future__ import annotations

import logging
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.models.mamf_net import MAMFNet
from src.training.train_mamf import MODALITIES, CKPT_DIR, load_split, set_seed
from src.evaluation.missing_modality_eval import make_random_mask
from src.baselines.early_fusion.model import EarlyFusionMLP
from src.baselines.mogonet.model import MOGONETBaseline
from src.baselines.m3care.model import M3CareBaseline
from src.baselines.muse.model import MUSEBaseline
from src.baselines.magnet.model import MAGNETBaseline

OUT_DIR = Path("results/comparisons")
FIG_DIR = OUT_DIR / "figures"
CLASS_NAMES = ["BRCA", "HNSC", "LGG", "THCA"]
SEED = 42

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("run_comparison")


def compute_metrics(y_true: np.ndarray, probs: np.ndarray) -> dict:
    preds = np.argmax(probs, axis=1)
    return {
        "accuracy": float(accuracy_score(y_true, preds)),
        "macro_precision": float(precision_score(y_true, preds, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, preds, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, preds, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, preds, average="weighted", zero_division=0)),
        "mcc": float(matthews_corrcoef(y_true, preds)),
        "macro_auroc": float(roc_auc_score(y_true, probs, multi_class="ovr", average="macro")),
    }


def predict_probs(model: nn.Module, x: dict[str, torch.Tensor], mask: torch.Tensor, is_mamf: bool = False) -> tuple[np.ndarray, float]:
    model.eval()
    x_masked = {m: x[m] * mask[:, i].unsqueeze(-1) for i, m in enumerate(MODALITIES)}
    t0 = time.perf_counter()
    with torch.inference_mode():
        out = model(x_masked, mask)
        logits = out[0] if is_mamf else out
        probs = F.softmax(logits, dim=1).numpy()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return probs, elapsed_ms


def train_baseline(model: nn.Module, x_tr, m_tr, y_tr, x_va, m_va, y_va, epochs: int = 25) -> float:
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()
    ds = TensorDataset(x_tr["CNV"], x_tr["Methy"], x_tr["miRNA"], x_tr["mRNA"], m_tr, y_tr)
    loader = DataLoader(ds, batch_size=64, shuffle=True)

    best_f1 = -1.0
    best_state = None
    t0 = time.perf_counter()
    for _ in range(epochs):
        model.train()
        for cnv, methy, mirna, mrna, mask_b, y_b in loader:
            x_b = {"CNV": cnv, "Methy": methy, "miRNA": mirna, "mRNA": mrna}
            optimizer.zero_grad()
            logits = model(x_b, mask_b)
            loss = criterion(logits, y_b)
            loss.backward()
            optimizer.step()
        probs_va, _ = predict_probs(model, x_va, m_va, is_mamf=False)
        f1_va = f1_score(y_va.numpy(), np.argmax(probs_va, axis=1), average="macro", zero_division=0)
        if f1_va > best_f1:
            best_f1 = f1_va
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
    train_sec = time.perf_counter() - t0
    if best_state is not None:
        model.load_state_dict(best_state)
    return train_sec


def main() -> None:
    set_seed(SEED)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    x_tr, m_tr, y_tr = load_split("train")
    x_va, m_va, y_va = load_split("val")
    x_te, m_te, y_te = load_split("test")
    y_te_np = y_te.numpy()
    n_te = len(y_te)
    input_dims = {m: x_tr[m].shape[1] for m in MODALITIES}

    models: dict[str, tuple[nn.Module, bool, float]] = {}
    for name, cls in [
        ("Early Fusion", EarlyFusionMLP),
        ("MOGONET", MOGONETBaseline),
        ("M3Care", M3CareBaseline),
        ("MUSE", MUSEBaseline),
        ("MAGNET", MAGNETBaseline),
    ]:
        set_seed(SEED)
        m = cls(input_dims=input_dims, num_classes=4)
        t_sec = train_baseline(m, x_tr, m_tr, y_tr, x_va, m_va, y_va)
        models[name] = (m, False, t_sec)
        logger.info("Trained %s in %.2fs", name, t_sec)

    # Load existing trained MAMF-Net (do not retrain)
    mamf = MAMFNet(input_dims=input_dims, num_classes=4)
    mamf.load_state_dict(torch.load(CKPT_DIR / "mamf_net_best.pt", map_location="cpu"))
    models["MAMF-Net"] = (mamf, True, 0.0)

    # 1. Complete Modalities + Computational + Per-Cancer
    comp_rows, compute_rows, per_cancer_rows = [], [], []
    for name, (model, is_mamf, train_sec) in models.items():
        probs, inf_ms = predict_probs(model, x_te, m_te, is_mamf=is_mamf)
        met = compute_metrics(y_te_np, probs)
        comp_rows.append({"model": name, **met})
        compute_rows.append({
            "model": name,
            "parameters": sum(p.numel() for p in model.parameters()),
            "train_time_sec": round(train_sec, 2) if not is_mamf else "Pre-trained",
            "test_inference_ms": round(inf_ms, 2),
        })
        preds = np.argmax(probs, axis=1)
        for c_idx, cname in enumerate(CLASS_NAMES):
            c_mask = (y_te_np == c_idx)
            per_cancer_rows.append({
                "model": name,
                "cohort": cname,
                "accuracy": float((preds[c_mask] == y_te_np[c_mask]).mean()),
            })
        logger.info("[Complete | %s] Acc=%.4f Macro-F1=%.4f MCC=%.4f", name, met["accuracy"], met["macro_f1"], met["mcc"])

    pd.DataFrame(comp_rows).to_csv(OUT_DIR / "complete_modality_results.csv", index=False)
    pd.DataFrame(compute_rows).to_csv(OUT_DIR / "computational_comparison.csv", index=False)
    pd.DataFrame(per_cancer_rows).to_csv(OUT_DIR / "per_cancer_results.csv", index=False)

    # 2. Single Missing Modality
    single_scenarios = {
        "Missing CNV": [0, 1, 1, 1],
        "Missing Methy": [1, 0, 1, 1],
        "Missing miRNA": [1, 1, 0, 1],
        "Missing mRNA": [1, 1, 1, 0],
    }
    single_rows = []
    for sc, pat in single_scenarios.items():
        mask = torch.tensor(pat, dtype=torch.float32).unsqueeze(0).repeat(n_te, 1)
        for name, (model, is_mamf, _) in models.items():
            probs, _ = predict_probs(model, x_te, mask, is_mamf=is_mamf)
            single_rows.append({"model": name, "scenario": sc, **compute_metrics(y_te_np, probs)})
    pd.DataFrame(single_rows).to_csv(OUT_DIR / "single_missing_modality_results.csv", index=False)

    # 3. Multiple Missing Modalities
    multi_scenarios = {
        "CNV + Methy only": [1, 1, 0, 0],
        "miRNA + mRNA only": [0, 0, 1, 1],
        "CNV only": [1, 0, 0, 0],
    }
    multi_rows = []
    for sc, pat in multi_scenarios.items():
        mask = torch.tensor(pat, dtype=torch.float32).unsqueeze(0).repeat(n_te, 1)
        for name, (model, is_mamf, _) in models.items():
            probs, _ = predict_probs(model, x_te, mask, is_mamf=is_mamf)
            multi_rows.append({"model": name, "scenario": sc, **compute_metrics(y_te_np, probs)})
    pd.DataFrame(multi_rows).to_csv(OUT_DIR / "multiple_missing_modality_results.csv", index=False)

    # 4. Random Missingness (10% - 50%)
    rng = np.random.default_rng(SEED)
    rand_rows = []
    for rate in [0.1, 0.2, 0.3, 0.4, 0.5]:
        mask = make_random_mask(n_te, 4, rate, rng)
        for name, (model, is_mamf, _) in models.items():
            probs, _ = predict_probs(model, x_te, mask, is_mamf=is_mamf)
            rand_rows.append({"model": name, "missing_rate": rate, **compute_metrics(y_te_np, probs)})
    rand_df = pd.DataFrame(rand_rows)
    rand_df.to_csv(OUT_DIR / "random_missingness_results.csv", index=False)

    # Figures
    comp_df = pd.DataFrame(comp_rows)
    plt.figure(figsize=(9, 4.5))
    sns.barplot(data=comp_df.melt(id_vars="model", value_vars=["accuracy", "macro_f1", "mcc"]), x="model", y="value", hue="variable", palette="Set2")
    plt.ylim(0.8, 1.02)
    plt.title("Complete-Modality Performance Comparison")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "overall_model_comparison.png", dpi=150)
    plt.close()

    plt.figure(figsize=(8.5, 4.8))
    sns.lineplot(data=rand_df, x="missing_rate", y="accuracy", hue="model", marker="o")
    plt.title("Accuracy vs. Random Missingness Rate (10% - 50%)")
    plt.xlabel("Missingness Rate")
    plt.ylabel("Test Accuracy")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "random_missingness_comparison.png", dpi=150)
    plt.close()

    logger.info("All comparison CSVs and figures saved to %s", OUT_DIR)


if __name__ == "__main__":
    main()
