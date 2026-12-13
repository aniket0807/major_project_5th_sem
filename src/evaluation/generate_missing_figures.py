"""Generate the remaining research figures (Figures 4, 8, 9, 10, 11, 14, 15, 16, 18, 19, 20)
that were not already generated in earlier phases.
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
import matplotlib.patches as patches
import seaborn as sns
from sklearn.metrics import roc_curve, auc, precision_recall_curve, average_precision_score
from sklearn.preprocessing import label_binarize

from src.models.mamf_net import MAMFNet
from src.training.train_mamf import MODALITIES, PROC_DIR, CKPT_DIR, METRICS_DIR, load_split
from src.evaluation.missing_modality_eval import make_random_mask

FIG_DIR = Path("results/figures")
RAW_DIR = Path("dataset/Extracted_BRCA_HNSC_LGG_THCA")
CLASS_NAMES = ["BRCA", "HNSC", "LGG", "THCA"]
SEED = 42

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("generate_missing_figures")


def fig04_class_distribution() -> None:
    labels = pd.read_csv(RAW_DIR / "labels.csv")
    counts = labels["cancer_type"].value_counts()
    plt.figure(figsize=(7, 4.5))
    ax = sns.barplot(x=counts.index, y=counts.values, hue=counts.index, palette="Set2", legend=False)
    total = len(labels)
    for i, v in enumerate(counts.values):
        ax.text(i, v + 12, f"{v}\n({v/total*100:.1f}%)", ha="center", fontsize=9, fontweight="bold")
    plt.title("Figure 4. Class Distribution Across Cancer Cohorts")
    plt.xlabel("Cancer Type")
    plt.ylabel("Sample Count")
    plt.ylim(0, max(counts.values) * 1.18)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig04_class_distribution_subtypes.png", dpi=150)
    plt.close()


def fig08_before_after_normalization() -> None:
    raw_mrna = pd.read_csv(RAW_DIR / "mRNA.csv", index_col=0, nrows=50).values.ravel()
    norm_mrna = pd.read_csv(PROC_DIR / "mRNA_train.csv", index_col=0, nrows=200).values.ravel()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    sns.histplot(raw_mrna, bins=50, kde=True, ax=axes[0], color="coral")
    axes[0].set_title("Before Normalization (Raw mRNA)")
    axes[0].set_xlabel("Raw Expression")
    sns.histplot(norm_mrna, bins=50, kde=True, ax=axes[1], color="teal")
    axes[1].set_title("After StandardScaler (Train mRNA)")
    axes[1].set_xlabel("Standardized Value")
    plt.suptitle("Figure 8. Before vs After Normalization")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig08_before_after_normalization.png", dpi=150)
    plt.close()


def fig09_architecture() -> None:
    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)
    ax.axis("off")

    boxes = [
        (0.4, 4.5, 1.8, 0.8, "CNV\n(500)", "#a6cee3"),
        (0.4, 3.3, 1.8, 0.8, "Methy\n(500)", "#b2df8a"),
        (0.4, 2.1, 1.8, 0.8, "miRNA\n(383)", "#fb9a99"),
        (0.4, 0.9, 1.8, 0.8, "mRNA\n(500)", "#fdbf6f"),
        (2.8, 4.5, 1.8, 0.8, "ModalityEncoder\n(128 -> 64)", "#1f78b4"),
        (2.8, 3.3, 1.8, 0.8, "ModalityEncoder\n(128 -> 64)", "#33a02c"),
        (2.8, 2.1, 1.8, 0.8, "ModalityEncoder\n(128 -> 64)", "#e31a1c"),
        (2.8, 0.9, 1.8, 0.8, "ModalityEncoder\n(128 -> 64)", "#ff7f00"),
        (5.3, 2.5, 2.1, 1.3, "ConfidenceGated\nFusion\n(+ Binary Mask)", "#cab2d6"),
        (8.0, 2.7, 1.6, 0.9, "Classifier\n(BRCA, HNSC,\nLGG, THCA)", "#6a3d9a"),
    ]
    for x, y, w, h, text, color in boxes:
        rect = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08", facecolor=color, edgecolor="black", alpha=0.85)
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8.5, fontweight="bold", color="black" if color != "#6a3d9a" else "white")

    for y in [4.9, 3.7, 2.5, 1.3]:
        ax.annotate("", xy=(2.8, y), xytext=(2.2, y), arrowprops=dict(arrowstyle="->", lw=1.5))
        ax.annotate("", xy=(5.3, 3.15), xytext=(4.6, y), arrowprops=dict(arrowstyle="->", lw=1.3))
    ax.annotate("", xy=(8.0, 3.15), xytext=(7.4, 3.15), arrowprops=dict(arrowstyle="->", lw=1.8))

    plt.title("Figure 9. Proposed MAMF-Net Multimodal Architecture", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig09_mamf_net_architecture.png", dpi=150)
    plt.close()


def fig10_missing_simulation() -> None:
    rng = np.random.default_rng(SEED)
    fig, axes = plt.subplots(1, 3, figsize=(10, 4))
    for ax, rate in zip(axes, [0.1, 0.3, 0.5]):
        mask = make_random_mask(40, 4, rate, rng).numpy()
        sns.heatmap(mask, cmap="YlGnBu", cbar=False, ax=ax, xticklabels=MODALITIES, yticklabels=False)
        ax.set_title(f"{int(rate*100)}% Missingness")
        ax.set_xlabel("Modality")
    axes[0].set_ylabel("Test Patients (sample)")
    plt.suptitle("Figure 10. Missing-Modality Simulation Strategy (1=Available, 0=Missing)")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig10_missing_modality_simulation.png", dpi=150)
    plt.close()


def fig11_14_15_model_outputs() -> None:
    device = torch.device("cpu")
    x_te, m_te, y_te = load_split("test")
    input_dims = {m: x_te[m].shape[1] for m in MODALITIES}
    model = MAMFNet(input_dims=input_dims, num_classes=4).to(device)
    model.load_state_dict(torch.load(CKPT_DIR / "mamf_net_best.pt", map_location=device))
    model.eval()

    with torch.no_grad():
        logits, weights = model(x_te, m_te)
        probs = F.softmax(logits, dim=1).numpy()
        mean_w = weights.mean(dim=0).numpy()

    # Fig 11: Modality contribution
    plt.figure(figsize=(6.5, 4))
    ax = sns.barplot(x=MODALITIES, y=mean_w, hue=MODALITIES, palette="viridis", legend=False)
    for i, v in enumerate(mean_w):
        ax.text(i, v + 0.01, f"{v:.3f}", ha="center", fontweight="bold")
    plt.title("Figure 11. Modality Contribution Analysis (Mean Fusion Weights)")
    plt.ylabel("Mean Attention Weight")
    plt.ylim(0, max(mean_w) * 1.2)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig11_modality_contribution.png", dpi=150)
    plt.close()

    y_bin = label_binarize(y_te.numpy(), classes=[0, 1, 2, 3])

    # Fig 14: ROC Curve
    plt.figure(figsize=(6.5, 5))
    for i, cname in enumerate(CLASS_NAMES):
        fpr, tpr, _ = roc_curve(y_bin[:, i], probs[:, i])
        plt.plot(fpr, tpr, label=f"{cname} (AUC={auc(fpr, tpr):.4f})")
    plt.plot([0, 1], [0, 1], "k--", alpha=0.5)
    plt.title("Figure 14. One-vs-Rest ROC Curves (MAMF-Net Test Set)")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig14_roc_curve.png", dpi=150)
    plt.close()

    # Fig 15: Precision-Recall Curve
    plt.figure(figsize=(6.5, 5))
    for i, cname in enumerate(CLASS_NAMES):
        prec, rec, _ = precision_recall_curve(y_bin[:, i], probs[:, i])
        ap = average_precision_score(y_bin[:, i], probs[:, i])
        plt.plot(rec, prec, label=f"{cname} (AP={ap:.4f})")
    plt.title("Figure 15. Precision-Recall Curves (MAMF-Net Test Set)")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.legend(loc="lower left")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig15_precision_recall_curve.png", dpi=150)
    plt.close()


def fig16_20_model_comparisons() -> None:
    base = pd.read_csv(METRICS_DIR / "baseline_results.csv")
    base_test = base[base["split"] == "test"].copy()
    mamf = pd.read_csv(METRICS_DIR / "mamf_net_results.csv")
    comp = pd.concat([base_test[["model", "accuracy", "macro_f1"]], mamf[["model", "accuracy", "macro_f1"]]], ignore_index=True)

    # Fig 16: Overall model comparison
    melted = comp.melt(id_vars="model", value_vars=["accuracy", "macro_f1"], var_name="Metric", value_name="Score")
    plt.figure(figsize=(9, 4.5))
    sns.barplot(data=melted, x="model", y="Score", hue="Metric", palette="Set2")
    plt.xticks(rotation=25, ha="right")
    plt.ylim(0.4, 1.05)
    plt.title("Figure 16. Model Performance Comparison (Test Set)")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig16_model_performance_comparison.png", dpi=150)
    plt.close()

    # Fig 20: Modality-wise performance comparison
    single = base_test[base_test["model"].str.startswith("Single-MLP")].copy()
    single["modality"] = single["model"].str.extract(r"\((.*?)\)")
    m_single = single.melt(id_vars="modality", value_vars=["accuracy", "macro_f1"], var_name="Metric", value_name="Score")
    plt.figure(figsize=(7, 4.5))
    sns.barplot(data=m_single, x="modality", y="Score", hue="Metric", palette="viridis")
    plt.ylim(0.4, 1.05)
    plt.title("Figure 20. Modality-Wise Performance Comparison (Single-Modality MLPs)")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig20_modality_wise_performance.png", dpi=150)
    plt.close()


def fig18_ablation() -> None:
    df = pd.read_csv(METRICS_DIR / "ablation_results.csv")
    plt.figure(figsize=(8.5, 4.5))
    sns.barplot(data=df, x="scenario", y="accuracy", hue="variant", palette="Set1")
    plt.ylim(0.0, 1.08)
    plt.title("Figure 18. Ablation Study Across Missing-Modality Scenarios")
    plt.ylabel("Test Accuracy")
    plt.xlabel("Scenario")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig18_ablation_study.png", dpi=150)
    plt.close()


def fig19_explainability() -> None:
    dfs = []
    for m in MODALITIES:
        df = pd.read_csv(PROC_DIR / "selected_features" / f"{m}_features.csv").head(5)
        df["feature_label"] = m + ": " + df["feature"].astype(str)
        dfs.append(df)
    top_all = pd.concat(dfs, ignore_index=True).sort_values("f_score", ascending=True).tail(15)
    plt.figure(figsize=(8, 5.5))
    plt.barh(top_all["feature_label"], top_all["f_score"], color="steelblue")
    plt.title("Figure 19. Explainability Analysis (Top 15 Discriminative Features by ANOVA F-Score)")
    plt.xlabel("ANOVA F-Score")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig19_explainability_analysis.png", dpi=150)
    plt.close()


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig04_class_distribution()
    fig08_before_after_normalization()
    fig09_architecture()
    fig10_missing_simulation()
    fig11_14_15_model_outputs()
    fig16_20_model_comparisons()
    fig18_ablation()
    fig19_explainability()
    logger.info("All 11 missing figures generated in %s", FIG_DIR)


if __name__ == "__main__":
    main()
