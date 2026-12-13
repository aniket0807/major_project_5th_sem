"""Phase 3: Exploratory Data Analysis on Preprocessed Training Data.

Generates figures in results/eda/ and a summary report in reports/eda_report.md.
Uses training split only for distribution/PCA/correlation analysis to avoid test leakage.
"""

from __future__ import annotations

import logging
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA

PROC_DIR = Path("data/processed")
FIG_DIR = Path("results/eda")
REPORT_PATH = Path("reports/eda_report.md")
MODALITIES = ["CNV", "Methy", "miRNA", "mRNA"]

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("eda_phase3")


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    # 1. Cohort distribution across splits
    split_dfs = []
    for split in ["train", "val", "test"]:
        df_l = pd.read_csv(PROC_DIR / f"labels_{split}.csv")
        df_l["split"] = split
        split_dfs.append(df_l)
    all_labels = pd.concat(split_dfs, ignore_index=True)

    plt.figure(figsize=(8, 4.5))
    sns.countplot(data=all_labels, x="cancer_type", hue="split", palette="Set2")
    plt.title("Sample Distribution Across Cancer Cohorts and Splits")
    plt.xlabel("Cancer Cohort")
    plt.ylabel("Sample Count")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "cohort_split_distribution.png", dpi=150)
    plt.close()

    # 2. Load training modalities
    train_data = {m: pd.read_csv(PROC_DIR / f"{m}_train.csv", index_col=0) for m in MODALITIES}
    y_train = pd.read_csv(PROC_DIR / "labels_train.csv", index_col=0)["cancer_type"]

    # 3. Modality feature value distributions (sampled)
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for ax, m in zip(axes.flat, MODALITIES):
        vals = train_data[m].to_numpy(dtype=np.float32).ravel()
        sampled = vals[::max(1, vals.size // 50000)]
        sns.histplot(sampled, bins=60, kde=True, ax=ax, color="teal")
        ax.set_title(f"{m} (Train) — Normalized Distribution")
        ax.set_xlabel("Standardized Value")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "modality_feature_distributions.png", dpi=150)
    plt.close()

    # 4. 2D PCA per modality (Train)
    fig, axes = plt.subplots(2, 2, figsize=(11, 9))
    pca_summary = []
    for ax, m in zip(axes.flat, MODALITIES):
        pca = PCA(n_components=2, random_state=42)
        coords = pca.fit_transform(train_data[m].values)
        var = pca.explained_variance_ratio_ * 100
        pca_summary.append((m, var[0], var[1]))
        sns.scatterplot(
            x=coords[:, 0], y=coords[:, 1], hue=y_train.values,
            palette="Set2", s=16, alpha=0.75, ax=ax, legend=(m == "CNV")
        )
        ax.set_title(f"{m} PCA (PC1: {var[0]:.1f}%, PC2: {var[1]:.1f}%)")
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "pca_2d_train.png", dpi=150)
    plt.close()

    # 5. Top 15 mRNA features correlation heatmap
    top_mrna = train_data["mRNA"].iloc[:, :15]
    plt.figure(figsize=(9, 7))
    sns.heatmap(top_mrna.corr(), cmap="coolwarm", center=0, square=True)
    plt.title("Correlation Heatmap (Top 15 Selected mRNA Features, Train)")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "top_feature_correlations.png", dpi=150)
    plt.close()

    # 6. Write EDA report
    ct_counts = all_labels.groupby(["cancer_type", "split"]).size().unstack(fill_value=0)
    lines = [
        "# Phase 3: Exploratory Data Analysis (EDA) Report",
        "",
        "## 1. Cohort & Split Distribution",
        "",
        "| Cancer Cohort | Train | Val | Test | Total |",
        "|---|---:|---:|---:|---:|",
    ]
    for ctype, row in ct_counts.iterrows():
        tot = int(row["train"] + row["val"] + row["test"])
        lines.append(f"| {ctype} | {row['train']} | {row['val']} | {row['test']} | {tot} |")

    lines.extend([
        "",
        "## 2. PCA Variance Explained (Training Set)",
        "",
        "| Modality | PC1 (%) | PC2 (%) |",
        "|---|---:|---:|",
    ])
    for m, pc1, pc2 in pca_summary:
        lines.append(f"| {m} | {pc1:.2f}% | {pc2:.2f}% |")

    lines.extend([
        "",
        "## 3. Generated Figures (`results/eda/`)",
        "- `cohort_split_distribution.png`",
        "- `modality_feature_distributions.png`",
        "- `pca_2d_train.png`",
        "- `top_feature_correlations.png`",
    ])
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    logger.info("Phase 3 EDA complete. Report saved to %s", REPORT_PATH)


if __name__ == "__main__":
    main()
