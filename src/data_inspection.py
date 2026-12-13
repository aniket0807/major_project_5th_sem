"""Phase 1: Dataset Inspection and Quality Assessment for TCGA Multi-Omics Data.

Inspects raw CSV files in dataset/Extracted_BRCA_HNSC_LGG_THCA/ without modifying them,
generates outputs/reports/data_inspection_report.txt, and saves diagnostic plots.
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

DATA_DIR = Path("dataset/Extracted_BRCA_HNSC_LGG_THCA")
REPORT_DIR = Path("outputs/reports")
FIG_DIR = REPORT_DIR / "figures"
MODALITIES = ["CNV", "Methy", "miRNA", "mRNA"]

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("data_inspection")


def extract_patient_id(sample_id: str) -> str:
    """Extract 12-character TCGA patient barcode (e.g., TCGA-AO-A0JJ)."""
    parts = str(sample_id).split("-")
    if len(parts) >= 3 and parts[0] == "TCGA":
        return "-".join(parts[:3])
    return str(sample_id)[:12]


def inspect_modality(name: str) -> dict:
    """Load and inspect a single molecular modality CSV."""
    path = DATA_DIR / f"{name}.csv"
    logger.info("Inspecting %s...", path)
    df = pd.read_csv(path, low_memory=False)

    first_col = df.columns[0]
    sample_cols = list(df.columns[1:])
    feature_ids = df[first_col].astype(str).tolist()

    # Orientation check: TCGA sample IDs start with 'TCGA-'
    tcga_in_cols = sum(1 for c in sample_cols if str(c).startswith("TCGA-"))
    tcga_in_rows = sum(1 for r in feature_ids[:50] if str(r).startswith("TCGA-"))
    orientation = "feature-by-sample" if tcga_in_cols > tcga_in_rows else "sample-by-feature"

    num_df = df[sample_cols].apply(pd.to_numeric, errors="coerce")
    n_total = num_df.size
    n_nan = int(num_df.isna().sum().sum())
    n_inf = int(np.isinf(num_df.to_numpy(dtype=np.float64, copy=False)).sum())
    non_numeric_coerced = n_nan - int(df[sample_cols].isna().sum().sum())

    dup_samples = int(pd.Index(sample_cols).duplicated().sum())
    dup_features = int(pd.Index(feature_ids).duplicated().sum())
    patient_ids = [extract_patient_id(s) for s in sample_cols]
    unique_patients = len(set(patient_ids))

    vals = num_df.to_numpy(dtype=np.float64).ravel()
    finite_vals = vals[np.isfinite(vals)]

    return {
        "name": name,
        "shape": df.shape,
        "orientation": orientation,
        "first_col_name": first_col,
        "n_features": len(feature_ids),
        "n_samples": len(sample_cols),
        "unique_patients": unique_patients,
        "dup_samples": dup_samples,
        "dup_features": dup_features,
        "n_total": n_total,
        "n_nan": n_nan,
        "nan_pct": (n_nan / n_total * 100.0) if n_total else 0.0,
        "n_inf": n_inf,
        "non_numeric_coerced": max(0, non_numeric_coerced),
        "dtypes": df[sample_cols].dtypes.value_counts().to_dict(),
        "mean": float(np.mean(finite_vals)) if finite_vals.size else np.nan,
        "std": float(np.std(finite_vals)) if finite_vals.size else np.nan,
        "min": float(np.min(finite_vals)) if finite_vals.size else np.nan,
        "q25": float(np.percentile(finite_vals, 25)) if finite_vals.size else np.nan,
        "median": float(np.median(finite_vals)) if finite_vals.size else np.nan,
        "q75": float(np.percentile(finite_vals, 75)) if finite_vals.size else np.nan,
        "max": float(np.max(finite_vals)) if finite_vals.size else np.nan,
        "sample_ids": set(sample_cols),
        "patient_ids": set(patient_ids),
        "sampled_values": finite_vals[::max(1, finite_vals.size // 50000)],
    }


def plot_class_distribution(labels_df: pd.DataFrame) -> None:
    """Plot cancer type distribution."""
    counts = labels_df["cancer_type"].value_counts()
    plt.figure(figsize=(7, 4.5))
    ax = sns.barplot(x=counts.index, y=counts.values, hue=counts.index, palette="Set2", legend=False)
    for i, v in enumerate(counts.values):
        ax.text(i, v + 10, str(v), ha="center", fontweight="bold")
    plt.title("Sample Distribution by Cancer Type")
    plt.xlabel("Cancer Type")
    plt.ylabel("Sample Count")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "class_distribution.png", dpi=150)
    plt.close()


def plot_feature_distributions(mod_results: list[dict]) -> None:
    """Plot sampled value distributions across modalities."""
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for ax, res in zip(axes.flat, mod_results):
        sns.histplot(res["sampled_values"], bins=60, kde=True, ax=ax, color="steelblue")
        ax.set_title(f"{res['name']} Value Distribution (mean={res['mean']:.2f}, std={res['std']:.2f})")
        ax.set_xlabel("Value")
        ax.set_ylabel("Frequency")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "feature_value_distributions.png", dpi=150)
    plt.close()


def plot_sample_availability(mod_results: list[dict], all_samples: list[str]) -> None:
    """Plot modality availability counts and missingness heatmap."""
    avail = pd.DataFrame(
        {res["name"]: [1 if s in res["sample_ids"] else 0 for s in all_samples] for res in mod_results},
        index=all_samples,
    )
    # Bar chart of sample counts per modality
    plt.figure(figsize=(7, 4))
    counts = avail.sum()
    ax = sns.barplot(x=counts.index, y=counts.values, hue=counts.index, palette="viridis", legend=False)
    for i, v in enumerate(counts.values):
        ax.text(i, v + 20, str(int(v)), ha="center", fontweight="bold")
    plt.title("Sample Availability Across Modalities")
    plt.ylabel("Available Samples")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "sample_availability.png", dpi=150)
    plt.close()

    # Heatmap of availability (subsampled if large)
    step = max(1, len(avail) // 200)
    plt.figure(figsize=(7, 6))
    sns.heatmap(avail.iloc[::step], cmap="YlGnBu", cbar=True, yticklabels=False)
    plt.title("Modality Availability Heatmap (1 = Available, 0 = Missing)")
    plt.xlabel("Modality")
    plt.ylabel("Samples (subsampled)")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "missing_value_heatmap.png", dpi=150)
    plt.close()


def main() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    labels_df = pd.read_csv(DATA_DIR / "labels.csv")
    label_num_df = pd.read_csv(DATA_DIR / "label_num.csv")
    logger.info("Loaded labels.csv %s and label_num.csv %s", labels_df.shape, label_num_df.shape)

    mod_results = [inspect_modality(m) for m in MODALITIES]

    all_sample_union = set().union(*(r["sample_ids"] for r in mod_results))
    common_samples = set.intersection(*(r["sample_ids"] for r in mod_results))
    all_patient_union = set().union(*(r["patient_ids"] for r in mod_results))
    common_patients = set.intersection(*(r["patient_ids"] for r in mod_results))

    # Build report
    lines = [
        "=" * 72,
        "PHASE 1: MULTI-OMICS DATASET INSPECTION & QUALITY ASSESSMENT REPORT",
        "=" * 72,
        f"Source Directory: {DATA_DIR}",
        "",
        "1. LABEL FILES INSPECTION",
        f"  - labels.csv shape: {labels_df.shape}, columns: {list(labels_df.columns)}",
        f"  - label_num.csv shape: {label_num_df.shape}, columns: {list(label_num_df.columns)}",
        f"  - Missing values in labels.csv: {int(labels_df.isna().sum().sum())}",
        f"  - Duplicate sample_ids in labels.csv: {int(labels_df['sample_id'].duplicated().sum())}",
        "  - Class distribution (cancer_type):",
    ]
    for ctype, cnt in labels_df["cancer_type"].value_counts().items():
        pct = cnt / len(labels_df) * 100
        lines.append(f"      {ctype}: {cnt} ({pct:.2f}%)")

    lines.extend(["", "2. MOLECULAR MODALITIES INSPECTION"])
    for r in mod_results:
        lines.extend([
            f"  [{r['name']}]",
            f"    Shape: {r['shape']} | Orientation: {r['orientation']} (ID col: '{r['first_col_name']}')",
            f"    Features: {r['n_features']} (duplicates: {r['dup_features']})",
            f"    Samples: {r['n_samples']} (duplicates: {r['dup_samples']}) | Unique Patients: {r['unique_patients']}",
            f"    Missing (NaN): {r['n_nan']} ({r['nan_pct']:.4f}%) | Inf: {r['n_inf']} | Non-numeric coerced: {r['non_numeric_coerced']}",
            f"    Distribution: min={r['min']:.4f}, q25={r['q25']:.4f}, median={r['median']:.4f}, "
            f"q75={r['q75']:.4f}, max={r['max']:.4f}, mean={r['mean']:.4f}, std={r['std']:.4f}",
        ])

    lines.extend([
        "",
        "3. CROSS-MODALITY SAMPLE & PATIENT ALIGNMENT",
        f"  - Total unique samples (union): {len(all_sample_union)}",
        f"  - Common samples across all 4 modalities: {len(common_samples)}",
        f"  - Samples missing >=1 modality: {len(all_sample_union) - len(common_samples)}",
        f"  - Total unique patients (union): {len(all_patient_union)}",
        f"  - Common patients across all 4 modalities: {len(common_patients)}",
        "=" * 72,
    ])

    report_path = REPORT_DIR / "data_inspection_report.txt"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    logger.info("Saved inspection report to %s", report_path)

    plot_class_distribution(labels_df)
    plot_feature_distributions(mod_results)
    plot_sample_availability(mod_results, sorted(all_sample_union))
    logger.info("Saved inspection figures to %s", FIG_DIR)


if __name__ == "__main__":
    main()
