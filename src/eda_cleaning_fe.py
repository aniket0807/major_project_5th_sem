"""Data cleaning, Exploratory Data Analysis (EDA), and Feature Engineering
for the Extracted_BRCA_HNSC_LGG_THCA multi-omics dataset.
"""

from pathlib import Path
import numpy as np
import pandas as pd
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns
    HAS_PLOT = True
except ImportError:
    HAS_PLOT = False
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif
from sklearn.preprocessing import StandardScaler

DATA_DIR = Path("dataset/Extracted_BRCA_HNSC_LGG_THCA")
EDA_DIR = Path("outputs/eda")
PROC_DIR = Path("outputs/processed")
MODALITIES = ["CNV", "Methy", "mRNA", "miRNA"]
TOP_K = 500


def load_modality(name: str) -> pd.DataFrame:
    """Load an omics CSV (features x samples) and transpose to (samples x features)."""
    path = DATA_DIR / f"{name}.csv"
    df = pd.read_csv(path, index_col=0)
    df = df.T
    df.index.name = "sample_id"
    df = df.apply(pd.to_numeric, errors="coerce").astype(np.float32)
    return df


def clean_modality(df: pd.DataFrame, name: str) -> tuple[pd.DataFrame, dict]:
    """Clean a modality DataFrame: handle inf/NaN, duplicates, and zero-variance features."""
    raw_shape = df.shape
    df = df.replace([np.inf, -np.inf], np.nan)
    missing_count = int(df.isna().sum().sum())

    # Drop features with >20% missing values, then impute remaining with median
    thresh = int(0.8 * len(df))
    df = df.dropna(axis=1, thresh=thresh)
    if df.isna().any().any():
        df = df.fillna(df.median(numeric_only=True))

    # Drop duplicate feature columns if any
    df = df.loc[:, ~df.columns.duplicated()]

    # Remove zero-variance features
    vt = VarianceThreshold(threshold=0.0)
    vals = vt.fit_transform(df.values)
    kept_cols = df.columns[vt.get_support()]
    df_clean = pd.DataFrame(vals, index=df.index, columns=kept_cols, dtype=np.float32)

    stats = {
        "modality": name,
        "raw_samples": raw_shape[0],
        "raw_features": raw_shape[1],
        "missing_values": missing_count,
        "clean_features": df_clean.shape[1],
        "mean": float(df_clean.values.mean()),
        "std": float(df_clean.values.std()),
        "min": float(df_clean.values.min()),
        "max": float(df_clean.values.max()),
    }
    return df_clean, stats


def plot_class_distribution(labels: pd.DataFrame) -> None:
    """Save bar plot of cancer type counts."""
    counts = labels["cancer_type"].value_counts()
    plt.figure(figsize=(7, 4.5))
    ax = sns.barplot(x=counts.index, y=counts.values, palette="Set2")
    for i, v in enumerate(counts.values):
        ax.text(i, v + 10, str(v), ha="center", fontweight="bold")
    plt.title("Sample Distribution by Cancer Type")
    plt.xlabel("Cancer Type")
    plt.ylabel("Number of Samples")
    plt.tight_layout()
    plt.savefig(EDA_DIR / "class_distribution.png", dpi=150)
    plt.close()


def plot_feature_counts(summary_df: pd.DataFrame) -> None:
    """Save grouped bar plot comparing raw, cleaned, and selected feature counts."""
    melted = summary_df.melt(
        id_vars="modality",
        value_vars=["raw_features", "clean_features", "selected_features"],
        var_name="Stage",
        value_name="Feature Count",
    )
    plt.figure(figsize=(8, 4.5))
    sns.barplot(data=melted, x="modality", y="Feature Count", hue="Stage", palette="viridis")
    plt.title("Feature Counts Across Cleaning & Selection Stages")
    plt.xlabel("Omics Modality")
    plt.ylabel("Number of Features (log scale)")
    plt.yscale("log")
    plt.tight_layout()
    plt.savefig(EDA_DIR / "feature_counts.png", dpi=150)
    plt.close()


def plot_pca_modalities(scaled_data: dict[str, pd.DataFrame], labels: pd.DataFrame) -> None:
    """Save 2x2 PCA scatter plots colored by cancer type."""
    fig, axes = plt.subplots(2, 2, figsize=(11, 9))
    cancer_types = labels["cancer_type"].values
    for ax, name in zip(axes.flat, MODALITIES):
        pca = PCA(n_components=2, random_state=42)
        coords = pca.fit_transform(scaled_data[name].values)
        var = pca.explained_variance_ratio_ * 100
        sns.scatterplot(
            x=coords[:, 0],
            y=coords[:, 1],
            hue=cancer_types,
            palette="Set2",
            s=16,
            alpha=0.75,
            ax=ax,
            legend=(name == "CNV"),
        )
        ax.set_title(f"{name} PCA (PC1: {var[0]:.1f}%, PC2: {var[1]:.1f}%)")
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
    plt.tight_layout()
    plt.savefig(EDA_DIR / "pca_2d_modalities.png", dpi=150)
    plt.close()


def main() -> None:
    EDA_DIR.mkdir(parents=True, exist_ok=True)
    PROC_DIR.mkdir(parents=True, exist_ok=True)

    labels = pd.read_csv(DATA_DIR / "labels.csv").set_index("sample_id")
    print(f"Loaded labels: {labels.shape}")
    print("Class distribution:\n", labels["cancer_type"].value_counts(), "\n")

    cleaned_data: dict[str, pd.DataFrame] = {}
    stats_list: list[dict] = []

    for name in MODALITIES:
        df = load_modality(name)
        df_clean, stats = clean_modality(df, name)
        cleaned_data[name] = df_clean
        stats_list.append(stats)
        print(
            f"[{name}] raw={stats['raw_features']} -> clean={stats['clean_features']} "
            f"(missing={stats['missing_values']}, mean={stats['mean']:.4f}, std={stats['std']:.4f})"
        )

    # Align samples across all modalities and labels
    common_samples = labels.index
    for name in MODALITIES:
        common_samples = common_samples.intersection(cleaned_data[name].index)
    labels = labels.loc[common_samples]
    for name in MODALITIES:
        cleaned_data[name] = cleaned_data[name].loc[common_samples]
    print(f"\nAligned common samples across all modalities: {len(common_samples)}")

    # Feature Engineering: Standardize + SelectKBest (ANOVA F-test)
    scaled_data: dict[str, pd.DataFrame] = {}
    y = labels["label_num"].values

    for i, name in enumerate(MODALITIES):
        df_c = cleaned_data[name]
        scaler = StandardScaler()
        x_scaled = scaler.fit_transform(df_c.values)
        scaled_df = pd.DataFrame(x_scaled, index=df_c.index, columns=df_c.columns, dtype=np.float32)
        scaled_data[name] = scaled_df

        k = min(TOP_K, scaled_df.shape[1])
        selector = SelectKBest(score_func=f_classif, k=k)
        x_sel = selector.fit_transform(scaled_df.values, y)
        sel_cols = scaled_df.columns[selector.get_support()]
        fe_df = pd.DataFrame(x_sel, index=scaled_df.index, columns=sel_cols, dtype=np.float32)
        fe_df.to_csv(PROC_DIR / f"{name}_fe.csv")
        stats_list[i]["selected_features"] = fe_df.shape[1]
        print(f"[{name}] Engineered & saved {fe_df.shape} -> {PROC_DIR / f'{name}_fe.csv'}")

    labels.to_csv(PROC_DIR / "labels_clean.csv")

    summary_df = pd.DataFrame(stats_list)
    try:
        summary_df.to_csv(EDA_DIR / "eda_summary.csv", index=False)
    except PermissionError:
        print(f"Warning: {EDA_DIR / 'eda_summary.csv'} is locked/open; skipping overwrite.")

    # Generate EDA plots if matplotlib/seaborn are available
    if HAS_PLOT:
        plot_class_distribution(labels)
        plot_feature_counts(summary_df)
        plot_pca_modalities(scaled_data, labels)
        print(f"\nSaved EDA plots and summary to {EDA_DIR}/")
    else:
        print(f"\nSaved EDA summary to {EDA_DIR / 'eda_summary.csv'} (plots skipped: matplotlib/seaborn not installed)")


if __name__ == "__main__":
    main()
