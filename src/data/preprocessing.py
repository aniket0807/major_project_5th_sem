"""Phase 2: Leakage-Free Multi-Omics Data Preprocessing Pipeline.

Performs patient-level stratified splitting (70/15/15) BEFORE fitting any
variance threshold, scaler, or feature selector, then saves train/val/test
splits, modality availability masks, and metadata to data/processed/.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

RAW_DIR = Path("dataset/Extracted_BRCA_HNSC_LGG_THCA")
OUT_DIR = Path("data/processed")
MODALITIES = ["CNV", "Methy", "miRNA", "mRNA"]
RANDOM_SEED = 42
TOP_K = 500

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("preprocessing")


def extract_patient_id(sample_id: str) -> str:
    """Extract 12-character TCGA patient barcode."""
    parts = str(sample_id).split("-")
    if len(parts) >= 3 and parts[0] == "TCGA":
        return "-".join(parts[:3])
    return str(sample_id)[:12]


def load_modality(name: str) -> pd.DataFrame:
    """Load feature-by-sample CSV and transpose to sample-by-feature."""
    df = pd.read_csv(RAW_DIR / f"{name}.csv", index_col=0).T
    df.index.name = "sample_id"
    return df.apply(pd.to_numeric, errors="coerce").astype(np.float32)


def main(top_k: int = TOP_K, seed: int = RANDOM_SEED) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "selected_features").mkdir(parents=True, exist_ok=True)

    labels = pd.read_csv(RAW_DIR / "labels.csv").set_index("sample_id")
    labels["patient_id"] = [extract_patient_id(s) for s in labels.index]

    data = {m: load_modality(m) for m in MODALITIES}
    common = labels.index
    for m in MODALITIES:
        common = common.intersection(data[m].index)
    labels = labels.loc[common]
    for m in MODALITIES:
        data[m] = data[m].loc[common]

    # Patient-level stratified split: 70% train, 15% val, 15% test
    patients = labels["patient_id"].unique()
    patient_labels = labels.groupby("patient_id")["label_num"].first().loc[patients]

    p_train, p_temp, _, y_temp = train_test_split(
        patients, patient_labels, test_size=0.30, stratify=patient_labels, random_state=seed
    )
    p_val, p_test = train_test_split(
        p_temp, test_size=0.50, stratify=y_temp, random_state=seed
    )

    splits = {
        "train": labels.index[labels["patient_id"].isin(p_train)],
        "val": labels.index[labels["patient_id"].isin(p_val)],
        "test": labels.index[labels["patient_id"].isin(p_test)],
    }
    logger.info(
        "Patient-level split sizes -> train: %d, val: %d, test: %d",
        len(splits["train"]), len(splits["val"]), len(splits["test"]),
    )

    # Save split labels & natural modality masks (1 = available)
    for split_name, idx in splits.items():
        labels.loc[idx].to_csv(OUT_DIR / f"labels_{split_name}.csv")
        mask = pd.DataFrame(1, index=idx, columns=MODALITIES, dtype=np.int8)
        mask.to_csv(OUT_DIR / f"modality_mask_{split_name}.csv")

    y_train = labels.loc[splits["train"], "label_num"].values
    feature_summary = {}

    for m in MODALITIES:
        df_m = data[m]
        x_train = df_m.loc[splits["train"]].values
        x_val = df_m.loc[splits["val"]].values
        x_test = df_m.loc[splits["test"]].values
        cols = df_m.columns

        # 1. VarianceThreshold fitted on train only
        vt = VarianceThreshold(threshold=0.0)
        x_train = vt.fit_transform(x_train)
        x_val = vt.transform(x_val)
        x_test = vt.transform(x_test)
        cols = cols[vt.get_support()]

        # 2. StandardScaler fitted on train only
        scaler = StandardScaler()
        x_train = scaler.fit_transform(x_train)
        x_val = scaler.transform(x_val)
        x_test = scaler.transform(x_test)

        # 3. SelectKBest (ANOVA F-test) fitted on train only
        k = min(top_k, x_train.shape[1])
        selector = SelectKBest(score_func=f_classif, k=k)
        x_train = selector.fit_transform(x_train, y_train)
        x_val = selector.transform(x_val)
        x_test = selector.transform(x_test)

        sel_mask = selector.get_support()
        sel_cols = cols[sel_mask]
        pd.DataFrame({
            "feature": sel_cols,
            "f_score": selector.scores_[sel_mask],
            "p_value": selector.pvalues_[sel_mask],
        }).sort_values("f_score", ascending=False).to_csv(
            OUT_DIR / "selected_features" / f"{m}_features.csv", index=False
        )

        for split_name, arr in [("train", x_train), ("val", x_val), ("test", x_test)]:
            pd.DataFrame(arr, index=splits[split_name], columns=sel_cols, dtype=np.float32).to_csv(
                OUT_DIR / f"{m}_{split_name}.csv"
            )

        feature_summary[m] = {"raw": int(df_m.shape[1]), "selected": int(len(sel_cols))}
        logger.info("[%s] %d -> %d features saved.", m, df_m.shape[1], len(sel_cols))

    meta = {
        "random_seed": seed,
        "top_k": top_k,
        "splits": {k: int(len(v)) for k, v in splits.items()},
        "features": feature_summary,
    }
    (OUT_DIR / "preprocessing_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    logger.info("Phase 2 preprocessing complete. Outputs saved to %s", OUT_DIR)


if __name__ == "__main__":
    main()
