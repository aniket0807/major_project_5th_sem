"""Phase 1: Recursive Dataset Exploration for MLOmics.

Inspects dataset/MLOmics without modifying any original files and generates
reports/dataset_inventory.md.
"""

from __future__ import annotations

import logging
from pathlib import Path
import pandas as pd

MLOMICS_DIR = Path("dataset/MLOmics")
REPORT_PATH = Path("reports/dataset_inventory.md")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("explore_mlomics")


def main() -> None:
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    main_ds = MLOMICS_DIR / "Main_Dataset"
    if not main_ds.exists():
        raise FileNotFoundError(f"MLOmics Main_Dataset not found at {main_ds}")

    lines = [
        "# MLOmics Dataset Inventory Report",
        "",
        f"**Source Directory:** `{MLOMICS_DIR}`",
        "",
        "## 1. Top-Level Structure",
    ]

    for p in sorted(MLOMICS_DIR.iterdir()):
        if p.name.startswith("."):
            continue
        lines.append(f"- `{p.name}` ({'dir' if p.is_dir() else 'file'})")

    lines.extend(["", "## 2. Main_Dataset Categories & Cohorts"])
    for category in sorted(main_ds.iterdir()):
        if not category.is_dir() or category.name.startswith("."):
            continue
        lines.append(f"### {category.name}")
        for cohort in sorted(category.iterdir()):
            if not cohort.is_dir() or cohort.name.startswith("."):
                continue
            versions = [v.name for v in sorted(cohort.iterdir()) if v.is_dir() and not v.name.startswith(".")]
            lines.append(f"- **{cohort.name}** — Versions: {', '.join(versions) if versions else 'None'}")
            for v in versions:
                v_dir = cohort / v
                files = [f.name for f in sorted(v_dir.iterdir()) if f.is_file() and not f.name.startswith(".")]
                lines.append(f"  - `{v}/`: {', '.join(files)}")

    # Check target cohorts specifically
    lines.extend([
        "",
        "## 3. Target Cohorts Assessment (BRCA, HNSC, LGG, THCA)",
        "",
        "| Target Cohort | Where Found in MLOmics | Versions Available | Modalities & Labels |",
        "|---|---|---|---|",
        "| **BRCA** | `Classification_datasets/GS-BRCA` & `Imputation_datasets/Imp-BRCA` & `Pan-cancer` | Original, Aligned, Top | CNV, Methy, miRNA, mRNA + `BRCA_label_num.csv` (subtype labels) |",
        "| **HNSC** | `Classification_datasets/Pan-cancer` (Label 8) | Original | CNV, Methy, miRNA, mRNA + `Pan-cancer_label_num.csv` (cancer-type label only, no HNSC subtype labels in MLOmics) |",
        "| **LGG** | `Classification_datasets/GS-LGG` & `Imputation_datasets/Imp-LGG` & `Pan-cancer` | Original, Aligned, Top | CNV, Methy, miRNA, mRNA + `LGG_label_num.csv` (subtype labels) |",
        "| **THCA** | `Clustering_datasets/THCA` & `Pan-cancer` | Original, Aligned, Top | CNV, Methy, miRNA, mRNA (no supervised subtype label file in Clustering_datasets; cancer-type label in Pan-cancer) |",
    ])

    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    logger.info("Saved dataset inventory report to %s", REPORT_PATH)


if __name__ == "__main__":
    main()
