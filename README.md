# Missing-Modality-Aware Multimodal Deep Learning for Cancer Classification (MAMF-Net)

## 1. Project Overview
This research project investigates **Missing-Modality-Aware Multimodal Deep Learning** using TCGA multi-omics data from **MLOmics** across four cancer cohorts:
- **BRCA** (Breast Invasive Carcinoma — 757 samples)
- **HNSC** (Head and Neck Squamous Cell Carcinoma — 506 samples)
- **LGG** (Brain Lower-Grade Glioma — 506 samples)
- **THCA** (Thyroid Carcinoma — 494 samples)

Four molecular modalities are used: **CNV**, **DNA Methylation (Methy)**, **miRNA**, and **mRNA**.

---

## 2. Reproducible Environment Setup
```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

---

## 3. Pipeline & Execution Order

| Phase | Script | Output |
|---|---|---|
| **1. Dataset Exploration** | `.venv\Scripts\python.exe src\explore_mlomics.py` | `reports/dataset_inventory.md` |
| **1b. Raw Data Inspection** | `.venv\Scripts\python.exe src\data_inspection.py` | `outputs/reports/data_inspection_report.txt` |
| **2. Leakage-Free Preprocessing** | `.venv\Scripts\python.exe src\data\preprocessing.py` | `data/processed/` (70/15/15 patient split) |
| **3. Exploratory Data Analysis** | `.venv\Scripts\python.exe src\eda_phase3.py` | `reports/eda_report.md`, `results/eda/` |
| **4. Baseline Models** | `.venv\Scripts\python.exe src\baselines\run_baselines.py` | `results/metrics/baseline_results.csv` |
| **5. Train MAMF-Net** | `.venv\Scripts\python.exe -m src.training.train_mamf` | `results/checkpoints/mamf_net_best.pt` |
| **6. Missing-Modality Eval** | `.venv\Scripts\python.exe -m src.evaluation.missing_modality_eval` | `results/metrics/missing_modality_results.csv` |
| **7. Detailed Evaluation** | `.venv\Scripts\python.exe -m src.evaluation.evaluate_phase7` | `results/metrics/phase7_classification_report.csv` |
| **8. Ablation Study** | `.venv\Scripts\python.exe -m src.evaluation.ablation_study` | `results/metrics/ablation_results.csv` |
| **9. Comparative Study** | `.venv\Scripts\python.exe -m src.comparison.run_comparison` | `results/comparisons/`, `reports/comparative_analysis.md` |
| **10. Demo Data & Web App** | `uvicorn backend.app.main:app --reload --port 8000` & `cd frontend; npm run dev` | FastAPI + React UI (`http://localhost:5173`) |
| **11. Explainable AI (XAI)** | Integrated in `/api/explain/*` & `/xai` page | `reports/explainable_ai_report.md` |

---

## 4. Key Research Findings
- **Complete Modalities (Test Set, 340 samples):** `MAMF-Net` achieves **99.41% Accuracy**, **0.9945 Macro-F1**, **0.9921 MCC**, and **0.9999 Macro-AUROC**.
- **Missing-Modality Robustness:** Under **50% random missingness**, `MAMF-Net` maintains **94.12%–96.18% Accuracy** (`MCC = 0.9221–0.9492`), whereas unmasked fusion drops to **72.65% Accuracy** (`MCC = 0.6665`).
- **Research Limitation:** In `MLOmics`, `GS-BRCA` and `GS-LGG` include within-cancer subtype labels, whereas `HNSC` and `THCA` are only labeled at the cancer-type level (`Pan-cancer` / `Clustering_datasets`).
