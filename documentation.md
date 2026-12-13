# Missing-Modality-Aware Multimodal Deep Learning for Cancer Classification (MAMF-Net)

**Research Paper Reference Documentation**

---

## 1. Abstract
Multi-omics cancer classification integrates complementary molecular views—Copy Number Variation (CNV), DNA Methylation (Methy), microRNA expression (miRNA), and messenger RNA expression (mRNA)—to improve diagnostic accuracy. However, in real-world clinical settings, not all molecular modalities are available for every patient. Standard multimodal models either discard incomplete patients or degrade sharply when modalities are missing. We present **MAMF-Net (Missing-Aware Multimodal Fusion Network)**, a modular PyTorch architecture that combines modality-specific MLP encoders, binary availability masks, and a learned `ConfidenceGatedFusion` mechanism. Evaluated on **2,263 TCGA patients** across four cancer cohorts (**BRCA, HNSC, LGG, THCA**) from the **MLOmics** database using a strict leakage-free 70/15/15 patient-level split, MAMF-Net achieves **99.41% accuracy (MCC = 0.9921, Macro-AUROC = 0.9999)** with complete modalities and maintains **94.12%–96.18% accuracy** under **50% random modality missingness**, outperforming unmasked fusion (**72.65% accuracy**) by **+23.53%**.

---

## 2. Dataset & Cohort Inventory
- **Source:** MLOmics (*Cancer Multi-Omics Database for Machine Learning*, derived from TCGA).
- **Extracted Cohort Directory:** `dataset/Extracted_BRCA_HNSC_LGG_THCA/`
- **Total Aligned Samples / Unique Patients:** **2,263** (0 missing values, 0 duplicate sample IDs, 0 duplicate features).
- **Class Distribution:**
  - **BRCA** (Breast Invasive Carcinoma): **757** (33.45%)
  - **HNSC** (Head and Neck Squamous Cell Carcinoma): **506** (22.36%)
  - **LGG** (Brain Lower-Grade Glioma): **506** (22.36%)
  - **THCA** (Thyroid Carcinoma): **494** (21.83%)
- **Raw Modalities (Feature-by-Sample orientation):**
  - `CNV`: 3,105 features (mean = -0.0534, std = 0.9105)
  - `Methy`: 3,139 features (mean = 0.0980, std = 1.0063)
  - `miRNA`: 383 features (mean = -0.0048, std = 0.9785)
  - `mRNA`: 3,217 features (mean = 0.0566, std = 1.0194)

---

## 3. Leakage-Free Preprocessing Methodology (`src/data/preprocessing.py`)
1. **Orientation & Alignment:** Transposed all four molecular matrices to sample-by-feature (`2,263 × D`) and aligned by `sample_id` and 12-character TCGA `patient_id`.
2. **Patient-Level Stratified Split (First):** Split patients into **Train (1,584 / 70%)**, **Validation (339 / 15%)**, and **Test (340 / 15%)** (`random_state=42`) *before* any statistical transformation.
3. **Train-Only Fitting:**
   - `VarianceThreshold(0.0)`
   - `StandardScaler()` (fitted separately per modality on training data only)
   - `SelectKBest(f_classif, k=min(500, n_features))` -> **500** features each for `CNV`, `Methy`, `mRNA`, and **383** for `miRNA` (1,883 total features).

---

## 4. Proposed Architecture: MAMF-Net (`src/models/mamf_net.py`)
1. **`ModalityEncoder`:** Separate MLP per modality (`in_dim -> 128 -> 64`) with `LayerNorm`, `ReLU`, and `Dropout(0.3)`.
2. **Binary Availability Mask:** `mask ∈ {0, 1}^{B × 4}` explicitly zeros out latent vectors of missing modalities.
3. **`ModalityReliabilityEstimator` & `ConfidenceGatedFusion`:** Computes a scalar reliability logit per modality, masks unavailable modalities with `-1e9` prior to `softmax`, normalizes weights over available modalities only, and computes a weighted sum of latent representations.
4. **Classifier Head:** `Dropout(0.3) -> Linear(64, 4)` trained with `CrossEntropyLoss` and `AdamW` (`lr=1e-3`, `weight_decay=1e-4`, 30 epochs, batch size 64).

---

## 5. Experimental Results (Unseen Test Set, N = 340)

### 5.1 Baseline Comparison (Complete Modalities)
| Model | Test Accuracy | Macro-F1 | MCC |
|---|---:|---:|---:|
| `Single-MLP (CNV)` | 0.6176 | 0.5629 | 0.5255 |
| `Single-MLP (Methy)` | 0.9882 | 0.9890 | 0.9841 |
| `Single-MLP (miRNA)` | 0.9941 | 0.9945 | 0.9921 |
| `Single-MLP (mRNA)` | 0.9941 | 0.9945 | 0.9921 |
| `Early-Fusion MLP` | 0.9941 | 0.9945 | 0.9921 |
| `Late-Fusion (Avg)` | 0.9941 | 0.9945 | 0.9921 |
| `Masked-Fusion Baseline` | 0.9941 | 0.9945 | 0.9921 |
| **MAMF-Net (Proposed)** | **0.9941** | **0.9945** | **0.9921** |

### 5.2 Per-Class Performance (MAMF-Net, Complete Modalities, Macro-AUROC = 0.9999)
| Cancer Cohort | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| `BRCA` | 0.9912 | 0.9912 | 0.9912 | 114 |
| `HNSC` | 0.9868 | 0.9868 | 0.9868 | 76 |
| `LGG` | 1.0000 | 1.0000 | 1.0000 | 76 |
| `THCA` | 1.0000 | 1.0000 | 1.0000 | 74 |

### 5.3 Missing-Modality Robustness (`src/evaluation/missing_modality_eval.py`)
| Scenario | Accuracy | Macro-F1 | MCC |
|---|---:|---:|---:|
| `All 4 Modalities` | 0.9941 | 0.9945 | 0.9921 |
| `Random 10% Missing` | 0.9941 | 0.9945 | 0.9921 |
| `Random 20% Missing` | 0.9941 | 0.9945 | 0.9921 |
| `Random 30% Missing` | 0.9735 | 0.9736 | 0.9644 |
| `Random 40% Missing` | 0.9676 | 0.9665 | 0.9569 |
| `Random 50% Missing` | 0.9412 | 0.9386 | 0.9221 |
| `CNV only` (3 missing) | 0.5735 | 0.4958 | 0.4889 |

### 5.4 Ablation Study (`src/evaluation/ablation_study.py`)
| Variant | Complete Acc | 50% Random Missing Acc | CNV-Only Acc |
|---|---:|---:|---:|
| `1. No Mask / No Confidence` | 0.9971 | 0.7265 (MCC 0.6665) | 0.3353 (MCC 0.0000) |
| `2. Masked Equal Average` | 0.9971 | 0.9618 (MCC 0.9489) | 0.5971 (MCC 0.4985) |
| `3. Complete MAMF-Net` | 0.9971 | 0.9618 (MCC 0.9492) | 0.5412 (MCC 0.4528) |

---

## 6. Research Limitations
1. **Cancer-Type vs. Within-Cancer Subtypes:** In `MLOmics`, `GS-BRCA` and `GS-LGG` contain within-cancer molecular subtype labels, whereas `HNSC` and `THCA` are only labeled at the cancer-type level (`Pan-cancer` / `Clustering_datasets`). Thus, the 4-class experiments evaluate cross-cancer classification.
2. **Simulated Missingness:** Because the extracted 2,263-sample cohort has complete natural availability across all 4 modalities, missingness was evaluated via controlled, reproducible simulation (`seed=42`).

---

## 7. Figure Index
- `outputs/reports/figures/`: `class_distribution.png`, `sample_availability.png`, `missing_value_heatmap.png`, `feature_value_distributions.png`
- `outputs/eda/`: `feature_counts.png`
- `results/eda/`: `cohort_split_distribution.png`, `modality_feature_distributions.png`, `pca_2d_train.png`, `top_feature_correlations.png`
- `results/figures/`: `fig04_class_distribution_subtypes.png`, `fig08_before_after_normalization.png`, `fig09_mamf_net_architecture.png`, `fig10_missing_modality_simulation.png`, `fig11_modality_contribution.png`, `confusion_matrix_complete.png`, `confusion_matrix_50pct_missing.png`, `fig14_roc_curve.png`, `fig15_precision_recall_curve.png`, `fig16_model_performance_comparison.png`, `missingness_vs_performance.png`, `fig18_ablation_study.png`, `fig19_explainability_analysis.png`, `fig20_modality_wise_performance.png`, `model_architecture.{svg,png,pdf,mmd}`, `missing_modality_fusion_detail.{svg,png,pdf}`
- `results/comparisons/figures/`: `overall_model_comparison.png`, `random_missingness_comparison.png`

---

## 8. Comparative Study, Explainable AI & Web Application
- **Comparative Evaluation (`reports/comparative_analysis.md`):** Compared `MAMF-Net` against `Early Fusion`, `MOGONET`, `M3Care`, `MUSE`, and `MAGNET` on the same 70/15/15 split (`MAGNET` 99.71% complete; `MUSE`/`M3Care` 95.00% and `MAMF-Net` 94.12% at 50% missingness).
- **Explainable AI (`reports/explainable_ai_report.md`):** Integrated `Captum` Integrated Gradients, `SHAP` GradientExplainer, and `ConfidenceGatedFusion` modality weights.
- **Full-Stack Demo:** FastAPI backend (`backend/app/main.py`) + React/Vite/Tailwind frontend (`frontend/src/`) supporting held-out test patient selection, molecular CSV upload, missing-modality comparison, and live XAI visualization.
