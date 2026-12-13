# Phase 3: Exploratory Data Analysis (EDA) Report

## 1. Cohort & Split Distribution

| Cancer Cohort | Train | Val | Test | Total |
|---|---:|---:|---:|---:|
| BRCA | 530 | 113 | 114 | 757 |
| HNSC | 354 | 76 | 76 | 506 |
| LGG | 354 | 76 | 76 | 506 |
| THCA | 346 | 74 | 74 | 494 |

## 2. PCA Variance Explained (Training Set)

| Modality | PC1 (%) | PC2 (%) |
|---|---:|---:|
| CNV | 75.72% | 12.22% |
| Methy | 43.45% | 23.76% |
| miRNA | 22.54% | 12.42% |
| mRNA | 63.80% | 14.17% |

## 3. Generated Figures (`results/eda/`)
- `cohort_split_distribution.png`
- `modality_feature_distributions.png`
- `pca_2d_train.png`
- `top_feature_correlations.png`