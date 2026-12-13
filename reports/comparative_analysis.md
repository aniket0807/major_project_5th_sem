# Comparative Performance Analysis: MAMF-Net vs. Multimodal Frameworks

**Date:** 2026-12-12  
**Dataset:** MLOmics (`BRCA`, `HNSC`, `LGG`, `THCA`; Train: 1,584 / Val: 339 / Test: 340)

---

## 1. Complete-Modality Performance (Test Set, N = 340)

| Model | Accuracy | Macro-F1 | MCC | Parameters | Inference (ms) |
|---|---:|---:|---:|---:|---:|
| **MAGNET** | **0.9971** | **0.9973** | **0.9960** | 292,996 | 4.51 |
| **MAMF-Net (Proposed)** | 0.9941 | 0.9945 | 0.9921 | 284,808 | 5.58 |
| **Early Fusion** | 0.9941 | 0.9945 | 0.9921 | 250,052 | 4.95 |
| **M3Care** | 0.9941 | 0.9945 | 0.9921 | 292,804 | 5.91 |
| **MUSE** | 0.9941 | 0.9945 | 0.9921 | 280,516 | 3.99 |
| **MOGONET** | 0.9912 | 0.9918 | 0.9881 | 154,116 | 16.08 |

## 2. 50% Random Missingness Performance (Test Set, N = 340)

| Model | Accuracy | Macro-F1 | MCC |
|---|---:|---:|---:|
| **MUSE** | **0.9500** | **0.9486** | 0.9334 |
| **M3Care** | **0.9500** | 0.9470 | **0.9341** |
| **MAGNET** | 0.9471 | 0.9444 | 0.9301 |
| **Early Fusion** | 0.9441 | 0.9420 | 0.9257 |
| **MAMF-Net (Proposed)** | 0.9412 | 0.9386 | 0.9221 |
| **MOGONET** | 0.9206 | 0.9253 | 0.8970 |

## 3. Key Scientific Observations
1. **Complete Modalities:** All six frameworks achieve >99.1% accuracy (`MAGNET` highest at 99.71%; `MAMF-Net`, `M3Care`, `MUSE`, and `Early Fusion` tied at 99.41%).
2. **Missing-Modality Robustness (50% Missingness):** `MUSE` and `M3Care` (95.00%) and `MAGNET` (94.71%) slightly edge out `MAMF-Net` (94.12%), while `MOGONET` (which lacks native missing-modality handling) drops to 92.06% and has the slowest inference (16.08 ms) due to per-batch k-NN graph construction.
3. **Generated Artifacts (`results/comparisons/`):**
   - `complete_modality_results.csv`, `single_missing_modality_results.csv`, `multiple_missing_modality_results.csv`, `random_missingness_results.csv`, `computational_comparison.csv`, `per_cancer_results.csv`
   - `figures/overall_model_comparison.png`, `figures/random_missingness_comparison.png`
