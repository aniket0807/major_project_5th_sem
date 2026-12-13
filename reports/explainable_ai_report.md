# Explainable AI (XAI) Report for MAMF-Net

**Date:** 2026-12-12  
**Model:** `MAMFNet` (`results/checkpoints/mamf_net_best.pt`, unmodified)

---

## 1. Implemented XAI Components (`src/explainability/xai_engine.py`)
1. **Modality-Level Explainability:** Extracts normalized fusion weights `w ∈ [0, 1]^4` from `ConfidenceGatedFusion`, strictly respecting the binary availability mask (`0.0` for missing modalities).
2. **Integrated Gradients (Captum 0.9.0):** Computes path-integrated feature attributions against a zero baseline (`n_steps=32`) for all available modalities, returning the convergence delta.
3. **SHAP (`shap.GradientExplainer` 0.54.1):** Computes class-specific feature attributions using a 30-sample training-set background (`seed=42`, no test labels used).

## 2. Verified Example (`TCGA-AR-A24T`, BRCA)
- **Modality Fusion Weights:** `mRNA = 0.8208`, `Methy = 0.1618`, `CNV = 0.0087`, `miRNA = 0.0087`
- **Integrated Gradients:** Convergence delta = `0.0903`; top positive feature = `mRNA: FOXA1` (`+0.0437`)
- **SHAP GradientExplainer:** Top positive feature = `mRNA: HOXC9` (`+0.0279`)

## 3. Limitations
- Attribution scores measure model sensitivity, not biological causation.
- Correlated genes within the same pathway may share or split attribution mass.
- Fusion weights reflect learned gating importance, not standalone clinical diagnostic reliability.
