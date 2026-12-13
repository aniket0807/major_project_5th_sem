# Framework Literature Review & Compatibility Assessment

**Date:** 2026-12-12  
**Target Dataset:** MLOmics (`CNV`: 500, `Methy`: 500, `miRNA`: 383, `mRNA`: 500; 2,263 patients: 1,584 Train / 339 Val / 340 Test)  
**Proposed Model (Baseline Reference):** `MAMF-Net` (`results/checkpoints/mamf_net_best.pt`)

---

## 1. Summary Table

| Framework | Paper & Year | Main Architecture | Native Missing-Modality Support | Compatibility with MLOmics | Planned Role |
|---|---|---|---|---|---|
| **MOGONET** | Wang et al., *Nature Communications* (2021) | Per-omics GCN + View Correlation Discovery Network (VCDN) | **No** (assumes complete modalities) | **High** (adapted with masked VCDN / zeroed missing views for controlled eval) | Graph-based multi-omics baseline |
| **M3Care** | Zhang et al., *ACM KDD* (2022) | Task-guided modality-adaptive similarity + latent neighbor imputation | **Yes** (latent imputation) | **High** (tabular encoders adapted to 4 omics dimensions) | Missing-modality imputation baseline |
| **MUSE** | Wu et al., *ICLR* (2024) | Bipartite patient-modality graph + mutual-consistent contrastive learning | **Yes** (bipartite edges) | **Medium-High** (adapted to 4 omics modalities) | Bipartite graph baseline |
| **MAGNET** | Tabakhi et al., *arXiv* (2025) | Patient-modality GraphSAGE + multi-head attention | **Yes** (missingness-aware graph) | **High** (designed for TCGA multi-omics) | GraphSAGE + attention baseline |
| **Early Fusion** | Standard Baseline | Concatenated feature vector + MLP classifier | **No** (requires zero/masking) | **High** (native) | Conventional multimodal baseline |

---

## 2. Detailed Notes & Required Adaptations

1. **MOGONET (`txWang/MOGONET`)**: Originally designed for complete-modality multi-omics (mRNA, Methy, miRNA) using cosine-similarity patient graphs and GCNs + VCDN. **Adaptation:** Extend to 4 modalities (`CNV`, `Methy`, `miRNA`, `mRNA`) and document clearly that missing modalities are zeroed at test time (since MOGONET lacks native missing-modality handling).
2. **M3Care (`choczhang/M3Care`)**: Originally designed for clinical EHR modalities, imputing missing modality latents from similar patients. **Adaptation:** Replace modality encoders with MLPs matching `(500, 500, 383, 500)` and run its latent neighbor imputation on the 70/15/15 split.
3. **MUSE (ICLR 2024)**: Uses a bipartite patient-modality graph so missing modalities simply have no edge. **Adaptation:** Implement a clean PyTorch bipartite message-passing + contrastive/classification reproduction for our 4 omics modalities.
4. **MAGNET (`SinaTabakhi/MAGNET`)**: Built specifically for TCGA multi-omics with missing modalities using GraphSAGE + multi-head attention. **Adaptation:** Reproduce its GraphSAGE + attention fusion on our exact 70/15/15 split.
5. **Early Fusion**: Concatenate `[CNV, Methy, miRNA, mRNA]` (`1,883` dims) -> MLP (`128 -> 64 -> 4`), with missing modalities zeroed out.

*Note: Where official repositories target different datasets/frameworks, these implementations are documented, fair, PyTorch reproductions on the exact same 70/15/15 split—not claimed as exact author-codebase runs.*
