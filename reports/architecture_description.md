# MAMF-Net Architecture Description

This document describes the **actual implemented architecture** of **MAMF-Net (Missing-Aware Multimodal Fusion Network)** verified directly from `src/models/mamf_net.py` and `src/training/train_mamf.py`.

---

## 1. Overview & Data Flow

MAMF-Net is an end-to-end multimodal neural network that maps four structured molecular modalities (`CNV`, `Methy`, `miRNA`, `mRNA`) and a binary modality availability mask into a 4-class cancer-type prediction (`BRCA`, `HNSC`, `LGG`, `THCA`).

```
Multi-Omics Inputs (x_dict) + Binary Availability Mask (mask)
   │
   ▼
Modality-Specific Encoders (ModalityEncoder × 4)  ──►  Latent Embeddings (B, 64)
   │
   ▼
Pre-Fusion Latent Masking (z_i * mask[:, i])      ──►  Masked Latents (B, 64)
   │
   ▼
Confidence-Gated Fusion (ConfidenceGatedFusion)   ──►  Fused Representation (B, 64) + Weights (B, 4)
   │
   ▼
Shared Classification Head (Dropout + Linear)     ──►  Logits (B, 4) -> {BRCA, HNSC, LGG, THCA}
```

---

## 2. Stage-by-Stage Specification

### Stage 1: Multi-Omics Input Layer
Each patient sample in a mini-batch of size `B` (default `B = 64` during training) is represented by:
- **CNV (`x_dict["CNV"]`)**: `torch.float32` tensor of shape `(B, 500)`
- **DNA Methylation (`x_dict["Methy"]`)**: `torch.float32` tensor of shape `(B, 500)`
- **miRNA Expression (`x_dict["miRNA"]`)**: `torch.float32` tensor of shape `(B, 383)`
- **mRNA Expression (`x_dict["mRNA"]`)**: `torch.float32` tensor of shape `(B, 500)`
- **Binary Availability Mask (`mask`)**: `torch.float32` tensor of shape `(B, 4)` with entries `1.0` (available) or `0.0` (missing).

### Stage 2: Modality-Specific Feature Extraction (`ModalityEncoder`)
Four independent `ModalityEncoder` modules stored in `MAMFNet.encoders` (`nn.ModuleDict`) transform each modality into a shared 64-dimensional latent space:
1. `nn.Linear(in_dim, 128)` → `(B, 128)`
2. `nn.LayerNorm(128)` → `nn.ReLU()` → `nn.Dropout(0.3)` *(training only; identity at inference)*
3. `nn.Linear(128, 64)` → `(B, 64)`
4. `nn.LayerNorm(64)` → `nn.ReLU()` → latent vector `z_m` of shape `(B, 64)`

### Stage 3: Missing-Modality Handling
Missing modalities are handled without imputation via **two explicit masking points**:
1. **Pre-Fusion Latent Zeroing (`MAMFNet.forward`)**: Each modality latent is multiplied by its availability indicator:
   $$z_m^{\text{masked}} = z_m \odot \text{mask}_{:, m}$$
2. **Attention Score Masking (`ConfidenceGatedFusion.forward`)**: Unavailable modality logits are set to `-1e9` prior to `Softmax`, and the resulting weights are multiplied by `mask` and re-normalized:
   $$s'_m = \begin{cases} s_m & \text{if } \text{mask}_{:,m} = 1 \\ -10^9 & \text{if } \text{mask}_{:,m} = 0 \end{cases}, \qquad w = \frac{\text{Softmax}(s') \odot \text{mask}}{\max\left(\sum_{k=1}^4 (\text{Softmax}(s') \odot \text{mask})_k,\ 10^{-8}\right)}$$

### Stage 4: Multimodal Feature Fusion (`ConfidenceGatedFusion`)
- **Modality Reliability Estimation (`ModalityReliabilityEstimator`)**: Four independent scoring heads in `nn.ModuleList` compute a scalar logit per modality:
  $$\text{Linear}(64 \to 32) \to \text{ReLU} \to \text{Linear}(32 \to 1) \implies s_m \in \mathbb{R}^{B \times 1}$$
- **Weighted Aggregation**: The stacked latents `Z ∈ R^(B × 4 × 64)` are combined using normalized confidence weights `w ∈ R^(B × 4)`:
  $$z_{\text{fused}} = \sum_{m=1}^{4} w_{:, m} \cdot z_m^{\text{masked}} \in \mathbb{R}^{B \times 64}$$

### Stage 5 & 6: Shared Classification Network & Final Prediction
- **Classifier (`MAMFNet.classifier`)**: A single shared head (`nn.Dropout(0.3)` during training, followed by `nn.Linear(64, 4)`) maps `z_fused` to raw class logits `(B, 4)`.
- **Training Objective**: `nn.CrossEntropyLoss()` optimized with `AdamW(lr=1e-3, weight_decay=1e-4)` for 30 epochs.
- **Inference Output**: `argmax(logits, dim=1)` predicts `0: BRCA`, `1: HNSC`, `2: LGG`, `3: THCA`. *(Note: The current implementation uses one shared 4-class head rather than separate cancer-specific subtype heads.)*
