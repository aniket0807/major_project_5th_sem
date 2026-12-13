# MAMF-Net Architecture-to-Code Mapping

Every component in `model_architecture.{svg,png,pdf,mmd}` and `missing_modality_fusion_detail.{svg,png,pdf}` maps directly to the verified source code below.

| Diagram Component | Source File | Class / Function | Lines | Verified Tensor Shape |
|---|---|---|---|---|
| **Inputs (`CNV`, `Methy`, `miRNA`, `mRNA`)** | `src/training/train_mamf.py` | `load_split()` | L37–L44 | `(B, 500)`, `(B, 500)`, `(B, 383)`, `(B, 500)` |
| **Binary Availability Mask (`mask`)** | `src/training/train_mamf.py` | `load_split()` | L42 | `(B, 4)` (`1.0` available, `0.0` missing) |
| **CNV Encoder** | `src/models/mamf_net.py` | `MAMFNet.encoders["CNV"]` (`ModalityEncoder`) | L17–L33, L92–L95 | `(B, 500) -> (B, 128) -> (B, 64)` |
| **DNA Methylation Encoder** | `src/models/mamf_net.py` | `MAMFNet.encoders["Methy"]` (`ModalityEncoder`) | L17–L33, L92–L95 | `(B, 500) -> (B, 128) -> (B, 64)` |
| **miRNA Encoder** | `src/models/mamf_net.py` | `MAMFNet.encoders["miRNA"]` (`ModalityEncoder`) | L17–L33, L92–L95 | `(B, 383) -> (B, 128) -> (B, 64)` |
| **mRNA Encoder** | `src/models/mamf_net.py` | `MAMFNet.encoders["mRNA"]` (`ModalityEncoder`) | L17–L33, L92–L95 | `(B, 500) -> (B, 128) -> (B, 64)` |
| **Pre-Fusion Latent Masking** | `src/models/mamf_net.py` | `MAMFNet.forward()` | L104–L108 | `z * mask[:, i].unsqueeze(-1)` -> `(B, 64)` |
| **Modality Reliability Estimator (×4)** | `src/models/mamf_net.py` | `ModalityReliabilityEstimator` | L36–L48, L56 | `(B, 64) -> (B, 32) -> (B, 1)` |
| **Masked Attention & Normalization** | `src/models/mamf_net.py` | `ConfidenceGatedFusion.forward()` | L68–L73 | `(B, 4)` weights (`0` for missing) |
| **Weighted Multimodal Fusion** | `src/models/mamf_net.py` | `ConfidenceGatedFusion.forward()` | L67, L75–L76 | `sum(stacked * weights)` -> `(B, 64)` |
| **Shared Classification Head** | `src/models/mamf_net.py` | `MAMFNet.classifier` | L97–L100, L111 | `Dropout(0.3) -> Linear(64, 4)` -> `(B, 4)` |
| **Training Loss & Optimizer** | `src/training/train_mamf.py` | `main()` | L74–L75, L91–L95 | `CrossEntropyLoss`, `AdamW(lr=1e-3, wd=1e-4)` |
| **Inference Prediction** | `src/training/train_mamf.py` | `evaluate()` | L47–L52 | `argmax(logits, dim=1)` -> `{0:BRCA, 1:HNSC, 2:LGG, 3:THCA}` |
