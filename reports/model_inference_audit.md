# MAMF-Net Model & Inference Audit

**Date:** 2026-12-12  
**Source of Truth:** `src/models/mamf_net.py`, `src/training/train_mamf.py`, `data/processed/preprocessing_metadata.json`

---

## 1. Trained Model & Checkpoint
- **Architecture Class:** `MAMFNet` (`src/models/mamf_net.py`)
- **Initialization Parameters:** `input_dims={"CNV": 500, "Methy": 500, "miRNA": 383, "mRNA": 500}`, `num_classes=4`, `hidden_dim=128`, `latent_dim=64`, `dropout=0.3`
- **Checkpoint Location:** `results/checkpoints/mamf_net_best.pt` (`state_dict`)
- **Inference Mode:** `model.eval()` with `torch.no_grad()` / `torch.inference_mode()`

## 2. Input & Output Contract
- **Inputs:**
  - `x_dict`: dictionary of `torch.float32` tensors:
    - `CNV`: `(B, 500)`
    - `Methy`: `(B, 500)`
    - `miRNA`: `(B, 383)`
    - `mRNA`: `(B, 500)`
  - `mask`: `torch.float32` tensor of shape `(B, 4)` in modality order `["CNV", "Methy", "miRNA", "mRNA"]` (`1.0` = available, `0.0` = missing).
- **Outputs:**
  - `logits`: `(B, 4)` raw class logits
  - `weights`: `(B, 4)` normalized confidence-gated attention weights (`0.0` for missing modalities)
- **Class Mapping (Cancer Cohort Classification):**
  - `0` -> `BRCA`
  - `1` -> `HNSC`
  - `2` -> `LGG`
  - `3` -> `THCA`

## 3. Preprocessing & Held-Out Test Data
- **Test Dataset Location (`data/processed/`):**
  - `CNV_test.csv` `(340, 500)`, `Methy_test.csv` `(340, 500)`, `miRNA_test.csv` `(340, 383)`, `mRNA_test.csv` `(340, 500)`
  - `labels_test.csv` `(340, 4)` (`sample_id`, `cancer_type`, `label_num`, `pan_cancer_label_num`, `patient_id`)
  - `modality_mask_test.csv` `(340, 4)` (all `1`s; no naturally missing modalities in the extracted 2,263-sample cohort)
- **Preprocessing Artifacts:**
  - `data/processed/preprocessing_metadata.json` (`random_seed=42`, `top_k=500`, `train=1584`, `val=339`, `test=340`)
  - `data/processed/selected_features/{CNV,Methy,miRNA,mRNA}_features.csv`
- **Supported Missing-Modality Configurations:**
  - Any non-empty subset of `["CNV", "Methy", "miRNA", "mRNA"]` (1 to 4 modalities available). All-zero masks (`[0, 0, 0, 0]`) must be rejected.
