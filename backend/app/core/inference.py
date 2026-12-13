"""Inference helper using torch.inference_mode()."""

from __future__ import annotations

import time
import numpy as np
import torch
import torch.nn.functional as F

from backend.app.config import CLASS_NAMES, INPUT_DIMS, MODALITIES
from backend.app.core.model_loader import get_model


def run_inference(arrays: dict[str, np.ndarray], selected_modalities: list[str]) -> dict:
    if not selected_modalities:
        raise ValueError("At least one modality must be selected.")
    for m in selected_modalities:
        if m not in MODALITIES:
            raise ValueError(f"Unsupported modality: {m}")

    model = get_model()
    mask_vec = [1.0 if m in selected_modalities else 0.0 for m in MODALITIES]
    mask = torch.tensor([mask_vec], dtype=torch.float32)

    x_dict = {}
    for m in MODALITIES:
        if m in selected_modalities:
            arr = np.asarray(arrays[m], dtype=np.float32).reshape(1, -1)
            if arr.shape[1] != INPUT_DIMS[m]:
                raise ValueError(f"{m} expected {INPUT_DIMS[m]} features, got {arr.shape[1]}")
            x_dict[m] = torch.from_numpy(arr)
        else:
            x_dict[m] = torch.zeros((1, INPUT_DIMS[m]), dtype=torch.float32)

    t0 = time.perf_counter()
    with torch.inference_mode():
        logits, weights = model(x_dict, mask)
        probs = F.softmax(logits, dim=1).squeeze(0).numpy()
        w_np = weights.squeeze(0).numpy()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    pred_idx = int(np.argmax(probs))
    return {
        "selected_modalities": selected_modalities,
        "missing_modalities": [m for m in MODALITIES if m not in selected_modalities],
        "availability_mask": [int(v) for v in mask_vec],
        "predicted_class": CLASS_NAMES[pred_idx],
        "predicted_index": pred_idx,
        "probabilities": {c: float(probs[i]) for i, c in enumerate(CLASS_NAMES)},
        "fusion_weights": {m: float(w_np[i]) for i, m in enumerate(MODALITIES)},
        "inference_time_ms": round(elapsed_ms, 3),
    }
