"""Explainable AI (XAI) Engine for MAMF-Net.

Provides:
1. Modality-level fusion weight extraction
2. Captum Integrated Gradients (with convergence delta)
3. SHAP GradientExplainer (using training-set background only)
4. Feature-ablation validation
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from captum.attr import IntegratedGradients
import shap

from src.models.mamf_net import MAMFNet

ROOT_DIR = Path(__file__).resolve().parents[2]
PROC_DIR = ROOT_DIR / "data" / "processed"
CKPT_PATH = ROOT_DIR / "results" / "checkpoints" / "mamf_net_best.pt"
MODALITIES = ["CNV", "Methy", "miRNA", "mRNA"]
INPUT_DIMS = {"CNV": 500, "Methy": 500, "miRNA": 383, "mRNA": 500}
CLASS_NAMES = ["BRCA", "HNSC", "LGG", "THCA"]


@lru_cache(maxsize=1)
def get_feature_names() -> dict[str, list[str]]:
    return {
        m: list(pd.read_csv(PROC_DIR / f"{m}_test.csv", index_col=0, nrows=1).columns)
        for m in MODALITIES
    }


@lru_cache(maxsize=1)
def get_train_background(n_bg: int = 40) -> tuple[torch.Tensor, ...]:
    rng = np.random.default_rng(42)
    dfs = [pd.read_csv(PROC_DIR / f"{m}_train.csv", index_col=0) for m in MODALITIES]
    idx = rng.choice(len(dfs[0]), size=min(n_bg, len(dfs[0])), replace=False)
    return tuple(torch.tensor(df.iloc[idx].values, dtype=torch.float32) for df in dfs)


class _MAMFWrapper(nn.Module):
    """Tuple-input wrapper for Captum IntegratedGradients and SHAP."""

    def __init__(self, model: MAMFNet, mask: torch.Tensor) -> None:
        super().__init__()
        self.model = model
        self.mask = mask

    def forward(self, cnv: torch.Tensor, methy: torch.Tensor, mirna: torch.Tensor, mrna: torch.Tensor) -> torch.Tensor:
        b = cnv.size(0)
        mask = self.mask.expand(b, -1)
        x_dict = {"CNV": cnv, "Methy": methy, "miRNA": mirna, "mRNA": mrna}
        logits, _ = self.model(x_dict, mask)
        return logits


def _build_inputs(arrays: dict[str, np.ndarray], selected_modalities: list[str]) -> tuple[tuple[torch.Tensor, ...], torch.Tensor]:
    mask_vec = [1.0 if m in selected_modalities else 0.0 for m in MODALITIES]
    mask = torch.tensor([mask_vec], dtype=torch.float32)
    tensors = []
    for m in MODALITIES:
        if m in selected_modalities:
            arr = np.asarray(arrays[m], dtype=np.float32).reshape(1, -1)
            tensors.append(torch.from_numpy(arr))
        else:
            tensors.append(torch.zeros((1, INPUT_DIMS[m]), dtype=torch.float32))
    return tuple(tensors), mask


def _top_features(attrs: tuple[torch.Tensor, ...], selected_modalities: list[str], top_k: int = 15) -> list[dict]:
    fnames = get_feature_names()
    items = []
    for i, m in enumerate(MODALITIES):
        if m not in selected_modalities:
            continue
        vals = attrs[i].squeeze(0).detach().numpy()
        for j, score in enumerate(vals):
            items.append({
                "modality": m,
                "feature": fnames[m][j],
                "attribution": float(score),
                "abs_attribution": float(abs(score)),
            })
    items.sort(key=lambda x: x["abs_attribution"], reverse=True)
    return items[:top_k]


def explain_integrated_gradients(
    model: MAMFNet,
    arrays: dict[str, np.ndarray],
    selected_modalities: list[str],
    target_class: int | None = None,
    top_k: int = 15,
) -> dict:
    inputs, mask = _build_inputs(arrays, selected_modalities)
    wrapper = _MAMFWrapper(model, mask)
    with torch.inference_mode():
        logits = wrapper(*inputs)
        probs = F.softmax(logits, dim=1).squeeze(0).numpy()
    if target_class is None:
        target_class = int(np.argmax(probs))

    ig = IntegratedGradients(wrapper)
    baselines = tuple(torch.zeros_like(t) for t in inputs)
    attrs, delta = ig.attribute(inputs, baselines=baselines, target=target_class, n_steps=32, return_convergence_delta=True)

    return {
        "method": "Integrated Gradients (Captum)",
        "target_class": CLASS_NAMES[target_class],
        "target_index": target_class,
        "convergence_delta": float(delta.abs().max().item()),
        "top_features": _top_features(attrs, selected_modalities, top_k=top_k),
    }


def explain_shap(
    model: MAMFNet,
    arrays: dict[str, np.ndarray],
    selected_modalities: list[str],
    target_class: int | None = None,
    top_k: int = 15,
) -> dict:
    inputs, mask = _build_inputs(arrays, selected_modalities)
    wrapper = _MAMFWrapper(model, mask)
    with torch.inference_mode():
        logits = wrapper(*inputs)
        probs = F.softmax(logits, dim=1).squeeze(0).numpy()
    if target_class is None:
        target_class = int(np.argmax(probs))

    bg = get_train_background(30)
    explainer = shap.GradientExplainer(wrapper, list(bg))
    shap_vals = explainer.shap_values(list(inputs), nsamples=50)
    # shap_vals is a list of 4 arrays, each (1, D_i, num_classes) in shap>=0.45
    if isinstance(shap_vals[0], np.ndarray) and shap_vals[0].ndim == 3:
        cls_attrs = tuple(torch.tensor(shap_vals[i][:, :, target_class], dtype=torch.float32) for i in range(4))
    else:
        cls_attrs = tuple(torch.tensor(shap_vals[target_class][i], dtype=torch.float32) for i in range(4))

    return {
        "method": "SHAP GradientExplainer",
        "target_class": CLASS_NAMES[target_class],
        "target_index": target_class,
        "top_features": _top_features(cls_attrs, selected_modalities, top_k=top_k),
    }


def generate_unified_explanation(
    model: MAMFNet,
    arrays: dict[str, np.ndarray],
    selected_modalities: list[str],
    target_class: int | None = None,
    top_k: int = 10,
) -> dict:
    """Unified XAI response combining modality weights, IG, SHAP, and dynamic text."""
    inputs, mask = _build_inputs(arrays, selected_modalities)
    with torch.inference_mode():
        x_dict = {m: t for m, t in zip(MODALITIES, inputs)}
        logits, weights = model(x_dict, mask)
        probs = F.softmax(logits, dim=1).squeeze(0).numpy()
        w_np = weights.squeeze(0).numpy()

    pred_idx = int(np.argmax(probs))
    tc = pred_idx if target_class is None else target_class
    pred_class = CLASS_NAMES[pred_idx]
    missing = [m for m in MODALITIES if m not in selected_modalities]
    mod_contrib = {m: float(w_np[i]) for i, m in enumerate(MODALITIES)}

    ig_res = explain_integrated_gradients(model, arrays, selected_modalities, target_class=tc, top_k=top_k)
    shap_res = explain_shap(model, arrays, selected_modalities, target_class=tc, top_k=top_k)

    top_feats = [f"{f['feature']} ({f['modality']}, {f['attribution']:+.3f})" for f in ig_res["top_features"][:3]]
    avail_weights = sorted(
        [(m, mod_contrib[m]) for m in selected_modalities], key=lambda x: x[1], reverse=True
    )
    top_mod_str = ", ".join(f"{m} ({w*100:.1f}%)" for m, w in avail_weights)
    miss_str = f" Missing modalities excluded from fusion: {', '.join(missing)}." if missing else ""

    text = (
        f"The model predicted {pred_class} (probability {probs[pred_idx]*100:.1f}%). "
        f"Among available modalities, learned fusion weights were {top_mod_str}.{miss_str} "
        f"Top contributing molecular features (Integrated Gradients) include {', '.join(top_feats)}. "
        f"Note: These attributions reflect model sensitivity, not biological causation or a clinical diagnosis."
    )

    return {
        "predicted_class": pred_class,
        "predicted_index": pred_idx,
        "target_class": CLASS_NAMES[tc],
        "confidence_score": float(probs[pred_idx]),
        "probabilities": {c: float(probs[i]) for i, c in enumerate(CLASS_NAMES)},
        "available_modalities": selected_modalities,
        "missing_modalities": missing,
        "availability_mask": [int(v) for v in mask.squeeze(0).tolist()],
        "modality_contributions": mod_contrib,
        "integrated_gradients": ig_res,
        "shap": shap_res,
        "human_readable_explanation": text,
        "methods_used": ["ConfidenceGatedFusion Weights", "Captum Integrated Gradients", "SHAP GradientExplainer"],
    }
