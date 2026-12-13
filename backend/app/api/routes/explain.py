"""Explainable AI (XAI) endpoints for MAMF-Net."""

from __future__ import annotations

from typing import Optional
import pandas as pd
from fastapi import APIRouter, File, HTTPException, UploadFile
from pydantic import BaseModel

from backend.app.config import CLASS_NAMES, INPUT_DIMS, MODALITIES, ROOT_DIR
from backend.app.core.inference import run_inference
from backend.app.core.model_loader import get_model
from backend.app.api.routes.predictions import _load_patient_arrays, _parse_csv_vector
from src.explainability.xai_engine import (
    explain_integrated_gradients,
    explain_shap,
    generate_unified_explanation,
)

router = APIRouter(tags=["explainability"])


class ExplainRequest(BaseModel):
    patient_id: str
    selected_modalities: list[str]
    target_class: Optional[int] = None
    top_k: int = 12


@router.post("/api/explain/modality")
def explain_modality(req: ExplainRequest) -> dict:
    arrays, row = _load_patient_arrays(req.patient_id)
    try:
        res = run_inference(arrays, req.selected_modalities)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "patient_id": req.patient_id,
        "ground_truth": row["cancer_cohort"],
        "predicted_class": res["predicted_class"],
        "probabilities": res["probabilities"],
        "fusion_weights": res["fusion_weights"],
        "availability_mask": res["availability_mask"],
    }


@router.post("/api/explain/integrated-gradients")
def explain_ig(req: ExplainRequest) -> dict:
    arrays, _ = _load_patient_arrays(req.patient_id)
    model = get_model()
    return explain_integrated_gradients(
        model, arrays, req.selected_modalities, target_class=req.target_class, top_k=req.top_k
    )


@router.post("/api/explain/features")
def explain_features_shap(req: ExplainRequest) -> dict:
    arrays, _ = _load_patient_arrays(req.patient_id)
    model = get_model()
    return explain_shap(
        model, arrays, req.selected_modalities, target_class=req.target_class, top_k=req.top_k
    )


@router.get("/api/explain/global")
def explain_global() -> dict:
    sel_dir = ROOT_DIR / "data" / "processed" / "selected_features"
    items = []
    for m in MODALITIES:
        p = sel_dir / f"{m}_features.csv"
        if p.exists():
            df = pd.read_csv(p).head(5)
            for _, r in df.iterrows():
                items.append({"modality": m, "feature": str(r["feature"]), "f_score": float(r["f_score"])})
    items.sort(key=lambda x: x["f_score"], reverse=True)
    return {"top_global_features": items[:15], "classes": CLASS_NAMES}


@router.post("/api/explainability/explain")
def explain_unified(req: ExplainRequest) -> dict:
    arrays, row = _load_patient_arrays(req.patient_id)
    if not req.selected_modalities:
        raise HTTPException(status_code=400, detail="At least one modality must be selected.")
    model = get_model()
    res = generate_unified_explanation(
        model, arrays, req.selected_modalities, target_class=req.target_class, top_k=req.top_k
    )
    return {"patient_id": req.patient_id, "ground_truth": row["cancer_cohort"], **res}


@router.post("/api/explainability/explain-upload")
def explain_upload(
    cnv_file: Optional[UploadFile] = File(default=None),
    methy_file: Optional[UploadFile] = File(default=None),
    mirna_file: Optional[UploadFile] = File(default=None),
    mrna_file: Optional[UploadFile] = File(default=None),
    top_k: int = 10,
) -> dict:
    uploads = {"CNV": cnv_file, "Methy": methy_file, "miRNA": mirna_file, "mRNA": mrna_file}
    arrays = {}
    selected: list[str] = []
    for m, f in uploads.items():
        if f is not None:
            try:
                vec = _parse_csv_vector(f)
            except Exception as exc:
                raise HTTPException(status_code=400, detail=f"Invalid {m} CSV: {exc}") from exc
            if vec.shape[0] != INPUT_DIMS[m]:
                raise HTTPException(
                    status_code=400,
                    detail=f"{m} expected {INPUT_DIMS[m]} features, got {vec.shape[0]}",
                )
            arrays[m] = vec
            selected.append(m)

    if not selected:
        raise HTTPException(status_code=400, detail="Upload at least one modality CSV file.")

    model = get_model()
    res = generate_unified_explanation(model, arrays, selected, top_k=top_k)
    return {"patient_id": "UPLOADED_SAMPLE", "ground_truth": None, **res}
