"""Prediction endpoints: existing test patients + CSV upload."""

from __future__ import annotations

import io
from typing import Optional
import numpy as np
import pandas as pd
from fastapi import APIRouter, File, HTTPException, UploadFile
from pydantic import BaseModel

from backend.app.config import DEMO_DIR, ROOT_DIR
from backend.app.core.inference import run_inference

router = APIRouter(prefix="/api/predict", tags=["predictions"])


class PredictRequest(BaseModel):
    patient_id: str
    selected_modalities: list[str]


class CompareRequest(BaseModel):
    patient_id: str
    configurations: list[list[str]]


def _load_patient_arrays(patient_id: str) -> tuple[dict[str, np.ndarray], dict]:
    df = pd.read_csv(DEMO_DIR / "test_sample_catalog.csv")
    match = df[df["patient_id"] == patient_id]
    if match.empty:
        raise HTTPException(status_code=404, detail=f"Patient {patient_id} not found in test catalog.")
    row = match.iloc[0].to_dict()
    npz_path = ROOT_DIR / row["sample_file"]
    with np.load(npz_path) as data:
        arrays = {k: data[k] for k in data.files}
    return arrays, row


@router.post("")
def predict_patient(req: PredictRequest) -> dict:
    arrays, row = _load_patient_arrays(req.patient_id)
    try:
        res = run_inference(arrays, req.selected_modalities)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "patient_id": req.patient_id,
        "ground_truth": row["cancer_cohort"],
        "ground_truth_index": int(row["label_num"]),
        **res,
    }


@router.post("/compare")
def compare_patient(req: CompareRequest) -> dict:
    arrays, row = _load_patient_arrays(req.patient_id)
    comparisons = []
    for cfg in req.configurations:
        try:
            res = run_inference(arrays, cfg)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        comparisons.append(res)
    return {
        "patient_id": req.patient_id,
        "ground_truth": row["cancer_cohort"],
        "comparisons": comparisons,
    }


def _parse_csv_vector(upload: UploadFile) -> np.ndarray:
    raw = upload.file.read().decode("utf-8")
    df = pd.read_csv(io.StringIO(raw))
    # Support either 1-row feature vector or numeric values in first row
    num_df = df.select_dtypes(include=[np.number])
    if num_df.empty:
        raise ValueError(f"No numeric features found in {upload.filename}")
    return num_df.iloc[0].to_numpy(dtype=np.float32)


@router.post("/upload")
def predict_upload(
    cnv_file: Optional[UploadFile] = File(default=None),
    methy_file: Optional[UploadFile] = File(default=None),
    mirna_file: Optional[UploadFile] = File(default=None),
    mrna_file: Optional[UploadFile] = File(default=None),
) -> dict:
    uploads = {"CNV": cnv_file, "Methy": methy_file, "miRNA": mirna_file, "mRNA": mrna_file}
    arrays: dict[str, np.ndarray] = {}
    selected: list[str] = []
    for m, f in uploads.items():
        if f is not None:
            try:
                arrays[m] = _parse_csv_vector(f)
            except Exception as exc:
                raise HTTPException(status_code=400, detail=f"Invalid {m} CSV: {exc}") from exc
            selected.append(m)

    if not selected:
        raise HTTPException(status_code=400, detail="Upload at least one modality CSV file.")
    try:
        res = run_inference(arrays, selected)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"patient_id": "UPLOADED_SAMPLE", "ground_truth": None, **res}
