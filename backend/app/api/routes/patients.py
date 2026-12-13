"""Patient catalog endpoints."""

from fastapi import APIRouter, HTTPException
import pandas as pd
from backend.app.config import DEMO_DIR

router = APIRouter(prefix="/api/patients", tags=["patients"])


def _load_catalog() -> pd.DataFrame:
    return pd.read_csv(DEMO_DIR / "test_sample_catalog.csv")


@router.get("")
def list_patients() -> list[dict]:
    df = _load_catalog()
    return df.to_dict(orient="records")


@router.get("/{patient_id}")
def get_patient(patient_id: str) -> dict:
    df = _load_catalog()
    match = df[df["patient_id"] == patient_id]
    if match.empty:
        raise HTTPException(status_code=404, detail=f"Patient {patient_id} not found in held-out test catalog.")
    return match.iloc[0].to_dict()
