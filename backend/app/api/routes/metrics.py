"""Saved evaluation metrics endpoint."""

from fastapi import APIRouter
import pandas as pd
from backend.app.config import METRICS_DIR

router = APIRouter(prefix="/api/model-metrics", tags=["metrics"])


@router.get("")
def get_metrics() -> dict:
    def _read(name: str) -> list[dict]:
        p = METRICS_DIR / name
        return pd.read_csv(p).to_dict(orient="records") if p.exists() else []

    return {
        "mamf_net": _read("mamf_net_results.csv"),
        "baselines": _read("baseline_results.csv"),
        "missing_modality": _read("missing_modality_results.csv"),
        "ablation": _read("ablation_results.csv"),
        "classification_report": _read("phase7_classification_report.csv"),
    }
