"""Health & Model Info endpoints."""

from fastapi import APIRouter
from backend.app.config import CKPT_PATH, CLASS_NAMES, INPUT_DIMS, MODALITIES
from backend.app.core.model_loader import get_model

router = APIRouter(prefix="/api", tags=["health"])


@router.get("/health")
def health() -> dict:
    model = get_model()
    return {"status": "ok", "model_loaded": model is not None, "checkpoint": str(CKPT_PATH.name)}


@router.get("/model-info")
def model_info() -> dict:
    model = get_model()
    n_params = sum(p.numel() for p in model.parameters())
    return {
        "model_name": "MAMF-Net",
        "modalities": MODALITIES,
        "input_dims": INPUT_DIMS,
        "output_classes": CLASS_NAMES,
        "num_parameters": n_params,
        "checkpoint": str(CKPT_PATH.name),
    }
