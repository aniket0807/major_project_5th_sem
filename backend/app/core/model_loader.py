"""Loads the trained MAMF-Net PyTorch model once at startup."""

from __future__ import annotations

import sys
import torch
from backend.app.config import CKPT_PATH, INPUT_DIMS, ROOT_DIR

if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.models.mamf_net import MAMFNet  # noqa: E402

_model: MAMFNet | None = None
_device = torch.device("cpu")


def get_model() -> MAMFNet:
    global _model
    if _model is None:
        model = MAMFNet(input_dims=INPUT_DIMS, num_classes=4).to(_device)
        model.load_state_dict(torch.load(CKPT_PATH, map_location=_device))
        model.eval()
        _model = model
    return _model
