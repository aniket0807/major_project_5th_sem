"""Backend configuration for MAMF-Net FastAPI service."""

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
CKPT_PATH = ROOT_DIR / "results" / "checkpoints" / "mamf_net_best.pt"
DEMO_DIR = ROOT_DIR / "demo_data"
METRICS_DIR = ROOT_DIR / "results" / "metrics"

MODALITIES = ["CNV", "Methy", "miRNA", "mRNA"]
INPUT_DIMS = {"CNV": 500, "Methy": 500, "miRNA": 383, "mRNA": 500}
CLASS_NAMES = ["BRCA", "HNSC", "LGG", "THCA"]
