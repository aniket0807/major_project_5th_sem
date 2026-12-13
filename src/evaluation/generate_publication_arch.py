"""Generate Publication-Quality Architecture Diagrams (SVG, PNG @ 300 DPI, PDF)
strictly matching the actual implementation in src/models/mamf_net.py.

Produces:
- Figure 1: results/figures/model_architecture.{svg,png,pdf}
- Figure 2: results/figures/missing_modality_fusion_detail.{svg,png,pdf}
"""

from __future__ import annotations

import logging
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches

FIG_DIR = Path("results/figures")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("publication_arch")

# Subtle, publication-grade color palette (white background)
PALETTE = {
    "Methy": ("#e8f1fa", "#3b82c4"),      # Blue
    "mRNA": ("#e7f5ec", "#2e8b57"),       # Green
    "miRNA": ("#f2ebf9", "#7b4bb7"),      # Purple
    "CNV": ("#fdf1e6", "#d97724"),        # Orange
    "Mask": ("#fef9e7", "#c99a00"),       # Yellow
    "Fusion": ("#e6f4f4", "#1b8a8a"),     # Teal
    "Classifier": ("#e8edf7", "#1e3a8a"), # Dark Blue
}


def draw_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str,
    facecolor: str,
    edgecolor: str,
    textcolor: str = "#111827",
    fontsize: float = 8.0,
    lw: float = 1.3,
    bold: bool = True,
) -> None:
    patch = patches.FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.04,rounding_size=0.10",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=lw,
    )
    ax.add_patch(patch)
    ax.text(
        x + w / 2, y + h / 2, text,
        ha="center", va="center",
        fontsize=fontsize,
        fontweight="bold" if bold else "normal",
        color=textcolor,
        linespacing=1.25,
        family="DejaVu Sans",
    )


def arrow(ax: plt.Axes, x1: float, y1: float, x2: float, y2: float, color: str = "#374151", lw: float = 1.3, ls: str = "-") -> None:
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, linestyle=ls, shrinkA=0, shrinkB=0),
    )


def save_all_formats(fig: plt.Figure, stem: str) -> None:
    for ext in ["svg", "png", "pdf"]:
        out = FIG_DIR / f"{stem}.{ext}"
        kwargs = {"bbox_inches": "tight", "facecolor": "white"}
        if ext == "png":
            kwargs["dpi"] = 300
        fig.savefig(out, **kwargs)
        logger.info("Saved %s", out)
    plt.close(fig)


def generate_figure1() -> None:
    """Figure 1: Overall MAMF-Net Model Architecture (16:9 landscape)."""
    fig, ax = plt.subplots(figsize=(16, 9))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 9)
    ax.axis("off")

    ax.text(8.0, 8.65, "MAMF-Net: Missing-Aware Multimodal Fusion Network", ha="center", va="center", fontsize=14, fontweight="bold", color="#111827")
    ax.text(8.0, 8.32, "Verified Implementation Architecture  |  4 Modality Encoders  •  Binary Masking  •  Confidence-Gated Fusion  •  Shared 4-Class Head", ha="center", va="center", fontsize=9.2, color="#4b5563")

    stage_labels = [
        (1.05, "Stage 1\nMulti-Omics Input"),
        (3.85, "Stage 2\nModality Encoders"),
        (6.75, "Stage 3\nMissingness Masking"),
        (9.85, "Stage 4\nConfidence-Gated Fusion"),
        (13.80, "Stage 5 & 6\nClassification & Output"),
    ]
    for sx, stitle in stage_labels:
        ax.text(sx, 7.82, stitle, ha="center", va="center", fontsize=9.0, fontweight="bold", color="#1f2937")

    modalities = [
        ("CNV", 500, 6.45, PALETTE["CNV"]),
        ("Methy (DNA)", 500, 4.95, PALETTE["Methy"]),
        ("miRNA", 383, 3.45, PALETTE["miRNA"]),
        ("mRNA", 500, 1.95, PALETTE["mRNA"]),
    ]

    for idx, (label, dim, y_c, (fc, ec)) in enumerate(modalities):
        bh = 1.05
        y0 = y_c - bh / 2
        draw_box(ax, 0.20, y0, 1.50, bh, f"{label}\n(B, {dim})", fc, ec, fontsize=8.2)
        draw_box(
            ax, 2.20, y0, 3.25, bh,
            f"ModalityEncoder\nLinear({dim}→128) → LN → ReLU → Drop(0.3)*\nLinear(128→64) → LN → ReLU  |  (B, 64)",
            fc, ec, fontsize=6.9,
        )
        draw_box(
            ax, 5.95, y0 + 0.12, 1.55, 0.80,
            f"Latent Masking\nz_{idx} ⊙ m_{idx}\n(B, 64)",
            PALETTE["Mask"][0], PALETTE["Mask"][1], fontsize=7.5,
        )
        arrow(ax, 1.70, y_c, 2.20, y_c, color=ec)
        arrow(ax, 5.45, y_c, 5.95, y_c, color=ec)

        # Latent to Reliability Estimator
        rel_y = [6.35, 5.15, 3.95, 2.75][idx]
        arrow(ax, 7.50, y_c, 8.05, rel_y, color="#374151", lw=1.1)

    # Binary Availability Mask at bottom
    draw_box(
        ax, 0.20, 0.35, 2.50, 0.85,
        "Binary Availability Mask\nm ∈ {0, 1}^(B, 4)\n(1=Available, 0=Missing)",
        PALETTE["Mask"][0], PALETTE["Mask"][1], fontsize=7.8,
    )
    ax.plot([2.70, 6.72, 6.72], [0.77, 0.77, 1.54], color=PALETTE["Mask"][1], lw=1.3, ls="--")
    arrow(ax, 6.72, 1.48, 6.72, 1.54, color=PALETTE["Mask"][1], lw=1.3, ls="--")
    ax.plot([6.72, 12.45, 12.45], [0.77, 0.77, 5.72], color=PALETTE["Mask"][1], lw=1.3, ls="--")
    arrow(ax, 12.45, 5.72, 12.25, 5.72, color=PALETTE["Mask"][1], lw=1.3, ls="--")

    # Stage 4: Reliability + Masked Attention + Weighted Sum
    draw_box(
        ax, 8.05, 2.35, 1.75, 4.40,
        "Modality\nReliability\nEstimators (×4)\n\nLinear(64→32)\n→ ReLU\n→ Linear(32→1)\n\nScores s ∈ (B, 4)",
        PALETTE["Fusion"][0], PALETTE["Fusion"][1], fontsize=7.4,
    )
    draw_box(
        ax, 10.25, 4.75, 2.00, 1.95,
        "Masked Attention\nmasked_fill(m==0, -1e9)\nSoftmax(s) ⊙ m\nNormalize Weights\nw ∈ (B, 4)",
        PALETTE["Mask"][0], PALETTE["Mask"][1], fontsize=6.9,
    )
    draw_box(
        ax, 10.25, 2.35, 2.00, 1.65,
        "Weighted Fusion\nz_fused =\nΣ w_i · z_i\n(B, 64)",
        PALETTE["Fusion"][0], PALETTE["Fusion"][1], fontsize=7.8,
    )
    arrow(ax, 9.80, 5.72, 10.25, 5.72, color=PALETTE["Fusion"][1])
    arrow(ax, 11.25, 4.75, 11.25, 4.00, color=PALETTE["Fusion"][1])

    # Stage 5 & 6: Classifier & Output
    draw_box(
        ax, 12.85, 4.30, 2.75, 1.35,
        "Shared Classifier Head\nDropout(0.3)* → Linear(64 → 4)\nLogits ∈ (B, 4)",
        PALETTE["Classifier"][0], PALETTE["Classifier"][1], fontsize=7.5,
    )
    draw_box(
        ax, 12.85, 2.15, 2.75, 1.45,
        "Cancer Cohort Prediction\n0: BRCA   1: HNSC\n2: LGG    3: THCA\nTrain: CrossEntropyLoss\nEval: argmax(logits)",
        PALETTE["Classifier"][0], PALETTE["Classifier"][1], fontsize=7.7,
    )
    arrow(ax, 12.25, 3.18, 12.85, 4.95, color=PALETTE["Classifier"][1], lw=1.5)
    arrow(ax, 14.22, 4.30, 14.22, 3.60, color=PALETTE["Classifier"][1], lw=1.5)

    ax.text(8.0, 0.18, "*Dropout(0.3) is active during training only and disabled at inference (eval mode). No imputation is performed.", ha="center", va="center", fontsize=8.0, color="#4b5563", style="italic")

    save_all_formats(fig, "model_architecture")


def generate_figure2() -> None:
    """Figure 2: Detailed Missing-Modality Handling & ConfidenceGatedFusion Mechanism."""
    fig, ax = plt.subplots(figsize=(14, 7))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 7)
    ax.axis("off")

    ax.text(7.0, 6.65, "Missing-Modality Handling & Confidence-Gated Fusion Mechanism", ha="center", va="center", fontsize=13.5, fontweight="bold", color="#111827")
    ax.text(7.0, 6.32, "Detailed Forward Pass of MAMFNet.forward() + ConfidenceGatedFusion.forward()", ha="center", va="center", fontsize=9.0, color="#4b5563")

    draw_box(ax, 0.4, 4.2, 2.4, 1.4, "Encoder Outputs\n{z_CNV, z_Methy,\nz_miRNA, z_mRNA}\neach ∈ (B, 64)", PALETTE["Methy"][0], PALETTE["Methy"][1], fontsize=8.2)
    draw_box(ax, 0.4, 1.6, 2.4, 1.4, "Binary Availability Mask\nm ∈ {0, 1}^(B, 4)\n1 = Modality Present\n0 = Modality Missing", PALETTE["Mask"][0], PALETTE["Mask"][1], fontsize=8.2)

    draw_box(ax, 3.5, 4.2, 2.6, 1.4, "1. Pre-Fusion Zeroing\nz_i = z_i ⊙ m_i\nPrevents missing features\nfrom entering fusion", PALETTE["Mask"][0], PALETTE["Mask"][1], fontsize=8.0)
    draw_box(ax, 3.4, 1.6, 2.8, 1.4, "2. Reliability Scoring\nModalityReliabilityEstimator\nLinear(64→32)→ReLU→Linear(32→1)\nConcat → s ∈ (B, 4)", PALETTE["Fusion"][0], PALETTE["Fusion"][1], fontsize=7.2)

    draw_box(ax, 6.9, 1.6, 3.1, 1.5, "3. Masked Softmax Normalization\ns' = s.masked_fill(m==0, -1e9)\nw = Softmax(s') ⊙ m\nw = w / clamp(Σ w, min=1e-8)", PALETTE["Mask"][0], PALETTE["Mask"][1], fontsize=7.8)
    draw_box(ax, 10.6, 2.9, 2.9, 1.6, "4. Weighted Aggregation\nz_fused = Σ_{i=1..4} w_i · z_i\nz_fused ∈ (B, 64)\nweights w ∈ (B, 4)", PALETTE["Fusion"][0], PALETTE["Fusion"][1], fontsize=8.2)

    arrow(ax, 2.8, 4.9, 3.5, 4.9)
    arrow(ax, 2.8, 2.3, 3.5, 4.5, color=PALETTE["Mask"][1], ls="--")
    ax.plot([1.6, 1.6, 8.45, 8.45], [1.6, 1.15, 1.15, 1.6], color=PALETTE["Mask"][1], lw=1.3, ls="--")
    arrow(ax, 8.45, 1.52, 8.45, 1.60, color=PALETTE["Mask"][1], lw=1.3, ls="--")
    arrow(ax, 4.8, 4.2, 4.8, 3.0)
    arrow(ax, 6.2, 2.3, 6.9, 2.3)
    arrow(ax, 6.1, 4.9, 10.6, 3.9)
    arrow(ax, 10.0, 2.35, 10.6, 3.4)

    save_all_formats(fig, "missing_modality_fusion_detail")


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    generate_figure1()
    generate_figure2()


if __name__ == "__main__":
    main()
