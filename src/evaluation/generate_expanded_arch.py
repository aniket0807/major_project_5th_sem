"""Generate an expanded, publication-grade architecture diagram of MAMF-Net
showing every layer, normalization, activation, dropout, masking step, and tensor shape.
"""

from __future__ import annotations

import logging
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches

FIG_DIR = Path("results/figures")
OUT_PATH = FIG_DIR / "fig09_mamf_net_architecture_expanded.png"

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("expanded_arch")


def draw_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str,
    facecolor: str,
    edgecolor: str = "#222222",
    textcolor: str = "#111111",
    fontsize: float = 8.0,
    lw: float = 1.2,
    bold: bool = True,
) -> None:
    box = patches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.06,rounding_size=0.12",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=lw,
    )
    ax.add_patch(box)
    ax.text(
        x + w / 2,
        y + h / 2,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        fontweight="bold" if bold else "normal",
        color=textcolor,
        linespacing=1.25,
    )


def arrow(
    ax: plt.Axes,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    color: str = "#333333",
    lw: float = 1.3,
    ls: str = "-",
) -> None:
    ax.annotate(
        "",
        xy=(x2, y2),
        xytext=(x1, y1),
        arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, linestyle=ls, shrinkA=0, shrinkB=0),
    )


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(18, 9.5))
    ax.set_xlim(0, 18)
    ax.set_ylim(0, 9.5)
    ax.axis("off")

    # Title & subtitle
    ax.text(
        9.0, 9.15,
        "MAMF-Net: Expanded Missing-Aware Multimodal Fusion Architecture",
        ha="center", va="center", fontsize=15, fontweight="bold", color="#111111",
    )
    ax.text(
        9.0, 8.78,
        "Total: 17 nn.Linear layers (4 Modality Encoders × 2 + 4 Reliability Estimators × 2 + 1 Classifier Head)  |  Network Depth: 4 Linear Layers",
        ha="center", va="center", fontsize=9.8, color="#444444",
    )

    # Stage headers
    stages = [
        (1.05, "1. Inputs\n(Modalities & Mask)"),
        (3.45, "2. Encoder Layer 1\n(Hidden: 128)"),
        (5.95, "3. Encoder Layer 2\n(Latent: 64)"),
        (8.10, "4. Latent\nMasking"),
        (10.50, "5. Reliability Estimator\n(32 → 1 per modality)"),
        (13.20, "6. Confidence-Gated\nFusion"),
        (16.20, "7. Classifier Head\n& Output"),
    ]
    for sx, stitle in stages:
        ax.text(sx, 8.28, stitle, ha="center", va="center", fontsize=9.2, fontweight="bold", color="#1f3a5f")

    # Background group containers for ModalityEncoders and ConfidenceGatedFusion
    enc_bg = patches.FancyBboxPatch(
        (2.25, 1.32), 4.95, 6.55,
        boxstyle="round,pad=0.08,rounding_size=0.18",
        facecolor="#f4f8fc", edgecolor="#9ab8d9", linestyle="--", linewidth=1.2, zorder=0,
    )
    ax.add_patch(enc_bg)
    ax.text(4.72, 1.48, "ModalityEncoder × 4 (Separate weights per modality)", ha="center", va="center", fontsize=8.5, color="#2b5785", style="italic")

    fusion_bg = patches.FancyBboxPatch(
        (9.10, 1.32), 5.55, 6.55,
        boxstyle="round,pad=0.08,rounding_size=0.18",
        facecolor="#f7f4fb", edgecolor="#b29dd4", linestyle="--", linewidth=1.2, zorder=0,
    )
    ax.add_patch(fusion_bg)
    ax.text(11.88, 1.48, "ConfidenceGatedFusion Module", ha="center", va="center", fontsize=8.5, color="#553982", style="italic")

    modalities = [
        ("CNV", 500, 6.75, "#d8ecf8", "#8ecae6"),
        ("Methy", 500, 5.25, "#dff3dc", "#90be6d"),
        ("miRNA", 383, 3.75, "#fde2e4", "#f28482"),
        ("mRNA", 500, 2.25, "#fff0d6", "#f6bd60"),
    ]

    for idx, (name, in_dim, y_c, light_c, mid_c) in enumerate(modalities):
        bh = 1.05
        y0 = y_c - bh / 2

        # 1. Input box
        draw_box(
            ax, 0.25, y0, 1.60, bh,
            f"{name} Input\n(B, {in_dim})",
            facecolor=light_c, edgecolor="#333333", fontsize=8.5,
        )

        # 2. Encoder Layer 1
        draw_box(
            ax, 2.45, y0, 2.00, bh,
            f"Linear({in_dim} → 128)\nLayerNorm(128) → ReLU\nDropout(0.3)  |  (B, 128)",
            facecolor=mid_c, edgecolor="#333333", fontsize=7.6,
        )

        # 3. Encoder Layer 2
        draw_box(
            ax, 4.95, y0, 2.00, bh,
            "Linear(128 → 64)\nLayerNorm(64) → ReLU\nLatent z  |  (B, 64)",
            facecolor=mid_c, edgecolor="#333333", fontsize=7.6,
        )

        # 4. Latent masking node
        draw_box(
            ax, 7.50, y0 + 0.15, 1.20, 0.75,
            f"z_{name} × m_{idx}\n(B, 64)",
            facecolor="#eef2f7", edgecolor="#4a607a", fontsize=7.8,
        )

        # 5. Reliability estimator branch
        draw_box(
            ax, 9.35, y0 + 0.05, 2.30, 0.95,
            "Linear(64 → 32) → ReLU\nLinear(32 → 1)\nScore s  |  (B, 1)",
            facecolor="#e9ddf7", edgecolor="#553982", fontsize=7.6,
        )

        # Horizontal arrows along modality pipeline
        arrow(ax, 1.85, y_c, 2.45, y_c)
        arrow(ax, 4.45, y_c, 4.95, y_c)
        arrow(ax, 6.95, y_c, 7.50, y_c)
        arrow(ax, 8.70, y_c, 9.35, y_c)

        # Latent z bypass arrow into Weighted Fusion (routed in gaps between boxes to avoid overlap)
        gap_y = [6.00, 4.50, 3.00, 1.62][idx]
        target_y = [3.80, 3.60, 3.25, 3.05][idx]
        ax.plot([8.88, 8.88, 11.98, 11.98], [y_c, gap_y, gap_y, target_y], color="#4a607a", lw=1.0, ls=":")
        arrow(ax, 11.98, target_y, 12.25, target_y, color="#4a607a", lw=1.0, ls=":")

        # Reliability score -> Masked Softmax
        score_target_y = [6.25, 5.95, 5.65, 5.35][idx]
        arrow(ax, 11.65, y_c, 12.25, score_target_y, color="#553982", lw=1.2)

    # Binary Availability Mask input at bottom
    draw_box(
        ax, 0.25, 0.45, 2.40, 0.85,
        "Binary Modality Mask\nm ∈ {0, 1}^(B, 4)\n(1=Available, 0=Missing)",
        facecolor="#e2e8f0", edgecolor="#1e293b", fontsize=8.0,
    )
    # Mask lines routed cleanly around Weighted Fusion to Masked Attention
    ax.plot([2.65, 8.10, 8.10], [0.87, 0.87, 1.88], color="#c1121f", lw=1.3, ls="--")
    arrow(ax, 8.10, 1.80, 8.10, 1.88, color="#c1121f", lw=1.3, ls="--")
    ax.plot([8.10, 14.42, 14.42], [0.87, 0.87, 5.75], color="#c1121f", lw=1.3, ls="--")
    arrow(ax, 14.42, 5.75, 14.15, 5.75, color="#c1121f", lw=1.3, ls="--")
    ax.text(11.10, 1.03, "Binary Mask Signal (zeros out missing latents & weights)", ha="center", va="center", fontsize=7.8, color="#c1121f", fontweight="bold")

    # 6a. Masked Softmax Normalization box
    draw_box(
        ax, 12.25, 4.95, 1.90, 1.60,
        "Masked Attention\nConcat Scores (B, 4)\nmasked_fill(m==0, -1e9)\nSoftmax × m / Σ\nWeights w  |  (B, 4)",
        facecolor="#d5c2f0", edgecolor="#553982", fontsize=7.5,
    )

    # 6b. Weighted Sum Fusion box
    draw_box(
        ax, 12.25, 2.85, 1.90, 1.15,
        "Weighted Fusion\nΣ_{i=1..4} w_i · z_i\nFused Vector\n(B, 64)",
        facecolor="#b89ae6", edgecolor="#3f2768", fontsize=8.0,
    )
    arrow(ax, 13.20, 4.95, 13.20, 4.00, color="#3f2768", lw=1.5)

    # 7a. Classifier Head
    draw_box(
        ax, 15.05, 4.10, 2.30, 1.35,
        "Classifier Head\nDropout(0.3)\nLinear(64 → 4)\nLogits  |  (B, 4)",
        facecolor="#5e3c99", edgecolor="#2b194d", textcolor="white", fontsize=8.4,
    )
    arrow(ax, 14.15, 3.42, 15.05, 4.78, color="#2b194d", lw=1.6)

    # 7b. Output classes
    draw_box(
        ax, 15.05, 2.15, 2.30, 1.25,
        "Cancer Prediction\n0: BRCA   |   1: HNSC\n2: LGG    |   3: THCA\nCrossEntropyLoss",
        facecolor="#ede9fe", edgecolor="#4c1d95", fontsize=8.0,
    )
    arrow(ax, 16.20, 4.10, 16.20, 3.40, color="#4c1d95", lw=1.6)

    # Training hyperparameters footer
    ax.text(
        9.0, 0.22,
        "Optimizer: AdamW (lr=1e-3, weight_decay=1e-4)   |   Batch Size: 64   |   Epochs: 30   |   Train/Val/Test: 1584 / 339 / 340 patients",
        ha="center", va="center", fontsize=8.5, color="#333333",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#f8fafc", edgecolor="#cbd5e1"),
    )

    plt.tight_layout()
    plt.savefig(OUT_PATH, dpi=300, bbox_inches="tight")
    plt.close()
    logger.info("Saved expanded architecture diagram to %s", OUT_PATH)


if __name__ == "__main__":
    main()
