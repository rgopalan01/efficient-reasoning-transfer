"""Render the experimental-design figure used in the project report."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUTPUT_DIR = Path(__file__).resolve().parent


def box(
    ax: plt.Axes,
    x: float,
    y: float,
    width: float,
    height: float,
    text: str,
    *,
    facecolor: str,
    edgecolor: str = "#364152",
    fontsize: float = 7.3,
    weight: str = "normal",
    radius: float = 0.012,
) -> None:
    patch = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle=f"round,pad=0.006,rounding_size={radius}",
        linewidth=0.8,
        edgecolor=edgecolor,
        facecolor=facecolor,
        zorder=2,
    )
    ax.add_patch(patch)
    ax.text(
        x + width / 2,
        y + height / 2,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        fontweight=weight,
        color="#172033",
        linespacing=1.18,
        zorder=3,
    )


def arrow(ax: plt.Axes, start: tuple[float, float], end: tuple[float, float]) -> None:
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=9,
            linewidth=1.0,
            color="#536174",
            shrinkA=1,
            shrinkB=1,
            zorder=1,
        )
    )


def stage_label(ax: plt.Axes, x: float, text: str) -> None:
    ax.text(
        x,
        0.925,
        text,
        ha="left",
        va="center",
        fontsize=7.2,
        fontweight="bold",
        color="#334155",
    )


def main() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    fig, ax = plt.subplots(figsize=(7.16, 2.65))
    fig.patch.set_facecolor("white")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Stage 1: deterministic data construction.
    stage_label(ax, 0.018, "1  DATA CONSTRUCTION")
    box(
        ax,
        0.018,
        0.56,
        0.205,
        0.25,
        "Reasoning Gym\nlogic generator",
        facecolor="#E8F0FA",
        weight="bold",
    )
    box(
        ax,
        0.018,
        0.21,
        0.205,
        0.25,
        "Exact Boolean oracle\nunique solution + audit",
        facecolor="#F1F5F9",
        weight="bold",
    )
    arrow(ax, (0.1205, 0.555), (0.1205, 0.468))
    ax.text(
        0.1205,
        0.105,
        "46 families  |  82 records",
        ha="center",
        va="center",
        fontsize=6.9,
        color="#475569",
    )

    # Stage 2: controlled family variants and fixed splits.
    stage_label(ax, 0.268, "2  CONTROLLED FAMILIES")
    box(
        ax,
        0.268,
        0.64,
        0.205,
        0.16,
        "Original puzzle",
        facecolor="#E5F4F0",
        weight="bold",
    )
    box(
        ax,
        0.268,
        0.425,
        0.205,
        0.16,
        "Surface variant\nrename; same solution",
        facecolor="#E5F4F0",
    )
    box(
        ax,
        0.268,
        0.21,
        0.205,
        0.16,
        "Premise variant\none edit; new solution",
        facecolor="#E5F4F0",
    )
    ax.text(
        0.3705,
        0.105,
        "Train: 24 originals   Test: 12 x 3",
        ha="center",
        va="center",
        fontsize=6.9,
        color="#475569",
    )
    arrow(ax, (0.225, 0.51), (0.263, 0.51))

    # Stage 3: matched, independently initialized training conditions.
    stage_label(ax, 0.518, "3  MATCHED TRAINING")
    box(
        ax,
        0.518,
        0.675,
        0.205,
        0.145,
        "Qwen3-1.7B\nrank-16 LoRA adapters",
        facecolor="#F4ECFA",
        weight="bold",
        fontsize=7.0,
    )
    box(
        ax,
        0.518,
        0.50,
        0.205,
        0.12,
        "Accuracy only   $\\gamma=0$",
        facecolor="#F7F3FA",
    )
    box(
        ax,
        0.518,
        0.34,
        0.205,
        0.12,
        "Moderate cost   $\\gamma=0.4$",
        facecolor="#F7F3FA",
    )
    box(
        ax,
        0.518,
        0.18,
        0.205,
        0.12,
        "Stronger cost   $\\gamma=0.6$",
        facecolor="#F7F3FA",
    )
    ax.text(
        0.6205,
        0.105,
        "20 GRPO steps  |  4 generations",
        ha="center",
        va="center",
        fontsize=6.9,
        color="#475569",
    )
    arrow(ax, (0.475, 0.51), (0.513, 0.51))

    # Stage 4: frozen evaluation and family-level inference.
    stage_label(ax, 0.768, "4  FROZEN EVALUATION")
    box(
        ax,
        0.768,
        0.57,
        0.214,
        0.24,
        "36 test instances\n12 families\noriginal + surface\n+ premise variants",
        facecolor="#FFF1DF",
        weight="bold",
        fontsize=7.0,
    )
    box(
        ax,
        0.768,
        0.21,
        0.214,
        0.28,
        "Exact accuracy\nCompletion tokens\nPair success + obsolete reuse\n10,000 family bootstrap draws",
        facecolor="#FFF8EE",
        fontsize=6.8,
    )
    ax.text(
        0.875,
        0.105,
        "Secondary: 4 harder puzzles",
        ha="center",
        va="center",
        fontsize=6.9,
        color="#475569",
    )
    arrow(ax, (0.725, 0.51), (0.763, 0.51))

    fig.subplots_adjust(left=0.01, right=0.99, top=0.98, bottom=0.04)
    pdf_path = OUTPUT_DIR / "experimental_design.pdf"
    png_path = OUTPUT_DIR / "experimental_design.png"
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.03)
    fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print(pdf_path)
    print(png_path)


if __name__ == "__main__":
    main()
