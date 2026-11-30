"""Render publication-ready figures from the frozen main-test summary."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

OUTPUT_DIR = Path(__file__).resolve().parent
CONDITIONS = ["Accuracy only", r"$\gamma=0.4$", r"$\gamma=0.6$"]
COLORS = ["#4C78A8", "#F58518", "#54A24B"]
MARKERS = ["o", "s", "^"]


def save(fig: plt.Figure, stem: str) -> None:
    fig.savefig(OUTPUT_DIR / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.04)
    fig.savefig(
        OUTPUT_DIR / f"{stem}.png",
        dpi=300,
        bbox_inches="tight",
        pad_inches=0.04,
    )
    plt.close(fig)


def accuracy_length() -> None:
    accuracy = np.array([97.2222, 94.4444, 94.4444])
    tokens = np.array([1639.3333, 1661.6111, 1604.5833])
    token_difference = np.array([22.2778, -34.75])
    token_lower = np.array([-67.5326, -141.8403])
    token_upper = np.array([116.75, 66.1667])

    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.55), gridspec_kw={"wspace": 0.44})

    ax = axes[0]
    for index, condition in enumerate(CONDITIONS):
        ax.scatter(
            tokens[index],
            accuracy[index],
            s=46,
            marker=MARKERS[index],
            facecolor=COLORS[index],
            edgecolor="#273444",
            linewidth=0.55,
            zorder=3,
        )
        offset = (5, 7) if index != 1 else (-4, -14)
        alignment = "left" if index != 1 else "right"
        ax.annotate(
            condition,
            (tokens[index], accuracy[index]),
            xytext=offset,
            textcoords="offset points",
            ha=alignment,
            va="center",
            fontsize=7.2,
            color="#172033",
        )
    ax.set_xlim(1592, 1673)
    ax.set_ylim(93.4, 98.1)
    ax.set_xlabel("Mean completion tokens")
    ax.set_ylabel("Exact accuracy (%)")
    ax.set_title("(a) Observed accuracy--length tradeoff", loc="left", fontsize=8.2)
    ax.grid(True, color="#D7DEE8", linewidth=0.55, alpha=0.9)
    ax.set_axisbelow(True)

    ax = axes[1]
    y = np.array([1, 0])
    xerr = np.vstack((token_difference - token_lower, token_upper - token_difference))
    ax.errorbar(
        token_difference,
        y,
        xerr=xerr,
        fmt="none",
        ecolor="#536174",
        elinewidth=1.2,
        capsize=3,
        zorder=2,
    )
    for index in range(2):
        ax.scatter(
            token_difference[index],
            y[index],
            s=46,
            marker=MARKERS[index + 1],
            facecolor=COLORS[index + 1],
            edgecolor="#273444",
            linewidth=0.55,
            zorder=3,
        )
    ax.axvline(0, color="#334155", linewidth=0.8, linestyle="--")
    ax.set_yticks(y, CONDITIONS[1:])
    ax.set_ylim(-0.55, 1.55)
    ax.set_xlim(-165, 140)
    ax.set_xlabel("Difference in mean tokens vs. accuracy only")
    ax.set_title("(b) Family-bootstrap 95% intervals", loc="left", fontsize=8.2)
    ax.grid(True, axis="x", color="#D7DEE8", linewidth=0.55, alpha=0.9)
    ax.set_axisbelow(True)

    save(fig, "accuracy_length_main")


def variant_and_pairs() -> None:
    categories = [
        "Original",
        "Surface",
        "Premise",
        "Original +\nsurface",
        "Original +\npremise",
    ]
    values = np.array(
        [
            [91.6667, 100.0, 100.0, 91.6667, 91.6667],
            [91.6667, 91.6667, 100.0, 83.3333, 91.6667],
            [100.0, 83.3333, 100.0, 83.3333, 100.0],
        ]
    )
    hatches = ["", "///", ".."]
    x = np.arange(len(categories))
    width = 0.245

    fig, ax = plt.subplots(figsize=(7.16, 2.75))
    for index, condition in enumerate(CONDITIONS):
        positions = x + (index - 1) * width
        bars = ax.bar(
            positions,
            values[index],
            width,
            label=condition,
            color=COLORS[index],
            edgecolor="#273444",
            linewidth=0.5,
            hatch=hatches[index],
        )
        for bar, value in zip(bars, values[index], strict=True):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + 1.2,
                f"{value:.1f}" if value < 100 else "100",
                ha="center",
                va="bottom",
                fontsize=6.4,
                color="#172033",
            )

    ax.set_xticks(x, categories)
    ax.set_ylim(0, 110)
    ax.set_yticks(np.arange(0, 101, 20))
    ax.set_ylabel("Success rate (%)")
    ax.grid(True, axis="y", color="#D7DEE8", linewidth=0.55, alpha=0.9)
    ax.set_axisbelow(True)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=3,
        frameon=False,
        fontsize=7.3,
        handlelength=1.8,
    )
    fig.subplots_adjust(top=0.84, bottom=0.19, left=0.085, right=0.99)
    save(fig, "variant_pair_success_main")


def main() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 7.5,
            "axes.edgecolor": "#364152",
            "axes.linewidth": 0.7,
            "xtick.color": "#172033",
            "ytick.color": "#172033",
            "axes.labelcolor": "#172033",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    accuracy_length()
    variant_and_pairs()


if __name__ == "__main__":
    main()
