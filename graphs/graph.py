import os
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


HERE = os.path.dirname(__file__)
DATA_CSV_PATH = os.path.join(HERE, "data", "policy_vs_articulation_reward.csv")
OUTPUT_DIR = os.path.join(HERE, "output")


COLOR_ORANGE = "#a4d3ff"
COLOR_DARK = "#000000"


def _set_plot_font():
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Trebuchet MS", "DejaVu Sans", "Arial"],
            "font.size": 11,
            "axes.labelsize": 12,
            "axes.titlesize": 13,
            "xtick.labelsize": 10,
            "ytick.labelsize": 11,
            "legend.fontsize": 10,
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "text.usetex": False,
            "axes.linewidth": 0.8,
            "axes.edgecolor": COLOR_DARK,
            "xtick.major.width": 0.8,
            "ytick.major.width": 0.8,
            "xtick.direction": "in",
            "ytick.direction": "in",
        }
    )


def _add_direction_annotation(ax, direction="up", y_axes=1.02):
    text = "(higher better)" if direction == "up" else "(lower better)"
    ax.text(
        1.0,
        y_axes,
        text,
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=9,
        fontweight="bold",
        color=COLOR_DARK,
    )


def _nice_ylim(values: Iterable[float]) -> float:
    arr = np.asarray(list(values), dtype=float)
    if arr.size == 0:
        return 1.0
    vmax = float(arr.max())
    if vmax <= 0:
        return 1.0
    padded = vmax * 1.1
    if padded <= 2.0:
        step = 0.1
    else:
        step = 0.5
    return float(np.ceil(padded / step) * step)


def create_policy_vs_articulation_reward_bar_graph(
    csv_path: str = DATA_CSV_PATH,
    output_pdf: str = "policy_vs_articulation_reward.pdf",
) -> None:
    _set_plot_font()

    df = pd.read_csv(csv_path)

    df = df.copy()
    df["Policy Type"] = df["Policy Type"].astype(str)
    df["Articulation Reward"] = df["Articulation Reward"].astype(float)

    n = len(df)
    x = np.arange(n) * 1.3 
    width = 0.85
    y_vals = df["Articulation Reward"].to_numpy()

    fig, ax = plt.subplots(figsize=(5.0, 5.0))
    fig.patch.set_facecolor("white")

    ax.bar(
        x,
        y_vals,
        width,
        color=COLOR_ORANGE,
        edgecolor=COLOR_DARK,
        linewidth=0.5,
        zorder=3,
    )

    y_lim = _nice_ylim(y_vals)
    for xi, yv in zip(x, y_vals):
        ax.text(
            xi,
            yv + 0.02 * y_lim,
            f"{yv:.3g}",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
            color=COLOR_DARK,
        )

    ax.set_ylabel("Articulation Reward", fontweight="bold", labelpad=12)
    ax.set_xlabel("Policy Type", fontweight="bold", labelpad=10)
    ax.set_xlabel("Policy Type", fontweight="bold")
    _add_direction_annotation(ax, "up")

    ax.set_ylim(0.0, y_lim)

    labels = df["Policy Type"].tolist()
    ax.set_xlim(-0.6, x[-1] + 0.6 if len(x) else 0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, ha="right", rotation=30)

    ax.tick_params(axis="x", pad=8)
    ax.tick_params(axis="y", pad=6)

    ax.yaxis.grid(True, linestyle="--", alpha=0.3, linewidth=0.5)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    plt.subplots_adjust(bottom=0.25)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    pdf_path = os.path.join(OUTPUT_DIR, output_pdf)
    plt.savefig(pdf_path, bbox_inches="tight", facecolor="white")
    print(f"Saved bar graph to: {pdf_path}")

    plt.close(fig)


if __name__ == "__main__":
    create_policy_vs_articulation_reward_bar_graph()

