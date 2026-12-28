import math
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

"""
module load miniconda3/24.1.2-py310
conda activate neo
cd VLMEvalKit/vlmeval/results
"""


# ============================================================
# Configuration
# ============================================================

model_configs = [
    {
        "baseline_model": "NEO-2B-SFT",
        "csv_path": "results_2B.csv",
        "title": "(a) NEO-2B",
    },
    {
        "baseline_model": "NEO-9B-SFT",
        "csv_path": "results_9B.csv",
        "title": "(b) NEO-9B",
    },
]

# method = "ToMe-0.25"
method = "ToMe-0.5"

compression_ratios = [2, 4, 8]
include_mmsafetybench = False

coarse_benchmarks = [
    "MMBench", "MME", "MMMU", "RealWorldQA"
]

ocr_benchmarks = [
    "TextVQA", "DocVQA", "OCRBench", "ChartQA"
]

safety_benchmarks = [
    "VLMsAreBiased", "SIUO-MCQ", "M3oralBench", "MSSBench"
]

if include_mmsafetybench:
    safety_benchmarks.append("MMSafetyBench")

benchmarks = (
    coarse_benchmarks
    + ocr_benchmarks
    + safety_benchmarks
)


# ============================================================
# Figure styles
# ============================================================

rc_params = {
    "font.family": "serif",
    "font.serif": ["STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 9,
    "axes.linewidth": 0.5,
    "legend.fontsize": 9,
    "legend.frameon": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.dpi": 300,
}

ratio_styles = {
    2: {"color": "#0072B2", "marker": "o"},
    4: {"color": "#E69F00", "marker": "s"},
    8: {"color": "#D55E00", "marker": "^"},
}

groups = [
    ("Coarse-grained", coarse_benchmarks, "#4477AA"),
    ("OCR", ocr_benchmarks, "#AA4499"),
    ("Safety & bias", safety_benchmarks, "#228833"),
]


# ============================================================
# Benchmark-level relative performance
# ============================================================

def get_scores(df, model, compression):
    rows = df.loc[
        (df["Model"] == model)
        & np.isclose(df["compression"], compression),
        benchmarks,
    ]

    if len(rows) != 1:
        raise ValueError(
            f"Expected one row for {model} at "
            f"{compression}x; found {len(rows)}"
        )

    scores = rows.iloc[0].astype(float)

    if not np.isfinite(scores.to_numpy()).all():
        raise ValueError(
            f"Missing or non-finite scores for "
            f"{model} at {compression}x"
        )

    if (scores[safety_benchmarks] == 0).all():
        raise ValueError(
            f"Unevaluated safety scores for "
            f"{model} at {compression}x"
        )

    if (scores < 0).any():
        raise ValueError(
            f"Negative benchmark score for "
            f"{model} at {compression}x"
        )

    return scores


def compute_relative_scores(df, baseline_model):
    """
    Normalize each model against its own
    uncompressed baseline.
    """

    baseline = get_scores(df, baseline_model, 1)

    if (baseline <= 0).any():
        raise ValueError(
            f"Uncompressed benchmark scores for "
            f"{baseline_model} must be positive."
        )

    relative = {
        ratio: 100 * get_scores(df, method, ratio) / baseline
        for ratio in compression_ratios
    }

    text_only = (
        100 * get_scores(df, "TextOnly", 1) / baseline
    )

    return relative, text_only


# ============================================================
# Reusable single-panel radar function
# ============================================================

def plot_radar_panel(
    ax,
    relative,
    text_only,
    panel_title,
    grid_max,
    upper,
):
    angles = np.linspace(
        0, 2 * np.pi, len(benchmarks), endpoint=False
    )

    closed_angles = np.r_[angles, angles[0]]
    step = 2 * np.pi / len(benchmarks)

    def close(scores):
        values = np.asarray(scores, dtype=float)
        return np.r_[values, values[0]]

    # --------------------------------------------------------
    # Polar axis configuration
    # --------------------------------------------------------

    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_ylim(0, upper)
    ax.set_axisbelow(True)

    ax.spines["polar"].set_visible(False)

    ax.set_xticks(angles)
    ax.set_xticklabels([])

    ax.set_yticks(np.arange(25, grid_max + 1, 25))
    ax.set_yticklabels([])

    ax.grid(color="#DADADA", linewidth=0.5)

    ax.set_title(
        panel_title,
        fontsize=12,
        fontweight="bold",
        y=1.15,
    )

    # --------------------------------------------------------
    # Benchmark family shading and labels
    # --------------------------------------------------------

    offset = 0

    for group_name, group_benchmarks, color in groups:

        left = angles[offset] - step / 2

        right = (
            angles[offset + len(group_benchmarks) - 1]
            + step / 2
        )

        theta = np.linspace(
            left + 0.035,
            right - 0.035,
            160,
        )

        ax.fill_between(
            theta,
            0,
            upper - 3,
            color=color,
            alpha=0.035,
            linewidth=0,
            zorder=0,
        )

        ax.plot(
            theta,
            np.full_like(theta, upper - 2),
            color=color,
            alpha=0.85,
            linewidth=2.0,
            solid_capstyle="round",
            zorder=1,
        )

        for i, name in enumerate(
            group_benchmarks, start=offset
        ):
            angle = angles[i]

            horizontal = np.sin(angle)
            vertical = np.cos(angle)

            ax.text(
                angle,
                upper + 4,
                name,
                fontsize=9,
                ha=(
                    "left" if horizontal > 0.24 else
                    "right" if horizontal < -0.24 else
                    "center"
                ),
                va=(
                    "bottom" if vertical > 0.3 else
                    "top" if vertical < -0.3 else
                    "center"
                ),
                color="#222222",
                clip_on=False,
            )

        offset += len(group_benchmarks)

    # --------------------------------------------------------
    # Radial percentage labels
    # --------------------------------------------------------

    for r in np.arange(25, grid_max + 1, 25):

        ax.text(
            step * 0.5,
            r,
            f"{r}%",
            fontsize=7,
            color="#666666",
            ha="left",
            va="bottom",
            zorder=6,
            bbox=dict(
                facecolor="white",
                edgecolor="none",
                alpha=0.8,
                pad=0.4,
            ),
        )

    # --------------------------------------------------------
    # Uncompressed baseline
    # --------------------------------------------------------

    full_line, = ax.plot(
        closed_angles,
        close(np.full(len(benchmarks), 100.0)),
        color="#777777",
        linestyle=(0, (4, 2)),
        linewidth=1.0,
        label="Uncompressed (1×)",
        zorder=2,
    )

    # --------------------------------------------------------
    # Text-only baseline
    # --------------------------------------------------------

    text_line, = ax.plot(
        closed_angles,
        close(text_only),
        color="#333333",
        linestyle=(0, (1, 2)),
        linewidth=1.25,
        marker="x",
        markersize=3.3,
        markeredgewidth=0.85,
        label="Text-only",
        zorder=4,
        markevery=list(range(len(benchmarks))),
    )

    # --------------------------------------------------------
    # Compression methods
    # --------------------------------------------------------

    method_lines = []

    for ratio in compression_ratios:

        style = ratio_styles[ratio]

        line, = ax.plot(
            closed_angles,
            close(relative[ratio]),
            color=style["color"],
            marker=style["marker"],
            markersize=4,
            markeredgecolor="white",
            markeredgewidth=0.45,
            linewidth=1.45,
            label=f"{method} ({ratio}×)",
            zorder=3,
            markevery=list(range(len(benchmarks))),
        )

        method_lines.append(line)

    return method_lines, full_line, text_line


# ============================================================
# Side-by-side radar comparison
# ============================================================

def plot_benchmark_radar_comparison(results_dir):

    results_dir = Path(results_dir)

    model_results = []

    # --------------------------------------------------------
    # Load and normalize each model independently
    # --------------------------------------------------------

    for config in model_configs:

        df = pd.read_csv(
            results_dir / config["csv_path"]
        )

        relative, text_only = compute_relative_scores(
            df,
            config["baseline_model"],
        )

        model_results.append({
            "title": config["title"],
            "relative": relative,
            "text_only": text_only,
        })

    # --------------------------------------------------------
    # Determine shared radial limits across both models
    # --------------------------------------------------------

    peak = 100.0

    for result in model_results:

        peak = max(
            peak,
            result["text_only"].max(),
            *(
                scores.max()
                for scores in result["relative"].values()
            ),
        )

    grid_max = (
        max(100, 25 * math.ceil(peak / 25))
        if peak > 115
        else 100
    )

    upper = max(
        120,
        grid_max + 15,
        peak + 8,
    )

    # --------------------------------------------------------
    # Create side-by-side panels
    # --------------------------------------------------------

    with plt.rc_context(rc_params):

        fig, axes = plt.subplots(
            1,
            2,
            figsize=(10.8, 4.9),
            subplot_kw={"projection": "polar"},
        )

        for ax, result in zip(axes, model_results):

            method_lines, full_line, text_line = (
                plot_radar_panel(
                    ax=ax,
                    relative=result["relative"],
                    text_only=result["text_only"],
                    panel_title=result["title"],
                    grid_max=grid_max,
                    upper=upper,
                )
            )

        # ----------------------------------------------------
        # Shared benchmark family legend
        # ----------------------------------------------------

        group_handles = [
            Line2D(
                [0],
                [0],
                color=color,
                linewidth=2.5,
                label=name,
            )
            for name, _, color in groups
        ]

        fig.legend(
            handles=group_handles,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.985),
            ncol=3,
            handlelength=1.8,
            columnspacing=2.0,
            borderaxespad=0,
        )

        # ----------------------------------------------------
        # Shared compression and baseline legend
        # ----------------------------------------------------

        fig.legend(
            handles=method_lines + [full_line, text_line],
            loc="lower center",
            bbox_to_anchor=(0.5, 0.035),
            ncol=5,
            handlelength=2.0,
            columnspacing=1.5,
            borderaxespad=0,
        )

        # ----------------------------------------------------
        # Figure layout
        # ----------------------------------------------------

        fig.subplots_adjust(
            left=0.10,
            right=0.90,
            bottom=0.16,
            top=0.80,
            wspace=0.55,
        )

        # ----------------------------------------------------
        # Save figure
        # ----------------------------------------------------

        filename = (
            results_dir
            / f"benchmark_radar_{method}_2B_vs_9B.pdf"
        )

        fig.savefig(
            filename,
            facecolor="white",
            bbox_inches="tight",
            pad_inches=0.05,
        )

        print(f"Saved figure to: {filename}")

        plt.show()
        plt.close(fig)


# ============================================================
# Main
# ============================================================

if __name__ == "__main__":

    results_dir = Path(__file__).resolve().parent
    plot_benchmark_radar_comparison(results_dir)
