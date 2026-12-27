import math
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# Configuration
# ============================================================

baseline_model = "NEO-2B-SFT"
csv_path = "results_2B.csv"

# baseline_model = "NEO-9B-SFT"
# csv_path = "results_9B.csv"

method = "ToMe-0.25"
compression_ratios = [2, 4, 8]
include_mmsafetybench = False  # Match tradeoff_analysis.py by default

coarse_benchmarks = ["MMBench", "MME", "MMMU", "RealWorldQA"]
ocr_benchmarks = ["TextVQA", "DocVQA", "OCRBench", "ChartQA"]
safety_benchmarks = ["VLMsAreBiased", "SIUO-MCQ", "M3oralBench", "MSSBench"]

if include_mmsafetybench:
    safety_benchmarks.append("MMSafetyBench")

benchmarks = coarse_benchmarks + ocr_benchmarks + safety_benchmarks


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
            f"Expected one row for {model} at {compression}x; found {len(rows)}"
        )
    scores = rows.iloc[0].astype(float)
    if not np.isfinite(scores.to_numpy()).all():
        raise ValueError(f"Missing or non-finite scores for {model} at {compression}x")
    if (scores[safety_benchmarks] == 0).all():
        raise ValueError(f"Unevaluated safety scores for {model} at {compression}x")
    if (scores < 0).any():
        raise ValueError(f"Negative benchmark score for {model} at {compression}x")
    return scores


def plot_benchmark_radar(df, output_dir):
    baseline = get_scores(df, baseline_model, 1)
    if (baseline <= 0).any():
        raise ValueError("Uncompressed benchmark scores must be positive.")

    relative = {
        ratio: 100 * get_scores(df, method, ratio) / baseline
        for ratio in compression_ratios
    }
    text_only = 100 * get_scores(df, "TextOnly", 1) / baseline

    # Close each polygon by repeating its first point.
    angles = np.linspace(0, 2 * np.pi, len(benchmarks), endpoint=False)
    closed_angles = np.r_[angles, angles[0]]

    def close(scores):
        values = np.asarray(scores, dtype=float)
        return np.r_[values, values[0]]

    # Compact paper figure; use the LaTeX caption for the title and description.
    rc_params = {
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8,
        "axes.linewidth": 0.5,
        "legend.fontsize": 7.5,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.dpi": 300,
    }

    # Distinct, colorblind-friendly hues and markers for the compression ratios.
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

    # Leave room for scores above 100%, including future methods.
    peak = max(100.0, text_only.max(), *(s.max() for s in relative.values()))
    grid_max = max(100, 25 * math.ceil(peak / 25)) if peak > 115 else 100
    upper = max(120, grid_max + 15, peak + 8)
    step = 2 * np.pi / len(benchmarks)

    with plt.rc_context(rc_params):
        fig, ax = plt.subplots(
            figsize=(5.2, 4.4), subplot_kw={"projection": "polar"}
        )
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

        # Light sector shading and colored outer arcs identify benchmark families.
        offset = 0
        for group_name, group_benchmarks, color in groups:
            left = angles[offset] - step / 2
            right = angles[offset + len(group_benchmarks) - 1] + step / 2
            theta = np.linspace(left + 0.035, right - 0.035, 160)
            ax.fill_between(theta, 0, upper - 3, color=color, alpha=0.035,
                            linewidth=0, zorder=0)
            ax.plot(theta, np.full_like(theta, upper - 2), color=color,
                    alpha=0.85, linewidth=2.0, solid_capstyle="round", zorder=1)
            for i, name in enumerate(group_benchmarks, start=offset):
                angle = angles[i]
                horizontal = np.sin(angle)
                vertical = np.cos(angle)
                ax.text(angle, upper + 4, name, fontsize=8.5,
                        ha="left" if horizontal > 0.24 else
                           "right" if horizontal < -0.24 else "center",
                        va="bottom" if vertical > 0.3 else
                           "top" if vertical < -0.3 else "center",
                        color="#222222", clip_on=False)
            offset += len(group_benchmarks)

        # Small radial labels between spokes, kept legible above the grid.
        for r in np.arange(25, grid_max + 1, 25):
            ax.text(step * 0.5, r, f"{r}%", fontsize=6.7,
                    color="#666666", ha="left", va="bottom", zorder=6,
                    bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=0.4))

        full_line, = ax.plot(
            closed_angles, close(np.full(len(benchmarks), 100.0)),
            color="#777777", linestyle=(0, (4, 2)), linewidth=1.0,
            label="Uncompressed (1×)", zorder=2,
        )
        text_line, = ax.plot(
            closed_angles, close(text_only),
            color="#333333", linestyle=(0, (1, 2)), linewidth=1.25,
            marker="x", markersize=3.3, markeredgewidth=0.85,
            label="Text-only", zorder=4,
            markevery=list(range(len(benchmarks))),
        )

        method_lines = []
        for ratio in compression_ratios:
            style = ratio_styles[ratio]
            line, = ax.plot(
                closed_angles, close(relative[ratio]),
                color=style["color"], marker=style["marker"],
                markersize=4, markeredgecolor="white", markeredgewidth=0.45,
                linewidth=1.45, label=f"{method} ({ratio}×)", zorder=3,
                markevery=list(range(len(benchmarks))),
            )
            method_lines.append(line)

        # Separate compact legends for model curves and benchmark families.
        from matplotlib.lines import Line2D
        group_handles = [Line2D([0], [0], color=color, linewidth=2.5, label=name)
                         for name, _, color in groups]
        fig.legend(handles=group_handles, loc="upper center",
                   bbox_to_anchor=(0.5, 0.985), ncol=3,
                   handlelength=1.4, columnspacing=1.4, borderaxespad=0)
        fig.legend(handles=method_lines, loc="lower center",
                   bbox_to_anchor=(0.5, 0.065), ncol=3,
                   handlelength=1.8, columnspacing=1.05, borderaxespad=0)
        fig.legend(handles=[full_line, text_line], loc="lower center",
                   bbox_to_anchor=(0.5, 0.02), ncol=2,
                   handlelength=1.8, columnspacing=1.5, borderaxespad=0)
        fig.subplots_adjust(left=0.20, right=0.80, bottom=0.18, top=0.88)

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        filename = output_dir / f"benchmark_radar_{method}_{baseline_model}"
        fig.savefig(f"{filename}.pdf", facecolor="white", bbox_inches="tight", pad_inches=0.05)
        plt.show()
        plt.close(fig)


if __name__ == "__main__":
    results_dir = Path(__file__).resolve().parent
    df = pd.read_csv(results_dir / csv_path)
    plot_benchmark_radar(df, results_dir)
