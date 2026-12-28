
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator

"""
module load miniconda3/24.1.2-py310
conda activate neo
cd VLMEvalKit/vlmeval/results
python flops_latency_analysis.py
"""


# ============================================================
# Configuration
# ============================================================

model_configs = [
    {
        "baseline_model": "NEO-2B-SFT",
        "csv_path": "results_2B.csv",
        "title": "(a) NEO-2B-SFT",
    },
    {
        "baseline_model": "NEO-9B-SFT",
        "csv_path": "results_9B.csv",
        "title": "(b) NEO-9B-SFT",
    },
]

flops_col = "TFLOPs"
latency_col = "stress_total_latency_ms"

compression_ratios = [2, 4, 8]

normalize = True
include_text_only = True


# ============================================================
# Compression methods
# ============================================================

methods = [
    "fixed pooling",
    "fixed pooling(train)",
    "spatial pooling",
    "random pruning",
    "random pruning(train)",
    "ToMe-0.25",
    "ToMe-0.5",
    "PruneSID",
    "CDPruner",
    "Perceiver",
    "VLVLM",
    "LLM-fixed pooling",
    "LLM-fixed pooling(train)",
    "FastV-2",
    "FastV-16",
    "PyramidDrop-16",
    "LLM-VLVLM",
]

paper_colors = {
    "fixed pooling":            "#4477AA",
    "fixed pooling(train)":     "#4477AA",
    "spatial pooling":          "#EE7733",
    "random pruning":           "#228833",
    "random pruning(train)":    "#228833",
    "ToMe-0.25":                "#CC3311",
    "ToMe-0.5":                 "#990000",
    "PruneSID":                 "#AA4499",
    "CDPruner":                 "#009988",
    "Perceiver":                "#CC6677",
    "VLVLM":                    "#BB8800",
    "LLM-fixed pooling":        "#33AACC",
    "LLM-fixed pooling(train)": "#33AACC",
    "LLM-VLVLM":                "#886600",
    "FastV-2":                  "#667788",
    "FastV-16":                 "#8877BB",
    "PyramidDrop-16":           "#885544",
}

legend_names = {
    "fixed pooling":            "Fixed pooling",
    "fixed pooling(train)":     "Fixed (train)",
    "spatial pooling":          "Spatial pooling",
    "random pruning":           "Random pruning",
    "random pruning(train)":    "Random (train)",
    "LLM-fixed pooling":        "LLM-Fixed",
    "LLM-fixed pooling(train)": "LLM-Fixed (train)",
}

ratio_markers = {
    2: "o",
    4: "s",
    8: "^",
}


# ============================================================
# Load and normalize results independently
# ============================================================

def load_results(config):

    df = pd.read_csv(config["csv_path"])

    for col in ["compression", flops_col, latency_col]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    baseline_rows = df[
        (df["Model"] == config["baseline_model"])
        & (df["compression"] == 1)
    ]

    if len(baseline_rows) != 1:
        raise ValueError(
            f"Expected one uncompressed baseline for "
            f"{config['baseline_model']}, "
            f"found {len(baseline_rows)}."
        )

    baseline = baseline_rows.iloc[0]

    baseline_flops = float(baseline[flops_col])
    baseline_latency = float(baseline[latency_col])

    if not (
        np.isfinite(baseline_flops)
        and np.isfinite(baseline_latency)
        and baseline_flops > 0
        and baseline_latency > 0
    ):
        raise ValueError(
            f"Invalid baseline: {config['baseline_model']}"
        )

    # Remove invalid or unevaluated efficiency measurements
    df = df[
        np.isfinite(df[flops_col])
        & np.isfinite(df[latency_col])
        & (df[flops_col] >= 0)
        & (df[latency_col] > 0)
    ].copy()

    # --------------------------------------------------------
    # Normalize against the model's OWN baseline
    # --------------------------------------------------------

    if normalize:

        df["PlotFLOPs"] = (
            df[flops_col] / baseline_flops * 100
        )

        df["PlotLatency"] = (
            df[latency_col] / baseline_latency * 100
        )

        baseline_x = 100.0
        baseline_y = 100.0

    else:

        df["PlotFLOPs"] = df[flops_col]
        df["PlotLatency"] = df[latency_col]

        baseline_x = baseline_flops
        baseline_y = baseline_latency

    plot_df = df[
        df["Model"].isin(methods)
        & df["compression"].isin(compression_ratios)
        & (df[flops_col] > 0)
    ].copy()

    if plot_df.empty:
        raise ValueError(
            f"No valid results for {config['baseline_model']}"
        )

    text_only = df[df["Model"] == "TextOnly"].copy()

    print(f"\n{config['baseline_model']}")
    print(f"  Baseline FLOPs:   {baseline_flops:.3f} TFLOPs")
    print(f"  Baseline latency: {baseline_latency:.3f} ms")
    print(f"  Operating points: {len(plot_df)}")

    return {
        **config,
        "plot_df": plot_df,
        "text_only": text_only,
        "baseline_x": baseline_x,
        "baseline_y": baseline_y,
    }


results = [
    load_results(config)
    for config in model_configs
]


# ============================================================
# Compute shared axis limits
# ============================================================

x_max = 0.0
y_max = 0.0

for result in results:

    x_max = max(
        x_max,
        result["baseline_x"],
        result["plot_df"]["PlotFLOPs"].max(),
    )

    y_max = max(
        y_max,
        result["baseline_y"],
        result["plot_df"]["PlotLatency"].max(),
    )

    text_only = result["text_only"]

    if include_text_only and not text_only.empty:

        x_max = max(
            x_max,
            text_only["PlotFLOPs"].max(),
        )

        y_max = max(
            y_max,
            text_only["PlotLatency"].max(),
        )

x_max *= 1.08
y_max *= 1.08

if normalize:

    # Both panels use identical square axes
    limit = np.ceil(max(x_max, y_max) / 20) * 20
    x_max = y_max = limit


# ============================================================
# Publication style
# ============================================================

rc_params = {
    "font.family": "serif",
    "font.serif": ["STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",

    "font.size": 9,
    "axes.labelsize": 10,
    "axes.titlesize": 10,
    "axes.titleweight": "bold",
    "axes.linewidth": 0.7,

    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,

    "legend.fontsize": 8,
    "legend.frameon": False,

    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.dpi": 300,
}


# ============================================================
# Reusable plotting function
# ============================================================

def plot_flops_latency(ax, result):

    plot_df = result["plot_df"]
    text_only = result["text_only"]

    baseline_x = result["baseline_x"]
    baseline_y = result["baseline_y"]

    # --------------------------------------------------------
    # Reference lines and shaded regions
    # --------------------------------------------------------

    x = np.linspace(0, x_max, 500)

    proportional_latency = (
        x * baseline_y / baseline_x
    )

    ax.fill_between(
        x,
        np.minimum(proportional_latency, y_max),
        y_max,
        color="#CC3311",
        alpha=0.035,
        linewidth=0,
        zorder=0,
    )

    ax.fill_between(
        x,
        0,
        np.minimum(proportional_latency, y_max),
        color="#009988",
        alpha=0.035,
        linewidth=0,
        zorder=0,
    )

    ax.plot(
        x,
        proportional_latency,
        linestyle="--",
        linewidth=1.0,
        color="#888888",
        zorder=1,
    )

    ax.axhline(
        baseline_y,
        color="#888888",
        linestyle=":",
        linewidth=1.0,
        zorder=1,
    )

    # --------------------------------------------------------
    # Compression methods
    # --------------------------------------------------------

    for method in methods:

        method_df = (
            plot_df[plot_df["Model"] == method]
            .sort_values("compression")
        )

        if method_df.empty:
            continue

        color = paper_colors[method]
        linestyle = "--" if "(train)" in method else "-"

        # Connect operating points
        ax.plot(
            method_df["PlotFLOPs"],
            method_df["PlotLatency"],
            color=color,
            linestyle=linestyle,
            linewidth=1.4,
            alpha=0.85,
            zorder=3,
        )

        # Different markers for different compression ratios
        for ratio in compression_ratios:

            ratio_df = method_df[
                method_df["compression"] == ratio
            ]

            if ratio_df.empty:
                continue

            ax.scatter(
                ratio_df["PlotFLOPs"],
                ratio_df["PlotLatency"],
                marker=ratio_markers[ratio],
                color=color,
                s=48,
                edgecolors="white",
                linewidths=0.5,
                zorder=4,
            )

    # --------------------------------------------------------
    # Uncompressed baseline
    # --------------------------------------------------------

    ax.scatter(
        baseline_x,
        baseline_y,
        marker="*",
        color="black",
        s=150,
        zorder=6,
    )

    # --------------------------------------------------------
    # Text-only baseline
    # --------------------------------------------------------

    if include_text_only and not text_only.empty:

        ax.scatter(
            text_only["PlotFLOPs"],
            text_only["PlotLatency"],
            marker="o",
            color="#777777",
            edgecolors="white",
            linewidths=0.5,
            s=48,
            zorder=5,
        )

    # --------------------------------------------------------
    # Axes formatting
    # --------------------------------------------------------

    ax.set_title(
        result["title"],
        pad=7,
    )

    ax.set_xlim(0, x_max)
    ax.set_ylim(0, y_max)

    if normalize:

        ax.set_aspect("equal", adjustable="box")

        ax.xaxis.set_major_locator(
            MultipleLocator(20)
        )

        ax.yaxis.set_major_locator(
            MultipleLocator(20)
        )

    ax.grid(
        True,
        linestyle="-",
        color="#DDDDDD",
        linewidth=0.5,
        alpha=0.7,
    )

    ax.set_axisbelow(True)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


# ============================================================
# Plot NEO-2B and NEO-9B side by side
# ============================================================

with plt.rc_context(rc_params):

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(7.8, 4.8),
        sharex=True,
        sharey=True,
    )

    for ax, result in zip(axes, results):

        plot_flops_latency(
            ax,
            result,
        )

    # --------------------------------------------------------
    # Shared axis labels
    # --------------------------------------------------------

    if normalize:

        xlabel = "Relative FLOPs (%)"
        ylabel = "Relative Prefill Latency (%)"

    else:

        xlabel = "Computational Cost (TFLOPs)"
        ylabel = "Prefill Latency (ms)"

    axes[0].set_ylabel(
        ylabel,
        labelpad=6,
    )

    fig.supxlabel(
        xlabel,
        fontsize=10,
        y=0.105,
    )

    # --------------------------------------------------------
    # Shared method legend
    # --------------------------------------------------------

    available_methods = set()

    for result in results:

        available_methods.update(
            result["plot_df"]["Model"].unique()
        )

    method_handles = []

    for method in methods:

        if method not in available_methods:
            continue

        method_handles.append(
            Line2D(
                [0], [0],
                color=paper_colors[method],
                linestyle="--" if "(train)" in method else "-",
                linewidth=1.6,
                label=legend_names.get(method, method),
            )
        )

    method_handles.append(
        Line2D(
            [0], [0],
            color="black",
            marker="*",
            linestyle="none",
            markersize=10,
            label="Uncompressed",
        )
    )

    if include_text_only and any(
        not result["text_only"].empty
        for result in results
    ):

        method_handles.append(
            Line2D(
                [0], [0],
                color="#777777",
                marker="o",
                linestyle="none",
                markersize=5,
                label="Text-only",
            )
        )

    fig.legend(
        handles=method_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.99),
        ncol=5,
        handlelength=1.8,
        columnspacing=1.1,
        handletextpad=0.5,
        labelspacing=0.5,
        frameon=False,
    )

    # --------------------------------------------------------
    # Shared compression ratio legend
    # --------------------------------------------------------

    ratio_handles = [
        Line2D(
            [0], [0],
            color="#444444",
            marker=ratio_markers[ratio],
            linestyle="none",
            markersize=6,
            label=f"{ratio}×",
        )
        for ratio in compression_ratios
    ]

    ratio_handles.append(
        Line2D(
            [0], [0],
            color="#888888",
            linestyle="--",
            linewidth=1.0,
            label="Proportional scaling",
        )
    )

    fig.legend(
        handles=ratio_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.015),
        ncol=4,
        frameon=False,
        columnspacing=1.5,
    )

    # --------------------------------------------------------
    # Final layout
    # --------------------------------------------------------

    fig.subplots_adjust(
        left=0.10,
        right=0.98,
        bottom=0.19,
        top=0.79,
        wspace=0.12,
    )

    # --------------------------------------------------------
    # Export
    # --------------------------------------------------------

    mode = "normalized" if normalize else "absolute"

    filename = (
        f"flops_latency_NEO-2B-9B_{mode}"
    )

    fig.savefig(
        f"{filename}.pdf",
        bbox_inches="tight",
        facecolor="white",
    )

    plt.show()
    plt.close(fig)
