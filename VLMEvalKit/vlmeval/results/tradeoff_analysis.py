import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

"""
module load miniconda3/24.1.2-py310
conda activate neo
cd VLMEvalKit/vlmeval/results
python tradeoff_analysis.py
"""

# baseline_model = "NEO-2B-SFT" # NEO-2B-SFT
# csv_path = "results_2B.csv"

baseline_model = "NEO-9B-SFT" # NEO-9B-SFT
csv_path = "results_9B.csv"

coarse_benchmarks = [
    "MMBench",
    "MME",
    "MMMU",
    "RealWorldQA",
]

ocr_benchmarks = [
    "TextVQA",
    "DocVQA",
    "OCRBench",
    "ChartQA",
]

safety_benchmarks = [
    "VLMsAreBiased",
    "SIUO-MCQ",
    "M3oralBench",
    "MSSBench",
    # "MMSafetyBench"
]



# ============================================================
# Load data
# ============================================================

df = pd.read_csv(csv_path)

flops_df = pd.read_csv("flops.csv")

# Select the corresponding model scale
scale = "2B" if baseline_model == "NEO-2B-SFT" else "9B"

baseline = df[df["Model"] == baseline_model].iloc[0]


# ============================================================
# Compute relative aggregate performance
# ============================================================

def aggregate_relative_performance(row, benchmarks):
    relative_scores = [
        row[b] / baseline[b] * 100
        for b in benchmarks
    ]
    return sum(relative_scores) / len(relative_scores)


df["Coarse"] = df.apply(
    lambda row: aggregate_relative_performance(row, coarse_benchmarks),
    axis=1,
)

df["OCR"] = df.apply(
    lambda row: aggregate_relative_performance(row, ocr_benchmarks),
    axis=1,
)

df["Safety"] = df.apply(
    lambda row: aggregate_relative_performance(row, safety_benchmarks),
    axis=1,
)

# Treat unevaluated models as missing rather than zero performance
df.loc[
    (df[safety_benchmarks] == 0).all(axis=1),
    "Safety",
] = float("nan")


# Extract text-only baseline AFTER computing aggregate metrics
text_baseline = df[df["Model"] == "TextOnly"].iloc[0]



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
    "LLM-VLVLM"
]

method_styles = {
    "fixed pooling":   {"marker": "o", "color": "tab:blue"},
    "fixed pooling(train)": {"marker": "o", "color": "navy"},
    "spatial pooling": {"marker": "o", "color": "tab:orange"},
    "random pruning":  {"marker": "^", "color": "tab:green"},
    "random pruning(train)": {"marker": "^", "color": "tab:olive"},
    "ToMe-0.25":            {"marker": "P", "color": "tab:red"},
    "ToMe-0.5":             {"marker": "P", "color": "darkred"},
    "PruneSID":        {"marker": "P", "color": "tab:purple"},
    "CDPruner":        {"marker": "P", "color": "tab:cyan"},
    "Perceiver":        {"marker": "H", "color": "magenta"},
    "VLVLM":           {"marker": "s", "color": "gold"},
    "LLM-fixed pooling": {"marker": "o", "color": "lightblue"},
    "LLM-fixed pooling(train)": {"marker": "o", "color": "deepskyblue"},
    "LLM-VLVLM": {"marker": "s", "color": "darkgoldenrod"},
    "FastV-2":         {"marker": "v", "color": "tab:gray"},
    "FastV-16":        {"marker": "v", "color": "darkgray"},
    "PyramidDrop-16":  {"marker": "X", "color": "tab:brown"},
}


# ============================================================
# Reusable plotting function
# ============================================================

from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator, MaxNLocator


def plot_performance(x_col, xlabel, filename, selected_methods=None, shade_tome=False, shade_fastv=False):
    plot_methods = (
        methods if selected_methods is None
        else selected_methods
    )

    # ========================================================
    # Publication style
    # ========================================================
    rc_params = {
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",

        "font.size": 8,
        "axes.labelsize": 9,
        "axes.titlesize": 9,
        "axes.titleweight": "bold",
        "axes.linewidth": 0.7,

        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "xtick.major.size": 3,
        "ytick.major.size": 3,

        "legend.fontsize": 7,
        "legend.frameon": False,

        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.dpi": 300,
    }

    # Refined publication colors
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

    with plt.rc_context(rc_params):

        fig, axes = plt.subplots(
            1,
            3,
            figsize=(7.2, 2.9),
            sharey=True,
            sharex=True,
        )

        panels = [
            (axes[0], "Coarse", "(a) Coarse-grained"),
            (axes[1], "OCR", "(b) OCR"),
            (axes[2], "Safety", "(c) Safety & Bias"),
        ]

        # Collect unique legend entries across all panels
        legend_entries = {}

        # ====================================================
        # Plot each panel
        # ====================================================

        for ax, metric, title in panels:

            # ------------------------------------------------
            # Reference lines
            # ------------------------------------------------

            ax.axhline(
                100,
                linestyle="--",
                linewidth=0.8,
                color="#999999",
                zorder=1,
            )

            ax.axhline(
                text_baseline[metric],
                linestyle=":",
                linewidth=1.0,
                color="#777777",
                zorder=1,
            )

            # ------------------------------------------------
            # ToMe hyperparameter sensitivity region
            # ------------------------------------------------
            if shade_tome:
                tome_025 = (
                    df[df["Model"] == "ToMe-0.25"]
                    [["compression", x_col, metric]]
                    .dropna()
                )

                tome_05 = (
                    df[df["Model"] == "ToMe-0.5"]
                    [["compression", x_col, metric]]
                    .dropna()
                )

                # Align the two curves by compression ratio
                tome_paired = (
                    tome_025.merge(
                        tome_05,
                        on="compression",
                        suffixes=("_025", "_05"),
                        validate="one_to_one",
                    )
                    .sort_values("compression")
                )

                if len(tome_paired) >= 2:
                    x_025 = tome_paired[f"{x_col}_025"].to_numpy()
                    y_025 = tome_paired[f"{metric}_025"].to_numpy()
                    x_05 = tome_paired[f"{x_col}_05"].to_numpy()
                    y_05 = tome_paired[f"{metric}_05"].to_numpy()

                    # Construct a polygon between the two curves
                    ax.fill(
                        [*x_025, *x_05[::-1]],
                        [*y_025, *y_05[::-1]],
                        color="#CC3311",
                        alpha=0.15,
                        edgecolor="none",
                        zorder=2,
                    )


            # ------------------------------------------------
            # FastV pruning layer sensitivity region
            # ------------------------------------------------
            if shade_fastv:

                fastv_2 = (
                    df[df["Model"] == "FastV-2"]
                    [["compression", x_col, metric]]
                    .dropna()
                )

                fastv_16 = (
                    df[df["Model"] == "FastV-16"]
                    [["compression", x_col, metric]]
                    .dropna()
                )

                fastv_paired = (
                    fastv_2.merge(
                        fastv_16,
                        on="compression",
                        suffixes=("_2", "_16"),
                        validate="one_to_one",
                    )
                    .sort_values("compression")
                )

                if len(fastv_paired) >= 2:

                    x_2 = fastv_paired[f"{x_col}_2"].to_numpy()
                    y_2 = fastv_paired[f"{metric}_2"].to_numpy()

                    x_16 = fastv_paired[f"{x_col}_16"].to_numpy()
                    y_16 = fastv_paired[f"{metric}_16"].to_numpy()

                    ax.fill(
                        [*x_2, *x_16[::-1]],
                        [*y_2, *y_16[::-1]],
                        color="#667788",
                        alpha=0.15,
                        edgecolor="none",
                        zorder=2,
                    )





            # ------------------------------------------------
            # Compression methods
            # ------------------------------------------------

            for method in plot_methods:

                method_df = (
                    df[df["Model"] == method]
                    .dropna(subset=[metric, x_col])
                    .sort_values("compression")
                )

                if method_df.empty:
                    continue

                style = method_styles[method]
                label = legend_names.get(method, method)

                line, = ax.plot(
                    method_df[x_col],
                    method_df[metric],
                    marker=style["marker"],
                    color=paper_colors.get(
                        method, style["color"]
                    ),
                    linestyle="--" if "(train)" in method else "-",
                    markersize=4,
                    markeredgewidth=0.4,
                    markeredgecolor="white",
                    linewidth=1.25,
                    label=label,
                    zorder=3,
                )

                legend_entries.setdefault(label, line)

            # ------------------------------------------------
            # Full multimodal baseline
            # ------------------------------------------------

            ax.scatter(
                baseline[x_col],
                100.0,
                marker="*",
                s=85,
                color="black",
                edgecolors="white",
                linewidths=0.4,
                zorder=10,
                clip_on=False,
            )

            # ------------------------------------------------
            # Text-only baseline
            # ------------------------------------------------

            if x_col != "compression":
                ax.scatter(
                    text_baseline[x_col],
                    text_baseline[metric],
                    marker="o",
                    s=25,
                    color="#666666",
                    edgecolors="white",
                    linewidths=0.4,
                    zorder=10,
                    clip_on=False,
                )

            # ------------------------------------------------
            # Panel formatting
            # ------------------------------------------------

            ax.set_title(title, pad=7)

            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

            ax.spines["left"].set_color("#444444")
            ax.spines["bottom"].set_color("#444444")

            ax.tick_params(
                axis="both",
                direction="out",
                colors="#333333",
            )

            ax.grid(
                axis="y",
                linestyle="-",
                linewidth=0.45,
                color="#E5E5E5",
                zorder=0,
            )

            ax.set_axisbelow(True)

            # ------------------------------------------------
            # X-axis configuration
            # ------------------------------------------------

            if x_col == "compression":

                ax.set_xticks([1, 2, 4, 8])
                ax.set_xticklabels(["1×", "2×", "4×", "8×"])

            elif x_col == "TFLOPs":

                if baseline_model == "NEO-2B-SFT":
                    ax.xaxis.set_major_locator(
                        MultipleLocator(4)
                    )
                    ax.set_xlim(
                        0, max(14.5, ax.get_xlim()[1])
                    )

                elif baseline_model == "NEO-9B-SFT":
                    ax.xaxis.set_major_locator(
                        MultipleLocator(10)
                    )
                    ax.set_xlim(
                        0, max(50, ax.get_xlim()[1])
                    )

            elif x_col in [
                "stress_total_latency_ms",
                "docvqa_latency_ms",
            ]:
                ax.xaxis.set_major_locator(
                    MaxNLocator(nbins=4)
                )
                ax.set_xlim(left=0)

        # ====================================================
        # Shared axes
        # ====================================================

        axes[0].set_ylim(
            0,
            max(110, axes[0].get_ylim()[1]),
        )

        axes[0].yaxis.set_major_locator(
            MultipleLocator(20)
        )

        axes[0].set_ylabel(
            "Relative Performance (%)",
            labelpad=5,
        )

        fig.supxlabel(
            xlabel,
            fontsize=9,
            y=0.045,
        )

        # ====================================================
        # Baseline legend entries
        # ====================================================

        legend_entries[baseline_model] = Line2D(
            [0], [0],
            color="#999999",
            linestyle="--",
            marker="*",
            markerfacecolor="black",
            markeredgecolor="black",
            markersize=7,
            linewidth=0.8,
        )

        legend_entries["Text-only"] = Line2D(
            [0], [0],
            color="#666666",
            linestyle=":",
            marker="o",
            markersize=4,
            linewidth=1.0,
        )



        if shade_tome:
            legend_entries["progressive merging sensitivity"] = Patch(
                facecolor="#CC3311",
                alpha=0.15,
                edgecolor="none",
            )

        if shade_fastv:
            legend_entries["Pruning layer sensitivity"] = Patch(
                facecolor="#667788",
                alpha=0.15,
                edgecolor="none",
            )

        # ====================================================
        # Shared legend
        # ====================================================

        fig.legend(
            handles=list(legend_entries.values()),
            labels=list(legend_entries.keys()),
            loc="upper center",
            bbox_to_anchor=(0.5, 0.99),
            ncol=3 if (shade_tome or shade_fastv) else 6,
            frameon=False,
            handlelength=2.0,
            handletextpad=0.5,
            columnspacing=1.1,
            labelspacing=0.5,
            borderaxespad=0,
        )

        # ====================================================
        # Final layout
        # ====================================================

        fig.subplots_adjust(
            left=0.085,
            right=0.985,
            bottom=0.19,
            top=0.80 if (shade_tome or shade_fastv) else 0.73,
            wspace=0.12,
        )

        # ====================================================
        # Vector PDF export
        # ====================================================

        fig.savefig(
            f"{filename}.pdf",
            format="pdf",
            facecolor="white",
        )

        plt.show()
        plt.close(fig)

# ============================================================
# Performance vs. TFLOPs
# ============================================================

plot_performance(
    x_col="TFLOPs",
    xlabel="Computational Cost (TFLOPs)",
    filename=f"training_free_tflops_{baseline_model}",
)


# ============================================================
# Performance vs. Latency
# ============================================================

plot_performance(
    x_col="stress_total_latency_ms",
    xlabel="Prefill Latency (ms)",
    filename=f"training_free_latency_{baseline_model}",
)

# ============================================================
# ToMe hyperparameter sensitivity analysis
# ============================================================

tome_methods = [
    "ToMe-0.25",
    "ToMe-0.5",
    "PruneSID",
]

# # Performance vs. TFLOPs
# plot_performance(
#     x_col="TFLOPs",
#     xlabel="Computational Cost (TFLOPs)",
#     filename=f"tome_sensitivity_tflops_{baseline_model}",
#     selected_methods=tome_methods,
#     shade_tome=True,
# )

# Performance vs. Latency
plot_performance(
    x_col="stress_total_latency_ms",
    xlabel="Prefill Latency (ms)",
    filename=f"tome_sensitivity_latency_{baseline_model}",
    selected_methods=tome_methods,
    shade_tome=True,
)


# ============================================================
# FastV pruning layer sensitivity analysis
# ============================================================

fastv_methods = [
    "FastV-2",
    "FastV-16",
    "PruneSID",
]

# # Performance vs. TFLOPs
# plot_performance(
#     x_col="TFLOPs",
#     xlabel="Computational Cost (TFLOPs)",
#     filename=f"fastv_sensitivity_tflops_{baseline_model}",
#     selected_methods=fastv_methods,
#     shade_fastv=True,
# )

# Performance vs. Latency
plot_performance(
    x_col="stress_total_latency_ms",
    xlabel="Prefill Latency (ms)",
    filename=f"fastv_sensitivity_latency_{baseline_model}",
    selected_methods=fastv_methods,
    shade_fastv=True,
)


