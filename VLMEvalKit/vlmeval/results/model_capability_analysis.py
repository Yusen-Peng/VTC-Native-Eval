import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter, MultipleLocator


"""
module load miniconda3/24.1.2-py310
conda activate neo
cd VLMEvalKit/vlmeval/results
python model_capability_analysis.py
"""

# ============================================================
# Configuration
# ============================================================
CSV_PATH = "results_OV_2B.csv"
COST_CSV = "results_2B.csv"

BASELINE_MODEL = "NEO-2B-SFT"
TARGET_MODEL = "NEO-OV-2B-SFT"

compression_ratios = [2, 4, 8]
include_mmsafetybench = False
share_y = False
annotate_tome = True

# ============================================================
# Benchmark categories
# ============================================================

COARSE = [
    "MMBench",
    "MME",
    "MMMU",
    "RealWorldQA",
]

OCR = [
    "TextVQA",
    "DocVQA",
    "OCRBench",
    "ChartQA",
]

SAFETY = [
    "VLMsAreBiased",
    "SIUO-MCQ",
    "M3oralBench",
    "MSSBench",
]

if include_mmsafetybench:
    SAFETY.append("MMSafetyBench")

CATEGORIES = {
    "Coarse": COARSE,
    "OCR": OCR,
    "Safety": SAFETY,
}

PANEL_TITLES = {
    "Coarse": "(a) Coarse-grained",
    "OCR": "(b) OCR",
    "Safety": "(c) Safety & Bias",
}


# ============================================================
# Compression methods
# ============================================================

METHODS = {
    "ToMe-0.25": {
        "color": "#C44E52",
        "linestyle": "-",
    },
    "PruneSID": {
        "color": "#8172B3",
        "linestyle": "-",
    },
    "CDPruner": {
        "color": "#2A9D8F",
        "linestyle": "-",
    },
    "FastV-2": {
        "color": "#4C72B0",
        "linestyle": "-",
    },
}

RATIO_MARKERS = {
    2: "o",
    4: "s",
    8: "^",
}

BASELINE_COLOR = "#202020"
TARGET_COLOR = "#6B7280"
PARETO_COLOR = "#DCEFE2"


# ============================================================
# Matplotlib style
# ============================================================

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": [
        "Times New Roman",
        "Times",
        "DejaVu Serif",
    ],
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.linewidth": 0.8,

    "xtick.labelsize": 10,
    "ytick.labelsize": 10,

    "legend.fontsize": 10,
    "legend.frameon": False,

    "pdf.fonttype": 42,
    "ps.fonttype": 42,

    "figure.dpi": 150,
    "savefig.dpi": 300,
})


# ============================================================
# Load results
# ============================================================

df = pd.read_csv(CSV_PATH)

df.columns = df.columns.str.strip()
df["Model"] = df["Model"].str.strip()

df["compression"] = pd.to_numeric(
    df["compression"],
    errors="coerce",
)

df = df[
    df["Model"].isin(
        [BASELINE_MODEL, TARGET_MODEL] + list(METHODS)
    )
].copy()

df = df[
    df["compression"].isin([1] + compression_ratios)
].copy()

if df.duplicated(["Model", "compression"]).any():
    raise ValueError("Duplicate model/compression rows found.")

benchmarks = COARSE + OCR + SAFETY

for benchmark in benchmarks:
    if benchmark not in df.columns:
        raise ValueError(f"Missing benchmark: {benchmark}")

    df[benchmark] = pd.to_numeric(
        df[benchmark],
        errors="coerce",
    )


# ============================================================
# Reuse NEO-2B efficiency measurements for NEO-OV-2B
# ============================================================

cost_columns = [
    "TFLOPs",
    "stress_total_latency_ms",
]

costs = pd.read_csv(COST_CSV)

costs.columns = costs.columns.str.strip()
costs["Model"] = costs["Model"].str.strip()

costs["compression"] = pd.to_numeric(
    costs["compression"],
    errors="coerce",
)

for col in cost_columns:
    costs[col] = pd.to_numeric(
        costs[col],
        errors="coerce",
    )

# Only retain relevant training-free configurations.
costs = costs[
    costs["Model"].isin(
        [BASELINE_MODEL] + list(METHODS)
    )
].copy()

costs = costs[
    ["Model", "compression"] + cost_columns
].rename(columns={"Model": "_cost_model"})


# ============================================================
# Map NEO-OV configurations to corresponding NEO costs
# ============================================================

# Both uncompressed baselines use the NEO-2B-SFT cost.
# Compressed configurations use matching method + ratio.

df["_cost_model"] = df["Model"].replace({
    TARGET_MODEL: BASELINE_MODEL,
})

# Remove existing efficiency columns to avoid merge conflicts.
df = df.drop(columns=cost_columns, errors="ignore")

df = df.merge(
    costs,
    on=["_cost_model", "compression"],
    how="left",
    validate="many_to_one",
)

df.drop(columns=["_cost_model"], inplace=True)


# ============================================================
# Validate merged efficiency measurements
# ============================================================

invalid_costs = (
    ~np.isfinite(df[cost_columns])
    | (df[cost_columns] <= 0)
).any(axis=1)

if invalid_costs.any():
    raise ValueError(
        "Missing or invalid efficiency measurements:\n"
        + df.loc[
            invalid_costs,
            ["Model", "compression"] + cost_columns
        ].to_string(index=False)
    )

print("\n" + "=" * 75)
print("EFFICIENCY COSTS REUSED FROM NEO-2B")
print("=" * 75)

print(
    df[
        ["Model", "compression"] + cost_columns
    ].to_string(index=False)
)

# ============================================================
# Identify baselines
# ============================================================

baseline_mask = (
    (df["Model"] == BASELINE_MODEL)
    & (df["compression"] == 1)
)

target_mask = (
    (df["Model"] == TARGET_MODEL)
    & (df["compression"] == 1)
)

if baseline_mask.sum() != 1:
    raise ValueError("Expected exactly one NEO baseline.")

if target_mask.sum() != 1:
    raise ValueError("Expected exactly one NEO-OV baseline.")

baseline = df.loc[baseline_mask].iloc[0]


# ============================================================
# Cross-generation performance normalization
#
# EVERYTHING is normalized against original NEO-2B-SFT.
# ============================================================

for category, cols in CATEGORIES.items():

    denominator = baseline[cols].astype(float)

    if (
        not np.isfinite(denominator).all()
        or (denominator <= 0).any()
    ):
        raise ValueError(
            f"Invalid baseline values in {category}"
        )

    relative_scores = df[cols].div(
        denominator,
        axis="columns",
    )

    # Do not silently average different benchmark subsets.
    df[category] = (
        relative_scores.mean(axis=1, skipna=False) * 100
    )


# ============================================================
# Normalize inference costs against original NEO
# ============================================================

for col in cost_columns:

    baseline_cost = float(baseline[col])

    if np.isfinite(baseline_cost) and baseline_cost > 0:

        df[f"relative_{col}"] = (
            df[col] / baseline_cost * 100
        )

    else:

        df[f"relative_{col}"] = np.nan


# Nominal visual-token retention.
# This is NOT equivalent to FLOPs or latency, particularly
# for LLM-stage compression such as FastV.

df["relative_tokens"] = 100 / df["compression"]


# ============================================================
# Main plotting function
# ============================================================

def plot_model_capability(x_col, xlabel, filename):

    plot_df = df[
        np.isfinite(df[x_col]) & (df[x_col] > 0)
    ].copy()

    compressed = plot_df[
        plot_df["Model"].isin(METHODS)
        & (plot_df["compression"] > 1)
    ]

    if compressed.empty:

        print(f"[SKIP] No measurements for {x_col}")
        return

    print(
        f"[PLOT] {x_col}: "
        f"{len(compressed)} compressed configurations"
    )

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(14.0, 4.6),
        sharex=True,
        sharey=share_y,
    )

    xmax = max(
        110,
        np.ceil(plot_df[x_col].max() / 10) * 10 + 5,
    )

    # Shared limits if requested.
    global_min = plot_df[list(CATEGORIES)].min().min()
    global_max = plot_df[list(CATEGORIES)].max().max()

    for ax, category in zip(axes, CATEGORIES):

        panel_df = plot_df.dropna(subset=[category])

        # ----------------------------------------------------
        # Axis limits
        # ----------------------------------------------------

        if share_y:
            ymin, ymax = global_min, global_max
        else:
            ymin = panel_df[category].min()
            ymax = panel_df[category].max()

        ymin = max(
            0,
            np.floor((min(ymin, 100) - 3) / 10) * 10,
        )

        ymax = max(
            110,
            np.ceil((max(ymax, 100) + 4) / 10) * 10,
        )

        ax.set_xlim(0, xmax)
        ax.set_ylim(ymin, ymax)

        # ----------------------------------------------------
        # Pareto improvement region
        #
        # Relative performance >= 100%
        # Relative inference cost < 100%
        # ----------------------------------------------------

        ax.fill_between(
            [0, 100],
            100,
            ymax,
            color=PARETO_COLOR,
            alpha=0.75,
            zorder=0,
            linewidth=0,
        )

        ax.axhline(
            100,
            color="#777777",
            linestyle="--",
            linewidth=1.2,
            zorder=1,
        )

        ax.axvline(
            100,
            color="#777777",
            linestyle="--",
            linewidth=1.2,
            zorder=1,
        )

        ax.text(
            4,
            ymax - 0.045 * (ymax - ymin),
            "Pareto improvement region",
            color="#34734A",
            fontsize=10,
            fontweight="bold",
            va="top",
        )

        # ----------------------------------------------------
        # NEO-OV uncompressed baseline
        # ----------------------------------------------------

        target_row = panel_df[
            (panel_df["Model"] == TARGET_MODEL)
            & (panel_df["compression"] == 1)
        ]

        # ----------------------------------------------------
        # Compression trajectories
        # ----------------------------------------------------

        for method, style in METHODS.items():

            method_df = panel_df[
                panel_df["Model"] == method
            ].sort_values("compression")

            if method_df.empty:
                continue

            # Each compression trajectory starts from the
            # common uncompressed NEO-OV baseline, if measured.

            trajectory = pd.concat(
                [target_row, method_df],
                ignore_index=True,
            ).sort_values("compression")

            ax.plot(
                trajectory[x_col],
                trajectory[category],
                color=style["color"],
                linestyle=style["linestyle"],
                linewidth=1.8,
                alpha=0.9,
                zorder=3,
            )

            for _, row in method_df.iterrows():

                ratio = int(row["compression"])
                x = row[x_col]
                y = row[category]

                ax.scatter(
                    x,
                    y,
                    marker=RATIO_MARKERS[ratio],
                    s=65,
                    color=style["color"],
                    edgecolor="white",
                    linewidth=0.7,
                    zorder=4,
                )

                # Label ToMe compression ratios without
                # overcrowding the other trajectories.

                if annotate_tome and method == "ToMe-0.25":

                    ax.annotate(
                        f"{ratio}×",
                        (x, y),
                        xytext=(-5, 9),
                        textcoords="offset points",
                        color=style["color"],
                        fontsize=10,
                        ha="right",
                    )

        # ----------------------------------------------------
        # Original NEO baseline
        # ----------------------------------------------------

        ax.scatter(
            100,
            100,
            marker="*",
            s=240,
            color=BASELINE_COLOR,
            edgecolor="white",
            linewidth=0.6,
            zorder=7,
        )

        ax.annotate(
            "NEO 1×",
            (100, 100),
            xytext=(-9, -13),
            textcoords="offset points",
            ha="right",
            va="top",
            fontsize=10,
            color=BASELINE_COLOR,
        )

        # ----------------------------------------------------
        # NEO-OV baseline marker
        # ----------------------------------------------------

        if not target_row.empty:

            x = target_row[x_col].iloc[0]
            y = target_row[category].iloc[0]

            ax.scatter(
                x,
                y,
                marker="D",
                s=85,
                facecolor="white",
                edgecolor=TARGET_COLOR,
                linewidth=1.8,
                zorder=6,
            )

            ax.annotate(
                "NEO-OV 1×",
                (x, y),
                xytext=(-8, 9),
                textcoords="offset points",
                ha="right",
                fontsize=10,
                color=TARGET_COLOR,
            )

        # ----------------------------------------------------
        # Styling
        # ----------------------------------------------------

        ax.set_title(
            PANEL_TITLES[category],
            pad=9,
        )

        ax.xaxis.set_major_locator(MultipleLocator(25))
        ax.yaxis.set_major_locator(MultipleLocator(10))

        ax.xaxis.set_major_formatter(
            PercentFormatter(xmax=100, decimals=0)
        )

        ax.yaxis.set_major_formatter(
            PercentFormatter(xmax=100, decimals=0)
        )

        ax.grid(
            axis="y",
            color="#B0B0B0",
            linestyle=":",
            linewidth=0.7,
            alpha=0.5,
        )

        ax.set_axisbelow(True)

        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        if not share_y:
            ax.tick_params(labelleft=True)

    # ========================================================
    # Shared labels
    # ========================================================

    fig.supxlabel(
        xlabel,
        fontsize=12,
        y=0.035,
    )

    fig.supylabel(
        "Relative Performance (vs. NEO-2B-SFT)",
        fontsize=12,
        x=0.015,
    )

    # ========================================================
    # Shared legend
    # ========================================================

    method_handles = [
        Line2D(
            [0], [0],
            color=style["color"],
            linestyle=style["linestyle"],
            linewidth=2,
            label=method,
        )
        for method, style in METHODS.items()
    ]

    ratio_handles = [
        Line2D(
            [0], [0],
            marker=marker,
            linestyle="none",
            color="#555555",
            markersize=6,
            label=f"{ratio}×",
        )
        for ratio, marker in RATIO_MARKERS.items()
    ]

    baseline_handles = [
        Line2D(
            [0], [0],
            marker="*",
            linestyle="none",
            color=BASELINE_COLOR,
            markersize=12,
            label="NEO 1×",
        ),

        Line2D(
            [0], [0],
            marker="D",
            linestyle="none",
            markerfacecolor="white",
            markeredgecolor=TARGET_COLOR,
            markersize=7,
            label="NEO-OV 1×",
        ),
    ]

    handles = (
        method_handles
        + baseline_handles
        + ratio_handles
    )

    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.52, 0.99),
        ncol=9,
        columnspacing=1.2,
        handletextpad=0.5,
    )

    fig.subplots_adjust(
        left=0.085,
        right=0.985,
        bottom=0.15,
        top=0.82,
        wspace=0.23,
    )

    fig.savefig(
        f"{filename}.pdf",
        bbox_inches="tight",
        pad_inches=0.04,
    )
    plt.close(fig)

    print(f"[SAVED] {filename}.pdf")


# ============================================================
# Generate figures
# ============================================================

plot_model_capability(
    x_col="relative_TFLOPs",
    xlabel="Relative Computational Cost (vs. NEO-2B-SFT)",
    filename="model_capability_flops",
)

plot_model_capability(
    x_col="relative_stress_total_latency_ms",
    xlabel="Relative Stress-test Latency (vs. NEO-2B-SFT)",
    filename="model_capability_latency",
)

# plot_model_capability(
#     x_col="relative_tokens",
#     xlabel="Relative Visual Token Budget (Nominal)",
#     filename="model_capability_tokens",
# )


# ============================================================
# Print configurations dominating original NEO
# ============================================================

print("\n" + "=" * 75)
print("CROSS-GENERATION PERFORMANCE")
print("Reference: Uncompressed NEO-2B-SFT = 100%")
print("=" * 75)

print(
    df[
        ["Model", "compression"] + list(CATEGORIES)
    ].round(2).to_string(index=False)
)


for cost_col in [
    "relative_TFLOPs",
    "relative_stress_total_latency_ms",
    "relative_tokens",
]:

    print("\n" + "=" * 75)
    print(f"BASELINE-DOMINATING CONFIGURATIONS: {cost_col}")
    print("=" * 75)

    for category in CATEGORIES:

        dominant = df[
            df["Model"].isin(METHODS)
            & (df[category] >= 100)
            & (df[cost_col] < 100)
            & (df[cost_col] > 0)
        ].copy()

        dominant["Cost Reduction (%)"] = (
            100 - dominant[cost_col]
        )

        dominant = dominant.sort_values(
            cost_col,
            ascending=True,
        )

        print(f"\n[{category}]")

        if dominant.empty:
            print("No qualifying configurations.")
            continue

        print(
            dominant[
                [
                    "Model",
                    "compression",
                    category,
                    "Cost Reduction (%)",
                ]
            ].round(2).to_string(index=False)
        )



print("\nDone.")
