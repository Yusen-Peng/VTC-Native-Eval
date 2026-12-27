
from pathlib import Path
from functools import reduce

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# Configuration
# ============================================================

ROOT = Path(__file__).resolve().parent

COMPRESSION = 4.0

BACKBONES = {
    "NEO-2B": {
        "csv": ROOT / "results_2B.csv",
        "baseline": "NEO-2B-SFT",
        "color": "#4878B5",
    },
    # "NEO-9B": {
    #     "csv": ROOT / "results_9B.csv",
    #     "baseline": "NEO-9B-SFT",
    #     "color": "#55A868",
    # },
    "Qwen3-VL-4B": {
        "csv": ROOT / "results_Qwen3VL_4B.csv",
        "baseline": "Qwen3VL-4B+SFT",
        "color": "#DD8452",
    },
}

BENCHMARKS = [
    "TextVQA",
    "OCRBench",
    "MMBench",
    "MME",
]

BENCHMARK_GROUPS = {
    "OCR": ["TextVQA", "OCRBench"],
    "Coarse": ["MMBench", "MME"],
}

METHODS = [
    "PruneSID",
    "CDPruner",
    "ToMe-0.25",
    "ToMe-0.5",
    "fixed pooling(train)",
    "VLVLM",
]

METHOD_LABELS = {
    "PruneSID": "PruneSID",
    "CDPruner": "CDPruner",
    "ToMe-0.25": "ToMe-0.25",
    "ToMe-0.5": "ToMe-0.5",
    "fixed pooling(train)": "Fixed Pooling (Train)",
    "VLVLM": "VLVLM",
}


# ============================================================
# Plotting style
# ============================================================

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 12,
    "axes.labelsize": 13,
    "axes.titlesize": 14,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "legend.fontsize": 12,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.dpi": 300,
})


# ============================================================
# Load and normalize each backbone independently
# ============================================================

def load_backbone(backbone, config):

    df = pd.read_csv(config["csv"])

    df.columns = df.columns.str.strip()
    df["Model"] = df["Model"].str.strip()
    df["compression"] = pd.to_numeric(df["compression"])

    for benchmark in BENCHMARKS:
        df[benchmark] = pd.to_numeric(
            df[benchmark],
            errors="raise",
        )

    # --------------------------------------------------------
    # Extract corresponding uncompressed baseline
    # --------------------------------------------------------

    baseline_rows = df[
        (df["Model"] == config["baseline"])
        & np.isclose(df["compression"], 1.0)
    ]

    if len(baseline_rows) != 1:
        raise ValueError(
            f"{backbone}: expected exactly one baseline "
            f"row for {config['baseline']}, "
            f"found {len(baseline_rows)}"
        )

    baseline = (
        baseline_rows.iloc[0][BENCHMARKS]
        .astype(float)
    )

    if baseline.isna().any() or (baseline <= 0).any():
        raise ValueError(
            f"Invalid baseline scores for {backbone}"
        )

    print(f"\n{backbone} baseline: {config['baseline']}")
    print(baseline.to_string())

    # --------------------------------------------------------
    # Select shared encoder-stage methods at 4x
    # --------------------------------------------------------

    results = df.loc[
        np.isclose(df["compression"], COMPRESSION)
        & df["Model"].isin(METHODS),
        ["Model", "compression"] + BENCHMARKS,
    ].copy()

    missing_methods = set(METHODS) - set(results["Model"])

    if missing_methods:
        raise ValueError(
            f"{backbone}: missing methods at "
            f"{COMPRESSION:g}x: {sorted(missing_methods)}"
        )

    if results["Model"].duplicated().any():
        raise ValueError(
            f"{backbone}: duplicate compression methods"
        )

    if results[BENCHMARKS].isna().any().any():
        raise ValueError(
            f"{backbone}: missing benchmark scores"
        )

    # --------------------------------------------------------
    # Independently normalize each benchmark
    # --------------------------------------------------------

    for benchmark in BENCHMARKS:

        results[f"{benchmark}_retention"] = (
            results[benchmark]
            / baseline[benchmark]
            * 100
        )

    # --------------------------------------------------------
    # Aggregate benchmark categories
    # --------------------------------------------------------

    for group, benchmarks in BENCHMARK_GROUPS.items():

        retention_columns = [
            f"{benchmark}_retention"
            for benchmark in benchmarks
        ]

        results[f"{group}_retention"] = (
            results[retention_columns].mean(axis=1)
        )

    # --------------------------------------------------------
    # Append backbone suffix before joining
    # --------------------------------------------------------

    results = results.rename(
        columns={
            col: f"{col}_{backbone}"
            for col in results.columns
            if col not in ["Model", "compression"]
        }
    )

    return results


# ============================================================
# Load and join all three backbones
# ============================================================

backbone_results = [
    load_backbone(backbone, config)
    for backbone, config in BACKBONES.items()
]

merged = reduce(
    lambda left, right: left.merge(
        right,
        on=["Model", "compression"],
        how="inner",
        validate="one_to_one",
    ),
    backbone_results,
)

merged = (
    merged
    .set_index("Model")
    .loc[METHODS]
    .reset_index()
)


# ============================================================
# Export joined results
# ============================================================

output_csv = ROOT / "cross_backbone_results_4x.csv"

# merged.to_csv(
#     output_csv,
#     index=False,
#     float_format="%.4f",
# )

# print(f"\nSaved: {output_csv}")


# ============================================================
# Print side-by-side comparison
# ============================================================

for group in BENCHMARK_GROUPS:

    columns = [
        f"{group}_retention_{backbone}"
        for backbone in BACKBONES
    ]

    summary = merged[
        ["Model"] + columns
    ].copy()

    summary.columns = [
        "Method",
        *BACKBONES.keys(),
    ]

    print(f"\n{group} Performance Retention (%)")
    print("=" * 75)

    print(
        summary.round(2).to_string(index=False)
    )


# ============================================================
# Reusable plotting function
# ============================================================

def plot_comparison(panels, filename, ncols=2):

    nrows = int(np.ceil(len(panels) / ncols))

    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(6.4 * ncols, 5.0 * nrows),
        sharex=True,
        sharey=True,
        squeeze=False,
    )

    axes = axes.ravel()

    y = np.arange(len(METHODS))

    n_backbones = len(BACKBONES)

    bar_height = 0.23

    labels = [
        METHOD_LABELS[method]
        for method in METHODS
    ]

    # --------------------------------------------------------
    # Consistent axis limits across all panels
    # --------------------------------------------------------

    max_value = max(
        100,
        *[
            merged[f"{metric}_retention_{backbone}"].max()
            for metric, _ in panels
            for backbone in BACKBONES
        ],
    )

    xmax = max(
        110,
        np.ceil((max_value + 8) / 10) * 10,
    )

    # --------------------------------------------------------
    # Plot grouped horizontal bars
    # --------------------------------------------------------

    for ax, (metric, title) in zip(axes, panels):

        for i, (backbone, config) in enumerate(
            BACKBONES.items()
        ):

            offset = (
                i - (n_backbones - 1) / 2
            ) * bar_height

            values = merged[
                f"{metric}_retention_{backbone}"
            ]

            bars = ax.barh(
                y + offset,
                values,
                height=bar_height * 0.90,
                color=config["color"],
                label=backbone,
                zorder=3,
            )

            ax.bar_label(
                bars,
                fmt="%.1f",
                padding=3,
                fontsize=9,
            )

        # Uncompressed baseline reference
        ax.axvline(
            100,
            color="black",
            linestyle="--",
            linewidth=1.2,
            alpha=0.65,
            zorder=2,
        )

        ax.set_title(title, pad=12)

        ax.set_yticks(y)
        ax.set_yticklabels(labels)

        ax.set_xlim(0, xmax)
        ax.set_xticks(np.arange(0, xmax + 1, 25))

        ax.set_xlabel("Performance Retention (%)")

        ax.grid(
            axis="x",
            linestyle=":",
            linewidth=0.8,
            alpha=0.5,
            zorder=0,
        )

        ax.tick_params(
            axis="y",
            length=0,
        )

    # --------------------------------------------------------
    # Shared axes
    # --------------------------------------------------------

    axes[0].invert_yaxis()

    for ax in axes[len(panels):]:
        ax.set_visible(False)

    # --------------------------------------------------------
    # Shared legend
    # --------------------------------------------------------

    handles, legend_labels = (
        axes[0].get_legend_handles_labels()
    )

    fig.legend(
        handles,
        legend_labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.99),
        ncol=n_backbones,
        frameon=False,
    )

    fig.tight_layout(
        rect=[0, 0, 1, 0.94],
        w_pad=2.5,
        h_pad=2.0,
    )

    output_path = ROOT / filename

    fig.savefig(
        output_path,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(f"Saved: {output_path}")


# ============================================================
# Figure 1: Individual benchmark comparison
# ============================================================

plot_comparison(
    panels=[
        ("TextVQA", "TextVQA"),
        ("OCRBench", "OCRBench"),
        ("MMBench", "MMBench"),
        ("MME", "MME"),
    ],
    filename="cross_backbone_benchmarks_4x.pdf",
    ncols=len(BENCHMARKS),
)


# ============================================================
# Figure 2: Aggregated benchmark comparison
# ============================================================

# plot_comparison(
#     panels=[
#         ("Coarse", "Coarse-grained Benchmarks"),
#         ("OCR", "OCR Benchmarks"),
#     ],
#     filename="cross_backbone_retention_4x.pdf",
#     ncols=2,
# )
