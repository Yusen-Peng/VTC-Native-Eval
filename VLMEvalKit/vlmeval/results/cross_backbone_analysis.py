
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
# Publication-ready plotting configuration
# ============================================================

SHOW_VALUES = False
HIGHLIGHT_METHOD = "VLVLM"

BACKBONE_COLORS = {
    "NEO-2B": "#4C78A8",
    "NEO-9B": "#59A14F",
    "Qwen3-VL-4B": "#E28B52",
}

COMPACT_METHOD_LABELS = {
    "PruneSID": "PruneSID",
    "CDPruner": "CDPruner",
    "ToMe-0.25": "ToMe-0.25",
    "ToMe-0.5": "ToMe-0.5",
    "fixed pooling(train)": "Fixed (Train)",
    "VLVLM": "VLVLM",
}

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": [
        "Times New Roman",
        "Nimbus Roman",
        "DejaVu Serif",
    ],
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 10,
    "axes.titleweight": "bold",
    "axes.linewidth": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.spines.left": False,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.5,
    "xtick.major.width": 0.6,
    "xtick.major.size": 2.5,
    "ytick.major.size": 0,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "savefig.dpi": 300,
})


# ============================================================
# Reusable publication-ready plotting function
# ============================================================

def plot_comparison(panels, filename, ncols=2):

    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.ticker import MultipleLocator
    import string

    nrows = int(np.ceil(len(panels) / ncols))
    n_backbones = len(BACKBONES)

    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(7.2, 1.85 * nrows + 0.4),
        sharex=True,
        sharey=True,
        squeeze=False,
    )

    axes = axes.ravel()

    y = np.arange(len(METHODS))

    # Total vertical space allocated to each method
    group_height = 0.76
    bar_height = group_height / n_backbones

    labels = [
        COMPACT_METHOD_LABELS.get(method, method)
        for method in METHODS
    ]

    # --------------------------------------------------------
    # Shared x-axis limits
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
        108,
        np.ceil((max_value + 5) / 5) * 5,
    )

    if SHOW_VALUES:
        xmax += 5

    # --------------------------------------------------------
    # Draw panels
    # --------------------------------------------------------

    for panel_idx, (ax, (metric, title)) in enumerate(
        zip(axes, panels)
    ):

        row_idx = panel_idx // ncols
        col_idx = panel_idx % ncols

        # ----------------------------------------------------
        # Grouped horizontal bars
        # ----------------------------------------------------

        for i, (backbone, config) in enumerate(
            BACKBONES.items()
        ):

            offset = (
                i - (n_backbones - 1) / 2
            ) * bar_height

            values = merged[
                f"{metric}_retention_{backbone}"
            ].to_numpy()

            color = BACKBONE_COLORS.get(
                backbone,
                config["color"],
            )

            bars = ax.barh(
                y + offset,
                values,
                height=bar_height * 0.88,
                color=color,
                edgecolor="none",
                linewidth=0,
                label=backbone,
                zorder=3,
            )

            if SHOW_VALUES:
                ax.bar_label(
                    bars,
                    fmt="%.1f",
                    padding=2,
                    fontsize=6.5,
                    color="#333333",
                )

        # ----------------------------------------------------
        # Uncompressed baseline reference
        # ----------------------------------------------------

        ax.axvline(
            100,
            color="#555555",
            linestyle=(0, (3, 2)),
            linewidth=0.9,
            alpha=0.9,
            zorder=4,
        )

        # ----------------------------------------------------
        # Panel title
        # ----------------------------------------------------

        panel_letter = string.ascii_lowercase[panel_idx]

        ax.set_title(
            f"({panel_letter}) {title}",
            loc="left",
            pad=5,
            fontsize=10,
            fontweight="bold",
        )

        # ----------------------------------------------------
        # Shared axis styling
        # ----------------------------------------------------

        ax.set_xlim(0, xmax)
        ax.set_ylim(len(METHODS) - 0.5, -0.5)

        ax.xaxis.set_major_locator(
            MultipleLocator(25)
        )

        ax.set_yticks(y)
        ax.set_yticklabels(labels)

        # Only display method names in the left column.
        ax.tick_params(
            axis="y",
            labelleft=(col_idx == 0),
            length=0,
            pad=4,
        )

        # Only display x-axis numbers on the bottom row.
        ax.tick_params(
            axis="x",
            labelbottom=(row_idx == nrows - 1),
            bottom=(row_idx == nrows - 1),
            color="#777777",
        )

        # ----------------------------------------------------
        # Highlight the proposed method
        # ----------------------------------------------------

        if col_idx == 0:

            for tick, method in zip(
                ax.get_yticklabels(),
                METHODS,
            ):

                if method == HIGHLIGHT_METHOD:
                    tick.set_fontweight("bold")
                    tick.set_color("#111111")
                else:
                    tick.set_color("#333333")

        # ----------------------------------------------------
        # Subtle vertical grid
        # ----------------------------------------------------

        ax.set_axisbelow(True)

        ax.grid(
            axis="x",
            color="#DDDDDD",
            linestyle="-",
            linewidth=0.5,
            alpha=0.7,
            zorder=0,
        )

        ax.spines["bottom"].set_color("#999999")
        ax.spines["bottom"].set_linewidth(0.6)

    # --------------------------------------------------------
    # Hide unused panels
    # --------------------------------------------------------

    for ax in axes[len(panels):]:
        ax.set_visible(False)

    # --------------------------------------------------------
    # Shared legend
    # --------------------------------------------------------

    handles = [
        Patch(
            facecolor=BACKBONE_COLORS.get(
                backbone,
                config["color"],
            ),
            edgecolor="none",
            label=backbone,
        )
        for backbone, config in BACKBONES.items()
    ]

    handles.append(
        Line2D(
            [0],
            [0],
            color="#555555",
            linestyle=(0, (3, 2)),
            linewidth=0.9,
            label="Uncompressed",
        )
    )

    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.57, 0.995),
        ncol=len(handles),
        frameon=False,
        handlelength=1.5,
        handletextpad=0.5,
        columnspacing=1.3,
        borderaxespad=0,
        fontsize=8.5,
    )

    # --------------------------------------------------------
    # Single global x-axis label
    # --------------------------------------------------------

    fig.supxlabel(
        "Performance Retention (%)",
        x=0.57,
        y=0.018,
        fontsize=9.5,
    )

    # --------------------------------------------------------
    # Compact conference-paper layout
    # --------------------------------------------------------

    fig.subplots_adjust(
        left=0.18,
        right=0.985,
        bottom=0.12 if nrows > 1 else 0.22,
        top=0.88 if nrows > 1 else 0.79,
        wspace=0.12,
        hspace=0.25,
    )

    # --------------------------------------------------------
    # Export
    # --------------------------------------------------------

    output_path = ROOT / filename

    fig.savefig(
        output_path,
        bbox_inches="tight",
        pad_inches=0.025,
        transparent=False,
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
    ncols=2,
)


# ============================================================
# Figure 2: Aggregated benchmark comparison (optional)
# ============================================================

plot_comparison(
    panels=[
        ("Coarse", "Coarse-grained"),
        ("OCR", "OCR"),
    ],
    filename="cross_backbone_retention_4x.pdf",
    ncols=2,
)
