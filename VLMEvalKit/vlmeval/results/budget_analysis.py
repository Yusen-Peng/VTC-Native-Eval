import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

"""
module load miniconda3/24.1.2-py310
conda activate neo
cd VLMEvalKit/vlmeval/results
python budget_analysis.py
"""


# ============================================================
# Configuration
# ============================================================

models = {
    "2B": {
        "csv_path": "results_2B.csv",
        "baseline": "NEO-2B-SFT",
        "color": "#4477AA",
        "marker": "o",
    },
    "9B": {
        "csv_path": "results_9B.csv",
        "baseline": "NEO-9B-SFT",
        "color": "#EE7733",
        "marker": "s",
    },
}

latency_col = "stress_total_latency_ms"

compression_ratios = [1, 2, 4, 8]

# Marginal latency reduction interval
ratio_start = 4
ratio_end = 8

show_individual_curves = True
show_iqr = False

methods = [
    "fixed pooling",
    # "spatial pooling",
    "random pruning",
    "ToMe-0.25",
    # "ToMe-0.5",
    "PruneSID",
    "CDPruner",
    # "Perceiver",
    "VLVLM",
    # "LLM-fixed pooling",
    "FastV-2",
    # "FastV-16",
    # "PyramidDrop-16",
    # "LLM-VLVLM",
]

method_labels = {
    "fixed pooling": "Fixed pooling",
    "spatial pooling": "Spatial pooling",
    "random pruning": "Random pruning",
    "LLM-fixed pooling": "LLM-Fixed",
}


# ============================================================
# Publication styling
# ============================================================

plt.rcParams.update({
    "font.family": "serif",
    "mathtext.fontset": "stix",
    "font.size": 10,
    "axes.labelsize": 11,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.linewidth": 0.8,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 10,
    "legend.frameon": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.dpi": 300,
})


# ============================================================
# Load results
# ============================================================

latency_tables = {}
baseline_latencies = {}

for scale, config in models.items():

    df = pd.read_csv(config["csv_path"])

    df["Model"] = df["Model"].str.strip()

    df["compression"] = pd.to_numeric(
        df["compression"],
        errors="coerce",
    )

    df[latency_col] = pd.to_numeric(
        df[latency_col],
        errors="coerce",
    )

    # Ignore missing or invalid latency measurements
    df = df[
        np.isfinite(df[latency_col])
        & (df[latency_col] > 0)
    ].copy()

    baseline_rows = df[
        (df["Model"] == config["baseline"])
        & (df["compression"] == 1)
    ]

    if len(baseline_rows) != 1:
        raise ValueError(
            f"Expected exactly one baseline for {scale}, "
            f"found {len(baseline_rows)}."
        )

    baseline_latency = baseline_rows[latency_col].iloc[0]

    baseline_latencies[scale] = baseline_latency

    method_df = df[
        df["Model"].isin(methods)
        & df["compression"].isin(compression_ratios[1:])
    ]

    latency_tables[scale] = method_df.pivot(
        index="Model",
        columns="compression",
        values=latency_col,
    ).reindex(columns=compression_ratios[1:])

    print(f"{scale} baseline latency: {baseline_latency:.2f} ms")


# ============================================================
# Identify matched methods
# ============================================================

# Panel (a): complete measurements at 2x, 4x, and 8x
# for BOTH model scales.
#
# This ensures that the aggregated curves do not change
# their method composition across compression ratios.

scaling_methods = [
    method for method in methods
    if all(
        method in latency_tables[scale].index
        and latency_tables[scale].loc[
            method, compression_ratios[1:]
        ].notna().all()
        for scale in models
    )
]

# Panel (b): complete measurements at the selected
# compression interval for BOTH model scales.
#
# This also allows methods without 2x results, such as
# spatial pooling, to participate in the paired comparison.

paired_methods = [
    method for method in methods
    if all(
        method in latency_tables[scale].index
        and latency_tables[scale].loc[
            method, [ratio_start, ratio_end]
        ].notna().all()
        for scale in models
    )
]

if not scaling_methods:
    raise ValueError("No matched methods for latency scaling.")

if not paired_methods:
    raise ValueError("No matched methods for paired comparison.")

print(f"\nScaling methods ({len(scaling_methods)}):")
print(scaling_methods)

print(f"\nPaired methods ({len(paired_methods)}):")
print(paired_methods)


# ============================================================
# Compute normalized latency
# ============================================================

normalized_latencies = {}

for scale in models:

    values = latency_tables[scale].loc[
        scaling_methods,
        compression_ratios[1:],
    ].to_numpy(dtype=float)

    values = values / baseline_latencies[scale] * 100

    # Uncompressed baseline = 100%
    values = np.column_stack([
        np.full(len(scaling_methods), 100.0),
        values,
    ])

    normalized_latencies[scale] = values


# ============================================================
# Compute method-wise marginal latency reduction
# ============================================================

paired_results = pd.DataFrame(index=paired_methods)

for scale in models:

    t_start = latency_tables[scale].loc[
        paired_methods, ratio_start
    ]

    t_end = latency_tables[scale].loc[
        paired_methods, ratio_end
    ]

    paired_results[scale] = (
        (t_start - t_end) / t_start * 100
    )

# Positive gap indicates larger marginal gains for NEO-9B
paired_results["Gap"] = (
    paired_results["9B"] - paired_results["2B"]
)

# Sort by model-scale gap
paired_results = paired_results.sort_values(
    "Gap",
    ascending=False,
)


# ============================================================
# Create figure
# ============================================================

fig, (ax1, ax2) = plt.subplots(
    1,
    2,
    figsize=(11.5, 4.6),
    gridspec_kw={"width_ratios": [1, 1.2]},
)

x = np.arange(len(compression_ratios))


# ============================================================
# Panel (a): Normalized latency vs. compression ratio
# ============================================================

for scale, config in models.items():

    values = normalized_latencies[scale]

    color = config["color"]
    marker = config["marker"]

    median = np.median(values, axis=0)

    q25, q75 = np.percentile(
        values,
        [25, 75],
        axis=0,
    )

    # Individual compression methods
    if show_individual_curves:

        for curve in values:

            ax1.plot(
                x,
                curve,
                color=color,
                linewidth=0.8,
                alpha=0.13,
                zorder=1,
            )

    # Interquartile range across methods
    if show_iqr:

        ax1.fill_between(
            x,
            q25,
            q75,
            color=color,
            alpha=0.16,
            linewidth=0,
            zorder=2,
        )

    # Median trend
    ax1.plot(
        x,
        median,
        color=color,
        marker=marker,
        markersize=7,
        linewidth=2.5,
        zorder=3,
    )

ax1.axhline(
    100,
    color="gray",
    linestyle="--",
    linewidth=1,
    alpha=0.6,
)

ax1.set_xticks(x)

ax1.set_xticklabels([
    f"{r}×" for r in compression_ratios
])

ax1.set_xlabel("Compression Ratio")
ax1.set_ylabel("Relative Prefill Latency (%)")

ax1.set_title(
    "(a) Latency Scaling",
    pad=12,
)

ax1.set_ylim(
    0,
    max(
        105,
        max(v.max() for v in normalized_latencies.values())
        * 1.05,
    ),
)

ax1.yaxis.set_major_formatter(
    PercentFormatter(xmax=100, decimals=0)
)

ax1.grid(
    axis="y",
    alpha=0.18,
)

ax1.text(
    0.97,
    0.96,
    f"n = {len(scaling_methods)} methods",
    transform=ax1.transAxes,
    ha="right",
    va="top",
    fontsize=9,
    color="dimgray",
)


# ============================================================
# Panel (b): Method-wise paired comparison
# ============================================================

y = np.arange(len(paired_results))

for i, (method, row) in enumerate(
    paired_results.iterrows()
):

    # Connect corresponding 2B and 9B measurements
    ax2.plot(
        [row["2B"], row["9B"]],
        [i, i],
        color="gray",
        linewidth=1.8,
        alpha=0.45,
        zorder=1,
    )

for scale, config in models.items():

    ax2.scatter(
        paired_results[scale],
        y,
        color=config["color"],
        marker=config["marker"],
        s=48,
        edgecolors="white",
        linewidths=0.5,
        zorder=3,
    )

ax2.axvline(
    0,
    color="gray",
    linestyle="--",
    linewidth=1.1,
    alpha=0.8,
)

ax2.set_yticks(y)

ax2.set_yticklabels([
    method_labels.get(method, method)
    for method in paired_results.index
])

ax2.invert_yaxis()

ax2.set_xlabel(
    f"Marginal Latency Reduction "
    f"({ratio_start}× → {ratio_end}×)"
)

ax2.set_title(
    "(b) Method-wise Marginal Gains",
    pad=12,
)

ax2.xaxis.set_major_formatter(
    PercentFormatter(xmax=100, decimals=0)
)

ax2.grid(
    axis="x",
    alpha=0.18,
)

ax2.margins(x=0.12, y=0.06)


# ============================================================
# Shared styling
# ============================================================

for ax in [ax1, ax2]:

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.set_axisbelow(True)

legend_handles = [
    Line2D(
        [0],
        [0],
        color=config["color"],
        marker=config["marker"],
        linewidth=2.5,
        markersize=7,
        label=f"NEO-{scale}-SFT",
    )
    for scale, config in models.items()
]

fig.legend(
    handles=legend_handles,
    loc="upper center",
    bbox_to_anchor=(0.5, 1.0),
    ncol=2,
    columnspacing=2.5,
)

fig.tight_layout(
    rect=[0, 0, 1, 0.92],
    w_pad=3.0,
)


# ============================================================
# Save figure
# ============================================================

filename = (
    f"budget_analysis_2B_vs_9B_"
    f"{ratio_start}x_to_{ratio_end}x"
)

fig.savefig(
    f"{filename}.pdf",
    bbox_inches="tight",
    pad_inches=0.02,
)


plt.close(fig)


# ============================================================
# Quantitative summary
# ============================================================

print("\n" + "=" * 65)
print("Normalized latency (%) — Median across matched methods")
print("=" * 65)

summary = pd.DataFrame(
    {
        scale: np.median(values, axis=0)
        for scale, values in normalized_latencies.items()
    },
    index=[f"{r}x" for r in compression_ratios],
)

print(summary.round(2).to_string())


print("\n" + "=" * 65)
print(f"Marginal latency reduction: {ratio_start}x -> {ratio_end}x")
print("=" * 65)

print(paired_results.round(2).to_string())

for scale in models:

    gains = paired_results[scale]

    print(f"\nNEO-{scale}:")
    print(f"  Mean marginal gain:   {gains.mean():.2f}%")
    print(f"  Median marginal gain: {gains.median():.2f}%")
    print(f"  IQR: [{gains.quantile(0.25):.2f}%, "
          f"{gains.quantile(0.75):.2f}%]")

    print(
        f"  Methods with latency regression: "
        f"{(gains < 0).sum()}/{len(gains)}"
    )

gap = paired_results["Gap"]

print(f"\nMedian paired gap: {gap.median():.2f} pp")

print(
    f"Methods favoring NEO-9B: "
    f"{(gap > 0).sum()}/{len(gap)}"
)

# paired_results.to_csv(
#     f"{filename}.csv",
#     float_format="%.4f",
# )