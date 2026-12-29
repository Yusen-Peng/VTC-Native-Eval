import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import friedmanchisquare, studentized_range
from pathlib import Path

"""
module load miniconda3/24.1.2-py310
conda activate neo
cd VLMEvalKit/vlmeval/results
python significance_analysis.py
"""

CSV_FILES = {"2B": "results_2B.csv", "9B": "results_9B.csv"}
COMPRESSION_RATIOS = [2, 4, 8]
ALPHA = 0.05
INCLUDE_MMSAFETYBENCH = False

# Treat all-zero safety results as missing evaluations
ZERO_SAFETY_AS_MISSING = True

# Statistical blocking strategy:
# 
# "ratio_benchmark":
#     N = #ratios * #benchmarks = 36
# "benchmark":
#     Aggregate ranks across ratios within each benchmark,
#     then re-rank. N = #benchmarks = 12.
BLOCK_MODE = "ratio_benchmark"


SELECTED_METHODS = None
# Example:
# SELECTED_METHODS = [
#     "ToMe-0.25",
#     "ToMe-0.5",
#     "PruneSID",
#     "CDPruner",
#     "FastV-2",
#     "FastV-16",
#     "PyramidDrop-16",
# ]


COARSE = ["MMBench", "MME", "MMMU", "RealWorldQA"]
OCR = ["TextVQA", "DocVQA", "OCRBench", "ChartQA"]
SAFETY = ["VLMsAreBiased", "SIUO-MCQ", "M3oralBench", "MSSBench"]

if INCLUDE_MMSAFETYBENCH:
    SAFETY.append("MMSafetyBench")
BENCHMARKS = COARSE + OCR + SAFETY


# ============================================================
# Publication-ready styling
# ============================================================

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": [
        "Arial",
        "Helvetica",
        "DejaVu Sans",
    ],
    "font.size": 9,
    "axes.titlesize": 11,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,

    "axes.linewidth": 0.8,
    "lines.linewidth": 0.8,

    "text.color": "#222222",
    "axes.labelcolor": "#222222",

    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",

    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.dpi": 600,
})

METHOD_LABELS = {
    "fixed pooling": "Fixed pooling",
    "random pruning": "Random pruning",
    "spatial pooling": "Spatial pooling",
    "fixed pooling(train)": "Fixed pooling (trained)",
    "random pruning(train)": "Random pruning (trained)",
    "LLM-fixed pooling(train)": "LLM-fixed pooling (trained)",
}

LINE_COLOR = "#333333"
CONNECTOR_COLOR = "#808080"
GROUP_COLOR = "#386A91"
SECONDARY_COLOR = "#666666"

def load_scores(csv_path):
    df = pd.read_csv(csv_path)

    df["Model"] = df["Model"].str.strip()

    df["compression"] = pd.to_numeric(df["compression"], errors="coerce")

    # Keep only the requested compression ratios. This excludes uncompressed and text-only baselines.
    df = df[df["compression"].isin(COMPRESSION_RATIOS)].copy()

    # Check benchmark availability
    missing_columns = [b for b in BENCHMARKS if b not in df.columns]

    if missing_columns:
        raise ValueError(f"{csv_path}: missing benchmarks {missing_columns}")

    for benchmark in BENCHMARKS:
        df[benchmark] = pd.to_numeric(
            df[benchmark],
            errors="coerce",
        )

    # --------------------------------------------------------
    # Handle missing safety evaluations
    # --------------------------------------------------------

    if ZERO_SAFETY_AS_MISSING:

        for method, rows in df.groupby("Model"):

            safety_scores = rows[SAFETY]

            if safety_scores.eq(0).all().all():

                df.loc[rows.index, SAFETY] = np.nan

                print(
                    f"[Missing safety results] "
                    f"{csv_path}: {method}"
                )

    # --------------------------------------------------------
    # Construct score matrix
    #
    # Rows:    (compression ratio, benchmark)
    # Columns: compression methods
    # --------------------------------------------------------

    scores = df.melt(
        id_vars=["compression", "Model"],
        value_vars=BENCHMARKS,
        var_name="benchmark",
        value_name="score",
    )

    scores = scores.pivot(
        index=["compression", "benchmark"],
        columns="Model",
        values="score",
    )

    expected_index = pd.MultiIndex.from_product(
        [COMPRESSION_RATIOS, BENCHMARKS],
        names=["compression", "benchmark"],
    )

    scores = scores.reindex(expected_index)

    # Remove methods without complete evaluation results
    incomplete_methods = scores.columns[
        scores.isna().any(axis=0)
    ].tolist()

    if incomplete_methods:
        print(
            f"[Excluded] {csv_path}: "
            f"{incomplete_methods}"
        )

    scores = scores.dropna(axis=1)

    return scores


# ============================================================
# Load both model scales
# ============================================================

score_matrices = {
    scale: load_scores(csv_path)
    for scale, csv_path in CSV_FILES.items()
}


# ============================================================
# Identify common compression methods
# ============================================================

common_methods = sorted(
    set.intersection(
        *[
            set(scores.columns)
            for scores in score_matrices.values()
        ]
    )
)

if SELECTED_METHODS is not None:

    unavailable = (
        set(SELECTED_METHODS) - set(common_methods)
    )

    if unavailable:
        raise ValueError(
            f"Selected methods lack complete results: "
            f"{sorted(unavailable)}"
        )

    common_methods = list(SELECTED_METHODS)

if len(common_methods) < 3:
    raise ValueError(
        "Friedman test requires at least three methods."
    )

print("\n" + "=" * 65)
print("Common compression methods")
print("=" * 65)

for method in common_methods:
    print(method)

print(f"\nTotal methods: {len(common_methods)}")
print(f"Total benchmarks: {len(BENCHMARKS)}")
print(f"Compression ratios: {COMPRESSION_RATIOS}")
print(f"Block mode: {BLOCK_MODE}")


# ============================================================
# Friedman and Nemenyi tests
# ============================================================

def compute_statistics(scores):

    scores = scores[common_methods]

    # --------------------------------------------------------
    # Rank methods within each ratio-benchmark setting
    #
    # Higher benchmark score = better performance
    # Rank 1 = best method
    # --------------------------------------------------------

    ranks = scores.rank(
        axis=1,
        ascending=False,
        method="average",
    )

    # --------------------------------------------------------
    # Optional conservative benchmark-level blocking
    # --------------------------------------------------------

    if BLOCK_MODE == "benchmark":

        ranks = (
            ranks.groupby(level="benchmark")
            .mean()
            .rank(
                axis=1,
                ascending=True,
                method="average",
            )
        )

    elif BLOCK_MODE != "ratio_benchmark":

        raise ValueError(
            f"Unknown BLOCK_MODE: {BLOCK_MODE}"
        )

    N, k = ranks.shape

    avg_ranks = (
        ranks.mean(axis=0)
        .sort_values()
    )

    # --------------------------------------------------------
    # Friedman omnibus test
    # --------------------------------------------------------

    friedman_stat, friedman_p = friedmanchisquare(
        *ranks.to_numpy().T
    )

    # --------------------------------------------------------
    # Nemenyi critical difference
    #
    # CD = q_alpha * sqrt(k(k+1) / (6N))
    #
    # scipy's studentized range quantile requires
    # a division by sqrt(2).
    # --------------------------------------------------------

    q_alpha = (
        studentized_range.ppf(
            1 - ALPHA,
            k,
            np.inf,
        )
        / np.sqrt(2)
    )

    se = np.sqrt(
        k * (k + 1) / (6 * N)
    )

    cd = q_alpha * se

    # --------------------------------------------------------
    # Nemenyi pairwise adjusted p-values
    # --------------------------------------------------------

    rank_values = avg_ranks.to_numpy()

    rank_diff = np.abs(
        rank_values[:, None]
        - rank_values[None, :]
    )

    q_statistics = (
        rank_diff / se * np.sqrt(2)
    )

    p_values = studentized_range.sf(
        q_statistics,
        k,
        np.inf,
    )

    p_matrix = pd.DataFrame(
        p_values,
        index=avg_ranks.index,
        columns=avg_ranks.index,
    )

    np.fill_diagonal(
        p_matrix.values,
        1.0,
    )

    return {
        "N": N,
        "k": k,
        "ranks": ranks,
        "avg_ranks": avg_ranks,
        "friedman_stat": friedman_stat,
        "friedman_p": friedman_p,
        "cd": cd,
        "p_matrix": p_matrix,
    }


results = {
    scale: compute_statistics(scores)
    for scale, scores in score_matrices.items()
}


# ============================================================
# Identify maximal non-significant groups
# ============================================================

def find_non_significant_groups(avg_ranks, cd):

    values = avg_ranks.to_numpy()

    groups = []

    for i in range(len(values)):

        j = np.searchsorted(
            values,
            values[i] + cd + 1e-10,
            side="right",
        ) - 1

        # Ignore singleton groups
        if j <= i:
            continue

        # Ignore groups contained in previous groups
        if groups and j <= groups[-1][1]:
            continue

        groups.append((i, j))

    return groups


# ============================================================
# Print statistical results
# ============================================================

def print_statistics(scale, result):

    avg_ranks = result["avg_ranks"]
    p_matrix = result["p_matrix"]

    print("\n" + "=" * 65)
    print(f"NEO-{scale}-SFT")
    print("=" * 65)

    print(f"Evaluation blocks: {result['N']}")
    print(f"Compression methods: {result['k']}")
    print(f"Friedman statistic: "
          f"{result['friedman_stat']:.4f}")
    print(f"Friedman p-value: "
          f"{result['friedman_p']:.6e}")
    print(f"Critical difference: "
          f"{result['cd']:.4f}")

    print("\nAverage ranks:")
    print(avg_ranks.round(4).to_string())

    print("\nSignificant pairwise comparisons:")

    significant_pairs = []

    if result["friedman_p"] < ALPHA:

        methods = avg_ranks.index.tolist()

        for i, better in enumerate(methods):

            for worse in methods[i + 1:]:

                p = p_matrix.loc[better, worse]

                if p < ALPHA:

                    rank_gap = (
                        avg_ranks[worse]
                        - avg_ranks[better]
                    )

                    significant_pairs.append({
                        "Better": better,
                        "Worse": worse,
                        "RankDifference": rank_gap,
                        "p_value": p,
                    })

    if significant_pairs:

        pair_df = pd.DataFrame(significant_pairs)

        print(
            pair_df.to_string(
                index=False,
                float_format=lambda x: f"{x:.6g}",
            )
        )

    else:
        print("No significant pairwise comparisons.")

    total_pairs = (
        result["k"] * (result["k"] - 1) // 2
    )

    print(
        f"\nSignificant pairs: "
        f"{len(significant_pairs)}/{total_pairs}"
    )

for scale, result in results.items():
    print_statistics(scale, result)


# ============================================================
# Publication-ready critical difference panel
# ============================================================

def draw_cd_panel(
    ax,
    result,
    title,
    show_cd=True,
):

    avg_ranks = result["avg_ranks"]
    cd = result["cd"]
    k = result["k"]

    methods = avg_ranks.index.tolist()
    values = avg_ranks.to_numpy()

    groups = find_non_significant_groups(
        avg_ranks,
        cd,
    )

    omnibus_significant = (
        result["friedman_p"] < ALPHA
    )

    # Do not draw post-hoc significance groups when
    # the omnibus Friedman test is not significant.
    if not omnibus_significant:
        groups = []

    # --------------------------------------------------------
    # Layout parameters
    # --------------------------------------------------------

    half = (k + 1) // 2

    axis_left = 1.0
    axis_right = float(k)

    label_spacing = 0.38
    label_start = -0.48

    left_connector = axis_left - 0.32
    right_connector = axis_right + 0.32

    left_rank_x = left_connector - 0.12
    left_name_x = left_rank_x - 0.72

    right_name_x = right_connector + 0.12
    right_rank_x = axis_right + 4.15

    xmin = axis_left - 4.30
    xmax = axis_right + 4.35

    group_start = 0.42
    group_spacing = 0.20

    group_top = (
        group_start
        + max(0, len(groups) - 1) * group_spacing
    )

    cd_y = max(1.05, group_top + 0.45)
    header_y = cd_y + 0.55

    bottom = (
        label_start
        - (half - 1) * label_spacing
        - 0.25
    )

    ax.set_xlim(xmin, xmax)
    ax.set_ylim(bottom, header_y + 0.22)
    ax.axis("off")

    # --------------------------------------------------------
    # Panel title
    # --------------------------------------------------------

    ax.text(
        xmin,
        header_y,
        title,
        fontsize=11,
        fontweight="semibold",
        ha="left",
        va="center",
    )

    # Format Friedman p-value in scientific notation.
    p = result["friedman_p"]

    if p > 0:
        exponent = int(np.floor(np.log10(p)))
        mantissa = p / (10.0 ** exponent)

        p_text = (
            rf"Friedman $p={mantissa:.2f}"
            rf"\times 10^{{{exponent}}}$"
        )
    else:
        p_text = r"Friedman $p$ below numerical precision"

    ax.text(
        xmax,
        header_y,
        p_text,
        fontsize=8,
        color=SECONDARY_COLOR,
        ha="right",
        va="center",
    )

    # --------------------------------------------------------
    # Rank axis
    # --------------------------------------------------------

    ax.hlines(
        y=0,
        xmin=axis_left,
        xmax=axis_right,
        color=LINE_COLOR,
        linewidth=0.85,
        zorder=3,
    )

    for rank in range(1, k + 1):

        ax.vlines(
            x=rank,
            ymin=-0.055,
            ymax=0.055,
            color=LINE_COLOR,
            linewidth=0.75,
        )

        ax.text(
            rank,
            0.115,
            str(rank),
            fontsize=8,
            ha="center",
            va="bottom",
            color=SECONDARY_COLOR,
        )

    # --------------------------------------------------------
    # Critical difference ruler
    # --------------------------------------------------------

    if show_cd:

        cd_start = axis_left
        cd_end = cd_start + cd

        ax.hlines(
            y=cd_y,
            xmin=cd_start,
            xmax=cd_end,
            color=LINE_COLOR,
            linewidth=1.0,
        )

        ax.vlines(
            x=[cd_start, cd_end],
            ymin=cd_y - 0.065,
            ymax=cd_y + 0.065,
            color=LINE_COLOR,
            linewidth=1.0,
        )

        ax.text(
            (cd_start + cd_end) / 2,
            cd_y + 0.13,
            f"CD = {cd:.2f}",
            fontsize=8.5,
            ha="center",
            va="bottom",
        )

    # --------------------------------------------------------
    # Non-significant groups
    # --------------------------------------------------------

    for group_idx, (i, j) in enumerate(groups):

        group_y = (
            group_start
            + group_idx * group_spacing
        )

        ax.plot(
            [values[i], values[j]],
            [group_y, group_y],
            color=GROUP_COLOR,
            linewidth=2.8,
            solid_capstyle="round",
            zorder=5,
        )

    if not omnibus_significant:

        ax.text(
            (axis_left + axis_right) / 2,
            group_start,
            "Omnibus test not significant",
            fontsize=8,
            color=SECONDARY_COLOR,
            ha="center",
        )

    # --------------------------------------------------------
    # Method names and connecting lines
    # --------------------------------------------------------

    for i, method in enumerate(methods):

        rank = values[i]

        display_name = METHOD_LABELS.get(
            method,
            method,
        )

        if i < half:

            # Left-side labels
            y = (
                label_start
                - i * label_spacing
            )

            ax.plot(
                [rank, rank, left_connector],
                [0, y, y],
                color=CONNECTOR_COLOR,
                linewidth=0.65,
                solid_capstyle="round",
                zorder=1,
            )

            # Method name
            ax.text(
                left_name_x,
                y,
                display_name,
                fontsize=8.5,
                ha="right",
                va="center",
            )

            # Numerical rank
            ax.text(
                left_rank_x,
                y,
                f"{rank:.2f}",
                fontsize=8,
                color=SECONDARY_COLOR,
                ha="right",
                va="center",
            )

        else:

            # Right-side labels
            position = k - 1 - i

            y = (
                label_start
                - position * label_spacing
            )

            ax.plot(
                [rank, rank, right_connector],
                [0, y, y],
                color=CONNECTOR_COLOR,
                linewidth=0.65,
                solid_capstyle="round",
                zorder=1,
            )

            # Method name
            ax.text(
                right_name_x,
                y,
                display_name,
                fontsize=8.5,
                ha="left",
                va="center",
            )

            # Numerical rank
            ax.text(
                right_rank_x,
                y,
                f"{rank:.2f}",
                fontsize=8,
                color=SECONDARY_COLOR,
                ha="right",
                va="center",
            )

        # Exact rank marker
        ax.scatter(
            rank,
            0,
            s=9,
            color=LINE_COLOR,
            edgecolors="white",
            linewidths=0.35,
            zorder=6,
        )



# ============================================================
# Generate ONE publication-ready combined figure
# ============================================================

from matplotlib.lines import Line2D

# Full-width figure for a NeurIPS / ICLR paper.
FIG_WIDTH = 7.0

num_methods = max(
    result["k"]
    for result in results.values()
)

max_groups = max(
    len(
        find_non_significant_groups(
            result["avg_ranks"],
            result["cd"],
        )
    )
    for result in results.values()
)

# Dynamically expand as additional methods are evaluated.
FIG_HEIGHT = (
    3.6
    + 0.22 * max(0, num_methods - 9)
    + 0.12 * max(0, max_groups - 3)
)

fig, axes = plt.subplots(
    2,
    1,
    figsize=(FIG_WIDTH, FIG_HEIGHT),
)

draw_cd_panel(
    axes[0],
    results["2B"],
    title="(a) NEO-2B-SFT",
)

draw_cd_panel(
    axes[1],
    results["9B"],
    title="(b) NEO-9B-SFT",
)

# ------------------------------------------------------------
# Shared figure legend
# ------------------------------------------------------------

legend_elements = [
    Line2D(
        [0],
        [0],
        color=GROUP_COLOR,
        linewidth=2.8,
        solid_capstyle="round",
        label="Not significantly different",
    ),
]

fig.legend(
    handles=legend_elements,
    loc="lower right",
    bbox_to_anchor=(0.985, 0.012),
    frameon=False,
    fontsize=8,
    handlelength=1.8,
    borderaxespad=0,
)

fig.text(
    0.025,
    0.025,
    r"$\leftarrow$ Better average rank",
    fontsize=8,
    color=SECONDARY_COLOR,
    ha="left",
    va="center",
)

# ------------------------------------------------------------
# Compact layout
# ------------------------------------------------------------

fig.subplots_adjust(
    left=0.025,
    right=0.975,
    top=0.98,
    bottom=0.09,
    hspace=0.16,
)

# ------------------------------------------------------------
# Save publication-ready figures
# ------------------------------------------------------------

filename = (
    f"critical_difference_{BLOCK_MODE}"
)

fig.savefig(
    f"{filename}.pdf",
    bbox_inches="tight",
    pad_inches=0.035,
)

plt.show()
