import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from pathlib import Path

"""
cd VLMEvalKit/vlmeval/results
python scaling_pareto.py
"""

# ============================================================
# Configuration
# ============================================================
ROOT = Path(__file__).resolve().parent
CSV_2B = ROOT / "results_2B.csv"
CSV_9B = ROOT / "results_9B.csv"
OUTPUT = ROOT / "scaling_pareto"

COARSE = ["MMBench", "MME", "MMMU", "RealWorldQA"]
OCR = ["TextVQA", "DocVQA", "OCRBench", "ChartQA"]
INCLUDE_MMSAFETYBENCH = False
SAFETY = ["VLMsAreBiased", "SIUO-MCQ", "M3oralBench", "MSSBench"]
if INCLUDE_MMSAFETYBENCH:
    SAFETY.append("MMSafetyBench")

BENCHMARKS = COARSE + OCR + SAFETY
METRICS = {"Coarse": COARSE, "OCR": OCR, "Safety": SAFETY}
# In the current CSVs, an entire block of zero safety scores indicates
# an unevaluated configuration. Keep individual zero scores valid.
EXCLUDE_ALL_ZERO_SAFETY = True

COLORS = {"2B": "#4477AA", "9B": "#EE7733"}
INCLUDE_TRAINED = True
INCLUDE_TEXT_ONLY = True

# Trained variants share the parent method's shape, but use open markers.
# The LLM-fixed pooling method is only available as a trained variant.
METHODS = {
    "fixed pooling": ("o", "Fixed pooling"),
    "spatial pooling": ("s", "Spatial pooling"),
    "random pruning": ("^", "Random pruning"),
    "ToMe-0.25": ("D", "ToMe-0.25"),
    "ToMe-0.5": ("d", "ToMe-0.5"),
    "PruneSID": ("P", "PruneSID"),
    "CDPruner": ("H", "CDPruner"),
    "Perceiver": ("p", "Perceiver"),
    "VLVLM": ("<", "VLVLM"),
    "LLM-fixed pooling": (">", "LLM-Fixed"),
    "FastV-2": ("v", "FastV-2"),
    "FastV-16": ("8", "FastV-16"),
    "PyramidDrop-16": ("X", "PyramidDrop-16"),
    "LLM-VLVLM": ("h", "LLM-VLVLM"),
    "baseline": ("*", "Uncompressed"),
    "TextOnly": ("+", "Text-only"),
}

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 10,
    "axes.titleweight": "bold",
    "axes.linewidth": 0.7,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "xtick.major.size": 3,
    "ytick.major.size": 3,
    "legend.fontsize": 7.6,
    "legend.frameon": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.dpi": 300,
})

# ============================================================
# Load / validate
# ============================================================
def load_results(path, size):
    data = pd.read_csv(path)
    required = ["Model", "compression", "TFLOPs", *BENCHMARKS]
    missing = set(required) - set(data.columns)
    if missing:
        raise ValueError(f"{path.name}: missing columns {sorted(missing)}")
    data["Model"] = data["Model"].astype(str).str.strip()
    for col in required[1:]:
        data[col] = pd.to_numeric(data[col], errors="coerce")
    data["Size"] = size
    return data


def get_baseline(data, size):
    rows = data[(data["Model"] == f"NEO-{size}-SFT") &
                (data["compression"] == 1)]
    if len(rows) != 1:
        raise ValueError(f"Expected exactly one {size} SFT baseline; found {len(rows)}")
    return rows.iloc[0]


df_2b = load_results(CSV_2B, "2B")
df_9b = load_results(CSV_9B, "9B")
baseline_9b = get_baseline(df_9b, "9B")
get_baseline(df_2b, "2B")
reference = baseline_9b[BENCHMARKS].astype(float)
if not np.isfinite(reference).all() or (reference <= 0).any():
    raise ValueError("The 9B benchmark reference must be finite and positive.")

df = pd.concat([df_2b, df_9b], ignore_index=True)
# Exclude MT checkpoint; retain only the exact SFT baselines and method rows.
df = df[~df["Model"].str.endswith("-MT")].copy()
df["Trained"] = df["Model"].str.endswith("(train)")
df["Method"] = df["Model"].str.replace(r"\s*\(train\)$", "", regex=True)
is_baseline = df["Model"].eq("NEO-" + df["Size"] + "-SFT") & df["compression"].eq(1)
df.loc[is_baseline, "Method"] = "baseline"
if not INCLUDE_TRAINED:
    df = df[~df["Trained"]].copy()
if not INCLUDE_TEXT_ONLY:
    df = df[df["Method"] != "TextOnly"].copy()
unknown = sorted(set(df["Method"]) - set(METHODS))
if unknown:
    raise ValueError(f"Add these methods to METHODS: {unknown}")

# ============================================================
# Common benchmark normalization (NOT per-model retention)
# ============================================================
for metric, benchmarks in METRICS.items():
    scores = df[benchmarks].div(reference[benchmarks], axis=1) * 100
    # Require every benchmark in the group; do not silently average a subset.
    valid = np.isfinite(scores).all(axis=1) & (scores >= 0).all(axis=1)
    if metric == "Safety" and EXCLUDE_ALL_ZERO_SAFETY:
        all_zero = df[benchmarks].eq(0).all(axis=1)
        print(f"Safety: excluding {all_zero.sum()} all-zero configurations")
        valid &= ~all_zero
    df[metric] = scores.mean(axis=1, skipna=False).where(valid)


def valid_points(data, metric):
    return data.loc[np.isfinite(data["TFLOPs"]) & (data["TFLOPs"] > 0) &
                    np.isfinite(data[metric])].copy()


# ============================================================
# Joint Pareto frontier (minimize absolute FLOPs, maximize score)
# ============================================================
def pareto_frontier(data, metric):
    data = valid_points(data, metric)
    points = data[["TFLOPs", metric]].to_numpy(dtype=float)
    keep = np.ones(len(points), dtype=bool)
    for i, (cost, perf) in enumerate(points):
        dominates = ((points[:, 0] <= cost) & (points[:, 1] >= perf) &
                     ((points[:, 0] < cost) | (points[:, 1] > perf)))
        keep[i] = not dominates.any()
    return data.loc[keep].sort_values(["TFLOPs", metric])


# ============================================================
# Publication figure (full-width, three panels)
# ============================================================
fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.75), sharex=True)
fig.subplots_adjust(left=0.095, right=0.985, top=0.83, bottom=0.34, wspace=0.30)
frontiers = {}

for ax, (metric, title) in zip(axes, [
    ("Coarse", "(a) Coarse-grained"), ("OCR", "(b) OCR"),
    ("Safety", "(c) Safety & Bias"),
]):
    data = valid_points(df, metric)
    frontier = pareto_frontier(data, metric)
    frontiers[metric] = frontier
    print(f"{metric}: {len(data)} valid configurations; {len(frontier)} Pareto-optimal")

    # Uncompressed model references, matching model colors.
    for size, color in COLORS.items():
        baseline = get_baseline(data, size)
        ax.axhline(baseline[metric], color=color, linestyle=":", lw=0.9,
                   alpha=0.65, zorder=1)

    # Step envelope is the best observed performance under a compute budget.
    # Identical coordinates are collapsed only for plotting, not for reporting.
    coords = frontier.drop_duplicates(["TFLOPs", metric])
    # Extend the envelope to the largest observed budget, even if its
    # configuration is dominated (as happens in the safety panel).
    step_x = np.r_[coords["TFLOPs"].to_numpy(), data["TFLOPs"].max()]
    step_y = np.r_[coords[metric].to_numpy(), coords[metric].iloc[-1]]
    ax.step(step_x, step_y, where="post", color="#333333",
            linestyle="--", lw=1.15, zorder=2)

    # Background points first; frontier points and baselines remain legible.
    for is_frontier in [False, True]:
        subset = data[data.index.isin(frontier.index) == is_frontier]
        for (size, method, trained), group in subset.groupby(
            ["Size", "Method", "Trained"], sort=False
        ):
            color = COLORS[size]
            marker = METHODS[method][0]
            is_base = method == "baseline"
            is_text = method == "TextOnly"
            ax.scatter(
                group["TFLOPs"], group[metric], marker=marker,
                s=85 if is_base else (30 if is_frontier else 23),
                facecolors="none" if trained else color,
                **({} if is_text else {"edgecolors": color if trained else "white"}),
                linewidths=0.85 if trained or is_text else 0.35,
                alpha=1 if is_frontier or is_base else 0.62,
                zorder=5 if is_base else (4 if is_frontier else 3),
            )

    ax.set_title(title, pad=7)
    ax.set_axisbelow(True)
    ax.grid(axis="both", color="0.9", lw=0.55)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xlim(-1.2, max(df["TFLOPs"].max() * 1.055, 5))
    # Different y ranges preserve detail while keeping all valid points.
    bottom = min({"Coarse": 50, "OCR": 0, "Safety": 70}[metric],
                 np.floor(data[metric].min() / 10) * 10)
    top = max(104, data[metric].max() + 4)
    ax.set_ylim(bottom, top)
    ax.set_xticks(np.arange(0, df["TFLOPs"].max() + 1, 10))

axes[0].set_ylabel("Performance relative to NEO-9B-SFT (%)", fontsize=9)
fig.supxlabel("Computational cost (TFLOPs)", y=0.245, fontsize=9)

# ============================================================
# Compact shared legends
# ============================================================
size_handles = [Line2D([], [], marker="o", ls="none", color=color,
                       markersize=6, label=f"NEO-{size}-SFT")
                for size, color in COLORS.items()]
size_handles.append(Line2D([], [], color="#333333", ls="--", lw=1.15,
                           label="Joint Pareto frontier"))
if df["Trained"].any():
    size_handles.append(Line2D([], [], marker="o", ls="none", color="0.25",
                               markerfacecolor="none", markersize=5.5,
                               label="Trained (open)"))
fig.legend(handles=size_handles, loc="upper center", bbox_to_anchor=(0.5, 0.995),
           ncol=len(size_handles), handletextpad=0.4, columnspacing=1.5)

method_handles = []
for method, (marker, label) in METHODS.items():
    rows = df[df["Method"] == method]
    if rows.empty:
        continue
    method_handles.append(Line2D([], [], marker=marker, ls="none", color="0.25",
        markerfacecolor="none" if rows["Trained"].all() else "0.25",
        markersize=6.6 if method == "baseline" else 5.0, label=label))
fig.legend(handles=method_handles, loc="lower center", bbox_to_anchor=(0.5, 0.005),
           ncol=4, handletextpad=0.35, columnspacing=1.35, labelspacing=0.48)

# ============================================================
# Save figure and exact frontier configurations
# ============================================================
fig.savefig(OUTPUT.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.04)
# fig.savefig(OUTPUT.with_suffix(".png"), dpi=300, bbox_inches="tight", pad_inches=0.04)

reports = []
for metric, frontier in frontiers.items():
    cols = ["Size", "Model", "compression", "TFLOPs", metric]
    print(f"\n{'=' * 60}\nJoint Pareto frontier: {metric}\n{'=' * 60}")
    print(frontier[cols].round(2).to_string(index=False))
    report = frontier[cols].rename(columns={metric: "RelativePerformance"})
    report = report.assign(Metric=metric)
    reports.append(report)
# pd.concat(reports, ignore_index=True).to_csv(
#     OUTPUT.with_name(OUTPUT.name + "_frontiers.csv"), index=False, float_format="%.6f")

plt.close(fig)
