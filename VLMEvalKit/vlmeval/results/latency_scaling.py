"""Plot prefill latency scaling figures from latency_sweep_{2B,9B}.csv.

Generates (in the current directory, VLMEvalKit/vlmeval/results/):
  1. latency_scaling_overview.{pdf,png}  -- Panel (a) 2B & 9B visual x text sweep;
                                            Panel (b) NEO-2B 2x VTC method overhead vs resolution.
  2. latency_methods_2B_vs_9B.{pdf,png}  -- Side-by-side 2B vs 9B VTC method overhead vs resolution
                                            (plus bottom strip showing wall-clock speedup vs 1x baseline).
"""
import argparse
import os.path as osp

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

COLORS_SCALE = {"2B": "#1f77b4", "9B": "#d62728"}

METHOD_STYLES = {
    "baseline":       {"color": "black",      "ls": "-",  "lw": 2.4, "marker": "*", "ms": 7},
    "CDPruner":       {"color": "tab:cyan",   "ls": "-",  "lw": 2.0, "marker": "H", "ms": 5.5},
    "PruneSID":       {"color": "tab:purple", "ls": "-",  "lw": 2.0, "marker": "P", "ms": 5.5},
    "PyramidDrop-16": {"color": "tab:brown",  "ls": "-",  "lw": 2.0, "marker": "X", "ms": 5.5},
    "FastV-2":        {"color": "tab:gray",   "ls": "-",  "lw": 2.0, "marker": "v", "ms": 5.5},
    "ToMe":           {"color": "tab:red",    "ls": "-",  "lw": 2.0, "marker": "D", "ms": 5.0},
    "fixed pooling":  {"color": "tab:blue",   "ls": "--", "lw": 1.8, "marker": "o", "ms": 5.0},
}

METHOD_ORDER = [
    "baseline",
    "CDPruner",
    "PruneSID",
    "PyramidDrop-16",
    "FastV-2",
    "ToMe",
    "fixed pooling",
]

TEXT_STYLES = [("-", 1.0), ("--", 0.88), (":", 0.90), ("-.", 0.85)]


def plot_panel_a(ax, df_a):
    text_lens = sorted(df_a["text_tokens"].unique())
    for scale in ["2B", "9B"]:
        sub_s = df_a[df_a["scale"] == scale]
        if sub_s.empty:
            continue
        col = COLORS_SCALE[scale]
        for idx, nt in enumerate(text_lens):
            sub = sub_s[sub_s["text_tokens"] == nt].sort_values("native_visual_tokens")
            if sub.empty:
                continue
            ls, alpha = TEXT_STYLES[idx % len(TEXT_STYLES)]
            x = sub["native_visual_tokens"].to_numpy()
            y = sub["total_latency_ms"].to_numpy()
            std = sub["total_latency_std_ms"].to_numpy()
            ax.plot(x, y, color=col, ls=ls, lw=2.0, alpha=alpha, marker="o", markersize=3.5)
            ax.fill_between(x, y - std, y + std, color=col, alpha=0.10)

    # Highlight NEO-2B launch-overhead floor if visible
    sub_2b = df_a[(df_a["scale"] == "2B") & (df_a["text_tokens"] == text_lens[0])].sort_values(
        "native_visual_tokens"
    )
    if not sub_2b.empty:
        min_lat = sub_2b["total_latency_ms"].min()
        flat = sub_2b[sub_2b["total_latency_ms"] <= min_lat * 1.08]
        if len(flat) >= 2:
            floor_end = float(flat["native_visual_tokens"].max())
            ax.axvspan(64, floor_end, color=COLORS_SCALE["2B"], alpha=0.07)
            ax.annotate(
                f"NEO-2B ~{min_lat:.0f} ms floor\n(flat up to ~{int(floor_end)} vis tok)",
                xy=(floor_end * 0.75, min_lat),
                xytext=(min(floor_end + 800, 2300), max(min_lat * 0.6, 55)),
                fontsize=8.3,
                color="#124b73",
                arrowprops=dict(arrowstyle="->", color="#124b73", lw=1.1),
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=COLORS_SCALE["2B"], alpha=0.95),
            )

    ax.set_title("(a) Baseline Prefill Latency vs. Visual & Text Tokens", fontsize=11.5, fontweight="bold")
    ax.set_xlabel("Native Visual Tokens (64 = 256² px  →  4096 = 2048² px)", fontsize=10)
    ax.set_ylabel("Total Prefill Latency (ms)", fontsize=10)
    ax.set_xlim(0, 4250)
    ax.set_ylim(bottom=0)
    ax.set_xticks([64, 512, 1024, 2048, 3072, 4096])
    ax.grid(True, ls="--", alpha=0.3)

    handles = [
        Line2D([0], [0], color=COLORS_SCALE["2B"], lw=2.2, label="NEO-2B-SFT"),
        Line2D([0], [0], color=COLORS_SCALE["9B"], lw=2.2, label="NEO-9B-SFT"),
    ]
    for idx, nt in enumerate(text_lens):
        ls, _ = TEXT_STYLES[idx % len(TEXT_STYLES)]
        handles.append(Line2D([0], [0], color="black", ls=ls, lw=1.8, label=f"Text = {int(nt)} tok"))
    ax.legend(handles=handles, loc="upper left", fontsize=8.5, frameon=True, framealpha=0.92)


def plot_methods_panel(ax, df_a, df_b, scale, ratio=2.0, title=None):
    base = df_a[(df_a["scale"] == scale) & (df_a["text_tokens"] == df_a["text_tokens"].min())].sort_values(
        "native_visual_tokens"
    )
    sub_b = df_b[(df_b["scale"] == scale) & (df_b["compression"] == ratio)]

    # Baseline 1x
    st = METHOD_STYLES["baseline"]
    ax.plot(
        base["native_visual_tokens"],
        base["total_latency_ms"],
        color=st["color"],
        ls=st["ls"],
        lw=st["lw"],
        marker=st["marker"],
        markersize=st["ms"],
        label=f"NEO-{scale} Baseline (1×)",
        zorder=6,
    )

    base_map = dict(zip(base["native_visual_tokens"], base["total_latency_ms"]))

    for m in METHOD_ORDER[1:]:
        mdf = sub_b[sub_b["Model"] == m].sort_values("native_visual_tokens")
        if mdf.empty:
            continue
        st = METHOD_STYLES[m]
        x = mdf["native_visual_tokens"].to_numpy()
        y = mdf["total_latency_ms"].to_numpy()
        ax.plot(
            x,
            y,
            color=st["color"],
            ls=st["ls"],
            lw=st["lw"],
            marker=st["marker"],
            markersize=st["ms"],
            label=f"{m} ({int(ratio)}×)",
            zorder=5,
        )
        if m == "CDPruner":
            yb = np.array([base_map.get(v, np.nan) for v in x])
            valid = ~np.isnan(yb)
            if valid.any():
                ax.fill_between(
                    x[valid],
                    yb[valid],
                    np.maximum(yb[valid], y[valid]),
                    color="tab:cyan",
                    alpha=0.10,
                )

    ax.set_title(
        title or f"(b) VTC Method Overhead vs. Resolution (NEO-{scale}, {int(ratio)}×)",
        fontsize=11.5,
        fontweight="bold",
    )
    ax.set_xlabel("Input Native Visual Tokens (before compression)", fontsize=10)
    ax.set_ylabel("Total Prefill Latency (ms)", fontsize=10)
    ax.set_xlim(0, 4250)
    ax.set_ylim(bottom=0)
    ax.set_xticks([64, 512, 1024, 2048, 3072, 4096])
    ax.grid(True, ls="--", alpha=0.3)
    ax.legend(loc="upper left", fontsize=8.3, frameon=True, framealpha=0.92)


def plot_speedup_panel(ax, df_a, df_b, scale, ratio=2.0):
    base = df_a[(df_a["scale"] == scale) & (df_a["text_tokens"] == df_a["text_tokens"].min())]
    base_map = dict(zip(base["native_visual_tokens"], base["total_latency_ms"]))
    sub_b = df_b[(df_b["scale"] == scale) & (df_b["compression"] == ratio)]

    ax.axhline(1.0, color="black", ls="--", lw=1.4, label="1.0× (break-even)")
    ax.axhspan(0.0, 1.0, color="#d62728", alpha=0.06)

    for m in METHOD_ORDER[1:]:
        mdf = sub_b[sub_b["Model"] == m].sort_values("native_visual_tokens")
        if mdf.empty:
            continue
        x = mdf["native_visual_tokens"].to_numpy()
        y_lat = mdf["total_latency_ms"].to_numpy()
        y_base = np.array([base_map.get(v, np.nan) for v in x])
        valid = ~np.isnan(y_base) & (y_lat > 0)
        if not valid.any():
            continue
        speedup = y_base[valid] / y_lat[valid]
        st = METHOD_STYLES[m]
        ax.plot(
            x[valid],
            speedup,
            color=st["color"],
            ls=st["ls"],
            lw=st["lw"],
            marker=st["marker"],
            markersize=st["ms"],
            label=f"{m}",
        )

    ax.set_title(f"Wall-Clock Speedup vs. Baseline (NEO-{scale}, {int(ratio)}×)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Input Native Visual Tokens", fontsize=10)
    ax.set_ylabel("Speedup (Baseline / Method)", fontsize=10)
    ax.set_xlim(0, 4250)
    ax.set_ylim(bottom=0)
    ax.set_xticks([64, 512, 1024, 2048, 3072, 4096])
    ax.grid(True, ls="--", alpha=0.3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv-2b", default="latency_sweep_2B.csv")
    ap.add_argument("--csv-9b", default="latency_sweep_9B.csv")
    ap.add_argument("--out-dir", default=".")
    ap.add_argument("--ratio", type=float, default=2.0)
    args = ap.parse_args()

    dfs = []
    for p in [args.csv_2b, args.csv_9b]:
        if osp.exists(p):
            dfs.append(pd.read_csv(p))
    if not dfs:
        raise FileNotFoundError(f"Neither {args.csv_2b} nor {args.csv_9b} found.")
    df = pd.concat(dfs, ignore_index=True)
    df = df[df["status"] == "ok"].copy()

    df_a = df[df["panel"] == "A"]
    df_b = df[df["panel"] == "B"]

    # Figure 1: 2-panel overview (Panel A: 2B+9B vis x text; Panel B: 2B VTC methods)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0), dpi=200)
    plot_panel_a(axes[0], df_a)
    plot_methods_panel(axes[1], df_a, df_b, scale="2B", ratio=args.ratio)
    plt.tight_layout()
    for ext in ["pdf", "png"]:
        out = osp.join(args.out_dir, f"latency_scaling_overview.{ext}")
        fig.savefig(out, bbox_inches="tight", dpi=200)
        print(f"Wrote {out}")
    plt.close(fig)

    # Figure 2: 2x2 grid comparing 2B vs 9B method latency (top) and wall-clock speedup (bottom)
    scales_present = [s for s in ["2B", "9B"] if not df_b[df_b["scale"] == s].empty]
    if scales_present:
        fig2, axes2 = plt.subplots(2, len(scales_present), figsize=(6.8 * len(scales_present), 8.2), dpi=200)
        if len(scales_present) == 1:
            axes2 = np.array([[axes2[0]], [axes2[1]]])
        for col_i, sc in enumerate(scales_present):
            lbl = "(a)" if col_i == 0 else "(b)"
            plot_methods_panel(
                axes2[0, col_i],
                df_a,
                df_b,
                scale=sc,
                ratio=args.ratio,
                title=f"{lbl} NEO-{sc}-SFT ({int(args.ratio)}× VTC) — Total Prefill Latency",
            )
            plot_speedup_panel(axes2[1, col_i], df_a, df_b, scale=sc, ratio=args.ratio)
        axes2[1, 0].legend(loc="upper left", fontsize=8.3, frameon=True, framealpha=0.92, ncol=2)
        plt.tight_layout()
        for ext in ["pdf", "png"]:
            out = osp.join(args.out_dir, f"latency_methods_2B_vs_9B.{ext}")
            fig2.savefig(out, bbox_inches="tight", dpi=200)
            print(f"Wrote {out}")
        plt.close(fig2)


if __name__ == "__main__":
    main()
