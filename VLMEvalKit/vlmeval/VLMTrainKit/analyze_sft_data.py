import argparse
import hashlib
import json

from pathlib import Path
from collections import Counter

import pandas as pd
import matplotlib.pyplot as plt

from tqdm import tqdm
from transformers import set_seed

from neo.data import data_list
from neo.data.data_processor import LazySupervisedDataset


"""
module load miniconda3/24.1.2-py310
conda activate neo
cd VLMEvalKit/vlmeval/VLMTrainKit

python analyze_sft_data.py
"""


# ============================================================
# Dataset loading
# Reuse the EXACT original training dataset loader.
# ============================================================

def load_data(dataset_use, seed):

    configs = data_list(dataset_use.split(","))

    assert len(configs) == 1, (
        "This analysis expects a single dataset configuration."
    )

    config = configs[0]

    print("\n========== DATASET CONFIG ==========")
    print(json.dumps(config, indent=2))

    # We only need the raw annotations.
    # No tokenizer, model, or image preprocessing.
    loader = LazySupervisedDataset.__new__(
        LazySupervisedDataset
    )

    # Load the complete dataset using the original loader.
    full_config = {
        **config,
        "sampling_rate": 1.0,
    }

    full_data = loader._load_dataset(full_config)

    # Reproduce the training seed.
    set_seed(seed)

    # Use the EXACT original training sampling implementation.
    sampled_data = loader._load_dataset(config)

    print("\n========== DATASET SIZE ==========")
    print(f"Full dataset:    {len(full_data):,}")
    print(f"Sampled dataset: {len(sampled_data):,}")
    print(f"Sampling rate:   {config.get('sampling_rate', 1.0)}")
    print(f"Seed:            {seed}")

    return full_data, sampled_data


# ============================================================
# Dataset fingerprint
# Hash actual sampled annotations, preserving their order.
# ============================================================

def dataset_fingerprint(dataset):

    hasher = hashlib.sha256()

    for sample in dataset:
        serialized = json.dumps(
            sample,
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
        )

        hasher.update(serialized.encode("utf-8"))
        hasher.update(b"\n")

    return hasher.hexdigest()


# ============================================================
# Extract image paths
# ============================================================

def get_images(sample):

    # Follow the original data processor's field precedence.
    if "image" in sample:
        images = sample["image"]
    elif "images" in sample:
        images = sample["images"]
    else:
        return []

    if not images:
        return []

    if isinstance(images, str):
        images = [images]

    return images


# ============================================================
# Extract source directly from image path
#
# coco/train2017/xxx.jpg  -> coco
# gqa/images/xxx.jpg      -> gqa
# ocr_vqa/xxx.jpg         -> ocr_vqa
#
# NO heuristic task classification.
# ============================================================

def get_source(sample):

    images = get_images(sample)

    if not images:
        return "text_only"

    sources = set()

    for image in images:

        if not isinstance(image, str):
            raise TypeError(
                f"Unexpected image format: {type(image)}"
            )

        path = Path(image)

        if path.is_absolute():
            data_root = sample.get("data_path")

            if data_root is None:
                raise ValueError(
                    f"Absolute image path without data_path: {path}"
                )

            path = path.relative_to(data_root)

        if len(path.parts) < 2:
            raise ValueError(
                f"Image path has no dataset prefix: {path}"
            )

        sources.add(path.parts[0])

    return "+".join(sorted(sources))


# ============================================================
# Extract conversation statistics
# ============================================================

def get_conversations(sample):

    questions = []
    answers = []

    for conv in sample.get("conversations", []):

        role = conv.get("from", conv.get("role"))
        content = conv.get("value", conv.get("content", ""))

        if not isinstance(content, str):
            raise TypeError(
                f"Unexpected conversation content: {type(content)}"
            )

        if role in ("human", "user"):
            questions.append(
                content.replace("<image>", "").strip()
            )

        elif role in ("gpt", "assistant"):
            answers.append(content)

    return questions, answers


# ============================================================
# Analyze raw annotations
# ============================================================

def analyze_dataset(dataset, name):

    rows = []
    unique_images = {}

    for idx, sample in enumerate(
        tqdm(dataset, desc=f"Analyzing {name}")
    ):

        source = get_source(sample)
        images = get_images(sample)

        questions, answers = get_conversations(sample)

        unique_images.setdefault(source, set()).update(images)

        rows.append({
            "sample_index": idx,
            "id": sample.get("id", idx),
            "source": source,
            "has_image": bool(images),
            "num_images": len(images),
            "num_questions": len(questions),
            "num_answers": len(answers),
            "question_words": sum(
                len(q.split()) for q in questions
            ),
            "answer_words": sum(
                len(a.split()) for a in answers
            ),
        })

    df = pd.DataFrame(rows)

    unique_image_counts = {
        source: len(images)
        for source, images in unique_images.items()
    }

    return df, unique_image_counts


# ============================================================
# Dataset composition
# ============================================================

def analyze_composition(full_df, sampled_df, output_dir):

    full_counts = full_df["source"].value_counts()
    sampled_counts = sampled_df["source"].value_counts()

    composition = pd.DataFrame({
        "full_count": full_counts,
        "sampled_count": sampled_counts,
    }).fillna(0).astype(int)

    composition["full_pct"] = (
        composition["full_count"] / len(full_df) * 100
    )

    composition["sampled_pct"] = (
        composition["sampled_count"] / len(sampled_df) * 100
    )

    composition["sampling_rate_pct"] = (
        composition["sampled_count"]
        / composition["full_count"] * 100
    )

    composition["distribution_diff_pp"] = (
        composition["sampled_pct"]
        - composition["full_pct"]
    )

    composition = composition.sort_values(
        "sampled_count",
        ascending=False,
    )

    print("\n========== DATASET COMPOSITION ==========")
    print(composition.round(3).to_string())

    composition.to_csv(
        output_dir / "dataset_composition.csv"
    )

    return composition


# ============================================================
# Supervision statistics
# ============================================================

def analyze_supervision(df, unique_image_counts, output_dir):

    stats = df.groupby("source").agg(
        samples=("sample_index", "size"),
        total_images=("num_images", "sum"),
        total_questions=("num_questions", "sum"),
        total_answers=("num_answers", "sum"),
        total_question_words=("question_words", "sum"),
        total_answer_words=("answer_words", "sum"),
        mean_questions=("num_questions", "mean"),
        mean_answers=("num_answers", "mean"),
        mean_question_words=("question_words", "mean"),
        mean_answer_words=("answer_words", "mean"),
        median_answer_words=("answer_words", "median"),
    )

    stats["unique_images"] = (
        pd.Series(unique_image_counts)
        .reindex(stats.index)
        .fillna(0)
        .astype(int)
    )

    stats["sample_share_pct"] = (
        stats["samples"] / len(df) * 100
    )

    stats["answer_share_pct"] = (
        stats["total_answers"]
        / max(stats["total_answers"].sum(), 1)
        * 100
    )

    stats["answer_word_share_pct"] = (
        stats["total_answer_words"]
        / max(stats["total_answer_words"].sum(), 1)
        * 100
    )

    stats["mean_words_per_answer"] = (
        stats["total_answer_words"]
        / stats["total_answers"].replace(0, float("nan"))
    )

    stats = stats.sort_values(
        "samples",
        ascending=False,
    )

    print("\n========== SUPERVISION STATISTICS ==========")
    print(stats.round(2).to_string())

    stats.to_csv(
        output_dir / "supervision_statistics.csv"
    )

    return stats


# ============================================================
# Modality statistics
# ============================================================

def analyze_modality(df, output_dir):

    counts = {
        "Multimodal": int(df["has_image"].sum()),
        "Text-only": int((~df["has_image"]).sum()),
    }

    modality = pd.DataFrame([
        {
            "modality": name,
            "count": count,
            "percentage": count / len(df) * 100,
        }
        for name, count in counts.items()
    ])

    print("\n========== MODALITY ==========")
    print(modality.round(2).to_string(index=False))

    modality.to_csv(
        output_dir / "modality.csv",
        index=False,
    )

    image_counts = df["num_images"].value_counts().sort_index()

    print("\n========== IMAGES PER SAMPLE ==========")
    print(image_counts.to_string())

    image_counts.to_csv(
        output_dir / "images_per_sample.csv",
        header=["count"],
    )

    return modality


# ============================================================
# Save actual examples from each source for manual inspection
# ============================================================

def save_examples(dataset, output_dir, n=10):

    examples = {}

    for sample in dataset:

        source = get_source(sample)

        examples.setdefault(source, [])

        if len(examples[source]) >= n:
            continue

        examples[source].append({
            "id": sample.get("id"),
            "images": get_images(sample),
            "conversations": sample.get("conversations", []),
        })

    with open(output_dir / "source_examples.json", "w") as f:
        json.dump(
            examples,
            f,
            indent=2,
            ensure_ascii=False,
        )


# ============================================================
# Plotting
# ============================================================

def setup_plot_style():

    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 12,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.labelsize": 13,
        "legend.fontsize": 11,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def save_figure(fig, output_dir, name):

    fig.tight_layout()

    fig.savefig(
        output_dir / f"{name}.png",
        dpi=300,
        bbox_inches="tight",
    )

    fig.savefig(
        output_dir / f"{name}.pdf",
        bbox_inches="tight",
    )

    plt.close(fig)


def plot_composition(composition, output_dir):

    fig, ax = plt.subplots(figsize=(8, 4.5))

    composition[["full_pct", "sampled_pct"]].plot.bar(
        ax=ax,
        color=["#B5C6D8", "#3973AC"],
        width=0.75,
        edgecolor="white",
    )

    ax.set_xlabel("")
    ax.set_ylabel("Dataset proportion (%)")

    ax.legend(
        ["Full dataset", "Sampled subset"],
        frameon=False,
    )

    ax.tick_params(axis="x", rotation=0)
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)

    save_figure(
        fig,
        output_dir,
        "dataset_composition",
    )


def plot_sample_counts(composition, output_dir):

    fig, ax = plt.subplots(figsize=(8, 4.5))

    bars = ax.bar(
        composition.index,
        composition["sampled_count"],
        color="#3973AC",
        edgecolor="white",
    )

    ax.bar_label(
        bars,
        labels=[
            f"{n:,}"
            for n in composition["sampled_count"]
        ],
        padding=4,
        fontsize=10,
    )

    ax.set_ylabel("Number of training samples")
    ax.tick_params(axis="x", rotation=0)
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)
    ax.margins(y=0.15)

    save_figure(
        fig,
        output_dir,
        "sample_counts",
    )


def plot_supervision(stats, output_dir):

    shares = stats[[
        "sample_share_pct",
        "answer_share_pct",
        "answer_word_share_pct",
    ]].rename(columns={
        "sample_share_pct": "Samples",
        "answer_share_pct": "Answers",
        "answer_word_share_pct": "Answer words",
    })

    fig, ax = plt.subplots(figsize=(9, 4.5))

    shares.plot.bar(
        ax=ax,
        color=["#B5C6D8", "#3973AC", "#D98C5F"],
        width=0.8,
        edgecolor="white",
    )

    ax.set_xlabel("")
    ax.set_ylabel("Proportion (%)")
    ax.legend(frameon=False)

    ax.tick_params(axis="x", rotation=0)
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)

    save_figure(
        fig,
        output_dir,
        "supervision_composition",
    )


def plot_conversation_lengths(df, output_dir):

    source_order = df["source"].value_counts().index.tolist()

    fig, ax = plt.subplots(figsize=(8, 4.5))

    values = [
        df.loc[
            df["source"] == source,
            "num_answers",
        ].values
        for source in source_order
    ]

    ax.boxplot(
        values,
        showfliers=False,
        patch_artist=True,
        boxprops={"facecolor": "#B5C6D8"},
        medianprops={"color": "#333333", "linewidth": 1.5},
    )

    ax.set_xticks(range(1, len(source_order) + 1))
    ax.set_xticklabels(source_order)

    ax.set_ylabel("Assistant responses per sample")
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)

    save_figure(
        fig,
        output_dir,
        "conversation_length_distribution",
    )


def plot_answer_lengths(df, output_dir):

    source_order = df["source"].value_counts().index.tolist()

    fig, ax = plt.subplots(figsize=(8, 4.5))

    values = [
        df.loc[
            df["source"] == source,
            "answer_words",
        ].values
        for source in source_order
    ]

    ax.boxplot(
        values,
        showfliers=False,
        patch_artist=True,
        boxprops={"facecolor": "#B5C6D8"},
        medianprops={"color": "#333333", "linewidth": 1.5},
    )

    ax.set_xticks(range(1, len(source_order) + 1))
    ax.set_xticklabels(source_order)

    ax.set_ylabel("Total answer words per sample")
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)

    save_figure(
        fig,
        output_dir,
        "answer_length_distribution",
    )


# ============================================================
# Main
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset",
        default="llava_665k%10",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--output_dir",
        default="analysis/sft_data",
    )

    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    setup_plot_style()

    # --------------------------------------------------------
    # Load data using original training loader.
    # --------------------------------------------------------

    full_data, sampled_data = load_data(
        args.dataset,
        args.seed,
    )

    # --------------------------------------------------------
    # Fingerprint actual sampled data.
    # --------------------------------------------------------

    fingerprint = dataset_fingerprint(sampled_data)

    print("\n========== DATASET FINGERPRINT ==========")
    print(f"SHA256: {fingerprint}")

    with open(output_dir / "dataset_info.json", "w") as f:
        json.dump({
            "dataset": args.dataset,
            "seed": args.seed,
            "full_count": len(full_data),
            "sampled_count": len(sampled_data),
            "sha256": fingerprint,
        }, f, indent=2)

    # --------------------------------------------------------
    # Analyze full and sampled datasets.
    # --------------------------------------------------------

    full_df, _ = analyze_dataset(
        full_data,
        "full dataset",
    )

    del full_data

    sampled_df, unique_image_counts = analyze_dataset(
        sampled_data,
        "sampled dataset",
    )

    # --------------------------------------------------------
    # Statistics
    # --------------------------------------------------------

    composition = analyze_composition(
        full_df,
        sampled_df,
        output_dir,
    )

    supervision = analyze_supervision(
        sampled_df,
        unique_image_counts,
        output_dir,
    )

    analyze_modality(
        sampled_df,
        output_dir,
    )

    # Save per-sample metadata.
    sampled_df.to_csv(
        output_dir / "sample_metadata.csv",
        index=False,
    )

    # Save original examples for qualitative inspection.
    save_examples(
        sampled_data,
        output_dir,
        n=10,
    )

    # --------------------------------------------------------
    # Figures
    # --------------------------------------------------------

    plot_composition(composition, output_dir)

    plot_sample_counts(composition, output_dir)

    plot_supervision(supervision, output_dir)

    plot_conversation_lengths(sampled_df, output_dir)

    plot_answer_lengths(sampled_df, output_dir)

    print("\n========== DONE ==========")
    print(f"Results saved to: {output_dir.resolve()}")


if __name__ == "__main__":
    main()