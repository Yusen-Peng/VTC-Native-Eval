"""Visualize NEO visual-token cosine similarity at two representation stages.

Stages (same visual-token positions, before LLMDRIP pooling):
    1. Post vision encoder
    2. Post Qwen3 decoder layer 2

Layout:
    DocVQA encoder | DocVQA LLM | Dog encoder    | Dog LLM
    Pancake encoder| Pancake LLM| Skiing encoder | Skiing LLM

Usage: 

python visualize_neo_spatial_similarity.py --num_tokens 4096
"""

import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

import visualize_neo_drip as shared
import visualize_neo_llm_drip as llm_viz


IMAGE_DIR = "/users/PAS2912/yusenpeng/VTC-Eval/VLMEvalKit/image_examples"


# ============================================================
# Feature capture
# ============================================================

class SpatialFeatureCapture:
    """Capture vision encoder and second Qwen3 layer outputs.

    Hooks execute during the model's normal chat() prefill.

    The layer-2 output hook runs BEFORE the LLMDRIP compressor,
    which is invoked by Qwen3Model.forward after the layer-2
    forward call returns.
    """

    def __init__(self, model):
        self.features = {}
        self.visual_mask = None
        self.handles = []

        language_model = model.language_model

        if hasattr(language_model, "get_base_model"):
            language_model = language_model.get_base_model()

        qwen = language_model.model

        # Post vision encoder.
        self.handles.append(
            model.vision_model.register_forward_hook(
                self._vision_hook
            )
        )

        # Capture visual token positions during prefill.
        self.handles.append(
            qwen.register_forward_pre_hook(
                self._qwen_pre_hook,
                with_kwargs=True,
            )
        )

        # Post second LLM layer, before compression.
        self.handles.append(
            qwen.layers[1].register_forward_hook(
                self._layer2_hook
            )
        )

    def _vision_hook(self, module, args, output):
        if "encoder" in self.features:
            return

        x = output.last_hidden_state

        if x.ndim == 3:
            if x.shape[0] != 1:
                raise RuntimeError(
                    f"Unexpected vision batch shape {tuple(x.shape)}"
                )
            x = x[0]

        if x.ndim != 2:
            raise RuntimeError(
                f"Unexpected vision feature shape {tuple(x.shape)}"
            )

        self.features["encoder"] = x.detach().float().cpu()

    def _qwen_pre_hook(self, module, args, kwargs):
        mask = kwargs.get("visual_mask")

        # Prefill only.
        if mask is not None and self.visual_mask is None:
            self.visual_mask = (
                mask.detach().bool().reshape(-1).cpu()
            )

    def _layer2_hook(self, module, args, output):
        if "layer2" in self.features:
            return

        if self.visual_mask is None:
            return

        x = output[0] if isinstance(output, tuple) else output

        if x.ndim != 3 or x.shape[0] != 1:
            raise RuntimeError(
                f"Unexpected layer2 shape: {tuple(x.shape)}"
            )

        if x.shape[1] != self.visual_mask.numel():
            raise RuntimeError(
                f"layer2 prefill mask mismatch: "
                f"hidden={x.shape[1]}, "
                f"mask={self.visual_mask.numel()}"
            )

        mask = self.visual_mask.to(x.device)

        self.features["layer2"] = (
            x[0, mask].detach().float().cpu()
        )

    def close(self):
        for handle in self.handles:
            handle.remove()

        self.handles.clear()


# ============================================================
# Feature extraction
# ============================================================

@torch.no_grad()
def extract_features(
    model,
    tokenizer,
    image_path,
    prompt,
    min_pixels,
    max_pixels,
):
    _, pixel_values, grid_hw = shared.prepare_neo_image(
        image_path,
        model,
        min_pixels=min_pixels,
        max_pixels=max_pixels,
    )

    capture = SpatialFeatureCapture(model)

    try:
        model.chat(
            tokenizer=tokenizer,
            pixel_values=pixel_values,
            question=prompt,
            generation_config={
                "max_new_tokens": 1,
                "do_sample": False,
            },
            grid_hw=grid_hw,
        )
    finally:
        capture.close()

    expected_keys = ("encoder", "layer2")

    missing = [
        key for key in expected_keys
        if key not in capture.features
    ]

    if missing:
        raise RuntimeError(
            f"Missing captured features {missing}. "
            "Check LLMDRIP initialization and whether generate() "
            "passes visual_mask into Qwen3Model.forward."
        )

    factor = model.vision_model.embeddings.downsample_factor

    height = int(grid_hw[0, 0].item()) // factor
    width = int(grid_hw[0, 1].item()) // factor

    expected_tokens = height * width

    for key in expected_keys:
        x = capture.features[key]

        if x.shape[0] != expected_tokens:
            raise RuntimeError(
                f"{key}: {x.shape[0]} tokens, expected "
                f"{expected_tokens} ({height} x {width})."
            )

    return capture.features, height, width


# ============================================================
# Cosine similarity
# ============================================================

def cosine_similarity_matrix(features, indices):
    """Exact pairwise cosine similarity (not PCA or t-SNE)."""

    x = F.normalize(
        features[indices].float(),
        p=2,
        dim=-1,
        eps=1e-12,
    )

    return (x @ x.T).clamp(-1, 1).numpy()


def color_limits(matrices):
    """Shared robust color scale for both stages of one image.

    Exclude the unit diagonal when estimating color limits.
    """

    n = matrices[0].shape[0]

    offdiag = ~np.eye(n, dtype=bool)

    values = np.concatenate([
        matrix[offdiag]
        for matrix in matrices
    ])

    if values.size == 0:
        return -1.0, 1.0

    lo, hi = np.percentile(values, [1, 99])

    if hi - lo < 1e-5:
        center = float((lo + hi) / 2)

        return (
            max(-1.0, center - 0.01),
            min(1.0, center + 0.01),
        )

    return (
        float(max(-1.0, lo)),
        float(min(1.0, hi)),
    )


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model_base",
        default=shared.MODEL_BASE,
    )
    parser.add_argument(
        "--llm_drip_path",
        default=llm_viz.DEFAULT_CHECKPOINT,
    )
    parser.add_argument(
        "--adapter_path",
        default=None,
    )
    parser.add_argument(
        "--compression_ratio",
        type=float,
        default=0.5,
    )
    parser.add_argument(
        "--compression_layer",
        type=int,
        default=2,
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.1,
    )
    parser.add_argument(
        "--prompt",
        default="Describe this image.",
    )
    parser.add_argument(
        "--image_dir",
        default=IMAGE_DIR,
    )
    parser.add_argument(
        "--num_tokens",
        type=int,
        default=256,
    )
    parser.add_argument(
        "--num_images",
        type=int,
        default=4,
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )
    parser.add_argument(
        "--min_pixels",
        type=int,
        default=shared.MIN_PIXELS,
    )
    parser.add_argument(
        "--max_pixels",
        type=int,
        default=shared.MAX_PIXELS,
    )
    parser.add_argument(
        "--output_dir",
        default=shared.OUTPUT_DIR,
    )

    args = parser.parse_args()

    if args.num_tokens < 2:
        raise ValueError("--num_tokens must be at least 2")

    if args.num_images < 1:
        raise ValueError("--num_images must be at least 1")

    if args.compression_layer != 2:
        raise ValueError(
            "This script captures features before layer-2 "
            "compression; use --compression_layer 2"
        )

    # ========================================================
    # Load images
    # ========================================================

    image_paths = [
        os.path.join(args.image_dir, name)
        for name in sorted(os.listdir(args.image_dir))
        if name.lower().endswith(shared.IMAGE_EXTENSIONS)
    ][:args.num_images]

    if not image_paths:
        raise ValueError(
            f"No images found in {args.image_dir}"
        )

    # ========================================================
    # Load model
    # ========================================================

    model, tokenizer = llm_viz.build_model(
        args.model_base,
        args.llm_drip_path,
        args.compression_ratio,
        args.compression_layer,
        args.temperature,
    )

    if args.adapter_path:
        from peft import PeftModel

        model.language_model = PeftModel.from_pretrained(
            model.language_model,
            args.adapter_path,
            is_trainable=False,
        )

        print(
            f"Loaded trained LoRA adapter: {args.adapter_path}",
            flush=True,
        )

    else:
        print(
            "Using base NEO-SFT (no trained LoRA adapter).",
            flush=True,
        )

    model.eval()

    # ========================================================
    # Initialize figure
    # ========================================================

    os.makedirs(args.output_dir, exist_ok=True)

    n_images = len(image_paths)

    images_per_row = 2
    stages_per_image = 2

    n_rows = (
        n_images + images_per_row - 1
    ) // images_per_row

    n_cols = images_per_row * stages_per_image

    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(18, 4.5 * n_rows),
        squeeze=False,
        constrained_layout=True,
    )

    rng = np.random.default_rng(args.seed)

    stage_names = (
        ("encoder", "Post vision encoder"),
        ("layer2", "Post LLM layer 2"),
    )

    # ========================================================
    # Process each image
    # ========================================================

    for image_idx, image_path in enumerate(image_paths):

        name = os.path.splitext(
            os.path.basename(image_path)
        )[0]

        print(
            f"[{image_idx + 1}/{n_images}] {name}",
            flush=True,
        )

        features, height, width = extract_features(
            model,
            tokenizer,
            image_path,
            args.prompt,
            args.min_pixels,
            args.max_pixels,
        )

        n_tokens = features["encoder"].shape[0]

        # Same sampled positions, sorted in raster order,
        # for both representation stages.
        indices = np.sort(
            rng.choice(
                n_tokens,
                size=min(args.num_tokens, n_tokens),
                replace=False,
            )
        )

        matrices = [
            cosine_similarity_matrix(features[key], indices)
            for key, _ in stage_names
        ]

        vmin, vmax = color_limits(matrices)

        # ----------------------------------------------------
        # Locate adjacent subplot pair
        # ----------------------------------------------------

        row = image_idx // images_per_row

        col_start = (
            image_idx % images_per_row
        ) * stages_per_image

        image_axes = []

        # ----------------------------------------------------
        # Plot both representation stages
        # ----------------------------------------------------

        for stage_idx, ((key, stage_label), matrix) in enumerate(
            zip(stage_names, matrices)
        ):
            col = col_start + stage_idx

            ax = axes[row, col]
            image_axes.append(ax)

            im = ax.imshow(
                matrix,
                cmap="viridis",
                vmin=vmin,
                vmax=vmax,
                interpolation="nearest",
                aspect="equal",
                origin="upper",
            )

            ax.set_title(
                f"{name}\n{stage_label}",
                fontsize=11,
            )

            ax.set_xlabel(
                "Visual token index",
                fontsize=9,
            )

            if stage_idx == 0:
                ax.set_ylabel(
                    "Visual token index",
                    fontsize=9,
                )

            ax.tick_params(labelsize=8)

            # Off-diagonal cosine similarity statistics.
            non_diag = matrix[
                ~np.eye(matrix.shape[0], dtype=bool)
            ]

            if non_diag.size > 0:
                print(
                    f"  {key}: "
                    f"mean_cos_offdiag={non_diag.mean():.5f} "
                    f"std={non_diag.std():.5f} "
                    f"min={non_diag.min():.5f} "
                    f"max={non_diag.max():.5f}",
                    flush=True,
                )

        # ----------------------------------------------------
        # Shared colorbar for each image pair
        # ----------------------------------------------------

        fig.colorbar(
            im,
            ax=image_axes,
            location="right",
            fraction=0.025,
            pad=0.015,
            label="Cosine similarity",
        )

        print(
            f"  grid={height}x{width}, "
            f"total={n_tokens}, "
            f"sampled={len(indices)}, "
            f"shared_clim=[{vmin:.4f}, {vmax:.4f}]",
            flush=True,
        )

    # ========================================================
    # Hide unused panels
    # ========================================================

    for image_idx in range(
        n_images,
        n_rows * images_per_row,
    ):
        row = image_idx // images_per_row

        col_start = (
            image_idx % images_per_row
        ) * stages_per_image

        for stage_idx in range(stages_per_image):
            axes[row, col_start + stage_idx].axis("off")

    # ========================================================
    # Save figure
    # ========================================================

    fig.suptitle(
        "NEO visual-token cosine similarity: "
        "encoder vs LLM layer 2\n"
        "Identical sampled positions within each image",
        fontsize=15,
    )

    filename = (
        f"NEO_spatial_similarity_layer2_"
        f"{n_images}images_"
        f"{args.num_tokens}tokens_4col.png"
    )

    out_path = os.path.join(
        args.output_dir,
        filename,
    )

    fig.savefig(
        out_path,
        dpi=220,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(f"Saved: {out_path}", flush=True)


if __name__ == "__main__":
    main()
