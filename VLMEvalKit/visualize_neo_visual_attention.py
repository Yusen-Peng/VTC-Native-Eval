"""Visualize NEO last-prompt-token-to-visual attention.

Attention criterion follows FastV:
    Average attention across heads, using the last prompt token
    as the query and visual tokens as keys.

Stages:
    1. LLM layer 1
    2. LLM layer 2

Outputs:
    1. Spatial attention heatmaps (4 columns x 2 rows).

Usage:
    python visualize_neo_visual_attention.py
"""

import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import torch

import visualize_neo_drip as shared
import visualize_neo_llm_drip as llm_viz


IMAGE_DIR = "/users/PAS2912/yusenpeng/VTC-Eval/VLMEvalKit/image_examples"

STAGE_NAMES = (
    ("layer1", "LLM layer 1"),
    ("layer2", "LLM layer 2"),
)


# ============================================================
# Attention capture
# ============================================================

class VisualAttentionCapture:
    """Capture FastV-style attention during prefill.

    The decoder pre-hook enables keep_attn after Qwen3Model
    has assigned its default value.

    The decoder forward hook extracts the final query row,
    averages across heads, and selects visual keys.

    Attention is captured before LLM-stage compression.
    """

    def __init__(self, model):

        self.scores = {}
        self.visual_mass = {}
        self.visual_mask = None
        self.handles = []

        language_model = model.language_model

        if hasattr(language_model, "get_base_model"):
            language_model = language_model.get_base_model()

        qwen = language_model.model

        # Capture original visual-token positions.
        self.handles.append(
            qwen.register_forward_pre_hook(
                self._qwen_pre_hook,
                with_kwargs=True,
            )
        )

        # Capture attention from all decoder layers.
        print(f"🎧🎧🎧 we have {len(qwen.layers)} LLM decoder layers!", flush=True)
        for layer_idx in range(len(qwen.layers)):

            layer = qwen.layers[layer_idx]

            self.handles.append(
                layer.register_forward_pre_hook(
                    self._make_attention_pre_hook(layer_idx + 1)
                )
            )

            self.handles.append(
                layer.register_forward_hook(
                    self._make_attention_hook(layer_idx + 1)
                )
            )

    def _qwen_pre_hook(self, module, args, kwargs):

        mask = kwargs.get("visual_mask")

        if mask is not None and self.visual_mask is None:

            self.visual_mask = (
                mask.detach().bool().reshape(-1).cpu()
            )

            if self.visual_mask[-1]:
                raise RuntimeError(
                    "The final prompt token is visual. "
                    "Expected a nonvisual final query token."
                )

    def _make_attention_pre_hook(self, layer_idx):

        key = f"layer{layer_idx}"

        def hook(module, args):

            if key in self.scores:
                return

            if self.visual_mask is None:
                return

            hidden_states = args[0]

            # Prefill only.
            if hidden_states.shape[1] <= 1:
                return

            if hidden_states.shape[1] != self.visual_mask.numel():
                raise RuntimeError(
                    f"{key}: unexpected sequence length "
                    f"{hidden_states.shape[1]}, expected "
                    f"{self.visual_mask.numel()}."
                )

            # Override Qwen3Model.forward's assignment.
            module.keep_attn = True

        return hook

    def _make_attention_hook(self, layer_idx):

        key = f"layer{layer_idx}"

        def hook(module, args, output):

            if key in self.scores:
                return

            if self.visual_mask is None:
                return

            hidden_states = args[0]

            if hidden_states.shape[1] <= 1:
                return

            attn = getattr(module, "last_attn", None)

            if attn is None:
                raise RuntimeError(
                    f"{key}: decoder_layer.last_attn is None. "
                    "Check whether keep_attn=True enables "
                    "attention weight extraction."
                )

            # Expected shape: [1, H, L, L].
            if attn.ndim != 4 or attn.shape[0] != 1:
                raise RuntimeError(
                    f"{key}: unexpected attention shape "
                    f"{tuple(attn.shape)}."
                )

            seq_len = self.visual_mask.numel()

            if attn.shape[-2:] != (seq_len, seq_len):
                raise RuntimeError(
                    f"{key}: attention shape mismatch: "
                    f"{tuple(attn.shape)}, expected "
                    f"[1, H, {seq_len}, {seq_len}]."
                )

            # Exact FastV importance computation.
            #
            # [1, H, L, L]
            # -> [H, L]
            # -> [L]
            #
            # Convert only the final query row to FP32.
            scores = attn[0, :, -1, :].float().mean(dim=0)

            mask = self.visual_mask.to(scores.device)

            visual_scores = scores[mask]

            if not torch.isfinite(visual_scores).all():
                raise RuntimeError(
                    f"{key}: non-finite attention weights."
                )

            self.scores[key] = (
                visual_scores.detach().cpu().numpy()
            )

            # Absolute attention mass allocated to visual tokens.
            self.visual_mass[key] = float(
                visual_scores.sum().item()
            )

            # We use the FixedPooling compressor during analysis,
            # so no downstream compressor needs last_attn.
            module.last_attn = None
            module.keep_attn = False

        return hook

    def close(self):

        for handle in self.handles:
            handle.remove()

        self.handles.clear()


# ============================================================
# Attention extraction
# ============================================================

@torch.no_grad()
def extract_attention(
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

    capture = VisualAttentionCapture(model)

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

    missing = [
        key for key, _ in STAGE_NAMES
        if key not in capture.scores
    ]

    if missing:
        raise RuntimeError(
            f"Missing attention scores: {missing}."
        )

    factor = model.vision_model.embeddings.downsample_factor

    height = int(grid_hw[0, 0].item()) // factor
    width = int(grid_hw[0, 1].item()) // factor

    expected_tokens = height * width

    for key, _ in STAGE_NAMES:

        scores = capture.scores[key]

        if scores.size != expected_tokens:
            raise RuntimeError(
                f"{key}: {scores.size} visual tokens, "
                f"expected {expected_tokens} "
                f"({height} x {width})."
            )

    return (
        capture.scores,
        capture.visual_mass,
        height,
        width,
    )


def print_attention_statistics(key, scores, visual_mass):

    print(
        f"  {key}: "
        f"mean={scores.mean():.8f} "
        f"std={scores.std():.8f} "
        f"min={scores.min():.8f} "
        f"max={scores.max():.8f} "
        f"visual_mass={visual_mass:.6f}",
        flush=True,
    )


# ============================================================
# Color limits
# ============================================================

def color_limits(arrays, robust=False):

    values = np.concatenate([
        x.reshape(-1) for x in arrays
    ])

    # Attention weights are nonnegative.
    vmin = 0.0

    if robust:
        vmax = float(np.percentile(values, 99))
    else:
        vmax = float(values.max())

    vmax = max(vmax, 1e-12)

    return vmin, vmax


# ============================================================
# Figure 1: Spatial attention heatmaps
# ============================================================

def plot_spatial_attention(
    results,
    output_dir,
    robust_color=False,
):

    n_images = len(results)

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

    for image_idx, result in enumerate(results):

        name = result["name"]
        height = result["height"]
        width = result["width"]

        attention_maps = [
            result["scores"][key].reshape(height, width)
            for key, _ in STAGE_NAMES
        ]

        # Shared absolute scale within each image.
        vmin, vmax = color_limits(
            attention_maps,
            robust=robust_color,
        )

        row = image_idx // images_per_row

        col_start = (
            image_idx % images_per_row
        ) * stages_per_image

        image_axes = []

        for stage_idx, ((key, label), attention_map) in enumerate(
            zip(STAGE_NAMES, attention_maps)
        ):

            ax = axes[row, col_start + stage_idx]

            image_axes.append(ax)

            im = ax.imshow(
                attention_map,
                cmap="viridis",
                vmin=vmin,
                vmax=vmax,
                interpolation="nearest",
                aspect="equal",
                origin="upper",
            )

            ax.set_title(
                f"{name}\n{label}",
                fontsize=11,
            )

            ax.set_xlabel(
                "Horizontal patch position",
                fontsize=9,
            )

            if stage_idx == 0:

                ax.set_ylabel(
                    "Vertical patch position",
                    fontsize=9,
                )

            ax.tick_params(labelsize=8)

        fig.colorbar(
            im,
            ax=image_axes,
            location="right",
            fraction=0.025,
            pad=0.015,
            label="Attention weight",
            extend="max" if robust_color else "neither",
        )

    # Hide unused panels.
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

    fig.suptitle(
        "NEO last-prompt-token-to-visual attention\n"
        "Head-averaged attention at LLM layers 1 and 2",
        fontsize=15,
    )

    suffix = "_robust" if robust_color else ""

    layer_numbers = "_vs_".join(
        label.rsplit(" ", 1)[-1]
        for _, label in STAGE_NAMES
    )

    out_path = os.path.join(
        output_dir,
        f"NEO_visual_attention_spatial_"
        f"{n_images}images{suffix}_layers_{layer_numbers}.png",
    )

    fig.savefig(
        out_path,
        dpi=220,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(f"Saved: {out_path}", flush=True)



# ============================================================
# Figure 2: Layer-wise average visual attention
# ============================================================

def plot_layerwise_attention(results, output_dir):

    fig, ax = plt.subplots(
        figsize=(12, 5),
        constrained_layout=True,
    )

    for result in results:

        scores = result["scores"]

        # Sort layers numerically, not lexicographically.
        layer_keys = sorted(
            scores.keys(),
            key=lambda key: int(key.removeprefix("layer")),
        )

        layer_numbers = [
            int(key.removeprefix("layer"))
            for key in layer_keys
        ]

        # Average attention weight across all visual tokens.
        mean_attention = [
            scores[key].mean()
            for key in layer_keys
        ]

        ax.plot(
            layer_numbers,
            mean_attention,
            marker="o",
            markersize=3,
            linewidth=1.8,
            label=result["name"],
        )

    ax.set_xlabel("LLM decoder layer", fontsize=12)

    ax.set_ylabel(
        "Average visual-token attention weight",
        fontsize=12,
    )

    ax.set_title(
        "NEO layer-wise last-prompt-token-to-visual attention",
        fontsize=14,
    )

    max_layer = max(
        int(key.removeprefix("layer"))
        for result in results
        for key in result["scores"]
    )

    ax.set_xticks(
        [1] + list(range(5, max_layer + 1, 5))
    )

    ax.set_xlim(1, max_layer)
    ax.set_ylim(bottom=0)

    ax.ticklabel_format(
        axis="y",
        style="sci",
        scilimits=(0, 0),
    )

    ax.grid(
        linestyle="--",
        alpha=0.3,
    )

    ax.legend(fontsize=11)

    out_path = os.path.join(
        output_dir,
        f"NEO_visual_attention_layerwise_{len(results)}images.png",
    )

    fig.savefig(
        out_path,
        dpi=220,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(f"Saved: {out_path}", flush=True)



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
        "--num_images",
        type=int,
        default=4,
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

    parser.add_argument(
        "--robust_color",
        action="store_true",
        help="Use the 99th percentile as the color maximum.",
    )

    args = parser.parse_args()

    if args.num_images < 1:

        raise ValueError("--num_images must be at least 1")

    if args.compression_layer != 2:

        raise ValueError(
            "Use --compression_layer 2 for this analysis."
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
            f"Loaded LoRA adapter: {args.adapter_path}",
            flush=True,
        )

    else:

        print(
            "Using base NEO-SFT (no trained LoRA adapter).",
            flush=True,
        )

    model.eval()

    # ========================================================
    # Disable ALL LLM-stage compression for attention analysis
    # ========================================================
    language_model = model.language_model
    if hasattr(language_model, "get_base_model"):
        language_model = language_model.get_base_model()
    qwen = language_model.model
    qwen.llm_compressor = None

    print(
        "LLM-stage compression disabled. "
        "All decoder layers retain the full token sequence.",
        flush=True,
    )

    os.makedirs(args.output_dir, exist_ok=True)

    results = []

    # ========================================================
    # Extract visual attention
    # ========================================================

    for image_idx, image_path in enumerate(image_paths):

        name = os.path.splitext(
            os.path.basename(image_path)
        )[0]

        print(
            f"\n[{image_idx + 1}/{len(image_paths)}] {name}",
            flush=True,
        )

        scores, visual_mass, height, width = extract_attention(
            model,
            tokenizer,
            image_path,
            args.prompt,
            args.min_pixels,
            args.max_pixels,
        )

        print(
            f"  grid={height}x{width}, "
            f"total={height * width}",
            flush=True,
        )

        for key, _ in STAGE_NAMES:

            print_attention_statistics(
                key,
                scores[key],
                visual_mass[key],
            )

        results.append({
            "name": name,
            "height": height,
            "width": width,
            "scores": scores,
            "visual_mass": visual_mass,
        })

    # ========================================================
    # Plot figures
    # ========================================================

    plot_spatial_attention(
        results,
        args.output_dir,
        robust_color=args.robust_color,
    )
    plot_layerwise_attention(
        results,
        args.output_dir,
    )

if __name__ == "__main__":
    main()
