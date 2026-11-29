"""Visualize NEO visual-token L2 norms across representation stages.

Stages (before LLMDRIP pooling):
    1. Post vision encoder
    2. Post Qwen3 decoder layer 1
    3. Post Qwen3 decoder layer 2

Outputs:
    1. Spatial norm heatmaps (4 columns x 2 rows)
       Encoder vs LLM layer 2.

    2. Norm distribution boxplots (2 columns x 2 rows)
       Encoder vs LLM layer 1 vs LLM layer 2.

All visual tokens are included. No sampling is necessary.

Usage:
    python visualize_neo_token_norms.py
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
    ("encoder", "Post vision encoder"),
    ("layer1", "Post LLM layer 1"),
    ("layer2", "Post LLM layer 2"),
)


# ============================================================
# Feature capture
# ============================================================

class NormFeatureCapture:
    """Capture visual features before LLMDRIP compression."""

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

        # Post LLM layer 1.
        self.handles.append(
            qwen.layers[0].register_forward_hook(
                self._make_layer_hook(1)
            )
        )

        # Post LLM layer 2, before LLMDRIP pooling.
        self.handles.append(
            qwen.layers[1].register_forward_hook(
                self._make_layer_hook(2)
            )
        )

    def _vision_hook(self, module, args, output):

        if "encoder" in self.features:
            return

        x = output.last_hidden_state

        if x.ndim == 3:
            if x.shape[0] != 1:
                raise RuntimeError(
                    f"Unexpected vision batch shape: "
                    f"{tuple(x.shape)}"
                )

            x = x[0]

        if x.ndim != 2:
            raise RuntimeError(
                f"Unexpected vision feature shape: "
                f"{tuple(x.shape)}"
            )

        self.features["encoder"] = (
            x.detach().float().cpu()
        )

    def _qwen_pre_hook(self, module, args, kwargs):

        mask = kwargs.get("visual_mask")

        # Prefill only.
        if mask is not None and self.visual_mask is None:
            self.visual_mask = (
                mask.detach().bool().reshape(-1).cpu()
            )

    def _make_layer_hook(self, layer_idx):

        key = f"layer{layer_idx}"

        def hook(module, args, output):

            if key in self.features:
                return

            if self.visual_mask is None:
                return

            x = output[0] if isinstance(output, tuple) else output

            if x.ndim != 3 or x.shape[0] != 1:
                raise RuntimeError(
                    f"Unexpected {key} shape: "
                    f"{tuple(x.shape)}"
                )

            if x.shape[1] != self.visual_mask.numel():
                raise RuntimeError(
                    f"{key} prefill mask mismatch: "
                    f"hidden={x.shape[1]}, "
                    f"mask={self.visual_mask.numel()}"
                )

            mask = self.visual_mask.to(x.device)

            self.features[key] = (
                x[0, mask].detach().float().cpu()
            )

        return hook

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

    capture = NormFeatureCapture(model)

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

    expected_keys = (
        "encoder",
        "layer1",
        "layer2",
    )

    missing = [
        key for key in expected_keys
        if key not in capture.features
    ]

    if missing:
        raise RuntimeError(
            f"Missing captured features: {missing}. "
            "Check whether generate() passes visual_mask "
            "into Qwen3Model.forward."
        )

    factor = model.vision_model.embeddings.downsample_factor

    height = int(grid_hw[0, 0].item()) // factor
    width = int(grid_hw[0, 1].item()) // factor

    expected_tokens = height * width

    for key in expected_keys:

        x = capture.features[key]

        if x.shape[0] != expected_tokens:
            raise RuntimeError(
                f"{key}: {x.shape[0]} tokens, "
                f"expected {expected_tokens} "
                f"({height} x {width})."
            )

        if not torch.isfinite(x).all():
            raise RuntimeError(
                f"Non-finite features detected in {key}."
            )

    feature_dims = {
        key: capture.features[key].shape[-1]
        for key in expected_keys
    }

    if len(set(feature_dims.values())) != 1:
        raise RuntimeError(
            f"Feature dimensions differ across stages: "
            f"{feature_dims}. "
            "Raw L2 norms would not be directly comparable."
        )

    return capture.features, height, width


# ============================================================
# Norm computation
# ============================================================

def compute_token_norms(features):
    """Compute one L2 norm per visual token.

    Input:
        features: [N, D]

    Output:
        norms: [N]
    """

    return torch.linalg.vector_norm(
        features.float(),
        ord=2,
        dim=-1,
    ).numpy()


def print_norm_statistics(key, norms):

    mean = norms.mean()
    std = norms.std()

    cv = std / max(mean, 1e-12)

    print(
        f"  {key:8s}: "
        f"mean={mean:.4f} "
        f"median={np.median(norms):.4f} "
        f"std={std:.4f} "
        f"min={norms.min():.4f} "
        f"max={norms.max():.4f} "
        f"CV={cv:.4f}",
        flush=True,
    )


# ============================================================
# Color scale
# ============================================================

def color_limits(norm_arrays, robust=False):
    """Shared color scale across stages of the same image.

    Default:
        Exact minimum and maximum.

    Optional robust mode:
        1st and 99th percentiles.
    """

    values = np.concatenate([
        norms.reshape(-1)
        for norms in norm_arrays
    ])

    if robust:
        lo, hi = np.percentile(values, [1, 99])
    else:
        lo, hi = values.min(), values.max()

    if hi - lo < 1e-8:
        hi = lo + 1e-8

    return float(lo), float(hi)


# ============================================================
# Spatial norm heatmaps
# ============================================================

def plot_spatial_norms(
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

    stages = (
        ("encoder", "Post vision encoder"),
        ("layer2", "Post LLM layer 2"),
    )

    for image_idx, result in enumerate(results):

        name = result["name"]
        height = result["height"]
        width = result["width"]
        norms = result["norms"]

        norm_maps = [
            norms[key].reshape(height, width)
            for key, _ in stages
        ]

        # Same color scale within each image pair.
        vmin, vmax = color_limits(
            norm_maps,
            robust=robust_color,
        )

        row = image_idx // images_per_row

        col_start = (
            image_idx % images_per_row
        ) * stages_per_image

        image_axes = []

        for stage_idx, ((key, label), norm_map) in enumerate(
            zip(stages, norm_maps)
        ):

            ax = axes[row, col_start + stage_idx]

            image_axes.append(ax)

            im = ax.imshow(
                norm_map,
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
            label="L2 norm",
            extend="both" if robust_color else "neither",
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
        "NEO visual-token L2 norms: "
        "encoder vs LLM layer 2\n"
        "Identical spatial positions within each image",
        fontsize=15,
    )

    out_path = os.path.join(
        output_dir,
        f"NEO_token_norms_spatial_{n_images}images.png",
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
        help="Use 1st/99th percentile color limits.",
    )

    parser.add_argument(
        "--log_scale",
        action="store_true",
        help="Use logarithmic y-axis for norm boxplots.",
    )

    args = parser.parse_args()

    if args.num_images < 1:
        raise ValueError("--num_images must be at least 1")

    if args.compression_layer != 2:
        raise ValueError(
            "Use --compression_layer 2 to capture all "
            "three stages before compression."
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

    os.makedirs(
        args.output_dir,
        exist_ok=True,
    )

    results = []

    # ========================================================
    # Extract features and compute norms
    # ========================================================

    for image_idx, image_path in enumerate(image_paths):

        name = os.path.splitext(
            os.path.basename(image_path)
        )[0]

        print(
            f"\n[{image_idx + 1}/{len(image_paths)}] {name}",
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

        norms = {
            key: compute_token_norms(features[key])
            for key, _ in STAGE_NAMES
        }

        print(
            f"  grid={height}x{width}, "
            f"total={height * width}, "
            f"hidden_dim={features['encoder'].shape[-1]}",
            flush=True,
        )

        # Print absolute norm statistics.
        for key, _ in STAGE_NAMES:
            print_norm_statistics(key, norms[key])

        # Relative magnitude changes.
        encoder_mean = norms["encoder"].mean()

        for key in ("layer1", "layer2"):

            ratio = (
                norms[key].mean()
                / max(encoder_mean, 1e-12)
            )

            print(
                f"  {key}/encoder mean norm ratio: "
                f"{ratio:.4f}x",
                flush=True,
            )

        results.append({
            "name": name,
            "height": height,
            "width": width,
            "norms": norms,
        })

        del features

    # ========================================================
    # Generate figures
    # ========================================================

    plot_spatial_norms(
        results,
        args.output_dir,
        robust_color=args.robust_color,
    )

if __name__ == "__main__":
    main()