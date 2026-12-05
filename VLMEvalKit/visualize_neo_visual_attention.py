"""Visualize native NEO last-prompt-token-to-visual attention.

Attention criterion follows FastV:
    Average attention across heads, using the last prompt token
    as the query and visual tokens as keys.

python visualize_neo_visual_attention.py \
--model_base Paranioar/NEO1_0-2B-SFT \
--num_images 4 \
--layers 1 2    
"""

import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import torch
from transformers import AutoTokenizer
import visualize_neo_drip as shared
from vlmeval.vlm.neo.local_models.configuration_neo_chat import NEOChatConfig
from vlmeval.vlm.neo.local_models.modeling_neo_chat import NEOChatModel


IMAGE_DIR = "/users/PAS2912/yusenpeng/VTC-Eval/VLMEvalKit/image_examples"

STAGE_NAMES = (
    ("layer1", "LLM layer 1"),
    ("layer2", "LLM layer 2"),
)

def build_model(model_base):

    config = NEOChatConfig.from_pretrained(model_base)
    # Preserve native NEO visual-token processing.
    # Disable only additional experimental VTC.
    config.vision_config.vtc_method = "none"
    config.vision_config.compression_ratio = 1.0
    config.llm_config.llm_vtc_method = "none"
    config.llm_config.compression_ratio = 1.0
    model = NEOChatModel.from_pretrained(
        model_base,
        config=config,
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        device_map="auto",
    )
    tokenizer = AutoTokenizer.from_pretrained(model_base, trust_remote_code=True)
    model.eval()
    qwen = model.language_model.model

    if getattr(qwen, "llm_compressor", None) is not None:
        raise RuntimeError("LLM-stage compressor unexpectedly initialized.")

    print(f"\nLoaded native model: {model_base}", flush=True)
    print(f"Number of decoder layers: {len(qwen.layers)}", flush=True)
    return model, tokenizer


class VisualAttentionCapture:
    """Capture native FastV-style visual attention.

    Visual-token positions are recovered directly from the
    input token IDs, independently of the VTC infrastructure.

    Decoder hooks capture attention without modifying token
    embeddings, sequence length, or token ordering.
    """

    def __init__(self, model: NEOChatModel, expected_tokens):

        self.model = model
        self.expected_tokens = expected_tokens

        self.scores = {}
        self.visual_mass = {}
        self.visual_mask = None
        self.handles = []

        language_model = model.language_model
        qwen = language_model.model
        self.num_layers = len(qwen.layers)

        # Capture image-context token positions BEFORE visual embeddings replace their corresponding embeddings.
        embedding_module = language_model.get_input_embeddings()
        self.handles.append(
            embedding_module.register_forward_pre_hook(
                self._embedding_pre_hook,
                with_kwargs=True,
            )
        )

        # Capture attention from ALL decoder layers
        for layer_idx, layer in enumerate(qwen.layers):
            self.handles.append(
                layer.register_forward_pre_hook(
                    self._make_attention_pre_hook(
                        layer_idx + 1
                    ),
                    with_kwargs=True,
                )
            )
            self.handles.append(
                layer.register_forward_hook(self._make_attention_hook(layer_idx + 1), with_kwargs=True)
            )

    # Recover visual-token positions from original input IDs.
    def _embedding_pre_hook(self, module, args, kwargs):
        if self.visual_mask is not None:
            return
        input_ids = kwargs.get("input_ids")
        if input_ids is None and len(args) > 0:
            input_ids = args[0]
        if input_ids is None:
            return
        if not isinstance(input_ids, torch.Tensor):
            return
        if input_ids.ndim != 2:
            return
        if input_ids.shape[0] != 1:
            raise RuntimeError("Attention analysis expects batch size 1.")
        if input_ids.shape[1] <= 1:
            return

        # NEO's chat() normally initializes this token ID before constructing the multimodal embeddings.
        image_token_id = getattr(self.model,
            "img_context_token_id",
            None,
        )

        if image_token_id is None:
            raise RuntimeError(
                "model.img_context_token_id is unavailable. "
                "Check the native NEO chat() implementation."
            )

        mask = input_ids.eq(image_token_id)

        num_visual_tokens = int(mask.sum().item())

        # Ignore embedding calls unrelated to the multimodal input sequence.
        if num_visual_tokens == 0:
            return

        if num_visual_tokens != self.expected_tokens:
            raise RuntimeError(
                "Visual-token count mismatch:\n"
                f"  From input_ids: {num_visual_tokens}\n"
                f"  From image grid: {self.expected_tokens}"
            )

        self.visual_mask = mask[0].detach().bool().cpu()

        if self.visual_mask[-1]:
            raise RuntimeError(
                "The final prompt token is visual. "
                "Expected a nonvisual final query token."
            )

    # Recover decoder hidden states from positional or keyword arguments.
    @staticmethod
    def _get_hidden_states(args, kwargs):

        hidden_states = kwargs.get("hidden_states")

        if hidden_states is None and len(args) > 0:
            hidden_states = args[0]

        if hidden_states is None:
            raise RuntimeError("Unable to recover decoder hidden states.")

        return hidden_states

    # Enable attention extraction before each decoder layer.

    def _make_attention_pre_hook(self, layer_idx):

        key = f"layer{layer_idx}"

        def hook(module, args, kwargs):
            if key in self.scores:
                return
            hidden_states = self._get_hidden_states(args, kwargs)

            # Prefill only.
            if hidden_states.shape[1] <= 1:
                return

            if self.visual_mask is None:
                raise RuntimeError(
                    f"{key}: visual-token mask was not captured "
                    "from the input embedding module."
                )

            seq_len = hidden_states.shape[1]
            expected = self.visual_mask.numel()

            # Verify that no token compression occurred.
            if seq_len != expected:
                raise RuntimeError(
                    f"{key}: sequence length changed!\n"
                    f"  Current length: {seq_len}\n"
                    f"  Original length: {expected}"
                )

            # Existing local Qwen attention instrumentation.
            # This does not activate a token compressor.
            module.keep_attn = True
            module.last_attn = None

        return hook

    # Extract last-prompt-token-to-visual attention.
    def _make_attention_hook(self, layer_idx):
        key = f"layer{layer_idx}"
        def hook(module, args, kwargs, output):

            if key in self.scores:
                return

            hidden_states = self._get_hidden_states(args, kwargs)

            if hidden_states.shape[1] <= 1:
                return

            if self.visual_mask is None:
                raise RuntimeError(f"{key}: missing visual-token mask.")
            attn = getattr(module, "last_attn", None)

            if attn is None:
                raise RuntimeError(
                    f"{key}: decoder_layer.last_attn is None.\n"
                    "Check whether keep_attn=True enables "
                    "attention extraction without VTC."
                )

            try:
                # Expected shape: [B, H, Q, K].
                if attn.ndim != 4 or attn.shape[0] != 1:
                    raise RuntimeError(f"{key}: unexpected attention shape {tuple(attn.shape)}.")

                seq_len = self.visual_mask.numel()

                if attn.shape[-2:] != (seq_len, seq_len):
                    raise RuntimeError(
                        f"{key}: attention shape mismatch:\n"
                        f"  Actual: {tuple(attn.shape)}\n"
                        f"  Expected: [1, H, "
                        f"{seq_len}, {seq_len}]"
                    )

                # FastV criterion:
                #
                # [1, H, L, L]
                #     -> [H, L]
                #     -> [L]
                #
                # Last prompt token as query.
                # Average across attention heads.
                scores = (attn[0, :, -1, :].float().mean(dim=0))
                mask = self.visual_mask.to(scores.device)
                visual_scores = scores[mask]
                if visual_scores.numel() != self.expected_tokens:
                    raise RuntimeError(
                        f"{key}: unexpected number of "
                        "visual attention scores."
                    )

                if not torch.isfinite(visual_scores).all():
                    raise RuntimeError(
                        f"{key}: non-finite attention weights."
                    )

                if (visual_scores < 0).any():
                    raise RuntimeError(
                        f"{key}: negative attention weights."
                    )

                # Store only the visual-token attention vector.
                self.scores[key] = visual_scores.detach().cpu().numpy()

                # Total probability mass allocated to vision.
                self.visual_mass[key] = float(
                    visual_scores.sum().item()
                )

            finally:
                # Release the full attention matrix immediately.
                # No compressor consumes these cached weights.
                module.last_attn = None
                module.keep_attn = False

        return hook

    # Remove hooks and release cached attention.
    def close(self):

        for handle in self.handles:
            handle.remove()

        self.handles.clear()

        for layer in self.model.language_model.model.layers:
            layer.last_attn = None
            layer.keep_attn = False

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

    # Native NEO spatial downsampling remains unchanged.
    factor = model.vision_model.embeddings.downsample_factor

    height = int(grid_hw[0, 0].item()) // factor
    width = int(grid_hw[0, 1].item()) // factor

    expected_tokens = height * width

    print(
        f"Expected visual grid: {height} x {width} "
        f"({expected_tokens} tokens)",
        flush=True,
    )

    capture = VisualAttentionCapture(model=model, expected_tokens=expected_tokens)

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

    if capture.visual_mask is None:
        raise RuntimeError(
            "Failed to capture native visual-token positions "
            "from the input embedding module."
        )

    # Require successful extraction from every decoder layer
    expected_layers = [
        f"layer{i}"
        for i in range(1, capture.num_layers + 1)
    ]

    missing = [
        key for key in expected_layers
        if key not in capture.scores
    ]

    if missing:
        raise RuntimeError(
            f"Missing attention scores: {missing}"
        )

    # Validate identical visual-token count across all layers.
    for key in expected_layers:

        scores = capture.scores[key]

        if scores.size != expected_tokens:
            raise RuntimeError(
                f"{key}: {scores.size} visual tokens, "
                f"expected {expected_tokens} "
                f"({height} x {width})."
            )

    print(
        f"Successfully captured attention from "
        f"all {capture.num_layers} decoder layers.",
        flush=True,
    )

    return (
        capture.scores,
        capture.visual_mass,
        height,
        width,
    )

# ============================================================
# Attention statistics
# ============================================================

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


def sorted_layer_keys(scores):

    return sorted(
        scores.keys(),
        key=lambda key: int(key.removeprefix("layer")),
    )


# ============================================================
# Color limits
# ============================================================

def color_limits(arrays, robust=False):

    values = np.concatenate([
        x.reshape(-1)
        for x in arrays
    ])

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
    model_name,
    stage_names,
    robust_color=False,
):

    n_images = len(results)

    images_per_row = 2
    stages_per_image = len(stage_names)

    n_rows = (
        n_images + images_per_row - 1
    ) // images_per_row

    n_cols = images_per_row * stages_per_image

    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(4.5 * n_cols, 4.5 * n_rows),
        squeeze=False,
        constrained_layout=True,
    )

    for image_idx, result in enumerate(results):

        name = result["name"]
        height = result["height"]
        width = result["width"]

        attention_maps = [
            result["scores"][key].reshape(height, width)
            for key, _ in stage_names
        ]

        # Shared absolute scale across selected layers
        # for the same image.
        vmin, vmax = 0, 0.001

        row = image_idx // images_per_row

        col_start = (
            image_idx % images_per_row
        ) * stages_per_image

        image_axes = []

        for stage_idx, (
            (key, label),
            attention_map,
        ) in enumerate(zip(stage_names, attention_maps)):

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

            axes[
                row,
                col_start + stage_idx
            ].axis("off")

    layer_numbers = [
        label.rsplit(" ", 1)[-1]
        for _, label in stage_names
    ]

    fig.suptitle(
        f"{model_name}: Native visual attention\n"
        "Head-averaged last-prompt-token attention "
        f"at layers {', '.join(layer_numbers)}",
        fontsize=15,
    )

    suffix = "_robust" if robust_color else ""

    model_tag = model_name.replace("/", "_")
    layer_tag = "_vs_".join(layer_numbers)

    out_path = os.path.join(
        output_dir,
        f"{model_tag}_visual_attention_spatial_"
        f"{n_images}images{suffix}_layers_{layer_tag}.png",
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

def plot_layerwise_attention(
    results,
    output_dir,
    model_name,
):

    fig, ax = plt.subplots(
        figsize=(12, 5),
        constrained_layout=True,
    )

    for result in results:

        scores = result["scores"]

        layer_keys = sorted_layer_keys(scores)

        layer_numbers = [
            int(key.removeprefix("layer"))
            for key in layer_keys
        ]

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

    ax.set_xlabel(
        "LLM decoder layer",
        fontsize=12,
    )

    ax.set_ylabel(
        "Average visual-token attention weight",
        fontsize=12,
    )

    ax.set_title(
        f"{model_name}: Native layer-wise visual attention",
        fontsize=14,
    )

    max_layer = max(
        int(key.removeprefix("layer"))
        for result in results
        for key in result["scores"]
    )

    ax.set_xticks(
        sorted(set(
            [1, max_layer]
            + list(range(5, max_layer + 1, 5))
        ))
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

    model_tag = model_name.replace("/", "_")

    out_path = os.path.join(
        output_dir,
        f"{model_tag}_visual_attention_layerwise_"
        f"{len(results)}images.png",
    )

    fig.savefig(
        out_path,
        dpi=220,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(f"Saved: {out_path}", flush=True)


# ============================================================
# Figure 3: Layer-wise total visual attention mass
# ============================================================

def plot_layerwise_visual_mass(
    results,
    output_dir,
    model_name,
):

    fig, ax = plt.subplots(
        figsize=(12, 5),
        constrained_layout=True,
    )

    for result in results:

        visual_mass = result["visual_mass"]

        layer_keys = sorted_layer_keys(visual_mass)

        layer_numbers = [
            int(key.removeprefix("layer"))
            for key in layer_keys
        ]

        masses = [
            visual_mass[key]
            for key in layer_keys
        ]

        ax.plot(
            layer_numbers,
            masses,
            marker="o",
            markersize=3,
            linewidth=1.8,
            label=result["name"],
        )

    max_layer = max(
        int(key.removeprefix("layer"))
        for result in results
        for key in result["visual_mass"]
    )

    ax.set_xlabel(
        "LLM decoder layer",
        fontsize=12,
    )

    ax.set_ylabel(
        "Total visual attention mass",
        fontsize=12,
    )

    ax.set_title(
        f"{model_name}: Attention mass allocated to vision",
        fontsize=14,
    )

    ax.set_xticks(
        sorted(set(
            [1, max_layer]
            + list(range(5, max_layer + 1, 5))
        ))
    )

    ax.set_xlim(1, max_layer)
    ax.set_ylim(bottom=0)

    ax.grid(
        linestyle="--",
        alpha=0.3,
    )

    ax.legend(fontsize=11)

    model_tag = model_name.replace("/", "_")

    out_path = os.path.join(
        output_dir,
        f"{model_tag}_visual_attention_mass_"
        f"{len(results)}images.png",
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

    parser.add_argument(
        "--layers",
        type=int,
        nargs="+",
        default=[1, 2],
        help="Decoder layers to visualize spatially (1-indexed).",
    )

    args = parser.parse_args()

    if args.num_images < 1:
        raise ValueError(
            "--num_images must be at least 1."
        )

    if any(layer < 1 for layer in args.layers):
        raise ValueError(
            "Decoder layers must be 1-indexed."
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
    # Load original NEO model
    # ========================================================

    model, tokenizer = build_model(args.model_base)

    num_layers = len(
        model.language_model.model.layers
    )

    if max(args.layers) > num_layers:
        raise ValueError(
            f"Requested layer {max(args.layers)}, "
            f"but model only has {num_layers} layers."
        )

    stage_names = tuple(
        (f"layer{layer}", f"LLM layer {layer}")
        for layer in args.layers
    )

    os.makedirs(
        args.output_dir,
        exist_ok=True,
    )

    results = []

    # ========================================================
    # Extract native visual attention
    # ========================================================

    for image_idx, image_path in enumerate(image_paths):

        name = os.path.splitext(
            os.path.basename(image_path)
        )[0]

        print(
            f"\n{'=' * 60}\n"
            f"[{image_idx + 1}/{len(image_paths)}] {name}\n"
            f"{'=' * 60}",
            flush=True,
        )

        scores, visual_mass, height, width = extract_attention(
            model=model,
            tokenizer=tokenizer,
            image_path=image_path,
            prompt=args.prompt,
            min_pixels=args.min_pixels,
            max_pixels=args.max_pixels,
        )

        print(
            f"  grid={height}x{width}, "
            f"total={height * width}",
            flush=True,
        )

        for key in sorted_layer_keys(scores):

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
        args.model_base,
        stage_names,
        robust_color=args.robust_color,
    )
    plot_layerwise_attention(
        results,
        args.output_dir,
        args.model_base,
    )

if __name__ == "__main__":
    main()