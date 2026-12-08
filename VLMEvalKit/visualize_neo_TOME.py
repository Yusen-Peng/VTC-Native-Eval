
import argparse
import math
from pathlib import Path
from unittest.mock import patch

import matplotlib.pyplot as plt
import numpy as np
import torch

from PIL import Image

from vlmeval.config import supported_VLM
from vlmeval.vlm.neo.utils import load_image_native

import vlmeval.vlm.neo.local_models.compressors.tome as tome
from vlmeval.vlm.neo.local_models.compressors.tome import (
    ToMeCompressor,
    bipartite_soft_matching,
)


"""
cd VLMEvalKit
module load miniconda3/24.1.2-py310
conda activate neo

python visualize_neo_TOME.py \
    --image image_examples/dog.jpg \
    --model NEO-9B-SFT \
    --compression 2 \
    --merge-ratios 0.25 \
    --alpha 0.5
"""


plt.rcParams.update({
    "font.family": "serif",
    "font.size": 12,
    "figure.dpi": 150,
    "savefig.dpi": 300,
})


# ============================================================
# Trace ToMe cluster membership
# ============================================================

class TracedToMeCompressor(ToMeCompressor):

    @torch.no_grad()
    def trace(self, x):
        self.N = self._flatten_tokens(x).shape[1]

        # Each original patch initially belongs to itself.
        self.assignment = torch.arange(
            self.N, device=x.device
        )

        self.history = []
        self.record_state(self.N)

        # Execute the original ToMe implementation.
        merged_x, _, _ = super()._merge(x)

        assert merged_x.shape[1] == self.history[-1]["num_tokens"]

        return self.history

    @torch.no_grad()
    def _merge_round(self, x, size, idx, r):

        captured = {}

        def capture_matching(metric, num_remove):

            unm_idx, src_idx, dst_idx = (
                bipartite_soft_matching(metric, num_remove)
            )

            captured["src_idx"] = src_idx
            captured["dst_idx"] = dst_idx

            return unm_idx, src_idx, dst_idx

        # Intercept the actual matching results without
        # modifying the original tome.py.
        with patch.object(
            tome,
            "bipartite_soft_matching",
            new=capture_matching,
        ):
            new_x, new_size, new_idx = super()._merge_round(
                x, size, idx, r
            )

        # Convert bipartite indices to original spatial indices.
        src_native = idx[0, ::2][captured["src_idx"][0]]
        dst_native = idx[0, 1::2][captured["dst_idx"][0]]

        # Update cumulative cluster membership.
        remap = torch.arange(self.N, device=x.device)
        remap[src_native] = dst_native

        self.assignment = remap[self.assignment]

        # Verify that cluster tracking matches ToMe's token sizes.
        counts = torch.bincount(
            self.assignment,
            minlength=self.N,
        )

        assert torch.equal(
            counts[new_idx[0]],
            new_size[0, :, 0].long(),
        )

        self.record_state(new_x.shape[1])

        return new_x, new_size, new_idx

    def record_state(self, num_tokens):

        self.history.append({
            "round": len(self.history),
            "num_tokens": num_tokens,
            "assignment": (
                self.assignment.detach().cpu().numpy().copy()
            ),
        })

        print(
            f"Round {len(self.history) - 1}: "
            f"{num_tokens} tokens "
            f"({self.N / num_tokens:.2f}x)"
        )


# ============================================================
# Extract original NEO visual features
# ============================================================

@torch.inference_mode()
def extract_visual_features(args):

    print(f"Loading {args.model}...")

    vlm = supported_VLM[args.model]()
    model = vlm.model.eval()

    vision_model = model.vision_model
    embeddings = vision_model.embeddings

    patch_size = embeddings.patch_size
    downsample_factor = embeddings.downsample_factor

    parameter = next(embeddings.parameters())
    device = parameter.device
    dtype = parameter.dtype

    pixel_values, grid_hw = load_image_native(
        args.image,
        patch_size=patch_size,
        downsample_ratio=1.0 / downsample_factor,
        min_pixels=args.min_pixels,
        max_pixels=args.max_pixels,
    )

    pixel_values = pixel_values.to(
        device=device,
        dtype=dtype,
    )

    grid_hw = grid_hw.to(device)

    output = vision_model(
        pixel_values=pixel_values,
        grid_hw=grid_hw,
    )

    features = output.last_hidden_state

    h = int(grid_hw[0, 0].item()) // downsample_factor
    w = int(grid_hw[0, 1].item()) // downsample_factor

    d = features.shape[-1]
    features = features.reshape(-1, d)

    assert features.shape[0] == h * w, (
        f"Expected {h * w} original visual tokens, "
        f"got {features.shape[0]}"
    )

    features = features.reshape(1, h, w, d)

    image = Image.open(args.image).convert("RGB")

    image = image.resize(
        (
            w * patch_size * downsample_factor,
            h * patch_size * downsample_factor,
        ),
        Image.Resampling.BICUBIC,
    )

    print(f"Visual grid: {h} x {w}")
    print(f"Visual tokens: {h * w}")
    print(f"Hidden dimension: {d}")

    return image, features, h, w


# ============================================================
# Construct compressor with matched token budget
# ============================================================

def build_tracer(compression, merge_ratio, n):

    valid_targets = {
        max(1, math.floor(n / compression)),
        max(1, math.ceil(n / compression)),
    }

    for internal_ratio in [1.0 / compression, compression]:

        try:
            compressor = TracedToMeCompressor(
                compression_ratio=internal_ratio,
                max_merge_ratio=merge_ratio,
            )

            if compressor._get_target_num_tokens(n) in valid_targets:
                return compressor

        except (ValueError, AssertionError):
            continue

    raise RuntimeError("Unable to match target token budget.")


# ============================================================
# Visualize progressive cluster membership
# ============================================================

def plot_cluster_progression(
    image,
    history,
    h,
    w,
    merge_ratio,
    alpha,
    output_path,
):

    N = h * w

    # Stable cluster colors across all merging rounds.
    rng = np.random.default_rng(42)
    palette = rng.uniform(0.05, 0.95, size=(N, 3))

    num_panels = len(history)

    # Horizontal progression, wrapping for longer sequences.
    ncols = min(4, num_panels)
    nrows = math.ceil(num_panels / ncols)

    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(4.5 * ncols, 4.5 * nrows),
        squeeze=False,
    )

    axes = axes.flatten()

    for ax, state in zip(axes, history):

        round_id = state["round"]
        num_tokens = state["num_tokens"]
        assignment = state["assignment"]

        # Show original image at FULL opacity.
        ax.imshow(
            image,
            extent=(0, w, h, 0),
        )

        if round_id > 0:

            # Original patch count per cluster.
            cluster_sizes = np.bincount(
                assignment,
                minlength=N,
            )

            # Every patch in the same cluster gets the same color.
            rgb = palette[assignment]

            # Only highlight clusters containing merged tokens.
            # Unmerged singleton patches remain transparent.
            opacity = np.where(
                cluster_sizes[assignment] > 1,
                alpha,
                0.0,
            )

            rgba = np.concatenate(
                [rgb, opacity[:, None]],
                axis=-1,
            ).reshape(h, w, 4)

            ax.imshow(
                rgba,
                interpolation="nearest",
                extent=(0, w, h, 0),
            )

        title = (
            "Original Image"
            if round_id == 0
            else f"Round {round_id}"
        )

        ax.set_title(
            f"{title}\n"
            f"{num_tokens} tokens ({N / num_tokens:.2f}×)",
            fontsize=12,
            fontweight="bold",
        )

        ax.axis("off")

    # Hide unused panels.
    for ax in axes[num_panels:]:
        ax.axis("off")

    fig.suptitle(
        f"Progressive ToMe Merging "
        f"($r_{{max}}={merge_ratio}$)",
        fontsize=12,
        fontweight="bold",
    )

    fig.tight_layout()

    fig.savefig(
        output_path,
        bbox_inches="tight",
        pad_inches=0.1,
    )

    plt.close(fig)

    print(f"Saved: {output_path}")


# ============================================================
# Main
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--image", required=True)
    parser.add_argument("--model", default="NEO-9B-SFT")
    parser.add_argument("--compression", type=float, default=2.0)

    parser.add_argument(
        "--merge-ratios",
        type=float,
        nargs="+",
        default=[0.25],
    )

    parser.add_argument("--alpha", type=float, default=0.30)
    parser.add_argument("--min-pixels", type=int, default=65536)
    parser.add_argument("--max-pixels", type=int, default=4194304)
    parser.add_argument("--output-dir", default="tome_analysis")

    args = parser.parse_args()

    assert args.compression > 1
    assert 0 <= args.alpha <= 1
    assert all(0 < r <= 0.5 for r in args.merge_ratios)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Extract original features only ONCE.
    image, features, h, w = extract_visual_features(args)

    final_counts = []

    for merge_ratio in args.merge_ratios:

        print("\n" + "=" * 60)
        print(f"ToMe max_merge_ratio = {merge_ratio}")
        print("=" * 60)

        compressor = build_tracer(
            compression=args.compression,
            merge_ratio=merge_ratio,
            n=h * w,
        )

        history = compressor.trace(features)
        final_counts.append(history[-1]["num_tokens"])

        ratio_name = str(args.compression) + "_" + str(merge_ratio).replace(".", "p")

        plot_cluster_progression(
            image=image,
            history=history,
            h=h,
            w=w,
            merge_ratio=merge_ratio,
            alpha=args.alpha,
            output_path=(
                output_dir / f"cluster_progression_{ratio_name}.png"
            ),
        )

    assert len(set(final_counts)) == 1, "Unmatched token budgets"


if __name__ == "__main__":
    main()
