#!/usr/bin/env python3
"""Diagnostic boundary-map probe & end-to-end eval smoke for DRIP-Transformer vs MLP-DRIP.

Measures on DocVQA_VAL and MMBench_DEV_EN images (using the exact NEO-2B-SFT vision stem):
  - Boundary probability distribution (mean, std, quantiles, 10-bin histogram, binary entropy)
  - Spatial alignment with image detail (Pearson/Spearman r vs patch gradient energy & ink density)
  - Hard-selection allocation for both `topk` and `two_tailed` (fraction of boundaries on top-25%
    detail patches, detail lift over random, fraction on flat background, mean segment length on
    high-detail vs low-detail patches)
  - Side-by-side comparison of trained DRIP-Transformer 4x vs trained MLP-DRIP 4x
  - Diagnostic PNG (`boundary_maps.png`) visualizing 4 DocVQA pages + probability histograms
  - Optional `--eval-smoke`: loads the exact VLMEvalKit `supported_VLM` entries for both `topk`
    and `twotailed` modes, runs 1 DocVQA generation each, verifies strict weight loading, exact 4x
    compressed token count, and non-empty responses (exits non-zero on failure so Slurm `afterok`
    can gate full eval jobs).

Usage:
  # Tier-1 local unit test (no model weights needed):
  python scripts/probe_drip_transformer.py --unit-test

  # Tier-2 Ascend debug-nextgen full 64-image probe + eval smoke:
  python scripts/probe_drip_transformer.py \
      --driptf-ckpt /fs/scratch/PAS2836/jacktaylor/VTC-Native-Eval-ckpts/output/NEO_continue_SFT_LLaVA_OV_llava66k_DRIPTF_4x \
      --mlp-ckpt /fs/scratch/PAS2836/jacktaylor/VTC-Native-Eval-ckpts/output/NEO_continue_SFT_LLaVA_OV_llava66k_DRIP_4x \
      --out-json /fs/scratch/PAS2836/jacktaylor/VTC-Native-Eval-ckpts/logs/e004_probe.json \
      --out-png /fs/scratch/PAS2836/jacktaylor/VTC-Native-Eval-ckpts/logs/e004_boundary_maps.png \
      --eval-smoke
"""
import argparse
import base64
import csv
import io
import json
import math
import os
import sys
import tempfile
import time
from typing import Dict, List, Tuple

import numpy as np
import torch

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
VLMEVAL_DIR = os.path.join(REPO_ROOT, "VLMEvalKit")
if VLMEVAL_DIR not in sys.path:
    sys.path.insert(0, VLMEVAL_DIR)

# Increase CSV field limit for base64-encoded images in VLMEvalKit TSVs.
csv.field_size_limit(min(sys.maxsize, 2**31 - 1))


def compute_patch_detail(rgb_resized: np.ndarray, h: int, w: int) -> Tuple[np.ndarray, np.ndarray]:
    """Compute per-super-patch gradient energy and ink density aligned with the (h, w) compressor grid.

    Args:
        rgb_resized: uint8/float array [H_img, W_img, 3] in [0, 255] or [0, 1]
        h, w: compressor spatial grid (H_img // 32, W_img // 32 for patch=16, downsample=0.5)
    Returns:
        grad_energy: [h, w] float32 mean luminance gradient magnitude per patch
        ink_density: [h, w] float32 fraction of pixels deviating from median background luminance
    """
    arr = rgb_resized.astype(np.float32)
    if arr.max() > 1.5:
        arr = arr / 255.0
    lum = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
    H_img, W_img = lum.shape
    assert H_img % h == 0 and W_img % w == 0, f"Image {(H_img, W_img)} not divisible by grid {(h, w)}"
    sh, sw = H_img // h, W_img // w

    gx = np.zeros_like(lum)
    gy = np.zeros_like(lum)
    gx[:, :-1] = np.abs(lum[:, 1:] - lum[:, :-1])
    gy[:-1, :] = np.abs(lum[1:, :] - lum[:-1, :])
    g = np.sqrt(gx * gx + gy * gy)

    bg = float(np.median(lum))
    ink = (np.abs(lum - bg) > 0.08).astype(np.float32)

    grad_energy = g.reshape(h, sh, w, sw).mean(axis=(1, 3))
    ink_density = ink.reshape(h, sh, w, sw).mean(axis=(1, 3))
    return grad_energy, ink_density


def _pearson(x: np.ndarray, y: np.ndarray) -> float:
    x = x.astype(np.float64).ravel()
    y = y.astype(np.float64).ravel()
    sx = x.std()
    sy = y.std()
    if sx < 1e-12 or sy < 1e-12:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


def _spearman(x: np.ndarray, y: np.ndarray) -> float:
    x = x.astype(np.float64).ravel()
    y = y.astype(np.float64).ravel()
    if x.std() < 1e-12 or y.std() < 1e-12:
        return 0.0

    def _ranks(a: np.ndarray) -> np.ndarray:
        order = np.argsort(a, kind="mergesort")
        ranks = np.empty_like(order, dtype=np.float64)
        sorted_a = a[order]
        n = len(a)
        i = 0
        while i < n:
            j = i
            while j + 1 < n and sorted_a[j + 1] == sorted_a[i]:
                j += 1
            avg_rank = 0.5 * (i + j)
            ranks[order[i : j + 1]] = avg_rank
            i = j + 1
        return ranks

    return _pearson(_ranks(x), _ranks(y))


def select_hard_boundaries(probs_1d: np.ndarray, ratio: float, mode: str) -> np.ndarray:
    """Exact deterministic inference selection matching TransformerBoundaryPredictor.inference()."""
    T = int(probs_1d.shape[0])
    k = max(1, min(int(T * ratio), T))
    hard = np.zeros(T, dtype=np.float32)
    if k > 1:
        n = k - 1
        order = np.argsort(-probs_1d[:-1], kind="mergesort")
        if mode == "topk":
            hard[order[:n]] = 1.0
        elif mode == "two_tailed":
            n_high = round(n * 0.5)
            n_low = n - n_high
            if n_high > 0:
                hard[order[:n_high]] = 1.0
            if n_low > 0:
                hard[order[(T - 1) - n_low :]] = 1.0
        else:
            raise ValueError(f"Unknown mode: {mode}")
    hard[-1] = 1.0
    return hard


def segment_lengths_per_token(hard_1d: np.ndarray) -> np.ndarray:
    """Return length of the 1D segment containing each token i in 0..T-1."""
    end_idx = np.where(hard_1d > 0.5)[0]
    T = len(hard_1d)
    if len(end_idx) == 0:
        return np.full(T, float(T), dtype=np.float32)
    seg_len = np.empty(T, dtype=np.float32)
    start = 0
    for e in end_idx:
        length = float(e - start + 1)
        seg_len[start : e + 1] = length
        start = int(e) + 1
    return seg_len


def analyze_single_image(
    probs_2d: np.ndarray,
    logits_2d: np.ndarray,
    grad_2d: np.ndarray,
    ink_2d: np.ndarray,
    ratio: float,
) -> Dict:
    p = probs_2d.astype(np.float64).ravel()
    z = logits_2d.astype(np.float64).ravel()
    g = grad_2d.astype(np.float64).ravel()
    ink = ink_2d.astype(np.float64).ravel()
    T = len(p)

    p_clip = np.clip(p, 1e-7, 1.0 - 1e-7)
    entropy = -(p_clip * np.log2(p_clip) + (1.0 - p_clip) * np.log2(1.0 - p_clip))
    hist, _ = np.histogram(p, bins=np.linspace(0.0, 1.0, 11))

    # Top-25% detail mask (exact count = max(1, int(T * 0.25)) so random baseline == 0.25)
    k_det = max(1, int(T * 0.25))
    det_idx = np.argsort(-g, kind="mergesort")[:k_det]
    top25_mask = np.zeros(T, dtype=bool)
    top25_mask[det_idx] = True

    bot50_idx = np.argsort(g, kind="mergesort")[: max(1, T // 2)]
    bot50_mask = np.zeros(T, dtype=bool)
    bot50_mask[bot50_idx] = True

    flat_bg_mask = g < 0.01
    flat_bg_frac = float(flat_bg_mask.mean())

    out = {
        "num_tokens": T,
        "prob_mean": float(p.mean()),
        "prob_std": float(p.std()),
        "prob_min": float(p.min()),
        "prob_p05": float(np.percentile(p, 5)),
        "prob_p50": float(np.percentile(p, 50)),
        "prob_p95": float(np.percentile(p, 95)),
        "prob_max": float(p.max()),
        "logit_std": float(z.std()),
        "binary_entropy_bits": float(entropy.mean()),
        "hist_10bins": [int(c) for c in hist],
        "pearson_r_grad": _pearson(p, g),
        "spearman_r_grad": _spearman(p, g),
        "pearson_r_ink": _pearson(p, ink),
        "spearman_r_ink": _spearman(p, ink),
        "flat_bg_frac": flat_bg_frac,
    }

    for mode in ("topk", "two_tailed"):
        hard = select_hard_boundaries(p, ratio, mode)
        sel = hard > 0.5
        n_sel = int(sel.sum())
        frac_top25 = float(sel[top25_mask].sum() / max(1, n_sel))
        frac_bot50 = float(sel[bot50_mask].sum() / max(1, n_sel))
        frac_flat = float(sel[flat_bg_mask].sum() / max(1, n_sel)) if flat_bg_mask.any() else 0.0
        # Flat background relative density: ratio of boundary fraction on flat bg to area fraction
        flat_bg_ratio = (frac_flat / flat_bg_frac) if flat_bg_frac > 0.01 else float("nan")

        seg_lens = segment_lengths_per_token(hard)
        mean_seg_top25 = float(seg_lens[top25_mask].mean())
        mean_seg_bot50 = float(seg_lens[bot50_mask].mean())

        out[mode] = {
            "n_selected": n_sel,
            "frac_on_top25_detail": frac_top25,
            "detail_lift": frac_top25 / 0.25,
            "frac_on_bot50_low_detail": frac_bot50,
            "frac_on_flat_bg": frac_flat,
            "flat_bg_relative_density": None if math.isnan(flat_bg_ratio) else flat_bg_ratio,
            "mean_seg_len_top25_detail": mean_seg_top25,
            "mean_seg_len_bot50_low": mean_seg_bot50,
            "seg_len_ratio_low_over_detail": mean_seg_bot50 / max(mean_seg_top25, 1e-6),
        }

    return out


def aggregate_records(records: List[Dict]) -> Dict:
    if not records:
        return {}
    scalar_keys = [
        "num_tokens",
        "prob_mean",
        "prob_std",
        "prob_min",
        "prob_p05",
        "prob_p50",
        "prob_p95",
        "prob_max",
        "logit_std",
        "binary_entropy_bits",
        "pearson_r_grad",
        "spearman_r_grad",
        "pearson_r_ink",
        "spearman_r_ink",
        "flat_bg_frac",
    ]
    agg = {"n_images": len(records)}
    for k in scalar_keys:
        agg[k] = float(np.mean([r[k] for r in records]))
    hist_sum = np.sum([r["hist_10bins"] for r in records], axis=0)
    agg["hist_10bins_frac"] = [float(c / max(1, hist_sum.sum())) for c in hist_sum]

    for mode in ("topk", "two_tailed"):
        mode_agg = {}
        for k in (
            "frac_on_top25_detail",
            "detail_lift",
            "frac_on_bot50_low_detail",
            "frac_on_flat_bg",
            "mean_seg_len_top25_detail",
            "mean_seg_len_bot50_low",
            "seg_len_ratio_low_over_detail",
        ):
            mode_agg[k] = float(np.mean([r[mode][k] for r in records]))
        fbr = [r[mode]["flat_bg_relative_density"] for r in records if r[mode]["flat_bg_relative_density"] is not None]
        mode_agg["flat_bg_relative_density"] = float(np.mean(fbr)) if fbr else None
        agg[mode] = mode_agg
    return agg


def plot_boundary_maps(samples: List[Dict], summary: Dict, out_png: str):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n_vis = len(samples)
    fig = plt.figure(figsize=(16, 3.3 * n_vis + 3.0), dpi=150)
    gs = fig.add_gridspec(n_vis + 1, 4, height_ratios=[1.0] * n_vis + [0.85], hspace=0.35, wspace=0.18)

    for row, s in enumerate(samples):
        img = s["rgb"]
        grad = s["grad"]
        p_tf = s["probs_tf"]
        p_mlp = s["probs_mlp"]
        h, w = p_tf.shape

        ax0 = fig.add_subplot(gs[row, 0])
        ax0.imshow(img)
        ax0.set_title(f"{s['id']} ({h}x{w}={h*w} tok)", fontsize=9)
        ax0.axis("off")

        ax1 = fig.add_subplot(gs[row, 1])
        ax1.imshow(grad, cmap="magma", aspect="auto")
        ax1.set_title("Patch Grad Energy (32x32)", fontsize=9)
        ax1.axis("off")

        ax2 = fig.add_subplot(gs[row, 2])
        im2 = ax2.imshow(p_tf, cmap="viridis", vmin=0.0, vmax=max(0.5, float(p_tf.max())), aspect="auto")
        r_tf = s["stats_tf"]["spearman_r_grad"]
        lift_tf = s["stats_tf"]["topk"]["detail_lift"]
        ax2.set_title(
            f"DRIP-TF probs [{p_tf.min():.3f}, {p_tf.max():.3f}]\nrho={r_tf:+.2f}, topk lift={lift_tf:.2f}x",
            fontsize=8.5,
        )
        ax2.axis("off")
        fig.colorbar(im2, ax=ax2, fraction=0.046, pad=0.02)

        ax3 = fig.add_subplot(gs[row, 3])
        im3 = ax3.imshow(p_mlp, cmap="viridis", vmin=0.0, vmax=max(0.5, float(p_mlp.max())), aspect="auto")
        r_mlp = s["stats_mlp"]["spearman_r_grad"]
        lift_mlp = s["stats_mlp"]["two_tailed"]["detail_lift"]
        ax3.set_title(
            f"MLP-DRIP probs [{p_mlp.min():.3f}, {p_mlp.max():.3f}]\nrho={r_mlp:+.2f}, 2-tail lift={lift_mlp:.2f}x",
            fontsize=8.5,
        )
        ax3.axis("off")
        fig.colorbar(im3, ax=ax3, fraction=0.046, pad=0.02)

    # Bottom row: probability histograms for DocVQA & MMBench
    bin_centers = np.linspace(0.05, 0.95, 10)
    for idx, ds_name in enumerate(("DocVQA_VAL", "MMBench_DEV_EN")):
        if ds_name not in summary:
            continue
        ax = fig.add_subplot(gs[n_vis, idx * 2 : idx * 2 + 2])
        h_tf = summary[ds_name]["drip_transformer"]["hist_10bins_frac"]
        h_mlp = summary[ds_name]["mlp_drip"]["hist_10bins_frac"]
        ax.bar(bin_centers - 0.018, h_tf, width=0.036, alpha=0.8, color="#1f77b4", label="DRIP-TF 4x")
        ax.bar(bin_centers + 0.018, h_mlp, width=0.036, alpha=0.8, color="#ff7f0e", label="MLP-DRIP 4x")
        ax.axvline(0.25, color="black", ls=":", lw=1.0, label="Prior 0.25")
        ax.set_title(
            f"{ds_name} Boundary Prob Histogram (n={summary[ds_name]['drip_transformer']['n_images']})",
            fontsize=9.5,
        )
        ax.set_xlabel("Boundary Probability")
        ax.set_ylabel("Token Fraction")
        ax.set_xlim(0.0, 1.0)
        ax.legend(fontsize=8)
        ax.grid(alpha=0.25)

    fig.suptitle("e004 Diagnostic Boundary Probe: DRIP-Transformer 4x vs MLP-DRIP 4x", fontsize=12)
    os.makedirs(os.path.dirname(os.path.abspath(out_png)), exist_ok=True)
    plt.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def load_tsv_samples(tsv_path: str, max_images: int) -> List[Dict]:
    """Stream unique images from a VLMEvalKit TSV without loading the entire file into RAM."""
    from PIL import Image

    samples = []
    seen_hashes = set()
    with open(tsv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            b64 = row.get("image", "")
            if not b64 or len(b64) < 32:
                continue
            key = b64[:128]
            if key in seen_hashes:
                continue
            seen_hashes.add(key)
            raw = base64.b64decode(b64)
            img = Image.open(io.BytesIO(raw)).convert("RGB")
            sid = row.get("ucsf_document_id") or row.get("docId") or row.get("index") or f"idx_{len(samples)}"
            samples.append(
                {
                    "id": str(sid),
                    "image": img,
                    "question": row.get("question", ""),
                    "answer": row.get("answer", ""),
                }
            )
            if len(samples) >= max_images:
                break
    return samples


def run_unit_test():
    """Fast Tier-1 synthetic verification of all probe metrics, selection modes, and plotting."""
    rng = np.random.default_rng(42)
    h, w = 16, 16
    H_img, W_img = h * 32, w * 32

    # Synthetic document page: white background with dark text stripes in upper-left quadrant
    rgb = np.full((H_img, W_img, 3), 245, dtype=np.uint8)
    for row in range(32, H_img // 2, 16):
        rgb[row : row + 4, 32 : W_img // 2, :] = 20

    grad, ink = compute_patch_detail(rgb, h, w)
    assert grad.shape == (h, w) and ink.shape == (h, w)
    assert grad[: h // 2, : w // 2].mean() > grad[h // 2 :, w // 2 :].mean() * 5.0

    # Content-aligned probs vs near-constant probs
    probs_good = np.clip(0.1 + 0.8 * (grad / max(grad.max(), 1e-6)), 1e-4, 1 - 1e-4)
    logits_good = np.log(probs_good / (1.0 - probs_good))
    stats_good = analyze_single_image(probs_good, logits_good, grad, ink, ratio=0.25)
    assert stats_good["spearman_r_grad"] > 0.8, f"Expected strong positive correlation, got {stats_good['spearman_r_grad']}"
    assert stats_good["topk"]["detail_lift"] > 2.5, f"Expected high detail lift, got {stats_good['topk']['detail_lift']}"
    assert stats_good["topk"]["n_selected"] == int(h * w * 0.25)
    assert stats_good["two_tailed"]["n_selected"] == int(h * w * 0.25)

    probs_flat = np.full((h, w), 0.25, dtype=np.float64) + rng.normal(0, 1e-4, size=(h, w))
    logits_flat = np.log(probs_flat / (1.0 - probs_flat))
    stats_flat = analyze_single_image(probs_flat, logits_flat, grad, ink, ratio=0.25)
    assert abs(stats_flat["binary_entropy_bits"] - 0.8113) < 0.01

    agg = aggregate_records([stats_good, stats_flat])
    assert agg["n_images"] == 2 and abs(sum(agg["hist_10bins_frac"]) - 1.0) < 1e-6

    with tempfile.TemporaryDirectory() as tmpdir:
        png = os.path.join(tmpdir, "test_boundary_maps.png")
        vis = [
            {
                "id": "synth_doc",
                "rgb": rgb,
                "grad": grad,
                "probs_tf": probs_good,
                "probs_mlp": probs_flat,
                "stats_tf": stats_good,
                "stats_mlp": stats_flat,
            }
        ]
        summary = {"DocVQA_VAL": {"drip_transformer": agg, "mlp_drip": agg}}
        plot_boundary_maps(vis, summary, png)
        assert os.path.exists(png) and os.path.getsize(png) > 10_000

    print("[PASS] probe_drip_transformer unit test passed.")


@torch.no_grad()
def run_full_probe(args):
    t0 = time.time()
    from PIL import Image
    import torchvision.transforms as T

    from vlmeval.vlm.neo.local_models.configuration_neo_chat import NEOChatConfig
    from vlmeval.vlm.neo.local_models.modeling_neo_vit import NEOVisionModel
    from vlmeval.vlm.neo.local_models.compressors import build_compressor
    from vlmeval.vlm.neo.utils import (
        IMAGENET_MEAN,
        IMAGENET_STD,
        dynamic_preprocess_native_resolution,
        preprocess_pixel_values,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[probe] device={device}, model={args.model_path}", flush=True)

    # Load only the NEO vision stem (base model, uncompressed) in bf16
    chat_cfg = NEOChatConfig.from_pretrained(args.model_path)
    vision_cfg = chat_cfg.vision_config
    vision_cfg.vtc_method = "none"
    vision_cfg.compression_ratio = 1.0

    # Load full NEOChatModel vision weights cleanly from cached safetensors
    from vlmeval.vlm.neo.local_models.modeling_neo_chat import NEOChatModel

    base_model = NEOChatModel.from_pretrained(
        args.model_path,
        config=chat_cfg,
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        device_map="auto",
    ).eval()
    vision_emb = base_model.vision_model.embeddings

    # Instantiate both trained compressors in eval mode
    driptf = build_compressor(
        "drip_transformer",
        compression_ratio=args.ratio,
        hidden_size=2048,
        d_bp=args.drip_tf_dim,
        n_layers=args.drip_tf_layers,
        n_heads=args.drip_tf_heads,
        mlp_ratio=args.drip_tf_mlp_ratio,
        temperature=0.5,
        inference_mode="topk",
    ).float().to(device).eval()
    driptf_weights = os.path.join(args.driptf_ckpt, "drip_transformer.bin")
    driptf.load_drip_transformer_weights(driptf_weights)

    mlp_drip = build_compressor(
        "drip",
        compression_ratio=args.ratio,
        hidden_size=2048,
        intermediate_size=4096,
        temperature=0.1,
    ).to(device=device, dtype=torch.bfloat16).eval()
    mlp_weights = os.path.join(args.mlp_ckpt, "drip.bin")
    mlp_drip.load_drip_weights(mlp_weights)

    transform = T.Compose(
        [
            T.ToTensor(),
            T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    min_pixels = 1280 * 32 * 32
    max_pixels = 4096 * 32 * 32
    patch_size = 16
    downsample_ratio = 0.5

    datasets = [
        ("DocVQA_VAL", os.path.join(args.lmudata, "DocVQA_VAL.tsv")),
        ("MMBench_DEV_EN", os.path.join(args.lmudata, "MMBench_DEV_EN.tsv")),
    ]

    summary = {}
    vis_samples = []
    first_docvqa_sample = None

    for ds_name, tsv_path in datasets:
        print(f"[probe] loading {args.num_images} images from {tsv_path}", flush=True)
        samples = load_tsv_samples(tsv_path, args.num_images)
        assert len(samples) > 0, f"No samples loaded from {tsv_path}"
        if ds_name == "DocVQA_VAL":
            first_docvqa_sample = samples[0]

        recs_tf, recs_mlp = [], []
        jaccards_tf_vs_mlp_topk = []
        jaccards_tf_vs_mlp_2t = []
        jaccards_tf_topk_vs_2t = []

        for idx, item in enumerate(samples):
            img = item["image"]
            resized = dynamic_preprocess_native_resolution(
                img,
                size_factor=int(patch_size // downsample_ratio),
                min_pixels=min_pixels,
                max_pixels=max_pixels,
            )
            pixel_values, grid_hw = preprocess_pixel_values(
                transform(resized).to(torch.float32), patch_size=patch_size
            )
            pv = pixel_values.to(device=device, dtype=torch.bfloat16)
            ghw = grid_hw.to(device=device)

            # Tap exact pre-compressor tensor [1, h, w, 2048]
            pv_4d = pv.view(-1, 3, vision_emb.patch_size, vision_emb.patch_size)
            pe = vision_emb.gelu(vision_emb.patch_embedding(pv_4d)).view(-1, vision_emb.embed_dim)
            vision_emb.cos_cached_x = vision_emb.cos_cached_x.to(pe.device)
            vision_emb.sin_cached_x = vision_emb.sin_cached_x.to(pe.device)
            vision_emb.cos_cached_y = vision_emb.cos_cached_y.to(pe.device)
            vision_emb.sin_cached_y = vision_emb.sin_cached_y.to(pe.device)
            pe = vision_emb._apply_2d_rotary_pos_emb(pe, ghw)
            H_p, W_p = int(ghw[0, 0].item()), int(ghw[0, 1].item())
            x = pe.view(H_p, W_p, -1).unsqueeze(0)
            x = vision_emb.dense_embedding(x.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)  # [1, h, w, 2048]
            h, w = int(x.shape[1]), int(x.shape[2])
            x_flat = x.reshape(1, h * w, 2048)

            # DRIP-Transformer logits & probs
            z_tf = driptf.boundary_predictor.predict_logits(x_flat, h, w, attn_dtype=torch.bfloat16)
            p_tf = torch.sigmoid(z_tf).squeeze(0).float().cpu().numpy().reshape(h, w)
            z_tf_np = z_tf.squeeze(0).float().cpu().numpy().reshape(h, w)

            # MLP-DRIP logits & probs (exact BP.py inference computation)
            z_mlp = mlp_drip.boundary_predictor.boundary_predictor(
                x_flat.transpose(0, 1)
            ).squeeze(-1).transpose(0, 1)
            p_mlp = torch.sigmoid(z_mlp).squeeze(0).float().cpu().numpy().reshape(h, w)
            z_mlp_np = z_mlp.squeeze(0).float().cpu().numpy().reshape(h, w)

            rgb_np = np.asarray(resized, dtype=np.uint8)
            grad_2d, ink_2d = compute_patch_detail(rgb_np, h, w)

            st_tf = analyze_single_image(p_tf, z_tf_np, grad_2d, ink_2d, args.ratio)
            st_mlp = analyze_single_image(p_mlp, z_mlp_np, grad_2d, ink_2d, args.ratio)
            recs_tf.append(st_tf)
            recs_mlp.append(st_mlp)

            h_tf_tk = select_hard_boundaries(p_tf.ravel(), args.ratio, "topk") > 0.5
            h_tf_2t = select_hard_boundaries(p_tf.ravel(), args.ratio, "two_tailed") > 0.5
            h_mlp_tk = select_hard_boundaries(p_mlp.ravel(), args.ratio, "topk") > 0.5
            h_mlp_2t = select_hard_boundaries(p_mlp.ravel(), args.ratio, "two_tailed") > 0.5

            def _jaccard(a, b):
                u = int((a | b).sum())
                return float((a & b).sum() / max(1, u))

            jaccards_tf_vs_mlp_topk.append(_jaccard(h_tf_tk, h_mlp_tk))
            jaccards_tf_vs_mlp_2t.append(_jaccard(h_tf_2t, h_mlp_2t))
            jaccards_tf_topk_vs_2t.append(_jaccard(h_tf_tk, h_tf_2t))

            if ds_name == "DocVQA_VAL" and idx in (0, 5, 12, 20):
                vis_samples.append(
                    {
                        "id": f"DocVQA[{idx}] {item['id']}",
                        "rgb": rgb_np,
                        "grad": grad_2d,
                        "probs_tf": p_tf,
                        "probs_mlp": p_mlp,
                        "stats_tf": st_tf,
                        "stats_mlp": st_mlp,
                    }
                )

        summary[ds_name] = {
            "drip_transformer": aggregate_records(recs_tf),
            "mlp_drip": aggregate_records(recs_mlp),
            "jaccard_driptf_vs_mlp_topk": float(np.mean(jaccards_tf_vs_mlp_topk)),
            "jaccard_driptf_vs_mlp_twotailed": float(np.mean(jaccards_tf_vs_mlp_2t)),
            "jaccard_driptf_topk_vs_twotailed": float(np.mean(jaccards_tf_topk_vs_2t)),
        }
        print(f"[probe] {ds_name} done in {time.time() - t0:.1f}s", flush=True)

    # Free base vision model before optional eval smoke
    del base_model, vision_emb, driptf, mlp_drip
    torch.cuda.empty_cache()

    if args.out_png and vis_samples:
        plot_boundary_maps(vis_samples, summary, args.out_png)
        print(f"[probe] saved figure to {args.out_png}", flush=True)

    result = {
        "ratio": args.ratio,
        "driptf_ckpt": args.driptf_ckpt,
        "mlp_ckpt": args.mlp_ckpt,
        "elapsed_sec": round(time.time() - t0, 2),
        "summary": summary,
        "eval_smoke": {},
    }
    if args.out_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
        with open(args.out_json, "w") as f:
            json.dump(result, f, indent=2)

    eval_smoke_results = {}
    if args.eval_smoke:
        assert first_docvqa_sample is not None
        from peft import PeftModel
        from vlmeval.config import supported_VLM

        with tempfile.TemporaryDirectory() as tmpdir:
            img_path = os.path.join(tmpdir, "docvqa_0.png")
            first_docvqa_sample["image"].save(img_path)
            q = first_docvqa_sample["question"]
            gt = first_docvqa_sample["answer"]

            for model_key, expected_mode in (
                ("NEO-2B-SFT-OV-LLaVA-llava66k-DRIPTF-4x-topk", "topk"),
                ("NEO-2B-SFT-OV-LLaVA-llava66k-DRIPTF-4x-twotailed", "two_tailed"),
            ):
                assert model_key in supported_VLM, f"Missing config.py key {model_key}"
                print(f"[eval-smoke] loading {model_key} ...", flush=True)
                vlm = supported_VLM[model_key]()
                comp = vlm.model.compressor
                actual_mode = comp.boundary_predictor.inference_mode
                assert actual_mode == expected_mode, f"Expected mode {expected_mode}, got {actual_mode}"
                assert isinstance(vlm.model.language_model, PeftModel), (
                    f"Expected PeftModel LoRA, got {type(vlm.model.language_model)}"
                )

                resp = vlm.generate(
                    [{"type": "image", "value": img_path}, {"type": "text", "value": q}],
                    dataset="DocVQA_VAL",
                )
                assert isinstance(resp, str) and len(resp.strip()) > 0, f"Empty response for {model_key}"
                kept = comp.last_kept_indices
                soft = comp.last_soft_boundaries
                assert kept is not None and soft is not None
                T = int(soft.shape[-1])
                expected_k = max(1, min(int(T * args.ratio), T))
                assert int(kept.numel()) == expected_k, (
                    f"Token budget mismatch for {model_key}: got {kept.numel()}, expected {expected_k} (T={T})"
                )
                eval_smoke_results[model_key] = {
                    "inference_mode": actual_mode,
                    "native_tokens": T,
                    "compressed_tokens": int(kept.numel()),
                    "question": q,
                    "ground_truth": gt,
                    "response": resp,
                }
                print(
                    f"[eval-smoke] PASS {model_key}: T={T}->{kept.numel()} tok | Q={q!r} | A={resp!r} (GT={gt!r})",
                    flush=True,
                )
                del vlm
                torch.cuda.empty_cache()

    result["elapsed_sec"] = round(time.time() - t0, 2)
    result["eval_smoke"] = eval_smoke_results

    if args.out_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
        with open(args.out_json, "w") as f:
            json.dump(result, f, indent=2)
        print(f"[probe] saved JSON to {args.out_json}", flush=True)

    print("\n===== SUMMARY =====")
    print(json.dumps(result["summary"], indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--unit-test", action="store_true")
    ap.add_argument("--lmudata", default=os.environ.get("LMUData", "/fs/scratch/PAS2836/jacktaylor/LMUData"))
    ap.add_argument("--model-path", default="Paranioar/NEO1_0-2B-SFT")
    ap.add_argument(
        "--driptf-ckpt",
        default="/fs/scratch/PAS2836/jacktaylor/VTC-Native-Eval-ckpts/output/NEO_continue_SFT_LLaVA_OV_llava66k_DRIPTF_4x",
    )
    ap.add_argument(
        "--mlp-ckpt",
        default="/fs/scratch/PAS2836/jacktaylor/VTC-Native-Eval-ckpts/output/NEO_continue_SFT_LLaVA_OV_llava66k_DRIP_4x",
    )
    ap.add_argument("--ratio", type=float, default=0.25)
    ap.add_argument("--drip-tf-dim", type=int, default=512)
    ap.add_argument("--drip-tf-layers", type=int, default=1)
    ap.add_argument("--drip-tf-heads", type=int, default=8)
    ap.add_argument("--drip-tf-mlp-ratio", type=int, default=4)
    ap.add_argument("--num-images", type=int, default=32)
    ap.add_argument("--out-json", default="")
    ap.add_argument("--out-png", default="")
    ap.add_argument("--eval-smoke", action="store_true")
    args = ap.parse_args()

    if args.unit_test:
        run_unit_test()
    else:
        run_full_probe(args)


if __name__ == "__main__":
    main()
