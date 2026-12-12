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
import ast
import base64
import csv
import hashlib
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
import torch.nn.functional as F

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

    fig.suptitle(
        f"Diagnostic Boundary Probe: DRIP-Transformer 4x vs MLP-DRIP 4x "
        f"(DocVQA n={summary.get('DocVQA_VAL', {}).get('drip_transformer', {}).get('n_images', 0)}, "
        f"MMBench n={summary.get('MMBench_DEV_EN', {}).get('drip_transformer', {}).get('n_images', 0)})",
        fontsize=12,
    )
    os.makedirs(os.path.dirname(os.path.abspath(out_png)), exist_ok=True)
    plt.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def compute_structural_scores(x_4d: torch.Tensor) -> Dict[str, np.ndarray]:
    """Compute zero-shot structural detail/transition scores on NEO pre-compressor tensor [1, h, w, D]."""
    x = x_4d[0].float()  # [h, w, D]
    h, w, D = x.shape
    x_flat = x.reshape(h * w, D)
    x_unit = F.normalize(x_flat, dim=-1, eps=1e-6)
    x_2d_unit = x_unit.reshape(h, w, D)

    # 1. Feature L2 norm (checks whether MLP-DRIP's 2-tail lift comes purely from patch norm)
    x_norm = x_flat.norm(dim=-1).reshape(h, w)

    # 2. H-Net-style 1D raster-order adjacent cosine dissimilarity & L2 difference
    cos_1d = (x_unit[:-1] * x_unit[1:]).sum(dim=-1).clamp(-1.0, 1.0)
    adj_cos_1d = torch.cat([0.5 * (1.0 - cos_1d), torch.ones(1, device=x.device)], dim=0).reshape(h, w)
    l2_1d = (x_flat[1:] - x_flat[:-1]).norm(dim=-1)
    adj_l2_1d = torch.cat([l2_1d, l2_1d.max().view(1) if l2_1d.numel() > 0 else torch.ones(1, device=x.device)], dim=0).reshape(h, w)

    # 3. 2D 4-neighbor mean cosine dissimilarity & L2 difference
    cos_sum = torch.zeros(h, w, device=x.device, dtype=torch.float32)
    l2_sum = torch.zeros(h, w, device=x.device, dtype=torch.float32)
    cnt = torch.zeros(h, w, device=x.device, dtype=torch.float32)
    if w > 1:
        c_h = (x_2d_unit[:, :-1] * x_2d_unit[:, 1:]).sum(dim=-1).clamp(-1.0, 1.0)
        d_h = (x[:, 1:] - x[:, :-1]).norm(dim=-1)
        cos_sum[:, :-1] += c_h
        cos_sum[:, 1:] += c_h
        l2_sum[:, :-1] += d_h
        l2_sum[:, 1:] += d_h
        cnt[:, :-1] += 1.0
        cnt[:, 1:] += 1.0
    if h > 1:
        c_v = (x_2d_unit[:-1, :] * x_2d_unit[1:, :]).sum(dim=-1).clamp(-1.0, 1.0)
        d_v = (x[1:, :] - x[:-1, :]).norm(dim=-1)
        cos_sum[:-1, :] += c_v
        cos_sum[1:, :] += c_v
        l2_sum[:-1, :] += d_v
        l2_sum[1:, :] += d_v
        cnt[:-1, :] += 1.0
        cnt[1:, :] += 1.0
    cnt = cnt.clamp_min(1.0)
    nbr_cos_2d = (0.5 * (1.0 - cos_sum / cnt)).clamp(0.0, 1.0)
    nbr_l2_2d = l2_sum / cnt

    # 4. 2D local deviation from 3x3 neighborhood mean
    x_chw = x.permute(2, 0, 1).unsqueeze(0)  # [1, D, h, w]
    mean_3x3 = F.avg_pool2d(x_chw, kernel_size=3, stride=1, padding=1, count_include_pad=False)[0].permute(1, 2, 0)
    local_var_2d = (x - mean_3x3).norm(dim=-1)

    return {
        "x_norm": x_norm.cpu().numpy().astype(np.float64),
        "adj_cos_1d": adj_cos_1d.cpu().numpy().astype(np.float64),
        "adj_l2_1d": adj_l2_1d.cpu().numpy().astype(np.float64),
        "nbr_cos_2d": nbr_cos_2d.cpu().numpy().astype(np.float64),
        "nbr_l2_2d": nbr_l2_2d.cpu().numpy().astype(np.float64),
        "local_var_2d": local_var_2d.cpu().numpy().astype(np.float64),
    }


def weighted_segment_pool(
    hard_boundaries: torch.Tensor,
    scores: torch.Tensor,
    hidden: torch.Tensor,
) -> torch.Tensor:
    """Differentiable intra-segment softmax pooling: y_k = sum_{j in seg_k} softmax(scores_j) * hidden_j.

    Args:
        hard_boundaries: [1, L] binary tensor with hard_boundaries[0, -1] == 1.0
        scores: [1, L] float32 per-token importance scores (receives exact smooth autograd on 100% of tokens)
        hidden: [L, 1, D] visual features
    Returns:
        [S, 1, D] pooled segment embeddings in hidden.dtype
    """
    B, L = hard_boundaries.shape
    _, _, D = hidden.shape
    assert B == 1, "weighted_segment_pool currently supports batch size 1."
    b_hard = hard_boundaries.detach() > 0.5
    end_idx = torch.where(b_hard[0])[0]
    S = int(end_idx.numel())
    assert S >= 1, "At least one boundary is required."

    rsi = b_hard.long().cumsum(dim=1) - b_hard.long()  # [1, L] in [0, S-1]
    s_fp32 = scores.float()  # [1, L]
    x_bld = hidden.transpose(0, 1).float()  # [1, L, D]

    seg_max = torch.full((1, S), -1e9, device=s_fp32.device, dtype=torch.float32)
    seg_max.scatter_reduce_(1, rsi, s_fp32.detach(), reduce="amax", include_self=True)
    shifted = (s_fp32 - seg_max.gather(1, rsi)).clamp(min=-30.0, max=30.0)
    exp_s = torch.exp(shifted)
    seg_denom = torch.zeros((1, S), device=s_fp32.device, dtype=torch.float32)
    seg_denom.scatter_add_(1, rsi, exp_s)
    weights = exp_s / seg_denom.gather(1, rsi).clamp_min(1e-9)  # [1, L]

    y = torch.zeros((1, S, D), device=x_bld.device, dtype=torch.float32)
    y.scatter_add_(1, rsi.unsqueeze(-1).expand(1, L, D), x_bld * weights.unsqueeze(-1))
    return y.transpose(0, 1).to(hidden.dtype)


def _parse_first_answer(raw_answer: str) -> str:
    s = str(raw_answer or "").strip()
    if s.startswith("[") and s.endswith("]"):
        try:
            parsed = ast.literal_eval(s)
            if isinstance(parsed, (list, tuple)) and len(parsed) > 0:
                return str(parsed[0]).strip()
        except Exception:
            pass
    return s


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
            key = hashlib.md5(b64.encode("ascii")).hexdigest()
            if key in seen_hashes:
                continue
            seen_hashes.add(key)
            raw = base64.b64decode(b64)
            img = Image.open(io.BytesIO(raw)).convert("RGB")
            sid = row.get("ucsf_document_id") or row.get("docId") or row.get("index") or f"idx_{len(samples)}"
            options = {k: row.get(k, "") for k in ("A", "B", "C", "D") if row.get(k, "") not in ("", "nan", "NaN", None)}
            samples.append(
                {
                    "id": str(sid),
                    "image": img,
                    "question": row.get("question", ""),
                    "hint": row.get("hint", ""),
                    "options": options,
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

    # Verify weighted_segment_pool matches uniform segment mean on constant scores and passes finite-diff + sign tests
    torch.set_grad_enabled(True)
    L_t, D_t = 32, 16
    x_t = torch.randn(L_t, 1, D_t, dtype=torch.float32)
    hard_t = torch.zeros(1, L_t, dtype=torch.float32)
    hard_t[0, [3, 9, 15, 22, 31]] = 1.0
    const_s = torch.full((1, L_t), -1.0986, dtype=torch.float32)
    y_w = weighted_segment_pool(hard_t, const_s, x_t)
    # Manual uniform segment mean check
    y_ref = torch.stack([x_t[0:4].mean(0), x_t[4:10].mean(0), x_t[10:16].mean(0), x_t[16:23].mean(0), x_t[23:32].mean(0)], dim=0)
    assert (y_w - y_ref).abs().max().item() < 1e-6, "weighted_segment_pool mismatch on constant scores"

    # Finite-difference gradient check
    s_var = torch.randn(1, L_t, dtype=torch.float32, requires_grad=True)
    target = torch.randn_like(y_ref)
    loss = 0.5 * ((weighted_segment_pool(hard_t, s_var, x_t) - target) ** 2).sum()
    loss.backward()
    g_auto = s_var.grad.detach().clone()
    eps = 1e-3
    for idx_check in (0, 2, 5, 11, 25, 30):
        sp = s_var.detach().clone()
        sm = s_var.detach().clone()
        sp[0, idx_check] += eps
        sm[0, idx_check] -= eps
        lp = 0.5 * ((weighted_segment_pool(hard_t, sp, x_t) - target) ** 2).sum().item()
        lm = 0.5 * ((weighted_segment_pool(hard_t, sm, x_t) - target) ** 2).sum().item()
        g_fd = (lp - lm) / (2 * eps)
        assert abs(g_auto[0, idx_check].item() - g_fd) < 5e-3, f"FD mismatch at {idx_check}: {g_auto[0, idx_check]} vs {g_fd}"

    # Signal-vs-background gradient sign check: if segment target == signal token, -dL/ds > 0 on signal, < 0 on bg
    x_sig = torch.zeros(4, 1, 8, dtype=torch.float32)
    x_sig[2, 0, :] = 1.0  # token 2 is the informative text token, tokens 0,1,3 are flat background
    h_sig = torch.tensor([[0.0, 0.0, 0.0, 1.0]])
    s_sig = torch.zeros(1, 4, requires_grad=True)
    y_sig = weighted_segment_pool(h_sig, s_sig, x_sig)
    loss_sig = 0.5 * ((y_sig - x_sig[2:3]) ** 2).sum()
    loss_sig.backward()
    neg_g = -s_sig.grad[0]
    assert neg_g[2].item() > 0.0 and neg_g[0].item() < 0.0, f"Unexpected sign: {neg_g.tolist()}"

    # Structural scores sanity check on synthetic 4D feature map
    x_4d_syn = torch.zeros(1, h, w, 32, dtype=torch.float32)
    x_4d_syn[0, : h // 2, : w // 2, :] = torch.randn(h // 2, w // 2, 32)
    x_4d_syn[0, h // 2 :, :, 0] = 1.0
    x_4d_syn[0, : h // 2, w // 2 :, 0] = 1.0
    struct = compute_structural_scores(x_4d_syn)
    assert set(struct.keys()) == {"x_norm", "adj_cos_1d", "adj_l2_1d", "nbr_cos_2d", "nbr_l2_2d", "local_var_2d"}
    assert struct["nbr_cos_2d"][: h // 2, : w // 2].mean() > struct["nbr_cos_2d"][h // 2 :, w // 2 :].mean() * 3.0

    # Dedup check: two different images with identical >128-char prefix must NOT collide
    assert hashlib.md5((b"A" * 200 + b"1")).hexdigest() != hashlib.md5((b"A" * 200 + b"2")).hexdigest()

    print("[PASS] probe_drip_transformer unit test passed.")


def _format_vqa_prompt(question: str, hint: str = "", options: Dict = None) -> str:
    if options:
        parts = ["<image>"]
        if hint and str(hint).strip() and str(hint).strip().lower() != "nan":
            parts.append(f"Hint: {str(hint).strip()}")
        parts.append(f"Question: {question}")
        parts.append("Options:")
        for k in ("A", "B", "C", "D"):
            if k in options and str(options[k]).strip() and str(options[k]).strip().lower() != "nan":
                parts.append(f"{k}. {str(options[k]).strip()}")
        parts.append("Please select the correct answer from the options above.")
        return "\n".join(parts)
    return "<image>\n" + question + "\nAnswer the question using a single word or phrase."


def _run_llm_answer_loss(
    base_model,
    tokenizer,
    vit_embeds: torch.Tensor,
    kept_idx: torch.Tensor,
    w_native: int,
    question: str,
    answer: str,
    device: torch.device,
    hint: str = "",
    options: Dict = None,
) -> torch.Tensor:
    """Run exact NEOChatModel.language_model forward on pre-computed compressed visual tokens and return answer CE loss."""
    from vlmeval.vlm.neo.local_models.conversation import get_conv_template
    from vlmeval.vlm.neo.local_models.modeling_neo_chat import (
        _offsets_to_doc_ids_tensor,
        create_flex_mask_padding,
    )

    IMG_START_TOKEN = "<img>"
    IMG_END_TOKEN = "</img>"
    IMG_CONTEXT_TOKEN = "<IMG_CONTEXT>"
    img_context_id = tokenizer.convert_tokens_to_ids(IMG_CONTEXT_TOKEN)
    img_start_id = tokenizer.convert_tokens_to_ids(IMG_START_TOKEN)

    S = int(vit_embeds.shape[0])
    assert S == int(kept_idx.numel()), f"vit_embeds {S} != kept_idx {kept_idx.numel()}"

    q_full = _format_vqa_prompt(question, hint=hint, options=options)
    template = get_conv_template(base_model.template)
    template.system_message = ""
    template.append_message(template.roles[0], q_full)
    template.append_message(template.roles[1], None)
    prompt = template.get_prompt()
    image_tokens = IMG_START_TOKEN + IMG_CONTEXT_TOKEN * S + IMG_END_TOKEN
    prompt = prompt.replace("<image>", image_tokens, 1)

    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
    ans_text = answer if answer else "unknown"
    eos_str = template.sep.strip()
    answer_ids = tokenizer.encode(ans_text + eos_str, add_special_tokens=False)
    if len(answer_ids) == 0:
        answer_ids = [tokenizer.eos_token_id]

    seq = prompt_ids + answer_ids
    input_ids = torch.tensor([seq], device=device, dtype=torch.long)
    labels = torch.full((len(seq),), -100, device=device, dtype=torch.long)
    labels[len(prompt_ids) :] = torch.tensor(answer_ids, device=device, dtype=torch.long)
    indexes_1d = torch.arange(len(seq), device=device, dtype=torch.long)
    seq_boundaries = torch.tensor([0, len(seq)], device=device, dtype=torch.long)

    hidden_states = base_model.language_model.get_input_embeddings()(input_ids)
    selected = input_ids == img_context_id
    assert int(selected.sum().item()) == S, f"IMG_CONTEXT count {selected.sum().item()} != {S}"

    abs_pos_h = (kept_idx // w_native).to(device=device, dtype=torch.long)
    abs_pos_w = (kept_idx % w_native).to(device=device, dtype=torch.long)
    pos_h = torch.zeros_like(indexes_1d)
    pos_w = torch.zeros_like(indexes_1d)
    pos_h[selected[0]] = abs_pos_h
    pos_w[selected[0]] = abs_pos_w
    indexes = torch.stack([indexes_1d, pos_h, pos_w], dim=0)

    img_start_flags = (input_ids[0] == img_start_id).long()
    shifted_flags = torch.cat(
        [torch.zeros(1, dtype=torch.long, device=device), img_start_flags], dim=0
    )[:-1]

    hidden_states = hidden_states.clone()
    hidden_states[selected] = vit_embeds.to(hidden_states.dtype)

    modality_indicators = shifted_flags.cumsum(0)
    modality_indicators[input_ids[0] != img_context_id] = -1
    document_ids = _offsets_to_doc_ids_tensor(seq_boundaries, has_pad=False)
    attention_mask, padding_length = create_flex_mask_padding(
        document_ids, modality_indicators=modality_indicators, div_num=128
    )

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        llm_outputs = base_model.language_model(
            inputs_embeds=hidden_states,
            labels=labels,
            indexes=indexes,
            padding_length=padding_length,
            attention_mask=attention_mask,
            inference_params=None,
            loss_weight=None,
            use_cache=False,
        )
    return llm_outputs.loss


def run_branch_b_diagnostics(
    base_model,
    tokenizer,
    cached_docvqa: List[Dict],
    ratio: float,
    n_grad: int,
    n_nll: int,
    device: torch.device,
) -> Dict:
    """Part 2 (exact LM-loss gradient sign) & Part 3 (zero-shot 4x DocVQA answer NLL) for Branch B design."""
    from vlmeval.vlm.neo.local_models.compressors.drip_modules.BP import downsample
    from vlmeval.vlm.neo.local_models.compressors.drip_transformer import sym_merge_downsample

    for p in base_model.parameters():
        p.requires_grad = False
    base_model.language_model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    base_model.language_model.train()
    null_tok = torch.zeros(1, 1, 2048, device=device, dtype=torch.float32)

    # --- Part 2: Exact LM-loss gradient sign diagnostic ---
    print(f"[branch-b] Part 2: LM-loss gradient sign diagnostic on {min(n_grad, len(cached_docvqa))} DocVQA images...", flush=True)
    op_names = [
        "sym_merge_downsample",
        "weighted_segment_pool",
        "ste_confidence_gate",
        "weighted_segment_pool_on_nbr2d",
    ]
    grad_records = {k: [] for k in op_names}
    rng = np.random.default_rng(42)

    with torch.enable_grad():
        for idx, item in enumerate(cached_docvqa[:n_grad]):
            x_4d = item["x_4d"].to(device=device, dtype=torch.float32)  # [1, h, w, 2048]
            h, w = int(x_4d.shape[1]), int(x_4d.shape[2])
            L = h * w
            x_lbd = x_4d.reshape(1, L, 2048).transpose(0, 1)  # [L, 1, 2048]
            grad_flat = item["grad_2d"].ravel().astype(np.float64)
            k_det = max(1, int(L * 0.25))
            top25 = np.zeros(L, dtype=bool)
            top25[np.argsort(-grad_flat, kind="mergesort")[:k_det]] = True
            bot50 = np.zeros(L, dtype=bool)
            bot50[np.argsort(grad_flat, kind="mergesort")[: max(1, L // 2)]] = True

            # Fixed random Bernoulli(ratio) boundary mask for fair cross-operator comparison
            rand_mask = (rng.random(L) < ratio).astype(np.float32)
            rand_mask[-1] = 1.0
            hard_rand = torch.from_numpy(rand_mask).view(1, L).to(device)
            kept_rand = torch.where(hard_rand[0] > 0.5)[0]

            # Structural nbr_cos_2d top-k boundary mask for Op 4
            hard_nbr = torch.from_numpy(
                select_hard_boundaries(item["struct"]["nbr_cos_2d"].ravel(), ratio, "topk")
            ).view(1, L).to(device)
            kept_nbr = torch.where(hard_nbr[0] > 0.5)[0]

            # Identify tokens in multi-token segments (where intra-segment softmax grad is non-trivial)
            def _multi_seg_mask(hard_1d_np: np.ndarray) -> np.ndarray:
                return segment_lengths_per_token(hard_1d_np) > 1.5

            for op_name in op_names:
                z = torch.full((1, L), math.log(ratio / (1.0 - ratio)), device=device, dtype=torch.float32, requires_grad=True)
                p = torch.sigmoid(z)

                if op_name == "sym_merge_downsample":
                    b_ste = hard_rand - p.detach() + p
                    y = sym_merge_downsample(b_ste, x_lbd, null_tok).squeeze(1)  # [S, D]
                    kept = kept_rand
                    active_mask = (rand_mask > 0.5)
                    active_mask[-1] = False
                elif op_name == "weighted_segment_pool":
                    y = weighted_segment_pool(hard_rand, z, x_lbd).squeeze(1)
                    kept = kept_rand
                    active_mask = _multi_seg_mask(rand_mask)
                elif op_name == "ste_confidence_gate":
                    y_mean = downsample(hard_rand, x_lbd, null_tok).squeeze(1).float()  # [S, D]
                    p_kept = p[0, kept_rand]
                    gate = (1.0 + (p_kept - p_kept.detach())).unsqueeze(-1)
                    y = y_mean * gate
                    kept = kept_rand
                    active_mask = (rand_mask > 0.5)
                elif op_name == "weighted_segment_pool_on_nbr2d":
                    y = weighted_segment_pool(hard_nbr, z, x_lbd).squeeze(1)
                    kept = kept_nbr
                    active_mask = _multi_seg_mask(hard_nbr[0].cpu().numpy())
                else:
                    raise ValueError(op_name)

                loss = _run_llm_answer_loss(
                    base_model, tokenizer, y, kept, w, item["question"], item["answer"], device
                )
                loss.backward()
                neg_g = (-z.grad[0]).detach().float().cpu().numpy().astype(np.float64)
                active_idx = np.where(active_mask)[0]
                if len(active_idx) < 4:
                    active_idx = np.arange(L)

                ng_a = neg_g[active_idx]
                g_a = grad_flat[active_idx]
                top_a = top25[active_idx]
                bot_a = bot50[active_idx]
                mean_top = float(ng_a[top_a].mean()) if top_a.any() else 0.0
                mean_bot = float(ng_a[bot_a].mean()) if bot_a.any() else 0.0
                frac_pos_top = float((ng_a[top_a] > 0).mean()) if top_a.any() else 0.0
                frac_pos_bot = float((ng_a[bot_a] > 0).mean()) if bot_a.any() else 0.0

                grad_records[op_name].append(
                    {
                        "loss": float(loss.item()),
                        "grad_l2": float(np.linalg.norm(neg_g)),
                        "active_frac": float(len(active_idx) / L),
                        "pearson_r_neg_grad_vs_detail": _pearson(ng_a, g_a),
                        "spearman_r_neg_grad_vs_detail": _spearman(ng_a, g_a),
                        "mean_neg_grad_top25_detail": mean_top,
                        "mean_neg_grad_bot50_flat": mean_bot,
                        "detail_minus_flat_neg_grad": mean_top - mean_bot,
                        "frac_pos_top25": frac_pos_top,
                        "frac_pos_bot50": frac_pos_bot,
                    }
                )
            torch.cuda.empty_cache()

    grad_summary = {}
    for op_name, recs in grad_records.items():
        if not recs:
            continue
        grad_summary[op_name] = {
            k: float(np.mean([r[k] for r in recs]))
            for k in recs[0].keys()
        }
        grad_summary[op_name]["n_images"] = len(recs)
        print(
            f"[branch-b grad] {op_name:32s} | r_pearson={grad_summary[op_name]['pearson_r_neg_grad_vs_detail']:+.4f} "
            f"| r_spearman={grad_summary[op_name]['spearman_r_neg_grad_vs_detail']:+.4f} "
            f"| detail-flat={grad_summary[op_name]['detail_minus_flat_neg_grad']:+.3e} "
            f"| ||g||={grad_summary[op_name]['grad_l2']:.3e}",
            flush=True,
        )

    # --- Part 3: Zero-shot 4x DocVQA teacher-forced answer NLL ---
    base_model.language_model.eval()
    print(f"[branch-b] Part 3: Zero-shot 4x DocVQA answer NLL on {min(n_nll, len(cached_docvqa))} images...", flush=True)
    nll_methods = [
        "uncompressed_1x",
        "random_4x",
        "uniform_stride4",
        "driptf_e003_topk",
        "driptf_e003_2t",
        "mlp_drip_2t",
        "x_norm_topk",
        "adj_cos_1d_topk",
        "nbr_cos_2d_topk",
        "nbr_l2_2d_topk",
        "nbr_cos_2d_wpool",
        "oracle_grad_topk",
        "oracle_grad_wpool",
    ]
    nll_scores = {m: [] for m in nll_methods}
    rng_nll = np.random.default_rng(123)

    with torch.no_grad():
        for item in cached_docvqa[:n_nll]:
            x_4d = item["x_4d"].to(device=device, dtype=torch.bfloat16)
            h, w = int(x_4d.shape[1]), int(x_4d.shape[2])
            L = h * w
            x_lbd = x_4d.reshape(1, L, 2048).transpose(0, 1)  # [L, 1, 2048]
            k_target = max(1, min(int(L * ratio), L))

            def _zscore(arr: np.ndarray) -> torch.Tensor:
                a = arr.ravel().astype(np.float32)
                s = float(a.std())
                a = (a - float(a.mean())) / (s if s > 1e-6 else 1.0)
                return torch.from_numpy(a).view(1, L).to(device)

            # Build uniform stride-4 mask with exact k_target boundaries
            stride_hard = np.zeros(L, dtype=np.float32)
            stride_idx = np.linspace(0, L - 1, k_target, dtype=np.int64)
            stride_hard[stride_idx] = 1.0
            stride_hard[-1] = 1.0

            rand_scores = rng_nll.random(L)
            method_specs = {
                "uncompressed_1x": (np.ones(L, dtype=np.float32), None),
                "random_4x": (select_hard_boundaries(rand_scores, ratio, "topk"), None),
                "uniform_stride4": (stride_hard, None),
                "driptf_e003_topk": (select_hard_boundaries(item["p_tf"].ravel(), ratio, "topk"), None),
                "driptf_e003_2t": (select_hard_boundaries(item["p_tf"].ravel(), ratio, "two_tailed"), None),
                "mlp_drip_2t": (select_hard_boundaries(item["p_mlp"].ravel(), ratio, "two_tailed"), None),
                "x_norm_topk": (select_hard_boundaries(item["struct"]["x_norm"].ravel(), ratio, "topk"), None),
                "adj_cos_1d_topk": (select_hard_boundaries(item["struct"]["adj_cos_1d"].ravel(), ratio, "topk"), None),
                "nbr_cos_2d_topk": (select_hard_boundaries(item["struct"]["nbr_cos_2d"].ravel(), ratio, "topk"), None),
                "nbr_l2_2d_topk": (select_hard_boundaries(item["struct"]["nbr_l2_2d"].ravel(), ratio, "topk"), None),
                "nbr_cos_2d_wpool": (
                    select_hard_boundaries(item["struct"]["nbr_cos_2d"].ravel(), ratio, "topk"),
                    _zscore(item["struct"]["nbr_cos_2d"]),
                ),
                "oracle_grad_topk": (select_hard_boundaries(item["grad_2d"].ravel(), ratio, "topk"), None),
                "oracle_grad_wpool": (
                    select_hard_boundaries(item["grad_2d"].ravel(), ratio, "topk"),
                    _zscore(item["grad_2d"]),
                ),
            }

            for m_name, (hard_np, pool_scores) in method_specs.items():
                if m_name == "uncompressed_1x":
                    y = x_lbd.squeeze(1)
                    kept = torch.arange(L, device=device, dtype=torch.long)
                else:
                    hard_t = torch.from_numpy(hard_np).view(1, L).to(device)
                    kept = torch.where(hard_t[0] > 0.5)[0]
                    if pool_scores is None:
                        y = downsample(hard_t, x_lbd, null_tok.to(x_lbd.dtype)).squeeze(1)
                    else:
                        y = weighted_segment_pool(hard_t, pool_scores, x_lbd).squeeze(1)
                loss = _run_llm_answer_loss(
                    base_model, tokenizer, y, kept, w, item["question"], item["answer"], device
                )
                nll_scores[m_name].append(float(loss.item()))

    nll_summary = {}
    for m_name, vals in nll_scores.items():
        nll_summary[m_name] = {
            "mean_nll": float(np.mean(vals)),
            "median_nll": float(np.median(vals)),
            "n_images": len(vals),
        }
        print(
            f"[branch-b nll] {m_name:22s} | mean_nll={nll_summary[m_name]['mean_nll']:.4f} "
            f"| median={nll_summary[m_name]['median_nll']:.4f}",
            flush=True,
        )

    return {
        "lm_gradient_sign": grad_summary,
        "zeroshot_docvqa_nll": nll_summary,
    }


def run_v2_nll_sweep(
    base_model,
    tokenizer,
    cached_by_dataset: Dict[str, List[Dict]],
    ratio: float,
    n_nll: int,
    device: torch.device,
    include_ckpt_v2: bool = False,
) -> Dict:
    """Zero-shot 4x answer NLL sweep on DocVQA + MMBench comparing ToMe, MLP-DRIP, and v2 structural+wpool scales."""
    from vlmeval.vlm.neo.local_models.compressors import build_compressor
    from vlmeval.vlm.neo.local_models.compressors.drip_modules.BP import downsample

    base_model.language_model.eval()
    tome_comp = build_compressor("tome", compression_ratio=ratio).to(device=device, dtype=torch.bfloat16).eval()
    null_tok = torch.zeros(1, 1, 2048, device=device, dtype=torch.bfloat16)

    def _zscore_np(arr: np.ndarray, clip: float = 5.0) -> np.ndarray:
        a = arr.ravel().astype(np.float32)
        s = float(a.std())
        z = (a - float(a.mean())) / (s if s > 1e-5 else 1.0)
        return np.clip(z, -clip, clip)

    def _zscore_t(arr: np.ndarray, scale: float = 1.0, clip: float = 5.0) -> torch.Tensor:
        z = _zscore_np(arr, clip=clip) * float(scale)
        return torch.from_numpy(z).view(1, -1).to(device)

    out_all = {}
    with torch.no_grad():
        for ds_name, items in cached_by_dataset.items():
            subset = items[:n_nll]
            if not subset:
                continue
            print(f"[v2-nll-sweep] {ds_name} (n={len(subset)}, ratio={ratio})...", flush=True)
            nll_scores = {}
            rng_nll = np.random.default_rng(123)

            for item in subset:
                x_4d = item["x_4d"].to(device=device, dtype=torch.bfloat16)
                h, w = int(x_4d.shape[1]), int(x_4d.shape[2])
                L = h * w
                x_lbd = x_4d.reshape(1, L, 2048).transpose(0, 1)

                rand_scores = rng_nll.random(L)
                z_nbr_l2 = _zscore_np(item["struct"]["nbr_l2_2d"])
                z_x_norm = _zscore_np(item["struct"]["x_norm"])
                hybrid_scores = 0.5 * z_nbr_l2 + 0.5 * z_x_norm

                hard_nbr = select_hard_boundaries(item["struct"]["nbr_l2_2d"].ravel(), ratio, "topk")
                hard_xnorm = select_hard_boundaries(item["struct"]["x_norm"].ravel(), ratio, "topk")
                hard_locvar = select_hard_boundaries(item["struct"]["local_var_2d"].ravel(), ratio, "topk")
                hard_hybrid = select_hard_boundaries(hybrid_scores, ratio, "topk")
                hard_oracle = select_hard_boundaries(item["grad_2d"].ravel(), ratio, "topk")

                specs = [
                    ("uncompressed_1x", "uncompressed", None, None),
                    ("tome_4x", "tome", None, None),
                    ("random_4x", "drip", select_hard_boundaries(rand_scores, ratio, "topk"), None),
                    ("mlp_drip_2t", "drip", select_hard_boundaries(item["p_mlp"].ravel(), ratio, "two_tailed"), None),
                    ("nbr_l2_2d_mean", "drip", hard_nbr, None),
                    ("nbr_l2_2d_wpool_s0.5", "drip", hard_nbr, _zscore_t(item["struct"]["nbr_l2_2d"], 0.5)),
                    ("nbr_l2_2d_wpool_s1.0", "drip", hard_nbr, _zscore_t(item["struct"]["nbr_l2_2d"], 1.0)),
                    ("nbr_l2_2d_wpool_s1.5", "drip", hard_nbr, _zscore_t(item["struct"]["nbr_l2_2d"], 1.5)),
                    ("nbr_l2_2d_wpool_s2.0", "drip", hard_nbr, _zscore_t(item["struct"]["nbr_l2_2d"], 2.0)),
                    ("nbr_l2_2d_wpool_s3.0", "drip", hard_nbr, _zscore_t(item["struct"]["nbr_l2_2d"], 3.0)),
                    ("x_norm_wpool_s1.5", "drip", hard_xnorm, _zscore_t(item["struct"]["x_norm"], 1.5)),
                    ("local_var_2d_wpool_s1.5", "drip", hard_locvar, _zscore_t(item["struct"]["local_var_2d"], 1.5)),
                    ("hybrid_wpool_s1.5", "drip", hard_hybrid, torch.from_numpy((hybrid_scores * 1.5).astype(np.float32)).view(1, L).to(device)),
                    ("oracle_grad_wpool_s1.5", "drip", hard_oracle, _zscore_t(item["grad_2d"], 1.5)),
                ]
                if include_ckpt_v2 and "z_tf" in item:
                    z_tf_1d = item["z_tf"].ravel().astype(np.float32)
                    hard_ckpt = select_hard_boundaries(z_tf_1d, ratio, "topk")
                    specs.append(
                        ("driptf_v2_ckpt_wpool", "drip", hard_ckpt, torch.from_numpy(z_tf_1d).view(1, L).to(device))
                    )

                for m_name, kind, hard_np, pool_scores in specs:
                    if m_name not in nll_scores:
                        nll_scores[m_name] = []
                    if kind == "uncompressed":
                        y = x_lbd.squeeze(1)
                        kept = torch.arange(L, device=device, dtype=torch.long)
                    elif kind == "tome":
                        y_tome, kept = tome_comp.forward_with_indices(x_4d)
                        y = y_tome.squeeze(0)
                    else:
                        hard_t = torch.from_numpy(hard_np).view(1, L).to(device)
                        kept = torch.where(hard_t[0] > 0.5)[0]
                        if pool_scores is None:
                            y = downsample(hard_t, x_lbd, null_tok).squeeze(1)
                        else:
                            y = weighted_segment_pool(hard_t, pool_scores, x_lbd).squeeze(1)

                    loss = _run_llm_answer_loss(
                        base_model,
                        tokenizer,
                        y,
                        kept,
                        w,
                        item["question"],
                        item["answer"],
                        device,
                        hint=item.get("hint", ""),
                        options=item.get("options"),
                    )
                    nll_scores[m_name].append(float(loss.item()))

            ds_out = {}
            for m_name, vals in nll_scores.items():
                ds_out[m_name] = {
                    "mean_nll": float(np.mean(vals)),
                    "median_nll": float(np.median(vals)),
                    "n_images": len(vals),
                }
                print(
                    f"[v2-nll {ds_name:14s}] {m_name:24s} | mean_nll={ds_out[m_name]['mean_nll']:.4f} "
                    f"| median={ds_out[m_name]['median_nll']:.4f}",
                    flush=True,
                )
            out_all[ds_name] = ds_out

    return out_all


def run_full_probe(args):
    t0 = time.time()
    from PIL import Image
    import torchvision.transforms as T
    from transformers import AutoTokenizer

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

    # Load full NEOChatModel weights cleanly from cached safetensors
    from vlmeval.vlm.neo.local_models.modeling_neo_chat import NEOChatModel

    base_model = NEOChatModel.from_pretrained(
        args.model_path,
        config=chat_cfg,
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    ).to(device).eval()
    vision_emb = base_model.vision_model.embeddings

    # Instantiate both trained compressors in eval mode
    driptf_kwargs = dict(
        compression_ratio=args.ratio,
        hidden_size=2048,
        d_bp=args.drip_tf_dim,
        n_layers=args.drip_tf_layers,
        n_heads=args.drip_tf_heads,
        mlp_ratio=args.drip_tf_mlp_ratio,
        temperature=0.5,
        inference_mode="topk",
    )
    if args.driptf_v2:
        driptf_kwargs.update(
            struct_prior="nbr_l2_2d",
            pool_mode="weighted",
            train_selection="topk",
            struct_scale_init=args.driptf_struct_scale_init,
        )
    driptf = build_compressor("drip_transformer", **driptf_kwargs).float().to(device).eval()
    if args.driptf_ckpt:
        driptf_weights = os.path.join(args.driptf_ckpt, "drip_transformer.bin")
        if not os.path.exists(driptf_weights):
            raise FileNotFoundError(f"Missing drip_transformer.bin in {args.driptf_ckpt}")
        driptf.load_drip_transformer_weights(driptf_weights)
    elif args.driptf_v2:
        print("[probe] No v2 checkpoint path provided; probing step-0 initialized DRIP-Transformer v2.", flush=True)
    else:
        raise FileNotFoundError(f"Missing drip_transformer.bin in {args.driptf_ckpt}")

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
    cached_docvqa = []
    cached_by_dataset = {"DocVQA_VAL": [], "MMBench_DEV_EN": []}
    max_cache = max(args.n_grad, args.n_nll) if (args.branch_b_diag or args.v2_nll_sweep) else 0
    struct_keys = ("x_norm", "adj_cos_1d", "adj_l2_1d", "nbr_cos_2d", "nbr_l2_2d", "local_var_2d")

    with torch.no_grad():
        for ds_name, tsv_path in datasets:
            print(f"[probe] loading {args.num_images} images from {tsv_path}", flush=True)
            samples = load_tsv_samples(tsv_path, args.num_images)
            assert len(samples) > 0, f"No samples loaded from {tsv_path}"
            print(f"[probe] {ds_name}: loaded {len(samples)} unique images", flush=True)
            if ds_name == "DocVQA_VAL":
                first_docvqa_sample = samples[0]

            recs_tf, recs_mlp = [], []
            recs_struct = {k: [] for k in struct_keys}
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

                # Structural signals on NEO pre-compressor features
                struct = compute_structural_scores(x)
                for sk in struct_keys:
                    arr = struct[sk]
                    lo, hi = float(arr.min()), float(arr.max())
                    p_norm = (arr - lo) / max(hi - lo, 1e-8)
                    recs_struct[sk].append(analyze_single_image(p_norm, arr, grad_2d, ink_2d, args.ratio))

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

                if len(cached_by_dataset[ds_name]) < max_cache:
                    entry = {
                        "id": item["id"],
                        "x_4d": x.detach().cpu(),
                        "grad_2d": grad_2d,
                        "p_tf": p_tf,
                        "z_tf": z_tf_np,
                        "p_mlp": p_mlp,
                        "struct": struct,
                        "question": item["question"],
                        "hint": item.get("hint", ""),
                        "options": item.get("options"),
                        "answer": _parse_first_answer(item["answer"]),
                    }
                    cached_by_dataset[ds_name].append(entry)
                    if ds_name == "DocVQA_VAL":
                        cached_docvqa.append(entry)

            ds_entry = {
                "drip_transformer": aggregate_records(recs_tf),
                "mlp_drip": aggregate_records(recs_mlp),
                "structural": {sk: aggregate_records(recs_struct[sk]) for sk in struct_keys},
                "jaccard_driptf_vs_mlp_topk": float(np.mean(jaccards_tf_vs_mlp_topk)),
                "jaccard_driptf_vs_mlp_twotailed": float(np.mean(jaccards_tf_vs_mlp_2t)),
                "jaccard_driptf_topk_vs_twotailed": float(np.mean(jaccards_tf_topk_vs_2t)),
            }
            if getattr(driptf.boundary_predictor, "struct_scale", None) is not None:
                ds_entry["driptf_v2_meta"] = {
                    "struct_scale": float(driptf.boundary_predictor.struct_scale.detach().float().item()),
                    "last_delta_z_std": float(driptf.boundary_predictor.last_delta_z_std or 0.0),
                    "last_logits_std": float(driptf.boundary_predictor.last_logits_std or 0.0),
                }
            summary[ds_name] = ds_entry
            print(f"[probe] {ds_name} done in {time.time() - t0:.1f}s", flush=True)

    del driptf, mlp_drip
    torch.cuda.empty_cache()

    branch_b_diag = {}
    v2_nll_sweep = {}
    if (args.branch_b_diag and cached_docvqa) or args.v2_nll_sweep:
        tokenizer = AutoTokenizer.from_pretrained(args.model_path, use_fast=False)
        if args.branch_b_diag and cached_docvqa:
            branch_b_diag = run_branch_b_diagnostics(
                base_model=base_model,
                tokenizer=tokenizer,
                cached_docvqa=cached_docvqa,
                ratio=args.ratio,
                n_grad=args.n_grad,
                n_nll=args.n_nll,
                device=device,
            )
        if args.v2_nll_sweep:
            v2_nll_sweep = run_v2_nll_sweep(
                base_model=base_model,
                tokenizer=tokenizer,
                cached_by_dataset=cached_by_dataset,
                ratio=args.ratio,
                n_nll=args.n_nll,
                device=device,
                include_ckpt_v2=args.driptf_v2,
            )

    # Free base model before optional eval smoke
    del base_model, vision_emb, cached_docvqa, cached_by_dataset
    torch.cuda.empty_cache()

    if args.out_png and vis_samples:
        plot_boundary_maps(vis_samples, summary, args.out_png)
        print(f"[probe] saved figure to {args.out_png}", flush=True)

    result = {
        "ratio": args.ratio,
        "driptf_ckpt": args.driptf_ckpt,
        "driptf_v2": bool(args.driptf_v2),
        "mlp_ckpt": args.mlp_ckpt,
        "elapsed_sec": round(time.time() - t0, 2),
        "summary": summary,
        "branch_b_diag": branch_b_diag,
        "v2_nll_sweep": v2_nll_sweep,
        "eval_smoke": {},
    }
    if args.out_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
        with open(args.out_json, "w") as f:
            json.dump(result, f, indent=2)

    eval_smoke_results = {}
    if args.eval_smoke:
        assert first_docvqa_sample is not None
        eval_smoke_results = run_eval_smoke_models(args, first_docvqa_sample)

    result["elapsed_sec"] = round(time.time() - t0, 2)
    result["eval_smoke"] = eval_smoke_results

    if args.out_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
        with open(args.out_json, "w") as f:
            json.dump(result, f, indent=2)
        print(f"[probe] saved JSON to {args.out_json}", flush=True)

    print("\n===== SUMMARY =====")
    print(json.dumps(result["summary"], indent=2))


def run_eval_smoke_models(args, first_docvqa_sample):
    from peft import PeftModel
    from vlmeval.config import supported_VLM

    if args.eval_smoke_models:
        model_specs = []
        for raw_key in args.eval_smoke_models.split(","):
            key = raw_key.strip()
            if not key:
                continue
            expected_mode = "two_tailed" if key.endswith("-twotailed") else "topk"
            model_specs.append((key, expected_mode))
    else:
        ratio_tag = f"{int(round(1.0 / args.ratio))}x"
        key_prefix = (
            f"NEO-2B-SFT-OV-LLaVA-llava66k-DRIPTF-v2-{ratio_tag}"
            if args.driptf_v2
            else f"NEO-2B-SFT-OV-LLaVA-llava66k-DRIPTF-{ratio_tag}"
        )
        model_specs = [
            (f"{key_prefix}-topk", "topk"),
            (f"{key_prefix}-twotailed", "two_tailed"),
        ]
    assert len(model_specs) > 0, "No model keys resolved for --eval-smoke"

    eval_smoke_results = {}
    with tempfile.TemporaryDirectory() as tmpdir:
        img_path = os.path.join(tmpdir, "docvqa_0.png")
        first_docvqa_sample["image"].save(img_path)
        q = first_docvqa_sample["question"]
        gt = first_docvqa_sample["answer"]

        for model_key, expected_mode in model_specs:
            assert model_key in supported_VLM, f"Missing config.py key {model_key}"
            print(f"[eval-smoke] loading {model_key} ...", flush=True)
            vlm = supported_VLM[model_key]()
            comp = vlm.model.compressor
            actual_mode = comp.boundary_predictor.inference_mode
            assert actual_mode == expected_mode, f"Expected mode {expected_mode}, got {actual_mode}"
            if args.driptf_v2:
                assert comp.boundary_predictor.struct_prior == "nbr_l2_2d", (
                    f"Expected v2 struct_prior='nbr_l2_2d', got {comp.boundary_predictor.struct_prior!r}"
                )
                assert comp.pool_mode == "weighted", (
                    f"Expected v2 pool_mode='weighted', got {comp.pool_mode!r}"
                )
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
            expected_ratio = float(comp.compression_ratio)
            expected_k = max(1, min(int(T * expected_ratio), T))
            assert int(kept.numel()) == expected_k, (
                f"Token budget mismatch for {model_key}: got {kept.numel()}, expected {expected_k} (T={T}, ratio={expected_ratio})"
            )
            eval_smoke_results[model_key] = {
                "compression_ratio": expected_ratio,
                "inference_mode": actual_mode,
                "struct_scale": float(comp.boundary_predictor.struct_scale.detach().float().item()),
                "native_tokens": T,
                "compressed_tokens": int(kept.numel()),
                "question": q,
                "ground_truth": gt,
                "response": resp,
            }
            print(
                f"[eval-smoke] PASS {model_key}: T={T}->{kept.numel()} tok (ratio={expected_ratio}) | Q={q!r} | A={resp!r} (GT={gt!r})",
                flush=True,
            )
            del vlm
            torch.cuda.empty_cache()
    return eval_smoke_results


def run_eval_smoke_only(args):
    t0 = time.time()
    tsv_path = os.path.join(args.lmudata, "DocVQA_VAL.tsv")
    samples = load_tsv_samples(tsv_path, 1)
    assert len(samples) > 0, f"No samples loaded from {tsv_path}"
    eval_smoke_results = run_eval_smoke_models(args, samples[0])
    result = {
        "eval_smoke_only": True,
        "driptf_v2": bool(args.driptf_v2),
        "elapsed_sec": round(time.time() - t0, 2),
        "eval_smoke": eval_smoke_results,
    }
    if args.out_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
        with open(args.out_json, "w") as f:
            json.dump(result, f, indent=2)
        print(f"[eval-smoke] saved JSON to {args.out_json}", flush=True)
    print(json.dumps(result, indent=2), flush=True)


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
    ap.add_argument("--eval-smoke-only", action="store_true")
    ap.add_argument("--eval-smoke-models", default="")
    ap.add_argument("--branch-b-diag", action="store_true")
    ap.add_argument("--v2-nll-sweep", action="store_true")
    ap.add_argument("--driptf-v2", action="store_true")
    ap.add_argument("--driptf-struct-scale-init", type=float, default=1.5)
    ap.add_argument("--n-grad", type=int, default=8)
    ap.add_argument("--n-nll", type=int, default=16)
    args = ap.parse_args()

    if args.unit_test:
        run_unit_test()
    elif args.eval_smoke_only:
        run_eval_smoke_only(args)
    else:
        run_full_probe(args)


if __name__ == "__main__":
    main()
