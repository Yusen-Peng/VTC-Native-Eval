import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

def sym_merge_downsample(
    boundaries: torch.Tensor,
    hidden: torch.Tensor,
    null_group: torch.Tensor,
) -> torch.Tensor:
    """Exact discrete segment-mean forward pass with local count-weighted symmetric-merge STE.

    Unlike BP_alternative.diff_downsample (which backpropagates through boundaries.cumsum(dim=1),
    causing O(L^1.5) gradient explosion and inverted spatial credit assignment), this operator keeps
    every boundary gradient strictly local to the two adjacent segments (k, k+1) it separates:
    decreasing b[e_k] by eps softly blends y_k and y_{k+1} toward their exact combined mean.
    Forward output matches discrete downsample() in fp32, in O(L * D) time and memory.
    """
    B, L = boundaries.shape
    _, _, D = hidden.shape
    if B != 1:
        raise NotImplementedError("sym_merge_downsample currently supports batch size 1.")

    b_hard = boundaries.detach() > 0.5
    end_idx = torch.where(b_hard[0])[0]
    S = int(end_idx.numel())
    if S == 0:
        return null_group.expand(1, B, D).to(device=hidden.device, dtype=hidden.dtype)

    cum_hard = b_hard.long().cumsum(dim=1)
    rsi = cum_hard - b_hard.long()  # [1, L] in [0, S - 1]

    x_bld = hidden.transpose(0, 1).float()  # [1, L, D]
    seg_sum = torch.zeros(B, S, D, device=hidden.device, dtype=torch.float32)
    seg_sum.scatter_add_(1, rsi.unsqueeze(-1).expand(B, L, D), x_bld)
    prev_end = F.pad(end_idx[:-1], (1, 0), value=-1)
    seg_cnt = (end_idx - prev_end).to(torch.float32).view(1, S, 1).clamp_min(1.0)
    y = seg_sum / seg_cnt  # [1, S, D]

    if S > 1:
        b_edge = boundaries[:, end_idx[:-1]]  # [1, S - 1]
        db_edge = (b_edge - b_edge.detach()).float().unsqueeze(-1)  # 0 forward, 1 backward
        n_left = seg_cnt[:, :-1, :]
        n_right = seg_cnt[:, 1:, :]
        n_tot = (n_left + n_right).clamp_min(1.0)
        # Detach diff_y so dL/d(hidden) stays the exact segment-mean gradient.
        diff_y = (y[:, 1:, :] - y[:, :-1, :]).detach()
        delta = torch.zeros_like(y)
        delta[:, :-1, :] = delta[:, :-1, :] + (-db_edge) * (n_right / n_tot) * diff_y
        delta[:, 1:, :] = delta[:, 1:, :] + (-db_edge) * (-n_left / n_tot) * diff_y
        y = y + delta

    return y.transpose(0, 1).to(hidden.dtype)


def weighted_segment_pool(
    hard_boundaries: torch.Tensor,
    scores: torch.Tensor,
    hidden: torch.Tensor,
    null_group: torch.Tensor,
) -> torch.Tensor:
    """Differentiable intra-segment softmax pooling: y_k = sum_{j in seg_k} softmax(scores_j) * hidden_j.

    Forward reduces dilution of high-detail tokens by trailing uniform background tokens inside
    each 1D segment; backward delivers exact, smooth (non-STE) LM-loss gradients to every token
    inside every multi-token segment in O(L * D) time and memory.
    """
    B, L = hard_boundaries.shape
    _, _, D = hidden.shape
    if B != 1:
        raise NotImplementedError("weighted_segment_pool currently supports batch size 1.")

    b_hard = hard_boundaries.detach() > 0.5
    end_idx = torch.where(b_hard[0])[0]
    S = int(end_idx.numel())
    if S == 0:
        return null_group.expand(1, B, D).to(device=hidden.device, dtype=hidden.dtype)

    rsi = b_hard.long().cumsum(dim=1) - b_hard.long()  # [1, L] in [0, S - 1]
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


def _zscore_clamp(t: torch.Tensor, clip: float = 5.0) -> torch.Tensor:
    flat = t.reshape(t.shape[0], -1)
    mean = flat.mean(dim=-1, keepdim=True)
    std = flat.std(dim=-1, keepdim=True, unbiased=False).clamp_min(1e-5)
    return ((flat - mean) / std).clamp(-clip, clip)


def compute_2d_structural_features(
    x_flat: torch.Tensor,
    h: int,
    w: int,
    clip: float = 5.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute standardized per-image 2D local dissimilarity and patch norm features in fp32.

    Returns:
        z_nbr_l2: [B, h*w] standardized 4-neighbor L2 dissimilarity (clamped to [-clip, clip])
        struct_feats: [B, h*w, 3] stacked [z_nbr_l2, z_nbr_cos, z_x_norm]
    """
    with torch.no_grad():
        B, L, D = x_flat.shape
        x_2d = x_flat.detach().float().view(B, h, w, D)
        x_norm = x_2d.norm(dim=-1)  # [B, h, w]
        x_unit = F.normalize(x_2d, dim=-1, eps=1e-6)

        l2_sum = torch.zeros(B, h, w, device=x_2d.device, dtype=torch.float32)
        cos_sum = torch.zeros(B, h, w, device=x_2d.device, dtype=torch.float32)
        cnt = torch.zeros(B, h, w, device=x_2d.device, dtype=torch.float32)

        if w > 1:
            d_h = (x_2d[:, :, 1:, :] - x_2d[:, :, :-1, :]).norm(dim=-1)
            c_h = (x_unit[:, :, 1:, :] * x_unit[:, :, :-1, :]).sum(dim=-1).clamp(-1.0, 1.0)
            l2_sum[:, :, :-1] += d_h
            l2_sum[:, :, 1:] += d_h
            cos_sum[:, :, :-1] += c_h
            cos_sum[:, :, 1:] += c_h
            cnt[:, :, :-1] += 1.0
            cnt[:, :, 1:] += 1.0
        if h > 1:
            d_v = (x_2d[:, 1:, :, :] - x_2d[:, :-1, :, :]).norm(dim=-1)
            c_v = (x_unit[:, 1:, :, :] * x_unit[:, :-1, :, :]).sum(dim=-1).clamp(-1.0, 1.0)
            l2_sum[:, :-1, :] += d_v
            l2_sum[:, 1:, :] += d_v
            cos_sum[:, :-1, :] += c_v
            cos_sum[:, 1:, :] += c_v
            cnt[:, :-1, :] += 1.0
            cnt[:, 1:, :] += 1.0

        cnt = cnt.clamp_min(1.0)
        nbr_l2 = l2_sum / cnt
        nbr_cos = (0.5 * (1.0 - cos_sum / cnt)).clamp(0.0, 1.0)

        z_nbr_l2 = _zscore_clamp(nbr_l2, clip=clip)
        z_nbr_cos = _zscore_clamp(nbr_cos, clip=clip)
        z_x_norm = _zscore_clamp(x_norm, clip=clip)
        struct_feats = torch.stack((z_nbr_l2, z_nbr_cos, z_x_norm), dim=-1)
    return z_nbr_l2, struct_feats


