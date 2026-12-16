import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import BaseVTCCompressor
from .drip_modules.BP import downsample
from .registry import register_compressor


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


def _rotate_2d(
    t: torch.Tensor,
    pos_h: torch.Tensor,
    pos_w: torch.Tensor,
    theta: float = 10000.0,
) -> torch.Tensor:
    """2D RoPE on attention heads: first half rotates with row, second half with column.

    Args:
        t: [B, heads, L, head_dim]
        pos_h, pos_w: [L]
    """
    d = t.shape[-1] // 2
    inv_freq = 1.0 / (theta ** (torch.arange(0, d, 2, device=t.device, dtype=torch.float32) / d))
    halves = []
    for x, pos in ((t[..., :d], pos_h), (t[..., d:], pos_w)):
        angle = pos.float()[:, None] * inv_freq  # [L, d/2]
        cos, sin = angle.cos(), angle.sin()
        x1, x2 = x[..., 0::2].float(), x[..., 1::2].float()
        halves.append(torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1).flatten(-2))
    return torch.cat(halves, dim=-1).to(t.dtype)


class TransformerBPBlock(nn.Module):
    """Pre-Norm 2D-RoPE self-attention + GELU FFN block for boundary prediction."""

    def __init__(self, d_bp: int, n_heads: int, mlp_ratio: int = 4, rope_theta: float = 10000.0):
        super().__init__()
        if d_bp % n_heads != 0:
            raise ValueError(f"d_bp ({d_bp}) must be divisible by n_heads ({n_heads})")
        head_dim = d_bp // n_heads
        if head_dim % 4 != 0:
            raise ValueError(f"head_dim ({head_dim}) must be divisible by 4 for 2D RoPE")
        self.d_bp = d_bp
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.rope_theta = rope_theta

        self.norm1 = nn.LayerNorm(d_bp)
        self.q_proj = nn.Linear(d_bp, d_bp)
        self.k_proj = nn.Linear(d_bp, d_bp)
        self.v_proj = nn.Linear(d_bp, d_bp)
        self.o_proj = nn.Linear(d_bp, d_bp)

        self.norm2 = nn.LayerNorm(d_bp)
        self.mlp = nn.Sequential(
            nn.Linear(d_bp, d_bp * mlp_ratio),
            nn.GELU(),
            nn.Linear(d_bp * mlp_ratio, d_bp),
        )

    def forward(
        self,
        x: torch.Tensor,
        pos_h: torch.Tensor,
        pos_w: torch.Tensor,
        use_sdpa: bool = True,
        attn_dtype: Optional[torch.dtype] = None,
    ) -> torch.Tensor:
        B, N, D = x.shape
        h = self.norm1(x)
        q = self.q_proj(h).view(B, N, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(B, N, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(B, N, self.n_heads, self.head_dim).transpose(1, 2)
        q = _rotate_2d(q, pos_h, pos_w, theta=self.rope_theta)
        k = _rotate_2d(k, pos_h, pos_w, theta=self.rope_theta)

        if use_sdpa:
            # Cast q/k/v to bf16/fp16 when available on CUDA so Flash/MemEfficient SDPA runs,
            # while keeping master weights and residual stream in fp32.
            if attn_dtype in (torch.bfloat16, torch.float16) and q.is_cuda:
                out = F.scaled_dot_product_attention(
                    q.to(attn_dtype), k.to(attn_dtype), v.to(attn_dtype)
                ).to(h.dtype)
            else:
                out = F.scaled_dot_product_attention(q, k, v)
        else:
            # Explicit matmul attention so torch FlopCounterMode / fvcore counts attention MACs accurately.
            attn = (q @ k.transpose(-2, -1)) * (self.head_dim ** -0.5)
            attn = attn.float().softmax(dim=-1).to(v.dtype)
            out = attn @ v

        out = out.transpose(1, 2).reshape(B, N, D)
        x = x + self.o_proj(out)
        x = x + self.mlp(self.norm2(x))
        return x


class TransformerBoundaryPredictor(nn.Module):
    """Bottlenecked Pre-Norm 2D-RoPE Transformer boundary predictor for DRIP.

    Supports both:
      - v1 (`struct_prior="none"`, `train_selection="bernoulli"`): pure Transformer logits + RelaxedBernoulli.
      - v2 (`struct_prior="nbr_l2_2d"`, `train_selection="topk"`): 2D local L2 dissimilarity structural residual
        prior (`logits = struct_scale * z_nbr_l2 + delta_z_TF`) with 3-channel structural feature fusion into
        the 2D-RoPE Transformer and deterministic top-k boundary selection during both training and inference.
    """

    def __init__(
        self,
        d_model: int,
        d_bp: int = 512,
        n_layers: int = 1,
        n_heads: int = 8,
        mlp_ratio: int = 4,
        temp: float = 0.1,
        prior: float = 0.25,
        threshold: float = 0.5,
        inference_mode: str = "topk",
        use_sdpa: bool = True,
        rope_theta: float = 10000.0,
        struct_prior: str = "none",
        struct_scale_init: float = 1.5,
        train_selection: str = "bernoulli",
    ):
        super().__init__()
        if inference_mode not in ("topk", "two_tailed"):
            raise ValueError(f"inference_mode must be 'topk' or 'two_tailed', got {inference_mode!r}")
        if struct_prior not in ("none", "nbr_l2_2d"):
            raise ValueError(f"struct_prior must be 'none' or 'nbr_l2_2d', got {struct_prior!r}")
        if train_selection not in ("bernoulli", "topk"):
            raise ValueError(f"train_selection must be 'bernoulli' or 'topk', got {train_selection!r}")

        self.d_model = d_model
        self.d_bp = d_bp
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.mlp_ratio = mlp_ratio
        self.temp = temp
        self.prior = prior
        self.compression_rate = prior
        self.threshold = threshold
        self.inference_mode = inference_mode
        self.use_sdpa = use_sdpa
        self.struct_prior = struct_prior
        self.struct_scale_init = float(struct_scale_init)
        self.train_selection = train_selection

        self.in_norm = nn.LayerNorm(d_model)
        self.in_proj = nn.Linear(d_model, d_bp)
        if self.struct_prior != "none":
            self.struct_in_proj = nn.Linear(3, d_bp)
            self.struct_scale = nn.Parameter(torch.tensor(self.struct_scale_init, dtype=torch.float32))
        else:
            self.struct_in_proj = None
            self.struct_scale = None
        self.blocks = nn.ModuleList(
            [TransformerBPBlock(d_bp, n_heads, mlp_ratio=mlp_ratio, rope_theta=rope_theta) for _ in range(n_layers)]
        )
        self.out_norm = nn.LayerNorm(d_bp)
        self.head = nn.Linear(d_bp, 1)

        self.last_logits = None
        self.last_delta_z_std = None
        self.last_logits_std = None

        self.reset_parameters()

    def reset_parameters(self):
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.LayerNorm)):
                m.reset_parameters()
        # Small non-zero head weight so step-0 logits stay near prior (or struct_scale * z_nbr_l2)
        # while still delivering strictly non-zero gradients to all Transformer layers on step 0.
        nn.init.normal_(self.head.weight, mean=0.0, std=0.05 / math.sqrt(self.d_bp))
        if self.struct_prior != "none":
            nn.init.normal_(self.struct_in_proj.weight, mean=0.0, std=0.25 / math.sqrt(3.0))
            nn.init.zeros_(self.struct_in_proj.bias)
            self.struct_scale.data.fill_(self.struct_scale_init)
            nn.init.zeros_(self.head.bias)
        else:
            p = min(max(float(self.prior), 1e-4), 1.0 - 1e-4)
            nn.init.constant_(self.head.bias, math.log(p / (1.0 - p)))

    def predict_logits(
        self,
        x_flat: torch.Tensor,
        h: int,
        w: int,
        attn_dtype: Optional[torch.dtype] = None,
    ) -> torch.Tensor:
        """Return boundary logits of shape [B, h*w] in fp32."""
        weight_dtype = self.in_proj.weight.dtype
        hidden = x_flat.to(weight_dtype)
        hidden = self.in_proj(self.in_norm(hidden))

        z_struct = None
        if self.struct_prior == "nbr_l2_2d":
            z_struct, struct_feats = compute_2d_structural_features(x_flat, h, w)
            hidden = hidden + self.struct_in_proj(struct_feats.to(weight_dtype))

        pos_h = torch.arange(h, device=hidden.device, dtype=torch.float32).repeat_interleave(w)
        pos_w = torch.arange(w, device=hidden.device, dtype=torch.float32).repeat(h)

        for blk in self.blocks:
            hidden = blk(hidden, pos_h, pos_w, use_sdpa=self.use_sdpa, attn_dtype=attn_dtype)

        delta_z = self.head(self.out_norm(hidden)).squeeze(-1).float()
        if z_struct is not None:
            logits = self.struct_scale.float() * z_struct + delta_z
        else:
            logits = delta_z

        self.last_delta_z_std = float(delta_z.detach().std(unbiased=False).item())
        self.last_logits_std = float(logits.detach().std(unbiased=False).item())
        return logits

    def _select_hard_boundaries(self, scores: torch.Tensor, mode: str) -> torch.Tensor:
        B, T = scores.shape
        k = max(1, min(int(T * self.compression_rate), T))
        hard_boundaries = torch.zeros_like(scores)

        if k > 1:
            n = k - 1
            if mode == "topk":
                topk_idx = scores[:, :-1].topk(k=n, dim=-1, largest=True).indices
                hard_boundaries.scatter_(1, topk_idx, 1.0)
            else:
                # Overlap-proof two-tailed 5:5 selection using argsort (immune to ties).
                order = scores[:, :-1].argsort(dim=-1, descending=True)
                n_high = round(n * 0.5)
                n_low = n - n_high
                if n_high > 0:
                    hard_boundaries.scatter_(1, order[:, :n_high], 1.0)
                if n_low > 0:
                    hard_boundaries.scatter_(1, order[:, (T - 1) - n_low :], 1.0)

        hard_boundaries[:, -1] = 1.0
        return hard_boundaries

    def forward(
        self,
        x_flat: torch.Tensor,
        h: int,
        w: int,
        attn_dtype: Optional[torch.dtype] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        boundary_logits = self.predict_logits(x_flat, h, w, attn_dtype=attn_dtype)
        self.last_logits = boundary_logits
        boundary_probs = torch.sigmoid(boundary_logits)
        if self.train_selection == "topk":
            with torch.no_grad():
                hard_boundaries = self._select_hard_boundaries(boundary_logits.detach(), mode="topk")
            return boundary_probs, hard_boundaries

        with torch.no_grad():
            bernoulli = torch.distributions.relaxed_bernoulli.RelaxedBernoulli(
                temperature=self.temp,
                logits=boundary_logits,
            )
            hard_raw = (bernoulli.rsample() > self.threshold).float()
        # Deterministic probability STE: stochastic exploration in forward, low-variance
        # d(hard)/d(logit) = p*(1-p) in backward without 1/temp variance amplification.
        hard_boundaries = hard_raw - boundary_probs.detach() + boundary_probs
        return boundary_probs, hard_boundaries

    def inference(
        self,
        x_flat: torch.Tensor,
        h: int,
        w: int,
        attn_dtype: Optional[torch.dtype] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        boundary_logits = self.predict_logits(x_flat, h, w, attn_dtype=attn_dtype)
        self.last_logits = boundary_logits
        boundary_probs = torch.sigmoid(boundary_logits)
        # Ranking on logits avoids sigmoid float32 saturation ties when |logit| is large.
        hard_boundaries = self._select_hard_boundaries(boundary_logits, mode=self.inference_mode)
        return boundary_probs, hard_boundaries

    def calc_loss(self, preds: torch.Tensor) -> torch.Tensor:
        preds_f = preds.float()
        total_count = preds_f.size(-1)
        target_count = preds_f.sum(dim=-1).clamp(min=1e-6, max=total_count - 1e-6)
        binomial = torch.distributions.binomial.Binomial(
            total_count=total_count,
            probs=torch.tensor([self.prior], device=preds_f.device, dtype=preds_f.dtype),
            validate_args=False,
        )
        return -binomial.log_prob(target_count).mean() / total_count


@register_compressor("drip_transformer")
class DRIPTransformerCompressor(BaseVTCCompressor):
    """DRIP compressor with a bottlenecked 2D-RoPE Transformer boundary predictor and differentiable downsampling."""

    def __init__(
        self,
        compression_ratio: float = 1.0,
        hidden_size: int = 2048,
        d_bp: int = 512,
        n_layers: int = 1,
        n_heads: int = 8,
        mlp_ratio: int = 4,
        temperature: float = 0.1,
        threshold: float = 0.5,
        inference_mode: str = "topk",
        use_sdpa: bool = True,
        struct_prior: str = "none",
        pool_mode: str = "mean",
        train_selection: str = "bernoulli",
        struct_scale_init: float = 1.5,
        drip_transformer_path: Optional[str] = None,
    ):
        super().__init__(compression_ratio)
        if pool_mode not in ("mean", "weighted"):
            raise ValueError(f"pool_mode must be 'mean' or 'weighted', got {pool_mode!r}")

        self.hidden_size = hidden_size
        self.d_bp = d_bp
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.mlp_ratio = mlp_ratio
        self.temperature = temperature
        self.inference_mode = inference_mode
        self.struct_prior = struct_prior
        self.pool_mode = pool_mode
        self.train_selection = train_selection
        self.struct_scale_init = float(struct_scale_init)

        self.boundary_predictor = TransformerBoundaryPredictor(
            d_model=hidden_size,
            d_bp=d_bp,
            n_layers=n_layers,
            n_heads=n_heads,
            mlp_ratio=mlp_ratio,
            temp=temperature,
            prior=compression_ratio,
            threshold=threshold,
            inference_mode=inference_mode,
            use_sdpa=use_sdpa,
            struct_prior=struct_prior,
            struct_scale_init=struct_scale_init,
            train_selection=train_selection,
        )
        # Non-trainable fallback buffer (S >= 1 always because the last token is forced to 1.0).
        self.register_buffer("null_token", torch.zeros(1, 1, hidden_size), persistent=False)

        self.last_boundary_loss = None
        self.last_boundaries = None
        self.last_soft_boundaries = None
        self.last_kept_indices = None

    def reset_parameters(self):
        self.boundary_predictor.reset_parameters()

    def load_drip_transformer_weights(self, weights_path: str):
        print(f"Loading DRIP-Transformer weights from {weights_path}", flush=True)
        sd = torch.load(weights_path, map_location="cpu", weights_only=True)
        sd = sd.get("state_dict", sd)
        self.load_state_dict(sd, strict=True)
        print(
            f"DRIP-Transformer weights loaded (ratio={self.compression_ratio}, "
            f"d_bp={self.d_bp}, layers={self.n_layers}, heads={self.n_heads}, "
            f"inference_mode={self.boundary_predictor.inference_mode}, "
            f"struct_prior={self.struct_prior}, pool_mode={self.pool_mode}, "
            f"train_selection={self.train_selection})",
            flush=True,
        )

    def num_output_tokens(self, h: int, w: int) -> int:
        N = h * w
        return max(1, min(int(N * self.compression_ratio), N))

    def kept_indices(self, h: int, w: int, device: Optional[torch.device] = None) -> torch.Tensor:
        if self.last_kept_indices is None:
            raise RuntimeError("DRIP-Transformer kept_indices() called before forward_with_indices().")
        return self.last_kept_indices.to(device=device)

    def _predict_boundaries(
        self, x_flat: torch.Tensor, h: int, w: int, attn_dtype: Optional[torch.dtype] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.training:
            soft_boundaries, hard_boundaries = self.boundary_predictor(x_flat, h, w, attn_dtype=attn_dtype)
        else:
            soft_boundaries, hard_boundaries = self.boundary_predictor.inference(x_flat, h, w, attn_dtype=attn_dtype)

        self.last_soft_boundaries = soft_boundaries.detach()

        # Force the final token to terminate the last segment (preserving gradients on [:, :-1]).
        hard_boundaries = torch.cat(
            [
                hard_boundaries[:, :-1],
                torch.ones_like(hard_boundaries[:, -1:]),
            ],
            dim=-1,
        )
        return soft_boundaries, hard_boundaries

    def forward_with_indices(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if x.ndim != 4:
            raise ValueError(f"DRIPTransformerCompressor expects [B, H, W, D], got {tuple(x.shape)}")
        B, h, w, D = x.shape
        if B != 1:
            raise NotImplementedError("DRIPTransformerCompressor currently supports one image per call.")
        if D != self.hidden_size:
            raise ValueError(f"Expected hidden size {self.hidden_size}, got {D}")

        out_dtype = x.dtype
        x_flat = x.reshape(B, h * w, D)
        N = h * w

        if self.compression_ratio == 1.0:
            indices = torch.arange(N, device=x.device)
            self.last_boundary_loss = x.new_zeros((), dtype=torch.float32)
            self.last_boundaries = torch.ones(1, N, device=x.device, dtype=torch.float32)
            self.last_soft_boundaries = self.last_boundaries
            self.last_kept_indices = indices
            return x_flat, indices

        soft_boundaries, hard_boundaries = self._predict_boundaries(x_flat, h, w, attn_dtype=out_dtype)
        indices = torch.where(hard_boundaries[0].detach() > 0.5)[0]
        self.last_kept_indices = indices.detach()

        if self.pool_mode == "weighted":
            logits_for_pool = self.boundary_predictor.last_logits
            self.boundary_predictor.last_logits = None
            compressed = weighted_segment_pool(
                hard_boundaries=hard_boundaries,
                scores=logits_for_pool,
                hidden=x_flat.transpose(0, 1),
                null_group=self.null_token,
            ).transpose(0, 1)
            if self.training:
                if self.train_selection == "topk":
                    self.last_boundary_loss = x.new_zeros((), dtype=torch.float32)
                else:
                    self.last_boundary_loss = self.boundary_predictor.calc_loss(soft_boundaries)
            else:
                self.last_boundary_loss = None
        elif self.training:
            self.boundary_predictor.last_logits = None
            compressed = sym_merge_downsample(
                boundaries=hard_boundaries,
                hidden=x_flat.transpose(0, 1),
                null_group=self.null_token,
            ).transpose(0, 1)
            self.last_boundary_loss = self.boundary_predictor.calc_loss(soft_boundaries)
        else:
            self.boundary_predictor.last_logits = None
            compressed = downsample(
                boundaries=hard_boundaries,
                hidden=x_flat.transpose(0, 1),
                null_group=self.null_token,
            ).transpose(0, 1)
            self.last_boundary_loss = None

        compressed = compressed.to(out_dtype)
        self.last_boundaries = hard_boundaries.detach()

        assert compressed.shape[1] == indices.numel(), (
            f"DRIP-Transformer token mismatch: {compressed.shape[1]} compressed tokens vs {indices.numel()} boundaries"
        )
        return compressed, indices

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        compressed, _ = self.forward_with_indices(x)
        return compressed
