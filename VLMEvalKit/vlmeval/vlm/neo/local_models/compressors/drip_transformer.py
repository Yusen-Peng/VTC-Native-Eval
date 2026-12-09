import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .drip import DRIPCompressor
from .drip_modules.BP import downsample
from .registry import register_compressor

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

    def __init__(self, d_bp: int, n_heads: int, intermediate_size: int = 4096, rope_theta: float = 10000.0):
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
            nn.Linear(d_bp, intermediate_size),
            nn.GELU(),
            nn.Linear(intermediate_size, d_bp),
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
    """Bottlenecked Pre-Norm 2D-RoPE Transformer boundary predictor for DRIP."""
    def __init__(
        self,
        d_model: int,
        d_bp: int = 512,
        n_layers: int = 1,
        n_heads: int = 8,
        intermediate_size: int = 4096,
        temp: float = 0.1,
        prior: float = 0.25,
        threshold: float = 0.5,
        inference_mode: str = "topk",
        use_sdpa: bool = True,
        rope_theta: float = 10000.0,
    ):
        super().__init__()
        if inference_mode not in ("topk", "two_tailed"):
            raise ValueError(f"inference_mode must be 'topk' or 'two_tailed', got {inference_mode!r}")

        self.d_model = d_model
        self.d_bp = d_bp
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.intermediate_size = intermediate_size
        self.temp = temp
        self.prior = prior
        self.compression_rate = prior
        self.threshold = threshold
        self.inference_mode = inference_mode
        self.use_sdpa = use_sdpa

        self.in_norm = nn.LayerNorm(d_model)
        self.in_proj = nn.Linear(d_model, d_bp)
        self.blocks = nn.ModuleList(
            [TransformerBPBlock(d_bp, n_heads, intermediate_size=intermediate_size, rope_theta=rope_theta) for _ in range(n_layers)]
        )
        self.out_norm = nn.LayerNorm(d_bp)
        self.head = nn.Linear(d_bp, 1)

        self.reset_parameters()

    def reset_parameters(self):
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.LayerNorm)):
                m.reset_parameters()
        # Small non-zero head weight so step-0 logits stay near logit(prior) while still
        # delivering strictly non-zero gradients to all Transformer layers on step 0.
        nn.init.normal_(self.head.weight, mean=0.0, std=0.05 / math.sqrt(self.d_bp))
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
        pos_h = torch.arange(h, device=hidden.device, dtype=torch.float32).repeat_interleave(w)
        pos_w = torch.arange(w, device=hidden.device, dtype=torch.float32).repeat(h)
        for blk in self.blocks:
            hidden = blk(hidden, pos_h, pos_w, use_sdpa=self.use_sdpa, attn_dtype=attn_dtype)
        logits = self.head(self.out_norm(hidden)).squeeze(-1).float()
        return logits

    def forward(
        self,
        x_flat: torch.Tensor,
        h: int,
        w: int,
        attn_dtype: Optional[torch.dtype] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        boundary_logits = self.predict_logits(x_flat, h, w, attn_dtype=attn_dtype)
        boundary_probs = torch.sigmoid(boundary_logits)
        bernoulli = torch.distributions.relaxed_bernoulli.RelaxedBernoulli(
            temperature=self.temp,
            probs=boundary_probs,
        )
        soft_boundaries = bernoulli.rsample()
        # Original DRIP thresholding
        hard_boundaries = (soft_boundaries > self.threshold).float()
        hard_boundaries = (
            hard_boundaries - soft_boundaries.detach() + soft_boundaries
        )
        return soft_boundaries, hard_boundaries

    def inference(
        self,
        x_flat: torch.Tensor,
        h: int,
        w: int,
        attn_dtype: Optional[torch.dtype] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        boundary_logits = self.predict_logits(x_flat, h, w, attn_dtype=attn_dtype)
        boundary_probs = torch.sigmoid(boundary_logits)
        
        B, T = boundary_probs.shape
        k = max(1, min(int(T * self.compression_rate), T))
        hard_boundaries = torch.zeros_like(boundary_probs)

        if k > 1:
            # Naive Top-K
            # topk_idx = boundary_probs[:, :-1].topk(k=k - 1, dim=-1).indices
            # hard_boundaries.scatter_(1, topk_idx, 1.0)

            # Two-tailed Top-K
            n = k - 1
            # high-probability boundaries
            n_high = round(n * 0.5)
            n_low = n - n_high
            high_idx = boundary_probs[:, :-1].topk(k=n_high, dim=-1, largest=True).indices
            low_idx = boundary_probs[:, :-1].topk(k=n_low, dim=-1, largest=False).indices
            hard_boundaries.scatter_(1, high_idx, 1.0)
            hard_boundaries.scatter_(1, low_idx, 1.0)

        hard_boundaries[:, -1] = 1.0
        return boundary_probs, hard_boundaries
    
    def calc_loss(self, preds):
        # B x T
        total_count = preds.size(-1)
        target_count = preds.sum(dim=-1)
        binomial = torch.distributions.binomial.Binomial(
            total_count=total_count,
            probs=torch.Tensor([self.prior]).to(preds.device)
        )
        loss_boundaries = -binomial.log_prob(target_count).mean() / total_count
        return loss_boundaries

@register_compressor("drip_transformer")
class DRIPTransformerCompressor(DRIPCompressor):

    def __init__(
        self,
        compression_ratio: float = 1.0,
        hidden_size: int = 2048,
        d_bp: int = 512,
        n_layers: int = 1,
        n_heads: int = 8,
        temperature: float = 0.1,
        threshold: float = 0.5,
        inference_mode: str = "topk",
        use_sdpa: bool = True,
        drip_transformer_path: Optional[str] = None,
        intermediate_size: int = 4096,
        smart_init: bool = False,
        drip_path: Optional[str] = None,
    ):
        super().__init__(
            compression_ratio=compression_ratio,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            temperature=temperature,
            threshold=threshold,
            smart_init=smart_init,
            drip_path=drip_path,
        )
    
        self.d_bp = d_bp
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.inference_mode = inference_mode

        # Replace the original MLP boundary predictor.
        self.boundary_predictor = TransformerBoundaryPredictor(
            d_model=hidden_size,
            d_bp=d_bp,
            n_layers=n_layers,
            n_heads=n_heads,
            intermediate_size=intermediate_size,
            temp=temperature,
            prior=compression_ratio,
            threshold=threshold,
            inference_mode=inference_mode,
            use_sdpa=use_sdpa,
        )

        # Preserve the original Transformer implementation's
        # non-trainable null token.
        del self.null_token
        self.register_buffer("null_token", torch.zeros(1, 1, hidden_size), persistent=False)

    def reset_parameters(self):
        self.boundary_predictor.reset_parameters()

    def load_drip_transformer_weights(self, weights_path):
        self.load_drip_weights(weights_path)

    def _predict_boundaries(self, x):
        h, w = self.spatial_shape
        if self.training:
            soft_boundaries, hard_boundaries = self.boundary_predictor(x, h, w, attn_dtype=x.dtype)
        else:
            soft_boundaries, hard_boundaries = self.boundary_predictor.inference(x, h, w, attn_dtype=x.dtype)
        self.last_soft_boundaries = soft_boundaries.detach()
        # Force the final token to terminate the last segment.
        hard_boundaries = torch.cat(
            [
                hard_boundaries[:, :-1],
                torch.ones_like(hard_boundaries[:, -1:]),
            ],
            dim=-1,
        )
        return soft_boundaries, hard_boundaries

    def forward_with_indices(self, x):
        if x.ndim != 4:
            raise ValueError(f"Expected [B, H, W, D], got {tuple(x.shape)}")

        # Save spatial dimensions before the parent flattens x.
        self.spatial_shape = x.shape[1:3]
        compressed, indices = super().forward_with_indices(x)
        # Handle missing cache updates in parent's 1x branch.
        if self.compression_ratio == 1.0:
            self.last_kept_indices = indices.detach()
            self.last_soft_boundaries = self.last_boundaries

        return compressed.to(x.dtype), indices
