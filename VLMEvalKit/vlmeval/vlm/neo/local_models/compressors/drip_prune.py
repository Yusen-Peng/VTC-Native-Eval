import torch

from .drip import DRIPCompressor
from .registry import register_compressor


@register_compressor("drip_prune")
class DRIPPruneCompressor(DRIPCompressor):
    """
    VLVLM with token pruning instead of segment merging.

    Uses the same boundary predictor as DRIPCompressor,
    but directly retains the tokens at predicted boundaries.
    """

    def forward_with_indices(self, x):
        x = self._flatten_tokens(x)

        B, N, D = x.shape

        if B != 1:
            raise NotImplementedError("DRIPPrune currently supports one image per call.")

        if D != self.hidden_size:
            raise ValueError(f"Expected hidden size {self.hidden_size}, got {D}")

        if self.compression_ratio == 1.0:
            indices = torch.arange(N, device=x.device)

            self.last_boundary_loss = x.new_zeros(())
            self.last_boundaries = x.new_ones(1, N)
            self.last_soft_boundaries = x.new_ones(1, N)
            self.last_kept_indices = indices.detach()

            return x, indices

        # Same boundary prediction as DRIP.
        soft_boundaries, hard_boundaries = self._predict_boundaries(x)

        # Select boundary tokens in their original spatial order.
        indices = torch.where(
            hard_boundaries[0].detach() > 0.5
        )[0]

        # Pure token pruning: [B, N, D] -> [B, K, D].
        compressed = x[:, indices, :]

        if self.training:
            # Straight-through gate:
            # forward value = 1, backward gradient is preserved.
            gates = hard_boundaries[:, indices]
            gates = 1.0 + (gates - gates.detach())
            compressed = compressed * gates.unsqueeze(-1).to(x.dtype)
            self.last_boundary_loss = self.boundary_predictor.calc_loss(soft_boundaries)
        
        else:
            self.last_boundary_loss = None

        # Cache for visualization and positional alignment.
        self.last_kept_indices = indices.detach()
        self.last_boundaries = hard_boundaries.detach()

        return compressed, indices

