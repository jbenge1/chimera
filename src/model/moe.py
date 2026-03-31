"""Mixture of Experts layer.

Routes each token to the top-k experts based on a learned router.
Only the selected experts compute — the rest are dormant. This gives
more total parameters (knowledge) with less compute per token.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class Expert(nn.Module):
    """A single expert — standard FFN block."""

    def __init__(self, dim: int, hidden_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Router(nn.Module):
    """Learned routing layer — decides which expert handles each token."""

    def __init__(self, dim: int, num_experts: int):
        super().__init__()
        self.gate = nn.Linear(dim, num_experts, bias=False)
        self.num_experts = num_experts

    def forward(
        self, x: torch.Tensor, top_k: int = 1
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: (batch, seq_len, dim)
            top_k: number of experts to select per token

        Returns:
            weights: (batch, seq_len, top_k) — normalized weights
            indices: (batch, seq_len, top_k) — selected expert indices
        """
        logits = self.gate(x)  # (batch, seq, num_experts)
        weights, indices = torch.topk(logits, top_k, dim=-1)
        weights = F.softmax(weights, dim=-1)
        return weights, indices


class MoELayer(nn.Module):
    """Full Mixture of Experts layer."""

    def __init__(
        self,
        dim: int,
        hidden_dim: int,
        num_experts: int = 4,
        top_k: int = 1,
    ):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k

        self.router = Router(dim, num_experts)
        self.experts = nn.ModuleList([
            Expert(dim, hidden_dim) for _ in range(num_experts)
        ])

        self.last_balance_loss = 0.0
        self.last_expert_counts = [0] * num_experts

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, seq_len, dim)

        Returns:
            output: (batch, seq_len, dim)
        """
        batch, seq_len, dim = x.shape
        weights, indices = self.router(x, self.top_k)

        # Track expert usage for load balancing
        expert_counts = [0] * self.num_experts
        flat_indices = indices.reshape(-1)
        for idx in flat_indices.tolist():
            expert_counts[idx] += 1
        self.last_expert_counts = expert_counts

        # Compute load balancing loss (auxiliary loss)
        # Encourages uniform expert utilization
        total_tokens = batch * seq_len * self.top_k
        freq = torch.tensor(
            [c / total_tokens for c in expert_counts],
            device=x.device, dtype=x.dtype,
        )
        target = 1.0 / self.num_experts
        self.last_balance_loss = (
            self.num_experts * (freq * freq).sum()
        )

        # Route tokens to experts and combine
        output = torch.zeros_like(x)
        for k in range(self.top_k):
            k_indices = indices[:, :, k]  # (batch, seq)
            k_weights = weights[:, :, k:k+1]  # (batch, seq, 1)

            for e_idx in range(self.num_experts):
                mask = (k_indices == e_idx)  # (batch, seq)
                if not mask.any():
                    continue

                # Gather tokens for this expert
                expert_input = x * mask.unsqueeze(-1).float()
                expert_output = self.experts[e_idx](expert_input)
                output += expert_output * k_weights * mask.unsqueeze(-1).float()

        return output
