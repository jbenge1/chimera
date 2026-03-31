"""Titans self-updating memory module.

Inspired by "Titans: Learning to Memorize at Test Time" (Behrouz et al.).
An MLP that updates its own weights during inference based on a surprise
metric — the gradient magnitude of the reconstruction error.

High surprise (novel input) → large weight update → memory encodes it.
Low surprise (familiar input) → small/no update → memory unchanged.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class TitansMemory(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, memory_lr: float = 0.01):
        super().__init__()
        self.dim = dim
        self.memory_lr = memory_lr

        # The memory network — tries to reconstruct input from memory
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, dim),
        )

        # Store initial weights for reset
        self._initial_state = None
        self._save_initial_state()

    def _save_initial_state(self):
        self._initial_state = {
            name: param.clone().detach()
            for name, param in self.net.named_parameters()
        }

    def reset(self):
        """Reset memory to initial state (fresh session)."""
        with torch.no_grad():
            for name, param in self.net.named_parameters():
                param.copy_(self._initial_state[name])

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: (batch, seq_len, dim)

        Returns:
            prediction: (batch, seq_len, dim) — memory's reconstruction
            surprise: (batch,) — how unexpected the input was
        """
        batch_size = x.shape[0]

        # Enable gradients locally — the memory module MUST compute
        # gradients even during inference. This is the whole point:
        # it learns at test time. The outer torch.no_grad() context
        # would block this without torch.enable_grad().
        with torch.enable_grad():
            # Memory tries to reconstruct the input
            x_detached = x.detach().requires_grad_(False)
            prediction = self.net(x_detached)

            # Surprise = reconstruction error per batch element
            surprise = F.mse_loss(
                prediction, x_detached, reduction='none'
            ).mean(dim=(1, 2))  # (batch,)

            # Compute gradients of reconstruction loss w.r.t. memory params
            recon_loss = F.mse_loss(prediction, x_detached)
            grads = torch.autograd.grad(
                recon_loss,
                self.net.parameters(),
                create_graph=False,
                retain_graph=False,
            )

            # Update memory weights — gradient descent on reconstruction
            with torch.no_grad():
                for param, grad in zip(self.net.parameters(), grads):
                    param.sub_(self.memory_lr * grad)

        return prediction.detach(), surprise.detach()
