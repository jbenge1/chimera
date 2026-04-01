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
    def __init__(
        self,
        dim: int,
        hidden_dim: int,
        memory_lr: float = 0.01,
        max_grad_norm: float = 1.0,
    ):
        super().__init__()
        self.dim = dim
        self.memory_lr = memory_lr
        self.max_grad_norm = max_grad_norm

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
        # Enable gradients locally — the memory module MUST compute
        # gradients even during inference. This is the whole point:
        # it learns at test time.
        with torch.enable_grad():
            x_detached = x.detach().requires_grad_(False)
            prediction = self.net(x_detached)

            # Surprise = reconstruction error per batch element
            surprise = F.mse_loss(
                prediction, x_detached, reduction='none'
            ).mean(dim=(1, 2))  # (batch,)

            # Compute gradients of reconstruction loss
            recon_loss = F.mse_loss(prediction, x_detached)
            grads = torch.autograd.grad(
                recon_loss,
                self.net.parameters(),
                create_graph=False,
                retain_graph=False,
            )

            # Clip gradients INSIDE the memory module — this is what
            # was causing NaN. Without clipping, a single surprising
            # input can produce enormous gradients that blow up the
            # memory weights, which then produce NaN on the next step.
            with torch.no_grad():
                # Compute total grad norm
                grad_norm = torch.sqrt(
                    sum(g.square().sum() for g in grads)
                )

                # Scale gradients if norm exceeds threshold
                clip_coef = self.max_grad_norm / (grad_norm + 1e-6)
                clip_coef = torch.clamp(clip_coef, max=1.0)

                for param, grad in zip(self.net.parameters(), grads):
                    param.sub_(self.memory_lr * grad * clip_coef)

        return prediction.detach(), surprise.detach()
