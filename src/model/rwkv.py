"""RWKV linear attention blocks.

Simplified RWKV-style attention that processes sequences in linear time
with constant memory. Maintains a recurrent state that carries information
across tokens, enabling theoretically unlimited context.

This is a simplified version focusing on the core properties:
- Linear time complexity (O(n) vs O(n²) for standard attention)
- Constant state size regardless of sequence length
- Equivalent results whether processing full sequence or chunks with state
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class RWKVBlock(nn.Module):
    """RWKV-style time-mixing block with linear attention."""

    def __init__(self, dim: int, num_heads: int):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        # Time-mixing parameters
        self.key = nn.Linear(dim, dim, bias=False)
        self.value = nn.Linear(dim, dim, bias=False)
        self.receptance = nn.Linear(dim, dim, bias=False)
        self.output = nn.Linear(dim, dim, bias=False)

        # Learned decay per head — controls how fast old info fades
        self.decay = nn.Parameter(
            torch.randn(num_heads, self.head_dim) * 0.01 - 0.5
        )

        # Layer norm for stability
        self.ln = nn.LayerNorm(dim)

    def forward(
        self, x: torch.Tensor, state: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: (batch, seq_len, dim)
            state: (batch, num_heads, head_dim, head_dim) or None

        Returns:
            output: (batch, seq_len, dim)
            new_state: (batch, num_heads, head_dim, head_dim)
        """
        batch, seq_len, _ = x.shape
        x_norm = self.ln(x)

        # Compute key, value, receptance (gate)
        k = self.key(x_norm).view(
            batch, seq_len, self.num_heads, self.head_dim
        )
        v = self.value(x_norm).view(
            batch, seq_len, self.num_heads, self.head_dim
        )
        r = torch.sigmoid(self.receptance(x_norm)).view(
            batch, seq_len, self.num_heads, self.head_dim
        )

        # Decay factor (0 to 1 range via sigmoid)
        w = torch.sigmoid(self.decay)  # (num_heads, head_dim)

        # Initialize state if needed
        if state is None:
            state = torch.zeros(
                batch, self.num_heads, self.head_dim, self.head_dim,
                device=x.device, dtype=x.dtype,
            )

        outputs = []
        for t in range(seq_len):
            kt = k[:, t]  # (batch, heads, head_dim)
            vt = v[:, t]  # (batch, heads, head_dim)
            rt = r[:, t]  # (batch, heads, head_dim)

            # State update: decay old state, add new key-value outer product
            # state = w * state + k^T * v
            state = (
                state * w.unsqueeze(0).unsqueeze(-1)
                + torch.einsum('bhi,bhj->bhij', kt, vt)
            )

            # Output: receptance gates the state-value product
            # out = r * (state @ 1)  — simplified readout
            out_t = torch.einsum(
                'bhi,bhij->bhj', rt, state
            )

            outputs.append(out_t)

        # Reshape outputs
        output = torch.stack(outputs, dim=1)  # (batch, seq, heads, head_dim)
        output = output.reshape(batch, seq_len, self.dim)
        output = self.output(output)

        return output, state


class RWKVLayer(nn.Module):
    """Full RWKV layer: time-mixing + channel-mixing (FFN) + residuals."""

    def __init__(self, dim: int, num_heads: int, ffn_dim: int):
        super().__init__()
        self.time_mix = RWKVBlock(dim, num_heads)
        self.ffn = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, ffn_dim),
            nn.SiLU(),
            nn.Linear(ffn_dim, dim),
        )

    def forward(
        self, x: torch.Tensor, state: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Time mixing with residual
        time_out, state = self.time_mix(x, state)
        x = x + time_out

        # Channel mixing (FFN) with residual
        x = x + self.ffn(x)

        return x, state
