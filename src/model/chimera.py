"""Chimera — the combined architecture.

Wires together RWKV attention + Titans memory + MoE routing into
a single language model. Each layer consists of:

1. RWKV time-mixing (linear attention with recurrent state)
2. MoE channel-mixing (sparse expert routing replaces standard FFN)
3. Titans memory (self-updating MLP that persists across sequences)

The three components serve different roles:
- RWKV: short-to-medium term context (recent tokens)
- MoE: capacity (more knowledge per compute)
- Titans: long-term memory (persists across sequences)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass

from src.model.rwkv import RWKVBlock
from src.model.titans import TitansMemory
from src.model.moe import MoELayer


@dataclass
class ChimeraConfig:
    vocab_size: int = 32000
    dim: int = 256
    num_layers: int = 4
    num_heads: int = 4
    ffn_dim: int = 512
    num_experts: int = 4
    top_k: int = 1
    titans_hidden_dim: int = 128
    titans_memory_lr: float = 0.01
    max_seq_len: int = 2048


class ChimeraLayer(nn.Module):
    """One layer of the Chimera architecture."""

    def __init__(self, config: ChimeraConfig):
        super().__init__()

        # RWKV time-mixing (linear attention)
        self.rwkv = RWKVBlock(config.dim, config.num_heads)

        # MoE channel-mixing (replaces standard FFN)
        self.moe = MoELayer(
            dim=config.dim,
            hidden_dim=config.ffn_dim,
            num_experts=config.num_experts,
            top_k=config.top_k,
        )

        # Titans memory module
        self.titans_memory = TitansMemory(
            dim=config.dim,
            hidden_dim=config.titans_hidden_dim,
            memory_lr=config.titans_memory_lr,
        )

        # Gating — blend RWKV output with Titans memory
        self.memory_gate = nn.Linear(config.dim * 2, config.dim)

        # Layer norms
        self.ln_moe = nn.LayerNorm(config.dim)

    def forward(
        self, x: torch.Tensor, rwkv_state: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # 1. RWKV time-mixing with residual
        rwkv_out, rwkv_state = self.rwkv(x, rwkv_state)
        x = x + rwkv_out

        # 2. Titans memory — read and update
        memory_out, _surprise = self.titans_memory(x)
        # Gate between current representation and memory
        x = self.memory_gate(torch.cat([x, memory_out], dim=-1))

        # 3. MoE channel-mixing with residual
        x = x + self.moe(self.ln_moe(x))

        return x, rwkv_state


class Chimera(nn.Module):
    """Full Chimera language model."""

    def __init__(self, config: ChimeraConfig):
        super().__init__()
        self.config = config

        # Token embedding
        self.embed = nn.Embedding(config.vocab_size, config.dim)

        # Chimera layers
        self.layers = nn.ModuleList([
            ChimeraLayer(config) for _ in range(config.num_layers)
        ])

        # Output projection
        self.ln_final = nn.LayerNorm(config.dim)
        self.head = nn.Linear(config.dim, config.vocab_size, bias=False)

        # Tie weights
        self.head.weight = self.embed.weight

        self._init_weights()

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    torch.nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """
        Args:
            tokens: (batch, seq_len) — token IDs

        Returns:
            logits: (batch, seq_len, vocab_size)
        """
        x = self.embed(tokens)

        for layer in self.layers:
            x, _ = layer(x)

        x = self.ln_final(x)
        logits = self.head(x)
        return logits

    def get_balance_loss(self) -> torch.Tensor:
        """Aggregate MoE load balancing loss across all layers."""
        total = 0.0
        for layer in self.layers:
            total += layer.moe.last_balance_loss
        return total / len(self.layers)

    def reset_memory(self):
        """Reset all Titans memory modules (fresh session)."""
        for layer in self.layers:
            layer.titans_memory.reset()

    def param_count(self) -> dict:
        """Break down parameter count by component."""
        counts = {
            'embedding': 0, 'rwkv': 0, 'moe': 0,
            'titans': 0, 'other': 0, 'total': 0,
        }
        for name, param in self.named_parameters():
            n = param.numel()
            counts['total'] += n
            if 'embed' in name or 'head' in name:
                counts['embedding'] += n
            elif 'rwkv' in name:
                counts['rwkv'] += n
            elif 'expert' in name or 'router' in name or 'moe' in name:
                counts['moe'] += n
            elif 'titans' in name or 'memory' in name:
                counts['titans'] += n
            else:
                counts['other'] += n
        return counts
