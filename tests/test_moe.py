"""Tests for the Mixture of Experts routing layer.

MoE routes each token to a subset of experts (1 of 4 in our POC).
The router learns which expert handles which input. Experts should
specialize over time.
"""

import torch
import pytest
from src.model.moe import MoELayer, Expert, Router


class TestExpertShape:
    """Individual experts should be standard FFN blocks."""

    def test_output_matches_input_shape(self):
        expert = Expert(dim=256, hidden_dim=512)
        x = torch.randn(2, 32, 256)
        out = expert(x)
        assert out.shape == x.shape

    def test_experts_are_independent(self):
        """Two experts with different weights produce different outputs."""
        e1 = Expert(dim=64, hidden_dim=128)
        e2 = Expert(dim=64, hidden_dim=128)
        x = torch.randn(1, 1, 64)
        assert not torch.equal(e1(x), e2(x))


class TestRouterShape:
    """Router should produce expert selection weights."""

    def test_router_outputs_num_experts_logits(self):
        router = Router(dim=256, num_experts=4)
        x = torch.randn(2, 32, 256)
        weights, indices = router(x, top_k=1)
        assert weights.shape == (2, 32, 1)
        assert indices.shape == (2, 32, 1)

    def test_router_top_k_selection(self):
        router = Router(dim=256, num_experts=4)
        x = torch.randn(2, 32, 256)
        weights, indices = router(x, top_k=2)
        assert weights.shape == (2, 32, 2)
        assert indices.shape == (2, 32, 2)

    def test_indices_in_valid_range(self):
        router = Router(dim=256, num_experts=4)
        x = torch.randn(2, 32, 256)
        _, indices = router(x, top_k=1)
        assert indices.min() >= 0
        assert indices.max() < 4

    def test_weights_sum_to_one(self):
        router = Router(dim=256, num_experts=4)
        x = torch.randn(2, 32, 256)
        weights, _ = router(x, top_k=2)
        sums = weights.sum(dim=-1)
        assert torch.allclose(sums, torch.ones_like(sums), atol=1e-5)


class TestMoELayer:
    """Full MoE layer: route tokens to experts, combine outputs."""

    def test_output_shape(self):
        moe = MoELayer(dim=256, hidden_dim=512, num_experts=4, top_k=1)
        x = torch.randn(2, 32, 256)
        out = moe(x)
        assert out.shape == x.shape

    def test_different_inputs_may_route_differently(self):
        moe = MoELayer(dim=64, hidden_dim=128, num_experts=4, top_k=1)
        x1 = torch.randn(1, 1, 64) * 10  # large magnitude
        x2 = torch.randn(1, 1, 64) * 0.1  # small magnitude
        # We can't guarantee different routing, but outputs should differ
        out1 = moe(x1)
        out2 = moe(x2)
        assert not torch.equal(out1, out2)

    def test_load_balancing_loss_exists(self):
        """MoE should provide a load balancing loss to prevent expert collapse."""
        moe = MoELayer(dim=64, hidden_dim=128, num_experts=4, top_k=1)
        x = torch.randn(4, 128, 64)  # larger batch for meaningful stats
        _ = moe(x)
        assert hasattr(moe, 'last_balance_loss')
        assert moe.last_balance_loss >= 0

    def test_all_experts_get_some_tokens(self):
        """Over a large enough batch, all experts should receive tokens."""
        moe = MoELayer(dim=64, hidden_dim=128, num_experts=4, top_k=1)
        x = torch.randn(8, 256, 64)  # large batch
        _ = moe(x)
        assert hasattr(moe, 'last_expert_counts')
        counts = moe.last_expert_counts
        assert all(c > 0 for c in counts), (
            f"All experts should receive tokens, got: {counts}"
        )
