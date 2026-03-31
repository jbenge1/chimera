"""Tests for the Titans self-updating memory module.

The memory module is an MLP that updates its own weights during inference
based on a surprise metric (how unexpected the input is). This is the
core innovation — the model learns during inference, not just training.
"""

import torch
import pytest
from src.model.titans import TitansMemory


class TestTitansMemoryShape:
    """Memory module should accept and return correct shapes."""

    def test_output_matches_input_shape(self):
        mem = TitansMemory(dim=256, hidden_dim=128)
        x = torch.randn(2, 32, 256)  # batch=2, seq=32, dim=256
        out, surprise = mem(x)
        assert out.shape == x.shape

    def test_surprise_is_scalar_per_batch(self):
        mem = TitansMemory(dim=256, hidden_dim=128)
        x = torch.randn(2, 32, 256)
        out, surprise = mem(x)
        assert surprise.shape == (2,)

    def test_works_with_single_token(self):
        mem = TitansMemory(dim=256, hidden_dim=128)
        x = torch.randn(1, 1, 256)
        out, surprise = mem(x)
        assert out.shape == (1, 1, 256)


class TestTitansSurpriseMetric:
    """Surprise should be high for novel input, low for repeated input."""

    def test_surprise_decreases_on_repeated_input(self):
        mem = TitansMemory(dim=64, hidden_dim=32, memory_lr=0.1)
        x = torch.randn(1, 1, 64)

        # First exposure — high surprise
        _, surprise_first = mem(x)

        # Same input again — memory has adapted, should be less surprised
        _, surprise_second = mem(x)

        assert surprise_second.item() < surprise_first.item(), (
            "Surprise should decrease when the same input is seen again"
        )

    def test_surprise_increases_on_novel_input(self):
        mem = TitansMemory(dim=64, hidden_dim=32, memory_lr=0.1)

        # Train on pattern A repeatedly
        a = torch.randn(1, 1, 64)
        for _ in range(10):
            mem(a)

        # Now show pattern B — should be surprised
        b = torch.randn(1, 1, 64)
        _, surprise_a = mem(a)
        _, surprise_b = mem(b)

        assert surprise_b.item() > surprise_a.item(), (
            "Novel input should produce higher surprise than familiar input"
        )


class TestTitansWeightUpdate:
    """Memory weights should change during inference (the key innovation)."""

    def test_weights_change_on_high_surprise(self):
        mem = TitansMemory(dim=64, hidden_dim=32, memory_lr=0.1)
        weights_before = mem.net[0].weight.clone()

        x = torch.randn(1, 1, 64)
        mem(x)

        weights_after = mem.net[0].weight
        assert not torch.equal(weights_before, weights_after), (
            "Memory weights should update during inference"
        )

    def test_weights_change_less_for_familiar_input(self):
        mem = TitansMemory(dim=64, hidden_dim=32, memory_lr=0.1)

        x = torch.randn(1, 1, 64)

        # First pass — big update
        weights_before_first = mem.net[0].weight.clone()
        mem(x)
        delta_first = (mem.net[0].weight - weights_before_first).abs().sum()

        # Second pass — smaller update (input is now familiar)
        weights_before_second = mem.net[0].weight.clone()
        mem(x)
        delta_second = (mem.net[0].weight - weights_before_second).abs().sum()

        assert delta_second < delta_first, (
            "Weight updates should be smaller for familiar inputs"
        )

    def test_memory_persists_across_sequences(self):
        """Key test: memory from sequence 1 should affect sequence 2."""
        mem = TitansMemory(dim=64, hidden_dim=32, memory_lr=0.1)

        # Sequence 1: train on pattern
        pattern = torch.randn(1, 1, 64)
        for _ in range(20):
            mem(pattern)

        # Sequence 2: fresh context, but memory persists
        _, surprise = mem(pattern)
        assert surprise.item() < 0.5, (
            "Memory should retain knowledge across sequence boundaries"
        )


class TestTitansMemoryReset:
    """Memory should be resettable for fresh sessions."""

    def test_reset_restores_initial_state(self):
        mem = TitansMemory(dim=64, hidden_dim=32, memory_lr=0.1)
        initial_weights = mem.net[0].weight.clone()

        # Modify memory
        x = torch.randn(1, 10, 64)
        mem(x)
        assert not torch.equal(mem.net[0].weight, initial_weights)

        # Reset
        mem.reset()
        assert torch.equal(mem.net[0].weight, initial_weights), (
            "Reset should restore initial memory state"
        )
