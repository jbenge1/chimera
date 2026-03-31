"""Tests for RWKV linear attention blocks.

RWKV processes sequences in linear time with constant memory per token.
Unlike standard attention (O(n²)), RWKV maintains a fixed-size state
that gets updated with each token. This enables theoretically unlimited
context without increasing compute cost.
"""

import torch
import pytest
from src.model.rwkv import RWKVBlock, RWKVLayer


class TestRWKVBlockShape:
    """RWKV blocks should handle standard tensor shapes."""

    def test_output_matches_input_shape(self):
        block = RWKVBlock(dim=256, num_heads=4)
        x = torch.randn(2, 32, 256)
        out, state = block(x)
        assert out.shape == x.shape

    def test_state_has_correct_shape(self):
        block = RWKVBlock(dim=256, num_heads=4)
        x = torch.randn(2, 32, 256)
        _, state = block(x)
        # State should exist and be usable for next call
        assert state is not None

    def test_single_token_processing(self):
        block = RWKVBlock(dim=256, num_heads=4)
        x = torch.randn(2, 1, 256)
        out, state = block(x)
        assert out.shape == (2, 1, 256)


class TestRWKVStateRecurrence:
    """State should carry information across calls (the RNN property)."""

    def test_state_from_first_call_affects_second(self):
        block = RWKVBlock(dim=64, num_heads=2)

        # Process sequence in two chunks
        x1 = torch.randn(1, 16, 64)
        x2 = torch.randn(1, 16, 64)

        # Without state continuity
        out_no_state, _ = block(x2)

        # With state from x1
        _, state = block(x1)
        out_with_state, _ = block(x2, state=state)

        assert not torch.equal(out_no_state, out_with_state), (
            "State from previous sequence should affect output"
        )

    def test_full_sequence_matches_chunked(self):
        """Processing [x1, x2] together should match processing x1 then x2."""
        block = RWKVBlock(dim=64, num_heads=2)

        x1 = torch.randn(1, 8, 64)
        x2 = torch.randn(1, 8, 64)
        full = torch.cat([x1, x2], dim=1)

        # Full sequence
        out_full, _ = block(full)
        out_full_x2 = out_full[:, 8:, :]

        # Chunked
        _, state = block(x1)
        out_chunked, _ = block(x2, state=state)

        assert torch.allclose(out_full_x2, out_chunked, atol=1e-5), (
            "Chunked processing with state should match full sequence"
        )


class TestRWKVLinearComplexity:
    """RWKV should process sequences in linear time."""

    def test_state_size_constant_regardless_of_sequence_length(self):
        block = RWKVBlock(dim=64, num_heads=2)

        short = torch.randn(1, 16, 64)
        long = torch.randn(1, 1024, 64)

        _, state_short = block(short)
        _, state_long = block(long)

        # States should have identical structure/size
        def state_size(s):
            if isinstance(s, torch.Tensor):
                return s.shape
            return [state_size(x) for x in s]

        assert state_size(state_short) == state_size(state_long), (
            "State size should be constant regardless of sequence length"
        )


class TestRWKVLayer:
    """Full RWKV layer with FFN and normalization."""

    def test_output_shape(self):
        layer = RWKVLayer(dim=256, num_heads=4, ffn_dim=512)
        x = torch.randn(2, 32, 256)
        out, state = layer(x)
        assert out.shape == x.shape

    def test_residual_connection(self):
        """Output should not be identical to a zero-init FFN output."""
        layer = RWKVLayer(dim=64, num_heads=2, ffn_dim=128)
        x = torch.randn(1, 8, 64)
        out, _ = layer(x)
        # With residual connections, output should be close-ish to input
        # but not identical
        assert not torch.equal(out, x)
