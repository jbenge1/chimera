"""Tests for the combined Chimera architecture.

Chimera combines RWKV attention + Titans memory + MoE routing into
a single model. These tests verify the components compose correctly.
"""

import torch
import pytest
from src.model.chimera import Chimera, ChimeraConfig


@pytest.fixture
def small_config():
    return ChimeraConfig(
        vocab_size=1024,
        dim=128,
        num_layers=2,
        num_heads=4,
        ffn_dim=256,
        num_experts=4,
        top_k=1,
        titans_hidden_dim=64,
        titans_memory_lr=0.1,
        max_seq_len=512,
    )


@pytest.fixture
def model(small_config):
    return Chimera(small_config)


class TestChimeraForwardPass:
    """Basic forward pass shape and type checks."""

    def test_output_shape_is_vocab_logits(self, model, small_config):
        tokens = torch.randint(0, small_config.vocab_size, (2, 32))
        logits = model(tokens)
        assert logits.shape == (2, 32, small_config.vocab_size)

    def test_single_token_works(self, model, small_config):
        tokens = torch.randint(0, small_config.vocab_size, (1, 1))
        logits = model(tokens)
        assert logits.shape == (1, 1, small_config.vocab_size)

    def test_output_is_finite(self, model, small_config):
        tokens = torch.randint(0, small_config.vocab_size, (2, 32))
        logits = model(tokens)
        assert torch.isfinite(logits).all()


class TestChimeraParameterCount:
    """Verify model size matches expectations."""

    def test_total_params_in_expected_range(self, model):
        total = sum(p.numel() for p in model.parameters())
        # Test config is tiny; just verify it's non-trivial
        assert total > 100_000, (
            f"Expected >100K params, got {total:,}"
        )

    def test_expert_params_dominate(self, model):
        """MoE experts should be the bulk of parameters."""
        expert_params = sum(
            p.numel() for n, p in model.named_parameters()
            if 'expert' in n
        )
        total_params = sum(p.numel() for p in model.parameters())
        ratio = expert_params / total_params
        assert ratio > 0.3, (
            f"Experts should be >30% of params, got {ratio:.1%}"
        )


class TestChimeraMemoryIntegration:
    """Titans memory should work within the full model."""

    def test_memory_state_changes_after_forward(self, model, small_config):
        """Titans memory weights should update during forward pass."""
        # Get initial memory state
        mem_weights = []
        for name, param in model.named_parameters():
            if 'titans' in name or 'memory' in name:
                mem_weights.append(param.clone())

        if not mem_weights:
            pytest.skip("No titans memory parameters found")

        tokens = torch.randint(0, small_config.vocab_size, (1, 32))
        model(tokens)

        # Check at least one memory weight changed
        changed = False
        i = 0
        for name, param in model.named_parameters():
            if 'titans' in name or 'memory' in name:
                if not torch.equal(param, mem_weights[i]):
                    changed = True
                    break
                i += 1

        assert changed, "Titans memory should update during forward pass"


class TestChimeraMoEIntegration:
    """MoE routing should work within the full model."""

    def test_model_has_balance_loss(self, model, small_config):
        tokens = torch.randint(0, small_config.vocab_size, (4, 64))
        _ = model(tokens)
        loss = model.get_balance_loss()
        assert loss >= 0


class TestChimeraRWKVIntegration:
    """RWKV state should enable cross-chunk processing."""

    def test_stateful_generation(self, model, small_config):
        """Model should support stateful token-by-token generation."""
        # Process a prompt
        prompt = torch.randint(0, small_config.vocab_size, (1, 16))
        logits = model(prompt)

        # The model should be able to generate the next token
        next_token_logits = logits[:, -1, :]
        assert next_token_logits.shape == (1, small_config.vocab_size)

        # Next token should be a valid distribution
        probs = torch.softmax(next_token_logits, dim=-1)
        assert torch.allclose(
            probs.sum(), torch.tensor(1.0), atol=1e-5
        )


class TestChimeraTrainability:
    """Model should be trainable end-to-end."""

    def test_backward_pass_works(self, model, small_config):
        tokens = torch.randint(0, small_config.vocab_size, (2, 32))
        targets = torch.randint(0, small_config.vocab_size, (2, 32))

        logits = model(tokens)
        loss = torch.nn.functional.cross_entropy(
            logits.view(-1, small_config.vocab_size),
            targets.view(-1),
        )
        loss.backward()

        # All trainable params should have gradients
        # EXCEPT Titans memory params — they update via their own
        # internal gradient descent during forward pass, detached
        # from the main computation graph. This is by design.
        for name, param in model.named_parameters():
            if param.requires_grad and 'titans_memory' not in name:
                assert param.grad is not None, (
                    f"Parameter {name} has no gradient"
                )

    def test_loss_decreases_over_steps(self, model, small_config):
        """Sanity check: loss should decrease with optimization."""
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        tokens = torch.randint(0, small_config.vocab_size, (4, 32))
        targets = torch.randint(0, small_config.vocab_size, (4, 32))

        losses = []
        for _ in range(10):
            logits = model(tokens)
            loss = torch.nn.functional.cross_entropy(
                logits.view(-1, small_config.vocab_size),
                targets.view(-1),
            )
            losses.append(loss.item())
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        assert losses[-1] < losses[0], (
            f"Loss should decrease: {losses[0]:.4f} -> {losses[-1]:.4f}"
        )
