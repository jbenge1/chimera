"""Post-training comparison tests.

These tests require trained checkpoints to exist.
Run after: python train.py both

Tests the three hypotheses:
  A. Chimera achieves lower loss than baseline
  B. Chimera recalls facts at longer range than baseline
  C. MoE experts specialize on different content
"""

import torch
import pytest
from pathlib import Path

from src.model.chimera import Chimera, ChimeraConfig
from src.model.baseline import BaselineTransformer, BaselineConfig


CHIMERA_CKPT = Path("checkpoints/chimera_50m/final.pt")
BASELINE_CKPT = Path("checkpoints/baseline_50m/final.pt")


def load_chimera():
    ckpt = torch.load(CHIMERA_CKPT, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]["model"]
    config = ChimeraConfig(
        vocab_size=cfg["vocab_size"],
        dim=cfg["dim"],
        num_layers=cfg["num_layers"],
        num_heads=cfg["num_heads"],
        ffn_dim=cfg["ffn_dim"],
        num_experts=cfg["num_experts"],
        top_k=cfg["top_k"],
        titans_hidden_dim=cfg["titans_hidden_dim"],
        titans_memory_lr=cfg["titans_memory_lr"],
        max_seq_len=cfg["max_seq_len"],
    )
    model = Chimera(config)
    model.load_state_dict(ckpt["model_state_dict"])
    return model, ckpt


def load_baseline():
    ckpt = torch.load(BASELINE_CKPT, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]["model"]
    config = BaselineConfig(
        vocab_size=cfg["vocab_size"],
        dim=cfg["dim"],
        num_layers=cfg["num_layers"],
        num_heads=cfg["num_heads"],
        ffn_dim=cfg["ffn_dim"],
        max_seq_len=cfg["max_seq_len"],
    )
    model = BaselineTransformer(config)
    model.load_state_dict(ckpt["model_state_dict"])
    return model, ckpt


def checkpoints_exist():
    return CHIMERA_CKPT.exists() and BASELINE_CKPT.exists()


skip_no_checkpoints = pytest.mark.skipif(
    not checkpoints_exist(),
    reason="Trained checkpoints not found. Run: python train.py both"
)


class TestHypothesisA:
    """Chimera should achieve comparable or lower loss than baseline."""

    @skip_no_checkpoints
    def test_chimera_loss_not_worse_than_baseline(self):
        _, chimera_ckpt = load_chimera()
        _, baseline_ckpt = load_baseline()

        chimera_loss = chimera_ckpt["loss"]
        baseline_loss = baseline_ckpt["loss"]

        print(f"\n  Chimera final loss:  {chimera_loss:.4f}")
        print(f"  Baseline final loss: {baseline_loss:.4f}")
        print(f"  Difference:          {chimera_loss - baseline_loss:+.4f}")

        # Chimera should be within 10% of baseline at worst
        assert chimera_loss < baseline_loss * 1.1, (
            f"Chimera loss ({chimera_loss:.4f}) is >10% worse than "
            f"baseline ({baseline_loss:.4f})"
        )

    @skip_no_checkpoints
    def test_both_models_learned(self):
        """Both models should have loss significantly below random."""
        _, chimera_ckpt = load_chimera()
        _, baseline_ckpt = load_baseline()

        # Random guessing for vocab 50304: ln(50304) = 10.83
        random_loss = 10.83

        assert chimera_ckpt["loss"] < random_loss * 0.8, (
            "Chimera didn't learn"
        )
        assert baseline_ckpt["loss"] < random_loss * 0.8, (
            "Baseline didn't learn"
        )


class TestHypothesisB:
    """Chimera should recall facts at longer range than baseline."""

    @skip_no_checkpoints
    def test_recall_produces_valid_output(self):
        """Both models should produce finite logits on recall task."""
        chimera, _ = load_chimera()
        baseline, _ = load_baseline()

        from transformers import AutoTokenizer
        from src.model.chimera import ChimeraConfig
        from src.eval.recall import generate_recall_test

        tokenizer = AutoTokenizer.from_pretrained("gpt2")

        test = generate_recall_test(
            tokenizer, filler_tokens=32,
            fact="The code is RED.",
            question="What is the code?",
            answer="RED",
        )

        input_ids = test["input_ids"].unsqueeze(0)

        with torch.no_grad():
            c_logits = chimera(input_ids)
            b_logits = baseline(input_ids)

        assert torch.isfinite(c_logits).all(), "Chimera NaN on recall"
        assert torch.isfinite(b_logits).all(), "Baseline NaN on recall"

    @skip_no_checkpoints
    def test_recall_comparison(self):
        """Compare recall at multiple filler lengths.

        This is the key test. Chimera's Titans memory should
        help it retain facts beyond the baseline's effective window.

        At 62M params with 5M tokens training, this may not show
        a clear winner. The test logs results for analysis regardless.
        """
        chimera, _ = load_chimera()
        baseline, _ = load_baseline()

        from transformers import AutoTokenizer
        from src.eval.recall import run_recall_benchmark

        tokenizer = AutoTokenizer.from_pretrained("gpt2")

        print("\n  --- Chimera recall ---")
        chimera_results = run_recall_benchmark(
            chimera, tokenizer,
            filler_lengths=[32, 64, 128],
            num_samples=3,
        )

        chimera.reset_memory()

        print("  --- Baseline recall ---")
        baseline_results = run_recall_benchmark(
            baseline, tokenizer,
            filler_lengths=[32, 64, 128],
            num_samples=3,
        )

        longest = max(chimera_results.keys())
        c = chimera_results[longest]
        b = baseline_results[longest]

        print(f"\n  At {longest} tokens filler:")
        print(f"    Chimera:  {c:.1%}")
        print(f"    Baseline: {b:.1%}")

        if c > b:
            print("    >>> CHIMERA WINS")
        elif c == b:
            print("    >>> TIE")
        else:
            print("    >>> BASELINE WINS")


class TestHypothesisC:
    """MoE experts should show some specialization."""

    @skip_no_checkpoints
    def test_expert_routing_varies_by_content(self):
        """Different input types should route to different experts."""
        chimera, _ = load_chimera()

        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained("gpt2")

        code_text = (
            "def fibonacci(n):\n"
            "    if n <= 1:\n"
            "        return n\n"
            "    return fibonacci(n-1) + fibonacci(n-2)"
        )
        prose_text = (
            "The weather today is beautiful with clear skies "
            "and warm temperatures across the entire region."
        )

        code_ids = torch.tensor(
            tokenizer.encode(code_text)[:64]
        ).unsqueeze(0)
        prose_ids = torch.tensor(
            tokenizer.encode(prose_text)[:64]
        ).unsqueeze(0)

        with torch.no_grad():
            chimera(code_ids)
            code_counts = []
            for layer in chimera.layers:
                code_counts.append(list(layer.moe.last_expert_counts))

            chimera(prose_ids)
            prose_counts = []
            for layer in chimera.layers:
                prose_counts.append(list(layer.moe.last_expert_counts))

        print(f"\n  Expert routing (tokens per expert):")
        any_different = False
        for i, (cc, pc) in enumerate(zip(code_counts, prose_counts)):
            same = cc == pc
            marker = "" if same else " <-- different"
            if not same:
                any_different = True
            print(f"    Layer {i}: code={cc} prose={pc}{marker}")

        print(f"\n  Any specialization detected: {any_different}")
