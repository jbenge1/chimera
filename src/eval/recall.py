"""Long-range recall benchmark.

The core test: bury a fact early in a sequence, pad with filler,
ask for the fact at the end. Standard transformers lose it when
the fact exits the attention window. Chimera should retain it
via the Titans memory module.

This is the benchmark that justifies the architecture.
"""

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer


def generate_recall_test(
    tokenizer,
    fact: str = "The secret code is BLUE HORSE.",
    question: str = "What is the secret code?",
    answer: str = "BLUE HORSE",
    filler_tokens: int = 2048,
) -> dict:
    """Generate a single recall test case.

    Structure:
      [fact] [filler...filler] [question] [answer]

    The model needs to recall `fact` after `filler_tokens` of padding.
    """
    fact_ids = tokenizer.encode(f" {fact}")
    question_ids = tokenizer.encode(f" {question}")
    answer_ids = tokenizer.encode(f" {answer}")

    filler_texts = [
        "The weather today is partly cloudy with a chance of rain.",
        "Python was created by Guido van Rossum in 1991.",
        "The capital of France is Paris, known for the Eiffel Tower.",
        "Machine learning models require large amounts of training data.",
        "The quick brown fox jumps over the lazy dog repeatedly.",
        "Database indexes improve query performance significantly.",
        "Renewable energy sources include solar, wind, and hydroelectric.",
        "The speed of light is approximately 299,792 kilometers per second.",
    ]

    filler_ids = []
    i = 0
    while len(filler_ids) < filler_tokens:
        text = filler_texts[i % len(filler_texts)]
        filler_ids.extend(tokenizer.encode(f" {text}"))
        i += 1
    filler_ids = filler_ids[:filler_tokens]

    input_ids = fact_ids + filler_ids + question_ids
    target_ids = answer_ids

    return {
        "input_ids": torch.tensor(input_ids),
        "target_ids": torch.tensor(target_ids),
        "fact": fact,
        "question": question,
        "answer": answer,
        "filler_tokens": len(filler_ids),
        "total_tokens": len(input_ids),
    }


def run_recall_benchmark(
    model,
    tokenizer,
    filler_lengths: list[int] = [128, 256, 512, 1024, 2048],
    num_samples: int = 5,
) -> dict:
    """Run recall benchmark at various filler lengths.

    Returns accuracy at each length.
    """
    facts = [
        ("The password is CRIMSON TIDE.", "What is the password?", "CRIMSON TIDE"),
        ("The secret code is BLUE HORSE.", "What is the secret code?", "BLUE HORSE"),
        ("The launch date is March 15.", "What is the launch date?", "March 15"),
        ("The API key is XK7-DELTA-99.", "What is the API key?", "XK7-DELTA-99"),
        ("The server name is PHOENIX.", "What is the server name?", "PHOENIX"),
    ]

    model.eval()  # note: file name is recall.py, not eval.py
    results = {}

    for filler_len in filler_lengths:
        correct = 0
        total = 0

        for fact, question, answer in facts[:num_samples]:
            test = generate_recall_test(
                tokenizer, fact, question, answer, filler_len
            )

            input_ids = test["input_ids"].unsqueeze(0)
            with torch.no_grad():
                logits = model(input_ids)

            answer_len = len(test["target_ids"])
            predicted = logits[0, -answer_len:].argmax(dim=-1)
            expected = test["target_ids"]

            match = (predicted == expected).float().mean().item()
            correct += match
            total += 1

        accuracy = correct / total if total > 0 else 0
        results[filler_len] = accuracy
        print(
            f"  Filler {filler_len:>5d} tokens | "
            f"Accuracy: {accuracy:.1%}"
        )

    return results


def compare_models(
    chimera_model,
    baseline_model,
    tokenizer_name: str = "gpt2",
    filler_lengths: list[int] = [128, 256, 512, 1024, 2048],
):
    """Head-to-head recall comparison."""
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)

    print("=" * 50)
    print("CHIMERA - Long-range recall")
    print("=" * 50)
    chimera_results = run_recall_benchmark(
        chimera_model, tokenizer, filler_lengths
    )

    print()
    print("=" * 50)
    print("BASELINE TRANSFORMER - Long-range recall")
    print("=" * 50)
    baseline_results = run_recall_benchmark(
        baseline_model, tokenizer, filler_lengths
    )

    print()
    print("=" * 50)
    print("COMPARISON")
    print("=" * 50)
    print(f"{'Filler':>8s} | {'Chimera':>8s} | {'Baseline':>8s} | {'Winner':>8s}")
    print("-" * 42)
    for fl in filler_lengths:
        c = chimera_results.get(fl, 0)
        b = baseline_results.get(fl, 0)
        winner = "CHIMERA" if c > b else "BASELINE" if b > c else "TIE"
        print(f"{fl:>8d} | {c:>7.1%} | {b:>7.1%} | {winner:>8s}")

    return chimera_results, baseline_results
