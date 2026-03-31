# Chimera

A 50M parameter proof-of-concept combining four architectural innovations
into one model to test whether they compose:

- **RWKV attention** — linear-time sequence processing, constant memory
- **Titans memory** — self-updating MLP that learns during inference
- **Mixture of Experts** — sparse activation, more knowledge per parameter
- **BitNet-style quantization** — more parameters per byte (future phase)

## Hypothesis

A model combining these architectures will outperform a standard
transformer of identical parameter count on:
1. Long-range recall (facts beyond the attention window)
2. Cross-session memory retention (Titans)
3. Perplexity per active parameter (MoE efficiency)

## Architecture (50M POC)

```
Total parameters: ~50M
Experts: 4 x ~12M each
Active per token: 1 expert = ~12M
Attention: RWKV (linear time, 4 layers, 256 dim)
Memory: Titans self-updating MLP (128 hidden dim)
Vocab: 32K (BPE tokenizer)
Context: 2048 tokens (short-term) + unlimited (Titans long-term)
```

## Project Structure

```
chimera/
  src/
    model/
      rwkv.py          # RWKV attention blocks
      titans.py        # Self-updating memory module
      moe.py           # Mixture of experts routing
      chimera.py       # Combined architecture
    training/
      trainer.py       # Training loop
      data.py          # Dataset loading
    eval/
      benchmarks.py    # Comparison benchmarks
      recall.py        # Long-range recall tests
  tests/
    test_rwkv.py
    test_titans.py
    test_moe.py
    test_chimera.py
    test_recall.py
  configs/
    chimera_50m.yaml   # POC config
    transformer_50m.yaml  # Baseline config
```

## Phases

1. **Architecture + tests** — define components, test each in isolation
2. **Integration** — wire components together, test composition
3. **Training** — train on code dataset, ~4-8 hours on M2 Air
4. **Baseline** — train identical-size transformer on same data
5. **Evaluation** — head-to-head comparison
6. **Scale decision** — if POC wins, scale to 500M, then 2B
