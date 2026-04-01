# Chimera

A novel architecture combining four innovations into one model:

- **RWKV attention** — linear-time sequence processing, constant memory
- **Titans memory** — self-updating MLP that learns during inference
- **Mixture of Experts** — sparse activation, more knowledge per parameter
- **BitNet-style quantization** — more parameters per byte (future phase)

## Status

### 50M POC (complete)
- Architecture composes, trains stably
- Chimera loss 6.87 vs baseline 6.94 (Chimera wins)
- MoE experts self-specialize by content type (code vs prose)
- Recall test inconclusive at this scale (both models 0%)

### 500M validation (in progress)
- Training on M2 Air, ~33 hours for 5000 steps
- Same comparison planned against 500M baseline
- If successful, next step is extended training on GPU rig

## Architectures

### Chimera 50M
```
Total: 62M params | Active/token: ~15M
Experts: 4 (1 active) | Layers: 6 | Dim: 512
RWKV heads: 8 | Titans hidden: 256
```

### Chimera 500M
```
Total: 542M params | Active/token: ~135M
Experts: 8 (2 active) | Layers: 12 | Dim: 1024
RWKV heads: 16 | Titans hidden: 512
```

## Quick Start

```bash
pip install -e ".[dev]"

# Run tests (37 architecture tests)
pytest tests/ -v

# Train 50M (2 hours on M2 Air)
python train.py chimera 50m

# Train 500M (33 hours M2 Air, ~7 hours RTX 4060)
python train.py chimera 500m

# Train baseline for comparison
python train.py baseline 50m

# Run comparison tests (after both models trained)
pytest tests/test_comparison.py -v -s
```

## Training Configs

| Config | Params | Steps | Seq Len | Est. Time (M2 Air) | Est. Time (4060) |
|--------|--------|-------|---------|---------------------|-------------------|
| chimera_50m | 62M | 5000 | 128 | ~2 hours | ~30 min |
| chimera_500m | 542M | 5000 | 128 | ~33 hours | ~7 hours |
| baseline_50m | 44M | 5000 | 128 | ~45 min | ~15 min |
| baseline_500m | ~500M | 5000 | 128 | ~20 hours | ~5 hours |

## Known Issues

- Titans memory module is sensitive to learning rate. If training
  goes NaN, lower `titans_memory_lr` in the config (currently 1e-5
  for 500M, may need further reduction at larger scales).
- Gradient clipping inside Titans (max_grad_norm=1.0) prevents most
  NaN events but aggressive LR warmup can still cause divergence.
- RWKV sequential token loop is the speed bottleneck on CPU. GPU
  training would benefit from a parallel scan implementation.

## Project Structure

```
chimera/
  src/model/
    rwkv.py        — RWKV linear attention blocks
    titans.py      — Self-updating memory module (surprise-driven)
    moe.py         — Mixture of experts with learned routing
    chimera.py     — Combined architecture
    baseline.py    — Standard transformer for comparison
  src/training/
    trainer.py     — Training loop (LR schedule, checkpoints, NaN detection)
    data.py        — Streaming HuggingFace dataset loader
  src/eval/
    recall.py      — Long-range fact recall benchmark
  tests/
    test_rwkv.py       — 8 tests
    test_titans.py     — 9 tests
    test_moe.py        — 10 tests
    test_chimera.py    — 10 tests
    test_comparison.py — 5 post-training comparison tests
  configs/
    chimera_50m.yaml    — 50M POC config
    chimera_500m.yaml   — 500M validation config
    baseline_50m.yaml   — 50M baseline
    baseline_500m.yaml  — 500M baseline
```
