# Chimera — Project Instructions

## What This Is

A novel LLM architecture combining RWKV + Titans + MoE, built as a
proof-of-concept to test whether these innovations compose. The goal
is eventually frontier-level intelligence on consumer hardware.

## Current State

- 50M POC: trained and validated. Beats baseline transformer on loss.
  MoE experts self-specialize. Recall test needs larger scale.
- 500M: config exists, may be training or awaiting training.
  Check `checkpoints/chimera_500m/` for existing checkpoints.

## What To Do Next

Priority order:

1. If 500M chimera hasn't been trained yet: train it.
   `python train.py chimera 500m`

2. If 500M chimera is trained but baseline isn't:
   `python train.py baseline 500m`

3. If both are trained: run comparison tests.
   `pytest tests/test_comparison.py -v -s`

4. If comparison passes and results are positive: scale to 2B.
   This requires writing a new config (chimera_2b.yaml).

## Training on GPU (Arch Linux rig)

This machine may have an RTX 4060 (8GB VRAM). If so:

```bash
# Install dependencies
pip install -e ".[dev]"

# Verify CUDA is available
python -c "import torch; print(torch.cuda.is_available())"
```

The trainer currently runs on CPU. To use the GPU, the training
loop needs device placement. If CUDA is available:

- Model fits on 8GB VRAM in BF16 (~4.2GB for 500M model)
- Optimizer states should be offloaded to system RAM
- Expected speedup: ~5x over M2 Air CPU

TODO: Add CUDA device placement to trainer.py. The model code is
device-agnostic (no hardcoded devices). The trainer needs:
- `model.to('cuda')` if available
- `input_ids.to('cuda')` and `labels.to('cuda')` in the loop
- Consider `torch.cuda.amp` for mixed precision

## Architecture Notes

### Titans Memory Module (the fragile piece)
- Updates its own weights during forward pass via internal gradient descent
- Has its own learning rate (`titans_memory_lr` in config)
- Gradient clipping (`max_grad_norm=1.0`) prevents NaN
- If training diverges, lower `titans_memory_lr` first
- Titans params are EXCLUDED from the main optimizer — they
  self-update via surprise-driven learning

### MoE Routing
- Load balancing loss weighted by `balance_loss_weight` in config
- Expert counts logged — check for collapse (one expert getting all tokens)

### RWKV Attention
- Sequential token-by-token loop — CPU bottleneck
- GPU would benefit from parallel scan implementation (future optimization)

## TDD Required

All code must be written test-first. Tests before implementation.
Run full suite before committing: `pytest tests/ -v`

Currently 42 tests across 5 test files.

## Config Files

All training hyperparameters live in `configs/*.yaml`. Do not
hardcode training parameters in Python code. If you need a new
training configuration, create a new YAML file.

## Checkpoints

Saved to `checkpoints/<config_name>/`. Each checkpoint contains:
- `model_state_dict` — full model weights
- `optimizer_state_dict` — optimizer state for resuming
- `step` — training step number
- `loss` — loss at checkpoint time
- `total_tokens` — tokens seen so far
- `config` — the full config dict

Resume is not yet implemented in the trainer but checkpoints
contain everything needed. Adding resume support is a valid
next task.
