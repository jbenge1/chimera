"""Training loop for Chimera and baseline models.

Handles: gradient accumulation, learning rate scheduling,
MoE balance loss, logging, checkpointing.
"""

import os
import time
import math
import yaml
import torch
import torch.nn.functional as F
from pathlib import Path

from src.model.chimera import Chimera, ChimeraConfig
from src.model.baseline import BaselineTransformer, BaselineConfig
from src.training.data import create_dataloader


def cosine_lr(step: int, warmup: int, max_steps: int, lr: float) -> float:
    if step < warmup:
        return lr * step / warmup
    progress = (step - warmup) / (max_steps - warmup)
    return lr * 0.5 * (1.0 + math.cos(math.pi * progress))


def create_model_from_config(config: dict):
    """Create either Chimera or baseline model from config dict."""
    model_cfg = config["model"]

    if model_cfg.get("type") == "transformer":
        cfg = BaselineConfig(
            vocab_size=model_cfg["vocab_size"],
            dim=model_cfg["dim"],
            num_layers=model_cfg["num_layers"],
            num_heads=model_cfg["num_heads"],
            ffn_dim=model_cfg["ffn_dim"],
            max_seq_len=model_cfg["max_seq_len"],
        )
        return BaselineTransformer(cfg), "baseline"
    else:
        cfg = ChimeraConfig(
            vocab_size=model_cfg["vocab_size"],
            dim=model_cfg["dim"],
            num_layers=model_cfg["num_layers"],
            num_heads=model_cfg["num_heads"],
            ffn_dim=model_cfg["ffn_dim"],
            num_experts=model_cfg["num_experts"],
            top_k=model_cfg["top_k"],
            titans_hidden_dim=model_cfg["titans_hidden_dim"],
            titans_memory_lr=model_cfg["titans_memory_lr"],
            max_seq_len=model_cfg["max_seq_len"],
        )
        return Chimera(cfg), "chimera"


def train(config_path: str):
    with open(config_path) as f:
        config = yaml.safe_load(f)

    train_cfg = config["training"]
    data_cfg = config["data"]
    output_cfg = config["output"]

    # Setup output
    output_dir = Path(output_cfg["dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    # Create model
    model, model_type = create_model_from_config(config)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model type: {model_type}")
    print(f"Total parameters: {total_params:,}")

    if hasattr(model, "param_count"):
        counts = model.param_count()
        if isinstance(counts, dict):
            for k, v in counts.items():
                print(f"  {k}: {v:,}")

    # Optimizer — exclude Titans memory from main optimizer
    # (it has its own internal gradient descent)
    main_params = []
    for name, param in model.named_parameters():
        if "titans_memory" not in name:
            main_params.append(param)

    optimizer = torch.optim.AdamW(
        main_params,
        lr=train_cfg["learning_rate"],
        weight_decay=train_cfg["weight_decay"],
        betas=(0.9, 0.95),
    )

    # Data
    dataloader = create_dataloader(
        dataset_name=data_cfg["dataset"],
        tokenizer_name=data_cfg["tokenizer"],
        max_seq_len=train_cfg["max_seq_len"],
        batch_size=train_cfg["batch_size"],
        subset=data_cfg.get("subset"),
        num_workers=data_cfg.get("num_workers", 0),
    )

    # Training loop
    data_iter = iter(dataloader)
    grad_accum = train_cfg["gradient_accumulation_steps"]
    balance_weight = train_cfg.get("balance_loss_weight", 0.01)

    print(f"\nStarting training for {train_cfg['max_steps']} steps...")
    print(f"Batch size: {train_cfg['batch_size']} x {grad_accum} = "
          f"{train_cfg['batch_size'] * grad_accum} effective")
    print(flush=True)

    # Warmup: time a single forward+backward to estimate speed
    print("Timing first micro-step...", flush=True)

    model.train()
    total_tokens = 0
    start_time = time.time()

    for step in range(1, train_cfg["max_steps"] + 1):
        step_start = time.time()

        # Learning rate schedule
        lr = cosine_lr(
            step, train_cfg["warmup_steps"],
            train_cfg["max_steps"], train_cfg["learning_rate"]
        )
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        # Gradient accumulation
        optimizer.zero_grad()
        total_loss = 0.0

        for micro_step in range(grad_accum):
            micro_start = time.time()
            try:
                input_ids, labels = next(data_iter)
            except StopIteration:
                data_iter = iter(dataloader)
                input_ids, labels = next(data_iter)

            if step == 1 and micro_step == 0:
                print(f"  Got batch: {input_ids.shape}, "
                      f"data load: {time.time()-micro_start:.2f}s",
                      flush=True)

            fwd_start = time.time()
            logits = model(input_ids)
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                labels.view(-1),
            )

            # Add MoE balance loss for Chimera
            if model_type == "chimera":
                balance_loss = model.get_balance_loss()
                loss = loss + balance_weight * balance_loss

            if step == 1 and micro_step == 0:
                print(f"  Forward: {time.time()-fwd_start:.2f}s, "
                      f"loss: {loss.item():.4f}", flush=True)

            bwd_start = time.time()
            scaled_loss = loss / grad_accum
            scaled_loss.backward()

            if step == 1 and micro_step == 0:
                print(f"  Backward: {time.time()-bwd_start:.2f}s",
                      flush=True)
                est_step = (time.time() - micro_start) * grad_accum
                print(f"  Est. time per step: {est_step:.1f}s "
                      f"({est_step/60:.1f}m)", flush=True)
                print(f"  Est. time for step 10: {est_step*10/60:.0f}m",
                      flush=True)

            total_loss += loss.item()
            total_tokens += input_ids.numel()

        # NaN check — stop early instead of wasting compute
        if math.isnan(total_loss):
            print(f"\nLoss is NaN at step {step}. Training diverged.")
            print("Try lowering learning_rate or titans_memory_lr.")
            break

        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(main_params, 1.0)
        optimizer.step()
        avg_loss = total_loss / grad_accum

        # Logging
        if step % output_cfg["log_interval"] == 0:
            elapsed = time.time() - start_time
            tok_per_sec = total_tokens / elapsed
            print(
                f"Step {step:>6d} | "
                f"Loss {avg_loss:.4f} | "
                f"LR {lr:.2e} | "
                f"Tok/s {tok_per_sec:.0f} | "
                f"Tokens {total_tokens:,}"
            )

        # Checkpointing
        if step % train_cfg["save_interval"] == 0:
            ckpt_path = output_dir / f"step_{step:06d}.pt"
            torch.save({
                "step": step,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "loss": avg_loss,
                "total_tokens": total_tokens,
                "config": config,
            }, ckpt_path)
            print(f"  Saved checkpoint: {ckpt_path}")

    # Final save
    final_path = output_dir / "final.pt"
    torch.save({
        "step": step,
        "model_state_dict": model.state_dict(),
        "loss": avg_loss,
        "total_tokens": total_tokens,
        "config": config,
    }, final_path)
    print(f"\nTraining complete. Final model: {final_path}")
    print(f"Total tokens seen: {total_tokens:,}", flush=True)


if __name__ == "__main__":
    import sys
    if len(sys.argv) != 2:
        print("Usage: python -m src.training.trainer <config.yaml>")
        sys.exit(1)
    train(sys.argv[1])
