#!/usr/bin/env python3
"""Launch training.

Usage:
    python train.py chimera    # Train the Chimera model
    python train.py baseline   # Train the baseline transformer
    python train.py both       # Train both for comparison
"""

import sys
from src.training.trainer import train


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in ("chimera", "baseline", "both"):
        print(__doc__)
        sys.exit(1)

    target = sys.argv[1]

    if target in ("chimera", "both"):
        print("\n" + "=" * 60)
        print("TRAINING CHIMERA (RWKV + Titans + MoE)")
        print("=" * 60 + "\n")
        train("configs/chimera_50m.yaml")

    if target in ("baseline", "both"):
        print("\n" + "=" * 60)
        print("TRAINING BASELINE TRANSFORMER")
        print("=" * 60 + "\n")
        train("configs/baseline_50m.yaml")


if __name__ == "__main__":
    main()
