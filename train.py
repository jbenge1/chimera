#!/usr/bin/env python3
"""Launch training.

Usage:
    python train.py chimera [size]    # Train Chimera (default: 50m)
    python train.py baseline [size]   # Train baseline transformer
    python train.py both [size]       # Train both for comparison

Sizes: 50m (default), 500m
"""

import sys
from src.training.trainer import train


CONFIGS = {
    "chimera": {
        "50m": "configs/chimera_50m.yaml",
        "500m": "configs/chimera_500m.yaml",
    },
    "baseline": {
        "50m": "configs/baseline_50m.yaml",
        "500m": "configs/baseline_500m.yaml",
    },
}


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in ("chimera", "baseline", "both"):
        print(__doc__)
        sys.exit(1)

    target = sys.argv[1]
    size = sys.argv[2] if len(sys.argv) > 2 else "50m"

    if size not in ("50m", "500m"):
        print(f"Unknown size: {size}. Use 50m or 500m.")
        sys.exit(1)

    if target in ("chimera", "both"):
        print("\n" + "=" * 60)
        print(f"TRAINING CHIMERA {size.upper()} (RWKV + Titans + MoE)")
        print("=" * 60 + "\n")
        train(CONFIGS["chimera"][size])

    if target in ("baseline", "both"):
        print("\n" + "=" * 60)
        print(f"TRAINING BASELINE TRANSFORMER {size.upper()}")
        print("=" * 60 + "\n")
        train(CONFIGS["baseline"][size])


if __name__ == "__main__":
    main()
