#!/usr/bin/env python
"""Check that physical_output_head does NOT clamp wind_u/wind_v to non-negative.

Wind components are signed (eastward/westward, northward/southward), so any
relu/softplus/clamp(min=0) applied for non-negative variables (solar, precip,
speed) would corrupt them. This probe feeds a tensor with negative values
through physical_output_head for each variable and reports whether negatives
survive.

Usage:  python scripts/probe_wind_output_head.py
"""

import sys
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.models.attention_unet import physical_output_head

def main():
    x = torch.tensor([[-3.0, -1.0, 0.0, 1.0, 3.0]]).reshape(1, 1, 1, 5)
    print("input:", x.flatten().tolist())
    for v in ["air_temperature", "wind_u", "wind_v", "wind_speed_10m",
              "solar_radiation", "precip", "relative_humidity"]:
        try:
            out = physical_output_head(x.clone(), v).flatten().tolist()
        except Exception as e:
            print(f"  {v:20s} ERROR: {e}")
            continue
        has_neg = any(o < -1e-6 for o in out)
        tag = "OK (neg preserved)" if has_neg else "CLAMPED >=0"
        flag = "" if (has_neg or v in ("solar_radiation", "precip", "wind_speed_10m", "relative_humidity")) else "  <-- PROBLEM for signed wind!"
        print(f"  {v:20s} -> {[round(o,2) for o in out]}  {tag}{flag}")
    print("\nIf wind_u/wind_v show CLAMPED, physical_output_head needs a branch")
    print("that returns the raw tensor (identity) for signed components.")
    return 0

if __name__ == "__main__":
    sys.exit(main())
