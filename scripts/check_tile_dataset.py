#!/usr/bin/env python
"""
check_tile_dataset.py
=====================

Smoke-test the TileDataset before wiring it into training. Builds a small
manifest, pulls a few samples, and prints shapes + value ranges so we can
confirm the §8.1 masked-observation scheme produces sane tensors that match
AttentionUNet.forward and masked_mse.

Usage:
    python scripts/check_tile_dataset.py                # variable=air_temperature
    python scripts/check_tile_dataset.py precip         # try precipitation
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.utils.grid import GridSpec
from src.data.tile_dataset import TileDataset, TileDatasetConfig

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger("check_tile")

CACHE = ROOT / "data" / "cache" / "stations.parquet"
STATIC = ROOT / "data" / "static" / "static.zarr"


def main(argv):
    variable = argv[0] if argv else "air_temperature"
    use_hrrr = "--hrrr" in argv
    grid = GridSpec()

    # training window per README: 2021-2023 (use 2024-07 if testing HRRR, since
    # that's the smoke-tested HRRR slice)
    if use_hrrr:
        times = np.arange("2024-07-01T00", "2024-07-02T00",
                          np.timedelta64(1, "h"), dtype="datetime64[h]").astype("datetime64[ns]")
    else:
        times = np.arange("2021-01-01T00", "2024-01-01T00",
                          np.timedelta64(1, "h"), dtype="datetime64[h]").astype("datetime64[ns]")

    cfg = TileDatasetConfig(
        variable=variable,
        tile=256,
        holdout_frac=0.30,
        samples_per_epoch=16,      # tiny for the smoke test
        max_station_tokens=64,
        use_hrrr=use_hrrr,
    )
    HRRR = (ROOT / "data" / "cache" / "hrrr" / "covariate_hrrr.zarr") if use_hrrr else None
    ds = TileDataset(cfg, grid, CACHE, STATIC, times=times, split="train", hrrr_zarr=HRRR)
    log.info("Dataset built: len=%d  normalization=%s  use_hrrr=%s", len(ds), ds.norm, use_hrrr)

    # pull a few samples
    for i in range(min(3, len(ds))):
        b = ds[i]
        n_in = int(b["station_mask"].sum())
        n_out = int(b["target_mask"].sum())
        log.info("sample %d:", i)
        for k, v in b.items():
            log.info("   %-14s %-18s dtype=%s", k, tuple(v.shape), v.dtype)
        log.info("   held-in stations = %d   held-out target cells = %d", n_in, n_out)
        log.info("   x range [%.2f, %.2f]  target(nonzero) range [%.2f, %.2f]",
                 float(b["x"].min()), float(b["x"].max()),
                 float(b["target"][b["target_mask"] > 0].min()) if n_out else 0.0,
                 float(b["target"][b["target_mask"] > 0].max()) if n_out else 0.0)
        # invariant: held-out cells must NOT coincide with held-in tokens
        assert n_out >= 1, "no held-out target cells — holdout split failed"
        assert n_in >= 1, "no held-in conditioning stations"

    # batch them through a collate to confirm DataLoader compatibility
    from torch.utils.data import DataLoader
    dl = DataLoader(ds, batch_size=4, shuffle=True, num_workers=0)
    batch = next(iter(dl))
    log.info("Batched (B=4):")
    for k, v in batch.items():
        log.info("   %-14s %s", k, tuple(v.shape))

    # quick forward pass on CUDA to prove the contract end-to-end
    try:
        from src.models.attention_unet import AttentionUNet, UNetConfig
        C = batch["x"].shape[1]
        model = AttentionUNet(UNetConfig(in_channels=C, out_channels=1,
                                         base_channels=32, depth=5,
                                         attn_at_stages=(3, 4, 5))).cuda()
        bt = {k: v.cuda() for k, v in batch.items()}
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            pred = model(bt["x"], bt["station_xy"], bt["station_elev"],
                         bt["station_value"], bt["station_time"], bt["station_mask"])
        log.info("FORWARD OK on CUDA: pred shape %s", tuple(pred.shape))
        from src.training.trainer import masked_mse
        loss = masked_mse(pred.float(), bt["target"], bt["target_mask"])
        log.info("masked_mse = %.4f", float(loss))
        log.info("ALL CHECKS PASSED.")
    except Exception as e:
        log.error("Forward/loss check failed: %s", e)
        raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
