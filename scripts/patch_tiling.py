#!/usr/bin/env python3
"""patch_tiling.py -- tile type-C diffusion windows across long gaps.

Diagnosis (full-fill run 2026-07-30): runs <=72 h filled at 89%, the 27
runs >72 h at 14% -- the runner built ONE centered seq_len window per
run, so only the middle ~72 h of a long outage was ever sampled (the
CSDIConfig comment "we tile longer gaps" was never implemented).

This patch:
  1. Splits each type-C run into consecutive segments of at most
     seq_len steps and builds one window per segment (window_for
     centers a seq_len window on the segment, so every segment is
     fully covered and conditioned on whatever flanks exist).
  2. Restricts each tile's scatter to its own segment span, so every
     row is written by the tile it is most centrally conditioned in
     (no cross-tile overwrites from window overlap).
  3. Logs runs -> windows expansion.

Anchored, idempotent, .bak-backed. Run from repo root:
    python scripts/patch_tiling.py
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent
for cand in [REPO, REPO.parent, Path.cwd()]:
    if (cand / "src").is_dir():
        REPO = cand
        break
RUNNER = REPO / "src" / "imputation" / "runner.py"

MARK = "type-C tiling:"


def fail(msg: str) -> None:
    print(f"PATCH FAILED: {msg}")
    sys.exit(1)


def main() -> None:
    s = RUNNER.read_text()
    if MARK in s:
        print("runner.py: tiling already patched, skipping")
        return

    # ---- 1. Replace the per-run loop header with a tiled job list ----
    old_loop = '''        for row in runs.iter_rows(named=True):
            window = neighbor_index.window_for(
                station_id=row["station_id"],
                t_start=row["t_start"],
                t_end=row["t_end"],
                seq_len=T,
            )'''
    if old_loop not in s:
        fail("loop-header anchor not found -- paste the current loop from "
             "runner.py (grep -n 'window_for' src/imputation/runner.py)")
    new_loop = '''        cad = getattr(self, "cadence_minutes", 60)
        step = _pd.Timedelta(minutes=cad)
        tile_span = _pd.Timedelta(minutes=T * cad)
        jobs = []
        for row in runs.iter_rows(named=True):
            t0 = _pd.Timestamp(row["t_start"])
            t1 = _pd.Timestamp(row["t_end"])
            seg = t0
            while seg <= t1:
                seg_end = min(seg + tile_span - step, t1)
                jobs.append((row, seg, seg_end))
                seg = seg_end + step
        logger.info("type-C tiling: %d runs -> %d windows", len(runs),
                    len(jobs))
        for row, seg_start, seg_end in jobs:
            window = neighbor_index.window_for(
                station_id=row["station_id"],
                t_start=seg_start,
                t_end=seg_end,
                seq_len=T,
            )'''
    s = s.replace(old_loop, new_loop, 1)

    # ---- 2. Restrict scatter to the tile's own segment ----
    old_scatter = '''            for ti0, t in enumerate(wt):
                gi = _lut.get((row["station_id"], row["variable"], t))
                if gi is None:
                    continue'''
    if old_scatter not in s:
        fail("scatter-loop anchor not found")
    new_scatter = '''            for ti0, t in enumerate(wt):
                if t < seg_start or t > seg_end:
                    continue          # this row belongs to another tile
                gi = _lut.get((row["station_id"], row["variable"], t))
                if gi is None:
                    continue'''
    s = s.replace(old_scatter, new_scatter, 1)

    shutil.copy(RUNNER, RUNNER.with_suffix(".py.tiling.bak"))
    RUNNER.write_text(s)
    import py_compile
    py_compile.compile(str(RUNNER), doraise=True)
    print("runner.py: type-C windows now tiled across long gaps; compiles")


if __name__ == "__main__":
    main()
