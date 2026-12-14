#!/usr/bin/env python3
"""patch_ridge_and_tileskip.py -- two anchored runner edits:

  1. RIDGE INJECTION: in _fill_a_b_d, when a variable has no analytical
     regressor and Type D rows exist, fit a per-station ridge
     (src/imputation/ridge_fill.py) and add it to the regressor dict for
     that series. Fixes the 0.0% Type-D fill for P_sta, T, ws10, wd10,
     wgust, swdn (verified 2026-07-30: only RH/Td had regressors).

  2. TILE SKIP: in _impute_long_gaps, skip type-C tiles whose calendar
     span contains no cache rows for that run's variable (2,439 of
     3,432 tiles wrote 0 rows in the tiled fill -- ~8 wasted GPU-hours,
     because long-outage rows are often absent from the parquet
     entirely, so calendar tiling walks empty stretches).

Idempotent, .bak-backed, compile-checked. Requires ridge_fill.py copied
to src/imputation/ first. Run from repo root:
    python scripts/patch_ridge_and_tileskip.py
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
RIDGE = REPO / "src" / "imputation" / "ridge_fill.py"


def fail(msg: str) -> None:
    print(f"PATCH FAILED: {msg}")
    sys.exit(1)


def main() -> None:
    if not RIDGE.is_file():
        fail(f"copy ridge_fill.py to {RIDGE} first")
    s = RUNNER.read_text()
    changed = False

    # ---- 1. Ridge injection in _fill_a_b_d ---------------------------
    if "fit_station_ridge" in s:
        print("runner.py: ridge injection already present, skipping")
    else:
        anchor = '''        # Type D.
        if cv_regressors:'''
        if anchor not in s:
            fail("Type D anchor not found in _fill_a_b_d")
        inject = '''        # Type D. Variables without an analytical regressor get a
        # fitted per-station ridge (see src/imputation/ridge_fill.py).
        if cv_regressors is not None and variable not in cv_regressors \\
                and (gap_type == GAP_TYPE_D).any():
            from .ridge_fill import fit_station_ridge
            _rr = fit_station_ridge(variable, times, values, is_valid,
                                    sibling_values, sibling_valid)
            if _rr is not None:
                cv_regressors = dict(cv_regressors)
                cv_regressors[variable] = _rr
        if cv_regressors:'''
        s = s.replace(anchor, inject, 1)
        changed = True
        print("runner.py: ridge fallback injected into _fill_a_b_d")

    # ---- 2. Tile skip in _impute_long_gaps ---------------------------
    if "_times_by" in s:
        print("runner.py: tile skip already present, skipping")
    else:
        a2 = '''        logger.info("type-C tiling: %d runs -> %d windows", len(runs),
                    len(jobs))'''
        if a2 not in s:
            fail("tiling log anchor not found (apply patch_tiling.py first)")
        add_lut_times = '''        # Per-(station, variable) sorted row times, for tile skipping.
        _times_by = {}
        for (sid, var, t) in _lut:
            _times_by.setdefault((sid, var), []).append(t.value)
        _times_by = {k: np.sort(np.array(v, dtype=np.int64))
                     for k, v in _times_by.items()}
        jobs = [(row, s0, s1) for (row, s0, s1) in jobs
                if (lambda arr: arr is not None and
                    np.searchsorted(arr, s1.value, side="right")
                    > np.searchsorted(arr, s0.value, side="left"))
                   (_times_by.get((row["station_id"], row["variable"])))]
        logger.info("type-C tiling: %d runs -> %d windows", len(runs),
                    len(jobs))'''
        s = s.replace(a2, add_lut_times, 1)
        changed = True
        print("runner.py: empty tiles now skipped before sampling")

    if changed:
        shutil.copy(RUNNER, RUNNER.with_suffix(".py.ridge.bak"))
        RUNNER.write_text(s)
    import py_compile
    py_compile.compile(str(RUNNER), doraise=True)
    print("runner.py compiles. Patch complete.")


if __name__ == "__main__":
    main()
