#!/usr/bin/env python
"""Verify the 2024 calibration-input parquet set is COMPLETE and USABLE.

run_eval_calib_2024.sh gates on parquet *existence* only. This goes further and
checks each parquet is actually usable by bias_correct.py / the stacker:
  * exists and is readable as parquet
  * has the expected columns (station_id, y_true, y_pred, elev_m, time)
  * has a sane row count (not a truncated/partial dump)
  * covers all four seasons (a per-season bias fit needs every season present)
  * y_pred/y_true are finite (no NaN/inf leaking from a bad run)

Prints a 9x2 ledger and a one-line verdict. Exit 0 iff every variable/model is
COMPLETE, so it can gate the next stage in a script:

    python scripts/verify_calib_set.py && echo "ready for bias_correct.py"

Use after run_eval_calib_2024.sh to confirm the set before fitting corrections.
"""

import sys
from pathlib import Path

# Fail fast and unambiguously if the data deps are missing: a missing module is
# an ENVIRONMENT problem, not a corrupt-parquet problem. Reporting it per-file as
# "BAD" would wrongly imply the data is malformed (and the BAD advice is "delete
# and re-run" -- dangerous when the files are actually fine).
try:
    import polars as pl  # noqa: F401
    import numpy as np   # noqa: F401
except ImportError as ex:
    sys.stderr.write(
        f"ERROR: required module not available ({ex}).\n"
        "This is an environment issue, not a data issue -- your parquets are "
        "probably fine.\nActivate the project env and retry:\n"
        "    conda activate mesonet-interp\n"
        "    python scripts/verify_calib_set.py\n")
    sys.exit(2)



ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "outputs" / "reports"
S, E = "2024-01-01", "2025-01-01"

VARS = ["air_temperature", "dew_point", "relative_humidity", "station_pressure",
        "solar_radiation", "wind_u", "wind_v", "precip", "wind_gust_5min"]
MODELS = ["base", "hrrr"]
NEEDED_COLS = {"station_id", "y_true", "y_pred", "elev_m", "time"}
SEASONS = {12: "DJF", 1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM",
           6: "JJA", 7: "JJA", 8: "JJA", 9: "SON", 10: "SON", 11: "SON"}
# a full-year LOO produces ~650-700k rows; flag anything well below as partial.
MIN_ROWS = 400_000


def pred_path(v, m):
    return REPORT_DIR / f"preds_{v}_{S}_{E}_{m}.parquet"


def check_one(v, m):
    """Return (status, detail). status in {DONE, MISSING, PARTIAL, BAD}."""
    pq = pred_path(v, m)
    if not pq.exists():
        return "MISSING", "no parquet"
    try:
        # cheap metadata read first
        lf = pl.scan_parquet(str(pq))
        cols = set(lf.collect_schema().names())
        if not NEEDED_COLS.issubset(cols):
            return "BAD", f"missing cols {NEEDED_COLS - cols}"
        df = pl.read_parquet(str(pq), columns=["y_true", "y_pred", "time"])
    except Exception as ex:
        return "BAD", f"unreadable: {ex}"
    n = len(df)
    if n < MIN_ROWS:
        return "PARTIAL", f"only {n:,} rows (<{MIN_ROWS:,}; likely truncated)"
    # finite check
    yp = df["y_pred"].to_numpy(); yt = df["y_true"].to_numpy()
    if not (np.isfinite(yp).all() and np.isfinite(yt).all()):
        return "BAD", "non-finite y_pred/y_true"
    # season coverage
    months = df["time"].dt.month().unique().to_list()
    seasons = {SEASONS[mo] for mo in months}
    if seasons != {"DJF", "MAM", "JJA", "SON"}:
        return "PARTIAL", f"seasons present: {sorted(seasons)} (need all 4)"
    return "DONE", f"{n:,} rows, all seasons"


def main():
    print(f"Calibration-input parquet verification  ({S} .. {E})")
    print("=" * 64)
    print(f"  {'variable':20s} {'base':28s} {'hrrr':28s}")
    all_ok = True
    pending = []
    for v in VARS:
        cells = {}
        for m in MODELS:
            st, detail = check_one(v, m)
            cells[m] = (st, detail)
            if st != "DONE":
                all_ok = False
                pending.append(f"{v}_{m} ({st})")
        def fmt(m):
            st, d = cells[m]
            mark = "OK " if st == "DONE" else "!! "
            return f"{mark}{st}: {d}"
        print(f"  {v:20s} {fmt('base'):28s} {fmt('hrrr'):28s}")

    print("=" * 64)
    if all_ok:
        print("VERDICT: COMPLETE — all 18 parquets present, well-formed, all seasons. "
              "Ready for bias_correct.py.")
        return 0
    print(f"VERDICT: INCOMPLETE — {len(pending)} of 18 not ready:")
    for x in pending:
        print(f"    {x}")
    print("\nFinish them with:  bash scripts/run_eval_calib_2024.sh")
    print("(it is resumable on parquet existence; PARTIAL/BAD files are overwritten "
          "only if you delete them first, since the launcher gates on existence).")
    return 1


if __name__ == "__main__":
    sys.exit(main())
