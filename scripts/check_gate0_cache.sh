#!/usr/bin/env bash
# check_gate0_cache.sh - Part B 5c gate 0: establish whether the corrected-precip
# cache rebuild completed and which station cache is the authoritative
# verification truth. Read-only; touches nothing. Run from the repo root:
#     bash scripts/check_gate0_cache.sh
#
# Background (ZARR session, 2026-07/08): a Polars .sum() over all-null slots
# fabricated 5,427 "valid" dry precip hours (mostly VEST and CROP); a corrected
# rebuild was launched (gated diff: precip -8,276 rows valid, all other
# variables exactly zero delta) and was mid-run when that session ended. The
# 5c verification harness must pin the CORRECTED cache as truth.
set -euo pipefail

source ~/miniforge3/etc/profile.d/conda.sh
set +u; conda activate mesonet-interp; set -u

echo "=== 1. Running sessions and rebuild-campaign logs ==="
tmux ls 2>/dev/null || echo "  (no tmux sessions)"
echo
for d in outputs/logs data/cache; do
  find "$d" -maxdepth 3 \( -name "*rebuild*" -o -name "*campaign*" -o -name "*recheck*" -o -name "*precip*" \) -newermt "2026-07-25" 2>/dev/null \
    | while read -r f; do
        echo "  log/artifact: $f  ($(date -r "$f" '+%Y-%m-%d %H:%M'))"
        [ -f "$f" ] && tail -3 "$f" 2>/dev/null | sed 's/^/      | /'
      done
done
echo

echo "=== 2. Candidate station caches (name, size, mtime) ==="
mapfile -t CANDS < <(find data -maxdepth 3 -name "stations*.parquet" 2>/dev/null | sort)
if [ ${#CANDS[@]} -eq 0 ]; then
  echo "  ERROR: no stations*.parquet found under data/" >&2
  exit 1
fi
for f in "${CANDS[@]}"; do
  printf "  %-60s %10s  %s\n" "$f" "$(du -h "$f" | cut -f1)" "$(date -r "$f" '+%Y-%m-%d %H:%M')"
done
echo

echo "=== 3. Precip-defect signature per cache (VEST/CROP fabricated dry hours) ==="
python - "${CANDS[@]}" <<'PY'
import sys
import polars as pl

paths = sys.argv[1:]
rows = []
for p in paths:
    try:
        lf = pl.scan_parquet(p)
        cols = lf.collect_schema().names()
        # normalize likely column-name variants
        stc = "station_id" if "station_id" in cols else ("station" if "station" in cols else None)
        if stc is None or "variable" not in cols:
            print(f"  {p}: SKIP (unexpected schema: {cols})")
            continue
        vc = "is_valid" if "is_valid" in cols else None
        pre = lf.filter(pl.col("variable") == "precip")
        if vc:
            pre = pre.filter(pl.col(vc))
        else:
            pre = pre.filter(pl.col("value").is_not_null())
        agg = (pre.group_by(stc).len()
                  .sort("len", descending=True)
                  .collect())
        total = int(agg["len"].sum()) if agg.height else 0
        vest = int(agg.filter(pl.col(stc) == "VEST")["len"].sum()) if agg.height else 0
        crop = int(agg.filter(pl.col(stc) == "CROP")["len"].sum()) if agg.height else 0
        n_all = int(pl.scan_parquet(p).select(pl.len()).collect().item())
        rows.append((p, n_all, total, vest, crop))
        print(f"  {p}")
        print(f"      total rows {n_all:,} | valid precip rows {total:,} | "
              f"VEST {vest:,} | CROP {crop:,}")
    except Exception as e:  # noqa: BLE001
        print(f"  {p}: READ ERROR {e}")

if len(rows) >= 2:
    print("\n  Pairwise valid-precip deltas (defect signature: the corrected")
    print("  cache has ~8,276 FEWER valid precip rows, concentrated in VEST/CROP;")
    print("  all other variables should be identical):")
    for i in range(len(rows)):
        for j in range(i + 1, len(rows)):
            a, b = rows[i], rows[j]
            print(f"    {a[0]}  vs  {b[0]}: "
                  f"precip {a[2] - b[2]:+,} | VEST {a[3] - b[3]:+,} | CROP {a[4] - b[4]:+,}")
elif len(rows) == 1:
    print("\n  Only one readable cache: if its mtime POSTDATES the rebuild launch")
    print("  (2026-07-31) it is likely the corrected in-place rebuild; confirm")
    print("  against the campaign log tails in section 1 before pinning.")
PY
echo

echo "=== 4. Verdict checklist (human) ==="
cat <<'TXT'
  PIN the authoritative cache for 5c if and only if:
    [ ] the rebuild campaign log shows completion (section 1), and
    [ ] the pinned cache's precip counts reflect the correction
        (VEST/CROP reduced; ~8,276 fewer valid precip rows than the
        defective version, other variables unchanged), and
    [ ] its mtime is consistent with the rebuild.
  Record the pinned path; verify_gapfill.py will take it as --cache and
  refuse to run against anything else.
  Then upload for the harness build:
    scripts/fill_gaps_csdi.py
    the CSDI model module it imports (src/models/csdi*.py)
    src/features/feature_engineering.py
TXT
