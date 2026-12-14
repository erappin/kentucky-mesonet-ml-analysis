#!/usr/bin/env python
"""Seasonal-bias diagnostic for the leave-station-out reports.

The 4-week quick pass suggested the 3-year HRRR models (temperature especially)
carry a SEASONAL BIAS SWING the baseline lacks. This reads the LOO report JSONs
and reports, per variable, base vs HRRR:
  * overall RMSE and bias
  * per-season bias (DJF/MAM/JJA/SON)
  * the SEASONAL BIAS SPREAD = max(bias) - min(bias) across seasons
    -> the specific quantity under test. A large HRRR spread vs a small baseline
       spread is the signature of a seasonally-varying HRRR offset.
  * the implied bias-free RMSE  sqrt(max(RMSE^2 - bias^2, 0))  -- how much of the
    error is systematic (removable by calibration) vs irreducible scatter.

Prefers full-year reports; falls back to *_quick if that's all that's present,
and says which it used. No new data, pure post-processing.

Usage:
  python scripts/diagnose_seasonal_bias.py
  python scripts/diagnose_seasonal_bias.py --year 2024   # default
  python scripts/diagnose_seasonal_bias.py --vars air_temperature dew_point
"""

import argparse
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "outputs" / "reports"

DEFAULT_VARS = ["air_temperature", "dew_point", "relative_humidity",
                "station_pressure"]
SEASONS = ["DJF", "MAM", "JJA", "SON"]


def load_report(variable, year, model):
    """Return (report_dict, is_quick) preferring full-year over quick."""
    start, end = f"{year}-01-01", f"{year+1}-01-01"
    full = REPORT_DIR / f"loo_{variable}_{start}_{end}_{model}.json"
    quick = REPORT_DIR / f"loo_{variable}_{start}_{end}_{model}_quick.json"
    if full.exists():
        return json.loads(full.read_text()), False
    if quick.exists():
        return json.loads(quick.read_text()), True
    return None, None


def biasfree_rmse(rmse, bias):
    return math.sqrt(max(rmse * rmse - bias * bias, 0.0))


def season_spread(rep):
    bs = rep.get("by_season", {})
    biases = [bs[s]["bias"] for s in SEASONS if s in bs]
    if not biases:
        return None, {}
    return (max(biases) - min(biases)), {s: bs[s]["bias"] for s in SEASONS if s in bs}


def fmt(x, w=7, p=3):
    return ("{:+%d.%df}" % (w, p)).format(x) if x is not None else " " * w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, default=2024)
    ap.add_argument("--vars", nargs="*", default=DEFAULT_VARS)
    args = ap.parse_args()

    print(f"\nSEASONAL-BIAS DIAGNOSTIC  (year {args.year})")
    print("=" * 78)
    print("Question: do the HRRR models carry a seasonal bias swing the baseline lacks?")
    print("Key column: SPREAD = max-min bias across DJF/MAM/JJA/SON (bigger = worse).\n")

    any_quick = False
    verdicts = []
    for v in args.vars:
        repb, qb = load_report(v, args.year, "base")
        reph, qh = load_report(v, args.year, "hrrr")
        if repb is None or reph is None:
            print(f"{v}: missing report(s) "
                  f"(base={'ok' if repb else 'MISSING'}, hrrr={'ok' if reph else 'MISSING'}) -- skipped\n")
            continue
        any_quick = any_quick or qb or qh
        ob, oh = repb["overall"], reph["overall"]
        sb, biasesb = season_spread(repb)
        sh, biasesh = season_spread(reph)

        tag = " [quick]" if (qb or qh) else " [full-year]"
        print(f"### {v}{tag}")
        print(f"  {'':10s}  {'RMSE':>8s} {'bias':>8s} {'bias-free':>10s} {'SPREAD':>8s}")
        print(f"  {'baseline':10s}  {ob['rmse']:8.3f} {ob['bias']:+8.3f} "
              f"{biasfree_rmse(ob['rmse'], ob['bias']):10.3f} {fmt(sb,8)}")
        print(f"  {'HRRR':10s}  {oh['rmse']:8.3f} {oh['bias']:+8.3f} "
              f"{biasfree_rmse(oh['rmse'], oh['bias']):10.3f} {fmt(sh,8)}")
        # per-season bias line
        bline = "  base bias/season: " + "  ".join(
            f"{s} {biasesb.get(s, float('nan')):+.2f}" for s in SEASONS)
        hline = "  HRRR bias/season: " + "  ".join(
            f"{s} {biasesh.get(s, float('nan')):+.2f}" for s in SEASONS)
        print(bline); print(hline)

        # interpretation
        d_rmse = oh["rmse"] - ob["rmse"]
        d_bf = biasfree_rmse(oh["rmse"], oh["bias"]) - biasfree_rmse(ob["rmse"], ob["bias"])
        if sb is not None and sh is not None:
            swing = "HRRR swing >> base" if sh > 2 * abs(sb) + 1e-9 and sh > 0.2 else \
                    "HRRR swing ~ base" if sh <= 1.5 * abs(sb) + 1e-9 else "HRRR swing > base"
        else:
            swing = "n/a"
        # the crux: does HRRR still win once bias is removed (i.e. is the loss
        # purely a calibratable seasonal offset)? Use a tolerance band so a
        # near-zero bias-free difference reads as a tie, not a loss -- on ~7e5
        # predictions a few-thousandths gap is not a real skill difference.
        # tol scales with the variable's error magnitude (0.5% of baseline RMSE,
        # floored at a small absolute value).
        tol = max(0.005 * ob["rmse"], 0.004)
        if abs(d_bf) <= tol:
            note = (f"bias-free RMSE is within tolerance ({d_bf:+.3f}, |tol|={tol:.3f}) "
                    "-> HRRR and baseline are EQUIVALENT once seasonal bias is removed; "
                    "the raw gap is a removable seasonal offset (CQR step recovers parity/win).")
            verdict = "calibratable: bias-free tie"
        elif d_rmse > 0 and d_bf < -tol:
            note = ("HRRR WORSE on raw RMSE but BETTER bias-free -> the loss is a removable "
                    "seasonal offset; the CQR/calibration step should recover the win.")
            verdict = "calibratable seasonal offset"
        elif d_rmse <= 0:
            note = "HRRR wins on raw RMSE -> no calibration needed for the headline."
            verdict = "clean HRRR win"
        else:
            note = ("HRRR worse even beyond tolerance bias-free -> not just a seasonal "
                    "offset; genuine skill loss on this variable/year.")
            verdict = "genuine HRRR loss"
        print(f"  -> seasonal swing: {swing};  raw dRMSE={d_rmse:+.3f}, "
              f"bias-free dRMSE={d_bf:+.3f}")
        print(f"  -> {note}\n")
        verdicts.append((v, d_rmse, d_bf, verdict))

    if any_quick:
        print("NOTE: at least one variable used the 4-week QUICK report -- a small sample "
              "can exaggerate seasonal bias. Re-run after the full-year eval for the "
              "definitive answer (run_eval_seasonal_check.sh).")
    # one-line summary
    if verdicts:
        print("\nSUMMARY:")
        for v, dr, dbf, verdict in verdicts:
            print(f"  {v:20s} dRMSE={dr:+.3f}  bias-free dRMSE={dbf:+.3f}  -> {verdict}")


if __name__ == "__main__":
    main()
