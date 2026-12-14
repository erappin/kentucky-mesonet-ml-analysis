#!/usr/bin/env python3
"""robust_rules.py: helpers for the rule B robustness run (run_robust_ruleB.sh). Run from the repo root.

  state     which CODC rule the cube holds now (from its cod_dqf_rule_log); last line "rule=<name>"
  snapshot  save sample GOES-19 hours of the cube (cod, proxy and their validity) to an .npz
  verify    check the cube against such a snapshot, byte for byte; exit 1 on any difference
  compare   rule MN against rule B on the same station-hours (the robustness verdict)

The question. Rule MN keeps 94% of GOES-19 cloudy pixels, far more than the 37% GOES-16's good-quality
code kept in the training year. Rule B keeps 22%, below the GOES-16 level. If the satellite channels still
help in the GOES-19 era under rule B, the transfer across the handoff does not depend on MN's denser cloud
coverage.

Decision rule, fixed before the run (GOES-19 era, 3-day block bootstrap, 2000 replicates, seed 20261130,
same blocks for all three arms):
  ROBUST      rule B's change in bias-free RMSE is negative, its 95% interval excludes zero, and its size is
              at least half of rule MN's.  Paper: one sentence that the benefit holds under the stricter
              filter, with rule B's number.
  PARTIAL     negative with an interval excluding zero, but less than half of rule MN's.  Paper: the benefit
              crosses the handoff, but its size depends on how much cloud the filter passes; report both.
  NOT ROBUST  rule B's interval reaches zero or the change is positive.  Paper: the transfer claim is
              conditional on the filter; the abstract and conclusion (iv) need rewording.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import partb_open_items as P  # noqa: E402  (loader, strata, block-bootstrap sums)

ZARR = "data/cache/covariate_goes.zarr"
STEM = "preds_solar_radiation_2025-01-01_2026-01-01"
OUT = Path("results_partb/robust_ruleB")
SAMPLE_HOURS = ["2025-04-10T18:00", "2025-05-15T18:00", "2025-07-15T18:00", "2025-07-15T06:00",
                "2025-10-15T18:00", "2025-12-15T18:00"]
SAMPLE_ARRAYS = ["cod", "cod_valid", "swdn_proxy", "swdn_proxy_valid"]
G19_ONLY = {"glint", "cloud_phase", "thick_cloud", "thin_cloud"}
RULES = {frozenset(): "A", frozenset({"nonconvergence"}): "B", frozenset(G19_ONLY): "M",
         frozenset(G19_ONLY | {"nonconvergence"}): "MN"}
T5_NAMES = {"overall": "overall", "GOES-16 era": "pre-handoff", "GOES-19 era": "post-handoff"}


def die(msg):
    print(f"STOP: {msg}")
    sys.exit(1)


def open_cube():
    import zarr
    root = zarr.open(ZARR, mode="r")
    t = pd.to_datetime(np.asarray(root["time"]).astype("int64"), utc=True)
    if t.year.min() < 2000 or t.year.max() > 2100:
        die("cube time axis does not decode to 2000-2100")
    return root, t


def cmd_state(a):
    root, _ = open_cube()
    log = dict(root.attrs).get("cod_dqf_rule_log") or {}
    if not log:
        print("no cod_dqf_rule_log in the cube (v1 ingest)")
        print("rule=v1")
        return
    key = sorted(log)[-1]
    ent = log[key]
    name = RULES.get(frozenset(ent.get("allow", [])), "unknown")
    print(f"latest rule-log entry {key}: {ent.get('rule')!r}, allow {ent.get('allow')}, "
          f"{ent.get('start')} to {ent.get('end')}")
    print(f"rule={name}")


def cmd_snapshot(a):
    root, t = open_cube()
    keep = {}
    for h in SAMPLE_HOURS:
        hit = np.where(t == pd.Timestamp(h, tz="UTC"))[0]
        if not hit.size:
            die(f"hour {h} not in the cube")
        for arr in SAMPLE_ARRAYS:
            if arr in root:
                keep[f"{arr}|{h}"] = np.asarray(root[arr][int(hit[0])])
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, **keep)
    fin = [100 * np.isfinite(v).mean() for k, v in keep.items() if k.startswith("cod|")]
    print(f"snapshot of {len(SAMPLE_HOURS)} GOES-19 hours x {len(keep) // len(SAMPLE_HOURS)} arrays -> {a.out} "
          f"(cod finite {min(fin):.1f} to {max(fin):.1f}%)")


def cmd_verify(a):
    root, t = open_cube()
    snap = np.load(a.snap)
    bad = []
    for k in snap.files:
        arr, h = k.split("|")
        i = int(np.where(t == pd.Timestamp(h, tz="UTC"))[0][0])
        if not np.array_equal(snap[k], np.asarray(root[arr][i]), equal_nan=True):
            bad.append(k)
    if bad:
        print(f"FATAL: {len(bad)} of {len(snap.files)} snapshot arrays differ from the cube: {bad}")
        sys.exit(1)
    print(f"GATE: all {len(snap.files)} snapshot arrays are byte-identical to the cube")


def ci_str(v, lo, hi):
    return f"{v:+7.2f} [{lo:+6.2f}, {hi:+6.2f}]"


def cmd_compare(a):
    rep = Path(a.reports)
    print("loading the three dumps:")
    arms = {"base": P.load_solar(rep / f"{STEM}_goesbase.parquet"),
            "MN": P.load_solar(rep / f"{STEM}_goes_ruleMN.parquet"),
            "B": P.load_solar(rep / f"{STEM}_goes_ruleB.parquet")}
    j = arms["base"].rename({"y_pred": "p_base"})
    for k in ("MN", "B"):
        j = j.join(arms[k].rename({"y_true": f"y_{k}", "y_pred": f"p_{k}"}), on=["station_id", "t_ns"],
                   how="inner")
        dy = np.abs(j["y_true"].to_numpy() - j[f"y_{k}"].to_numpy())
        dy = dy[np.isfinite(dy)]
        if dy.size and dy.max() > 1e-6:
            die(f"y_true differs between the baseline and rule {k} dumps (max {dy.max():.3g})")
    cols = ["y_true", "p_base", "p_MN", "p_B"]
    ok = np.all(np.isfinite(j.select(cols).to_numpy()), axis=1)
    j = j.filter(ok)
    print(f"  station-hours present and finite in all three: {j.height:,}")

    t = j["t_ns"].to_numpy()
    y = j["y_true"].to_numpy()
    e = {k: j[f"p_{k}"].to_numpy() - y for k in ("base", "MN", "B")}
    _, st = np.unique(j["station_id"].to_numpy(), return_inverse=True)
    nst = int(st.max()) + 1
    blocks = (t - t.min()) // (a.block_days * P.NS_DAY)
    rng = np.random.default_rng(a.seed)

    # GOES-16 hours: identical inputs under both rules, so any difference here is not the filter
    g16 = t < P.SEAM_NS
    dd = e["B"][g16] - e["MN"][g16]
    print(f"\nGOES-16 era, rule B minus rule MN predictions (identical inputs): {100 * np.mean(np.abs(dd) < 1e-6):.2f}% "
          f"identical, mean {dd.mean():+.4f}, sd {dd.std():.4f}, max |diff| {np.abs(dd).max():.3f} W m-2")

    rows = []
    for name, msk in P.solar_strata(t):
        n = int(msk.sum())
        if not n:
            continue
        pt = {k: P.bf_point(e[k][msk], st[msk], nst) for k in e}
        ub, bi = np.unique(blocks[msk], return_inverse=True)
        nb = len(ub)
        key = bi * nst + st[msk]
        N = np.bincount(key, minlength=nb * nst).reshape(nb, nst).astype(float)
        sums = {k: (np.bincount(key, weights=e[k][msk], minlength=nb * nst).reshape(nb, nst),
                    np.bincount(key, weights=e[k][msk] ** 2, minlength=nb * nst).reshape(nb, nst)) for k in e}
        W = rng.multinomial(nb, np.full(nb, 1.0 / nb), size=a.n_boot).astype(float)
        bw = {k: P.bf_weighted(W, N, *sums[k])[0] for k in e}
        dMN = 100 * (bw["MN"] - bw["base"]) / bw["base"]
        dB = 100 * (bw["B"] - bw["base"]) / bw["base"]
        diff = dB - dMN
        r = {"stratum": name, "n": n, "n_blocks": nb,
             "bf_base": pt["base"][0], "bf_MN": pt["MN"][0], "bf_B": pt["B"][0],
             "delta_MN": 100 * (pt["MN"][0] - pt["base"][0]) / pt["base"][0],
             "delta_B": 100 * (pt["B"][0] - pt["base"][0]) / pt["base"][0],
             "bias_base": pt["base"][1], "bias_MN": pt["MN"][1], "bias_B": pt["B"][1]}
        r["B_minus_MN"] = r["delta_B"] - r["delta_MN"]
        r["delta_MN_lo"], r["delta_MN_hi"] = np.percentile(dMN, [2.5, 97.5])
        r["delta_B_lo"], r["delta_B_hi"] = np.percentile(dB, [2.5, 97.5])
        r["B_minus_MN_lo"], r["B_minus_MN_hi"] = np.percentile(diff, [2.5, 97.5])
        # stations that improve, per-station bias-free RMSE within the stratum
        ns = np.bincount(st[msk], minlength=nst).astype(float)
        has = ns > 0

        def station_var(ek):
            s1 = np.bincount(st[msk], weights=ek, minlength=nst)
            s2 = np.bincount(st[msk], weights=ek * ek, minlength=nst)
            return s2[has] / ns[has] - (s1[has] / ns[has]) ** 2

        vb = station_var(e["base"][msk])
        for k in ("MN", "B"):
            r[f"stations_improved_{k}"] = int(np.sum(station_var(e[k][msk]) < vb))
        r["stations"] = int(has.sum())
        rows.append(r)
    res = pd.DataFrame(rows)

    # gates: each rule's point deltas reproduce its own Table 5
    bad = []
    for k in ("MN", "B"):
        p = Path(f"results_partb/solar_ab/table5_rule{k}.csv")
        if not p.exists():
            die(f"missing {p}")
        t5 = pd.read_csv(p).set_index("stratum")
        for _, r in res.iterrows():
            nm = T5_NAMES.get(r["stratum"], r["stratum"])
            if nm in t5.index and abs(float(t5.at[nm, "delta_bf_pct"]) - r[f"delta_{k}"]) > 0.006:
                bad.append(f"rule {k} {r['stratum']}: {r[f'delta_{k}']:.3f} here vs {t5.at[nm, 'delta_bf_pct']} in {p.name}")
    if bad:
        die("recomputed deltas do not match the run's Table 5:\n  " + "\n  ".join(bad))
    print("GATE: both rules' deltas reproduce their own Table 5 (table5_ruleMN.csv, table5_ruleB.csv)")

    print(f"\n== change in bias-free RMSE against the baseline arm, % (95% interval; {a.n_boot} replicates, "
          f"3-day blocks, seed {a.seed}) ==")
    print(f"{'stratum':13s}{'n':>8s}  {'rule MN':>24s}  {'rule B':>24s}  {'B minus MN (points)':>26s}"
          f"{'bias MN':>9s}{'bias B':>8s}{'stations MN/B':>15s}")
    for _, r in res.iterrows():
        print(f"{r['stratum']:13s}{int(r['n']):8d}  {ci_str(r['delta_MN'], r['delta_MN_lo'], r['delta_MN_hi']):>24s}  "
              f"{ci_str(r['delta_B'], r['delta_B_lo'], r['delta_B_hi']):>24s}  "
              f"{ci_str(r['B_minus_MN'], r['B_minus_MN_lo'], r['B_minus_MN_hi']):>26s}"
              f"{r['bias_MN']:9.2f}{r['bias_B']:8.2f}"
              f"{str(r['stations_improved_MN']) + '/' + str(r['stations_improved_B']) + ' of ' + str(r['stations']):>15s}")

    g = res.set_index("stratum").loc["GOES-19 era"]
    if g["delta_B_hi"] < 0 and g["delta_B"] <= 0.5 * g["delta_MN"]:
        verdict = "ROBUST"
        say = ("the GOES-19-era benefit holds under the stricter filter and is at least half of rule MN's; "
               "add one sentence with rule B's number")
    elif g["delta_B_hi"] < 0:
        verdict = "PARTIAL"
        say = ("the benefit crosses the handoff under rule B, but at less than half of rule MN's size; "
               "the paper should report both and say the size depends on how much cloud the filter passes")
    else:
        verdict = "NOT ROBUST"
        say = ("rule B's interval reaches zero or the change is positive; the transfer claim is conditional on "
               "the filter, so the abstract and conclusion (iv) need rewording")
    cov = ("the filters differ: B minus MN excludes zero" if g["B_minus_MN_lo"] > 0 or g["B_minus_MN_hi"] < 0
           else "the two filters are not distinguishable at 95%")
    print(f"\nVERDICT (rule fixed before the run): {verdict}. GOES-19 era: rule MN "
          f"{g['delta_MN']:+.2f}% [{g['delta_MN_lo']:+.2f}, {g['delta_MN_hi']:+.2f}], rule B {g['delta_B']:+.2f}% "
          f"[{g['delta_B_lo']:+.2f}, {g['delta_B_hi']:+.2f}]; {cov}.")
    print(f"Meaning: {say}.")
    OUT.mkdir(parents=True, exist_ok=True)
    res.to_csv(OUT / "compare_MN_vs_B.csv", index=False)
    (OUT / "verdict.json").write_text(json.dumps({"verdict": verdict, "goes19_era": {
        k: float(g[k]) for k in ("delta_MN", "delta_MN_lo", "delta_MN_hi", "delta_B", "delta_B_lo", "delta_B_hi",
                                 "B_minus_MN", "B_minus_MN_lo", "B_minus_MN_hi")}}, indent=1))
    print(f"wrote {OUT}/compare_MN_vs_B.csv and verdict.json")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("state")
    s = sub.add_parser("snapshot")
    s.add_argument("--out", required=True)
    s = sub.add_parser("verify")
    s.add_argument("--snap", required=True)
    s = sub.add_parser("compare")
    s.add_argument("--reports", default="outputs/reports")
    s.add_argument("--block-days", type=int, default=3)
    s.add_argument("--n-boot", type=int, default=2000)
    s.add_argument("--seed", type=int, default=20261130)
    a = ap.parse_args()
    print(f"ARGV: {' '.join(sys.argv)}")
    {"state": cmd_state, "snapshot": cmd_snapshot, "verify": cmd_verify, "compare": cmd_compare}[a.cmd](a)


if __name__ == "__main__":
    main()
