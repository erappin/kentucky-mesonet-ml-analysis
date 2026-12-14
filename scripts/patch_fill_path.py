#!/usr/bin/env python3
"""patch_fill_path.py -- wire the runtime gap-filling path to the trained
CSDI model. Anchored, line-based edits with loud failures; makes .bak
copies; idempotent (re-running detects the applied markers and skips).

Edits:
  1. src/features/feature_engineering.py
     window_for() also returns the window's sorted variable list
     ("variables"), so the runner can align normalization stats by NAME
     (a window missing a variable entirely would otherwise silently
     misalign channels).
  2. src/imputation/runner.py
     a. covariate_lookup called with (station_id, times) -- per-station
        covariates instead of the old 1-arg signature.
     b. Type-C windows are NORMALIZED (per-variable, same stats as
        training) before the diffusion call and the returned mean/std
        are DENORMALIZED before scatter-back. The stats arrive via a
        ``norm_stats`` attribute set on the runner by the fill driver:
        (means, stds, variable_name_order).

Run from the repo root:  python scripts/patch_fill_path.py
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

FE = REPO / "src" / "features" / "feature_engineering.py"
RUNNER = REPO / "src" / "imputation" / "runner.py"

MARK_FE = '"variables": variables,'
MARK_COV = 'covariate_lookup(row["station_id"]'
MARK_NORM = "norm_stats"


def fail(msg: str) -> None:
    print(f"PATCH FAILED: {msg}")
    sys.exit(1)


def patch_feature_engineering() -> None:
    s = FE.read_text()
    if MARK_FE in s:
        print("feature_engineering.py: already patched, skipping")
        return
    anchor = '"neigh_mask": neigh_mask, "row_index": row_index,'
    if anchor not in s:
        fail(f"anchor not found in {FE}: {anchor!r}")
    s = s.replace(anchor,
                  anchor + '\n            "variables": variables,', 1)
    shutil.copy(FE, FE.with_suffix(".py.bak"))
    FE.write_text(s)
    print("feature_engineering.py: window_for now returns 'variables'")


def patch_runner() -> None:
    lines = RUNNER.read_text().splitlines(keepends=True)
    text = "".join(lines)
    if MARK_COV in text and MARK_NORM in text:
        print("runner.py: already patched, skipping")
        return

    # ---- (a) covariate_lookup 2-arg call -------------------------------
    old_cov = 'side=covariate_lookup(window["times"])[None],'
    hits = [i for i, ln in enumerate(lines) if old_cov in ln]
    if len(hits) != 1:
        fail(f"expected exactly 1 covariate_lookup line, found {len(hits)}")
    i = hits[0]
    lines[i] = lines[i].replace(
        old_cov,
        'side=covariate_lookup(row["station_id"], window["times"])[None],')

    # ---- (b) normalization wrap around _fill_type_c_batch --------------
    call_hits = [j for j, ln in enumerate(lines)
                 if "mean, std = self._fill_type_c_batch(" in ln]
    if len(call_hits) != 1:
        fail(f"expected exactly 1 _fill_type_c_batch call, found "
             f"{len(call_hits)}")
    j = call_hits[0]
    indent = lines[j][: len(lines[j]) - len(lines[j].lstrip())]
    norm_block = "".join(f"{indent}{ln}\n" for ln in [
        "# Normalize the window with the TRAINING stats (set by the fill",
        "# driver as self.norm_stats); the model expects standardized",
        "# inputs. Aligned by variable NAME to survive missing channels.",
        'norm = getattr(self, "norm_stats", None)',
        "if norm is not None:",
        "    mu_all, sd_all, name_order = norm",
        '    wvars = window.get("variables")',
        "    if wvars is None:",
        "        raise RuntimeError(",
        '            "window lacks \'variables\' -- feature_engineering "',
        '            "patch not applied")',
        "    vidx = [name_order.index(v) for v in wvars]",
        "    mu = mu_all[vidx][:, None]",
        "    sd = sd_all[vidx][:, None]",
        "    window = dict(window)",
        '    window["values"] = ((window["values"] - mu) / sd',
        '                        * window["mask"])',
        '    window["neigh_vals"] = ((window["neigh_vals"] - mu[..., None])',
        "                            / sd[..., None]",
        '                            * window["neigh_mask"])',
    ])
    lines.insert(j, norm_block)

    # ---- (c) denormalize before scatter-back ---------------------------
    scat_hits = [k for k, ln in enumerate(lines)
                 if "# Scatter back into the global arrays." in ln]
    if len(scat_hits) != 1:
        fail(f"expected exactly 1 scatter-back comment, found "
             f"{len(scat_hits)}")
    k = scat_hits[0]
    indent2 = lines[k][: len(lines[k]) - len(lines[k].lstrip())]
    denorm_block = "".join(f"{indent2}{ln}\n" for ln in [
        "if norm is not None:",
        "    # Back to physical units: mean (1,V,T), sd/mu (V,1).",
        "    mean = mean * sd[None] + mu[None]",
        "    std = std * sd[None]",
    ])
    lines.insert(k, denorm_block)

    shutil.copy(RUNNER, RUNNER.with_suffix(".py.bak"))
    RUNNER.write_text("".join(lines))
    print("runner.py: 2-arg covariate_lookup + normalize/denormalize wrap")


def main() -> None:
    print(f"repo root: {REPO}")
    for p in (FE, RUNNER):
        if not p.is_file():
            fail(f"missing {p}")
    patch_feature_engineering()
    patch_runner()
    # Syntax sanity.
    import py_compile
    for p in (FE, RUNNER):
        py_compile.compile(str(p), doraise=True)
    print("both files compile. Patch complete.")
    print("NOTE: CovariateStack.colocate_to_stations (the domain-mean stub)")
    print("is intentionally untouched -- the fill driver passes")
    print("StationCovariateSampler.sample_station directly. Consider")
    print("deleting the stub later so nothing else can call it.")


if __name__ == "__main__":
    main()
