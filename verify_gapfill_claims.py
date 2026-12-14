#!/usr/bin/env python3
"""verify_gapfill_claims.py

Read-only evidence gatherer for six manuscript claims in the gap-filling
section (Part B, section e). Prints the relevant source lines for each
claim so the wording can be checked against the code, and finishes with
a summary of automatic findings.

Run from the repo root:

    python verify_gapfill_claims.py

No GPU, no torch, no writes. Pure text inspection of src/.
Exit code 0 always (this is an evidence tool, not a gate).
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent
# Allow running from scripts/ by walking up until src/ is found.
for cand in [REPO, REPO.parent, Path.cwd(), Path.home() / "mesonet_interpolation"]:
    if (cand / "src").is_dir():
        REPO = cand
        break

SRC = REPO / "src"

FILES = {
    "runner": SRC / "imputation" / "runner.py",
    "csdi": SRC / "imputation" / "csdi.py",
    "strategies": SRC / "imputation" / "strategies.py",
    "features": SRC / "features" / "feature_engineering.py",
}

SUMMARY: list[str] = []


def read(name: str) -> list[str] | None:
    p = FILES[name]
    if not p.is_file():
        print(f"  !! {p} NOT FOUND -- adjust FILES mapping at top of script")
        return None
    return p.read_text(errors="replace").splitlines()


def show(lines: list[str], lo: int, hi: int, label: str = "") -> None:
    """Print 1-indexed inclusive line range with numbers."""
    lo = max(1, lo)
    hi = min(len(lines), hi)
    if label:
        print(f"  --- {label} (lines {lo}-{hi}) ---")
    for i in range(lo - 1, hi):
        print(f"  {i + 1:5d} | {lines[i]}")


def find_all(lines: list[str], pattern: str) -> list[int]:
    """Return 1-indexed line numbers matching regex (case-insensitive)."""
    rx = re.compile(pattern, re.IGNORECASE)
    return [i + 1 for i, ln in enumerate(lines) if rx.search(ln)]


def header(n: int, title: str) -> None:
    print()
    print("=" * 72)
    print(f" CLAIM {n}: {title}")
    print("=" * 72)


# ------------------------------------------------------------------ #
# 1. "sampled 32 times" -- n_csdi_samples value
# ------------------------------------------------------------------ #
def claim_1() -> None:
    header(1, '"Each long-gap window is sampled 32 times" (n_csdi_samples)')
    verdict = "UNRESOLVED"
    for name in ("runner", "csdi", "strategies"):
        lines = read(name)
        if lines is None:
            continue
        hits = find_all(lines, r"n_csdi_samples|n_samples")
        for h in hits:
            show(lines, h - 1, h + 1, f"{FILES[name].name}")
        # Try to extract a default value.
        for h in hits:
            m = re.search(r"n_csdi_samples\s*:\s*int\s*=\s*(\d+)", lines[h - 1])
            if m:
                verdict = f"default n_csdi_samples = {m.group(1)} in {FILES[name].name}:{h}"
    # Also look for any config/yaml overrides in the repo.
    for cfg in list(REPO.glob("configs/**/*.y*ml")) + list(REPO.glob("*.y*ml")):
        txt = cfg.read_text(errors="replace")
        for i, ln in enumerate(txt.splitlines(), 1):
            if "csdi_samples" in ln or "n_samples" in ln:
                print(f"  {cfg}:{i}: {ln.strip()}")
                verdict += f" | override candidate in {cfg.name}:{i}"
    print(f"\n  >> {verdict}")
    print("  >> Manuscript says 32. It matches only if the value above is 32")
    print("     AND no config override changed it for the production run.")
    SUMMARY.append(f"1) n_csdi_samples: {verdict}")


# ------------------------------------------------------------------ #
# 2. hard conditioning each reverse step
# ------------------------------------------------------------------ #
def claim_2() -> None:
    header(2, '"hard conditioning on observed values at every reverse-diffusion step"')
    lines = read("csdi")
    if lines is None:
        SUMMARY.append("2) hard conditioning: csdi.py missing")
        return
    # Locate the sampling loop and any per-step overwrite of observed positions.
    loop_hits = find_all(lines, r"for\s+i\s+in\s+range\(n_steps\)")
    cond_hits = find_all(
        lines,
        r"cond_mask\s*\*|\*\s*cond_mask|torch\.where\(.*mask|x\s*=\s*.*obs.*mask|"
        r"x\[.*mask.*\]\s*=|\(1\s*-\s*cond_mask\)|\(1\.0?\s*-\s*.*mask\)",
    )
    for h in loop_hits:
        show(lines, h, h + 30, "sampling loop in csdi.py")
    if not loop_hits:
        print("  no 'for i in range(n_steps)' loop found; searching 'def sample'")
        for h in find_all(lines, r"def .*sample"):
            show(lines, h, h + 40, "sample function")
    inside = [c for c in cond_hits if any(l < c <= l + 35 for l in loop_hits)]
    if inside:
        verdict = f"overwrite/blend of observed positions found INSIDE the step loop (lines {inside})"
    elif cond_hits:
        verdict = (
            f"mask-mixing found at lines {cond_hits} but NOT inside the step loop; "
            "conditioning may be once-only -- read the loop above"
        )
    else:
        verdict = "NO per-step re-imposition found -- claim likely WRONG; read the loop above"
    print(f"\n  >> {verdict}")
    SUMMARY.append(f"2) hard conditioning: {verdict}")


# ------------------------------------------------------------------ #
# 3. CQR within deciles for precip + gust
# ------------------------------------------------------------------ #
def claim_3() -> None:
    header(3, "CQR within predicted-magnitude deciles for precip and wind gust")
    found_any = False
    for p in SRC.rglob("*.py"):
        txt = p.read_text(errors="replace")
        if re.search(r"conformal|cqr", txt, re.IGNORECASE):
            found_any = True
            lines = txt.splitlines()
            for h in find_all(lines, r"conformal|cqr|decile|quantile_bins|qbin"):
                show(lines, h - 1, h + 3, str(p.relative_to(REPO)))
    if not found_any:
        print("  NO file in src/ mentions conformal/CQR at all.")
        verdict = "NOT IMPLEMENTED in src/ -- claim is aspirational; cut or reword to future tense"
    else:
        verdict = (
            "conformal code exists (see above); check that (a) deciles/bins appear "
            "and (b) precip + gust are routed through the binned path"
        )
    print(f"\n  >> {verdict}")
    SUMMARY.append(f"3) CQR-in-deciles: {verdict}")


# ------------------------------------------------------------------ #
# 4. covariate alignment to 5-min window ("interpolated to the window"?)
# ------------------------------------------------------------------ #
def claim_4() -> None:
    header(4, "covariate_lookup: hourly covariates -> 5-min window (interp or repeat?)")
    verdict = "UNRESOLVED"
    for name in ("runner", "features"):
        lines = read(name)
        if lines is None:
            continue
        hits = find_all(lines, r"covariate_lookup|def .*covariate")
        for h in hits:
            show(lines, h, h + 40, f"{FILES[name].name}")
        # Heuristics for the alignment mechanism.
        for h in hits:
            block = "\n".join(lines[h - 1 : h + 40])
            if re.search(r"interp1d|np\.interp|\.interp\(|resample.*interpolate|PchipInterpolator", block):
                verdict = f"temporal INTERPOLATION found near {FILES[name].name}:{h} -- 'interpolated to the window' OK"
            elif re.search(r"ffill|reindex.*nearest|repeat|searchsorted|floor.*hour|method=.pad", block):
                verdict = f"REPEAT/nearest alignment found near {FILES[name].name}:{h} -- say 'held constant within each hour' instead"
    print(f"\n  >> {verdict}")
    print("  >> If UNRESOLVED, read the shown blocks and decide by eye.")
    SUMMARY.append(f"4) covariate alignment: {verdict}")


# ------------------------------------------------------------------ #
# 5. runner handling of window_for(...) is None
# ------------------------------------------------------------------ #
def claim_5() -> None:
    header(5, '"remain flagged as missing" -- runner handling of window_for None')
    lines = read("runner")
    if lines is None:
        SUMMARY.append("5) None handling: runner.py missing")
        return
    hits = find_all(lines, r"window_for")
    for h in hits:
        show(lines, h - 2, h + 15, "runner.py around window_for")
    none_checks = [
        h for h in find_all(lines, r"is None|if not window|window is None")
        if any(w <= h <= w + 15 for w in hits)
    ]
    if none_checks:
        verdict = f"None branch exists (lines {none_checks}) -- read what it does (skip? log? fallback?)"
    else:
        verdict = "NO None check near window_for call -- a None return would CRASH; claim and code both need attention"
    print(f"\n  >> {verdict}")
    SUMMARY.append(f"5) None handling: {verdict}")


# ------------------------------------------------------------------ #
# 6. neighbour-mean centring before the smoother
# ------------------------------------------------------------------ #
def claim_6() -> None:
    header(6, 'neighbour mean "after centring" -- offset adjustment before Kalman?')
    verdict = "no centring found"
    for name in ("runner", "features", "strategies"):
        lines = read(name)
        if lines is None:
            continue
        hits = find_all(lines, r"centr|center|centre|offset|demean|de-mean|anomal|\- *\w*mean")
        rel = [h for h in hits if re.search(r"neigh|mean_series", "\n".join(lines[max(0, h - 6) : h + 6]), re.IGNORECASE)]
        for h in rel:
            show(lines, h - 5, h + 8, f"{FILES[name].name}")
        if rel:
            verdict = f"centring-adjacent code near neighbour mean in {FILES[name].name} lines {rel} -- read to confirm mechanism"
    print(f"\n  >> {verdict}")
    print("  >> If an offset IS removed: write 'adjusted for inter-station offsets'.")
    print("  >> If nothing found: docstring's 'after centring' may itself be stale; fix the docstring.")
    SUMMARY.append(f"6) centring: {verdict}")


def main() -> None:
    print(f"repo root: {REPO}")
    for k, p in FILES.items():
        print(f"  {k:10s} -> {p} {'[ok]' if p.is_file() else '[MISSING]'}")
    claim_1()
    claim_2()
    claim_3()
    claim_4()
    claim_5()
    claim_6()
    print()
    print("=" * 72)
    print(" SUMMARY (read the evidence above before trusting these one-liners)")
    print("=" * 72)
    for s in SUMMARY:
        print("  " + s)
    print()
    print("Manuscript actions keyed to findings:")
    print("  1: if value != 32 -> change '32 times' to the real value")
    print("  2: if no per-step re-imposition -> drop 'at every reverse-diffusion step'")
    print("  3: if not implemented -> cut the decile sentence or move to future work")
    print("  4: interp -> reinstate 'interpolated to the window'; repeat -> 'held constant within each hour'")
    print("  5: match the sentence to the actual None behavior")
    print("  6: centred -> add 'adjusted for inter-station offsets'")


if __name__ == "__main__":
    sys.exit(main())
