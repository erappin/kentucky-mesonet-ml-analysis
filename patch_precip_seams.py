#!/usr/bin/env python
"""
patch_precip_seams.py
=====================

Port the tile-seam fix from scripts/produce_field_grid.py into
scripts/produce_precip_grid.py.

produce_precip_grid.py (Jul 1) predates the seam fix that went into
produce_field_grid.py (Jul 8): it tiles the domain with NON-overlapping tiles
and hard-assigns each tile's output into the field, which leaves visible
discontinuities at tile boundaries. Every other variable was regenerated with
the Hann-window feather blend, so regenerating precip unpatched would put a
seamed field next to six seamless ones.

This applies the SAME transformation that was validated for the field producer:
  * add _tile_taper()  -- 2-D separable Hann taper with a positive floor
  * tiles overlap by `overlap` cells (step = tile - overlap)
  * accumulate value*weight and weight, divide at the end
  * add --overlap to argparse and pass it through to unet_field_for_hour

Precip-specific care: the precip producer denormalizes the whole batch at once
(ds._denormalize(med), log1pz -> expm1, no lon/lat/when dependence), unlike the
field producer which denormalizes per tile. So the feather accumulation here
wraps the already-denormalized med_phys rather than adding a denorm call.

Run from the project root:
    python patch_precip_seams.py                 # apply
    python patch_precip_seams.py --dry-run       # show what would change
    python patch_precip_seams.py --revert        # restore the .preseam backup

A backup is written to scripts/produce_precip_grid.py.preseam before any edit.
"""

from __future__ import annotations
import argparse, re, shutil, sys
from pathlib import Path

TARGET = Path("scripts/produce_precip_grid.py")
BACKUP = Path("scripts/produce_precip_grid.py.preseam")

# ---------------------------------------------------------------- the taper
# copied verbatim from produce_field_grid.py (lines 162-179)
TAPER_SRC = '''def _tile_taper(h, w, edge, floor=1e-3):
    """2-D separable Hann taper: ~1 in the interior, smoothly ->`floor` (not 0)
    over `edge` cells at each border. The positive floor is important: where only
    ONE tile covers a cell (the domain boundary), acc/wsum = phys*w/w = phys
    reproduces that tile exactly instead of dividing near-zero by near-zero. In
    interior overlaps, neighboring tiles contribute full interior weight, so the
    seam is smoothed by the weighted average. Verified to reduce tile-boundary
    curvature ~6x while reproducing solo-tile regions to machine precision."""
    def ramp(n):
        w1 = np.ones(n, np.float64)
        e = min(edge, n // 2)
        if e > 0:
            t = 0.5 * (1 - np.cos(np.linspace(0, np.pi, 2 * e)[:e]))  # 0->1 over e
            w1[:e] = t; w1[-e:] = t[::-1]
        return np.maximum(w1, floor)          # never exactly zero
    wy = ramp(h); wx = ramp(w)
    return np.outer(wy, wx)


'''

# ---------------------------------------------------------------- edits
OLD_SIG = "def unet_field_for_hour(ds, t, model, grid, device, tile, quant):"
NEW_SIG = "def unet_field_for_hour(ds, t, model, grid, device, tile, quant, overlap=64):"

OLD_SETUP = """    xs = ds.grid.x_coords; ys = ds.grid.y_coords
    field = np.full((ny, nx), np.nan, np.float32)
    N = ds.cfg.max_station_tokens
    half_w = 0.5 * tile * ds.grid.dx

    tiles, coords = [], []
    for r0 in range(0, ny, tile):
        for c0 in range(0, nx, tile):"""

NEW_SETUP = """    xs = ds.grid.x_coords; ys = ds.grid.y_coords
    N = ds.cfg.max_station_tokens
    half_w = 0.5 * tile * ds.grid.dx
    step = max(1, tile - overlap)               # overlapping stride
    edge = max(1, overlap // 2)                 # taper width per border

    # accumulators for the Hann feather blend (value*weight, and weight)
    acc = np.zeros((ny, nx), np.float64)
    wsum = np.zeros((ny, nx), np.float64)

    # overlapping tile origins; make sure the last row/col reaches the edge
    r_starts = list(range(0, max(1, ny - tile + 1), step))
    if not r_starts or r_starts[-1] != ny - tile:
        r_starts.append(max(0, ny - tile))
    c_starts = list(range(0, max(1, nx - tile + 1), step))
    if not c_starts or c_starts[-1] != nx - tile:
        c_starts.append(max(0, nx - tile))
    r_starts = sorted(set(r_starts)); c_starts = sorted(set(c_starts))

    tiles, coords = [], []
    for r0 in r_starts:
        for c0 in c_starts:"""

OLD_ASM = """    for b, (r0, r1, c0, c1, Hh, Ww) in enumerate(coords):
        field[r0:r1, c0:c1] = med_phys[b, :Hh, :Ww]
    return field"""

NEW_ASM = """    # feather-accumulate each tile's PHYSICAL field into the blend buffers.
    # (med_phys is already denormalized for the whole batch above; precip's
    # log1pz inverse has no lon/lat/when dependence, so no per-tile denorm.)
    for b, (r0, r1, c0, c1, Hh, Ww) in enumerate(coords):
        phys = med_phys[b, :Hh, :Ww]
        wgt = _tile_taper(Hh, Ww, edge)
        acc[r0:r1, c0:c1] += phys * wgt
        wsum[r0:r1, c0:c1] += wgt

    field = np.where(wsum > 0, acc / np.maximum(wsum, 1e-12), np.nan).astype(np.float32)
    return field"""

ARG_ANCHOR = '    ap.add_argument("--tile", type=int'
ARG_NEW = '''    ap.add_argument("--overlap", type=int, default=64,
                    help="tile overlap in cells for feather-blended stitching "
                         "(0 = original hard stitching; launchers use 96)")
'''


def apply(src: str) -> tuple[str, list[str]]:
    notes = []

    # 1. insert the taper just before unet_field_for_hour
    if "_tile_taper" in src:
        notes.append("_tile_taper already present; not inserted again")
    else:
        if src.count(OLD_SIG) != 1 and src.count(NEW_SIG) != 1:
            raise SystemExit("could not find unet_field_for_hour definition")
        anchor = OLD_SIG if OLD_SIG in src else NEW_SIG
        src = src.replace(anchor, TAPER_SRC + anchor, 1)
        notes.append("inserted _tile_taper()")

    # 2. signature
    if OLD_SIG in src:
        src = src.replace(OLD_SIG, NEW_SIG, 1)
        notes.append("added overlap=64 to unet_field_for_hour signature")
    elif NEW_SIG in src:
        notes.append("signature already has overlap")
    else:
        raise SystemExit("unet_field_for_hour signature not found")

    # 3. tiling setup -> overlapping origins + accumulators
    if OLD_SETUP in src:
        src = src.replace(OLD_SETUP, NEW_SETUP, 1)
        notes.append("replaced hard tiling with overlapping origins + blend accumulators")
    elif "wsum = np.zeros" in src:
        notes.append("tiling setup already patched")
    else:
        raise SystemExit("could not find the tiling setup block to replace "
                         "(file may have drifted from the expected form)")

    # 4. assembly -> feather accumulate
    if OLD_ASM in src:
        src = src.replace(OLD_ASM, NEW_ASM, 1)
        notes.append("replaced hard assignment with feather accumulation")
    elif "_tile_taper(Hh, Ww, edge)" in src:
        notes.append("assembly already patched")
    else:
        raise SystemExit("could not find the tile assembly block to replace")

    # 5. argparse flag
    if '"--overlap"' in src:
        notes.append("--overlap flag already present")
    else:
        i = src.find(ARG_ANCHOR)
        if i < 0:
            raise SystemExit('could not find the --tile argparse line to anchor --overlap')
        src = src[:i] + ARG_NEW + src[i:]
        notes.append("added --overlap argparse flag")

    # 6. call site: pass args.overlap through
    call_re = re.compile(r"unet_field_for_hour\(\s*ds\s*,\s*t\s*,\s*([A-Za-z_][\w\.]*)\s*,\s*"
                         r"([A-Za-z_][\w\.]*)\s*,\s*([A-Za-z_][\w\.]*)\s*,\s*"
                         r"([A-Za-z_][\w\.]*)\s*,\s*([A-Za-z_][\w\.]*)\s*\)")
    hits = call_re.findall(src)
    if hits:
        src = call_re.sub(lambda m: (f"unet_field_for_hour(ds, t, {m.group(1)}, {m.group(2)}, "
                                     f"{m.group(3)}, {m.group(4)}, {m.group(5)}, "
                                     f"overlap=args.overlap)"), src)
        notes.append(f"patched {len(hits)} call site(s) to pass overlap=args.overlap")
    elif "overlap=args.overlap" in src:
        notes.append("call site already passes overlap")
    else:
        notes.append("WARNING: no call site matched; check that unet_field_for_hour(...) "
                     "is called with overlap=args.overlap")

    return src, notes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--revert", action="store_true")
    ap.add_argument("--file", default=str(TARGET))
    a = ap.parse_args()
    target = Path(a.file)
    backup = Path(str(target) + ".preseam")

    if a.revert:
        if not backup.exists():
            raise SystemExit(f"no backup at {backup}")
        shutil.copy(backup, target)
        print(f"reverted {target} from {backup}")
        return

    if not target.exists():
        raise SystemExit(f"not found: {target} (run from the project root)")

    src = target.read_text()
    new, notes = apply(src)

    print("changes:")
    for n in notes:
        print("  -", n)

    if a.dry_run:
        print("\n(dry run; nothing written)")
        return

    if not backup.exists():
        shutil.copy(target, backup)
        print(f"\nbackup -> {backup}")
    target.write_text(new)
    print(f"patched {target}")

    # syntax check
    import ast
    try:
        ast.parse(new)
        print("syntax check: OK")
    except SyntaxError as e:
        print(f"SYNTAX ERROR after patch: {e}")
        shutil.copy(backup, target)
        print("reverted from backup; nothing changed")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
