#!/usr/bin/env python3
"""
patch_goes_scaling.py - Part B: make the evaluator scale GOES (and HRRR) inputs exactly as in training.

Why. TileDataset (src/data/tile_dataset.py) standardizes each GOES field with a mean and standard deviation
that it computes every time it is built, from 48 evenly spaced hours of covariate_goes.zarr as the cube is
at that moment. train_unet_ddp.py never saved those two numbers, so after the GOES-19 cube fixes the
evaluator scaled every satellite input, GOES-16 hours included, differently from training.

What it changes (each original is kept as <file>.bak_scaling; run with --revert to put them back):
  src/data/input_scaling.py            new: freeze_from_checkpoint(ds, ck, ckpt_path)
  scripts/evaluate_leave_station_out.py three lines after the TileDataset(...) block: apply the training
                                        scaling from the checkpoint, or from the sidecar
                                        checkpoints/<name>.input_scaling.json (scripts/goes_scaling.py rebuild)
  scripts/train_unet_ddp.py            future checkpoints carry "goes_norm" and "hrrr_norm"
src/data/tile_dataset.py is not touched.

Run from the repo root (idempotent):
    python scripts/patch_goes_scaling.py            apply
    python scripts/patch_goes_scaling.py --check    report state, change nothing
                                         (--expect original|patched: exit 1 unless the state is that)
    python scripts/patch_goes_scaling.py --revert   restore the three originals from their backups
"""
from __future__ import annotations

import argparse
import hashlib
import py_compile
import shutil
import sys
from pathlib import Path

EVAL = Path("scripts/evaluate_leave_station_out.py")
TRAIN = Path("scripts/train_unet_ddp.py")
MODULE = Path("src/data/input_scaling.py")
BAK = ".bak_scaling"
MARK = "freeze_from_checkpoint"

EVAL_MD5 = "823d3994384ea345b276e65d64fee5fb"     # server copy, 2 Dec 2026 (determinism log)
TRAIN_MD5 = "a48c4e1d45b871ba85431078d8f2a797"    # server copy uploaded 2 Dec 2026

EVAL_ANCHOR = (
    '    ds = TileDataset(cfg, grid, CACHE, STATIC, times=times,\n'
    '                     norm_stats=ck["norm"], split="val", hrrr_zarr=HRRR,\n'
    '                     goes_zarr=GOES)\n')
EVAL_ADD = (
    '    # Part B: GOES/HRRR inputs scaled exactly as in training, not from the cubes as they are today\n'
    '    # (src/data/input_scaling.py; scripts/goes_scaling.py rebuild writes the sidecar for older checkpoints)\n'
    '    from src.data.input_scaling import freeze_from_checkpoint\n'
    '    freeze_from_checkpoint(ds, ck, args.checkpoint)\n')

TRAIN_ANCHOR = '                ckpt = {"model": sd, "norm": train_ds.norm,\n'
TRAIN_NEW = (
    '                ckpt = {"model": sd, "norm": train_ds.norm,\n'
    '                        # covariate input scaling as trained (src/data/input_scaling.py)\n'
    '                        "goes_norm": getattr(train_ds, "_goes_norm", None),\n'
    '                        "hrrr_norm": getattr(train_ds, "_hrrr_norm", None),\n')

MODULE_TEXT = '''"""
input_scaling.py - give a TileDataset the covariate input scaling its model was trained with.

TileDataset standardizes each GOES field (swdn_proxy, log1p cod) and each HRRR field with a mean and
standard deviation computed when the dataset is built, from 48 evenly spaced hours of the covariate cube
as the cube is at that moment. Checkpoints written before 2 Dec 2026 do not store them, so an evaluation
run after a cube changed scaled the inputs differently from training.

freeze_from_checkpoint(ds, ck, ckpt_path) sets ds._goes_norm / ds._hrrr_norm from, in order:
  1. ck["goes_norm"] / ck["hrrr_norm"] (checkpoints from train_unet_ddp.py after 2 Dec 2026);
  2. the sidecar <checkpoint stem>.input_scaling.json (scripts/goes_scaling.py rebuild), used only when
     the md5 it records matches the checkpoint file;
  3. nothing: the values computed from today's cube stay, and the log says so.
Call it right after building the dataset, before any sample is drawn.
"""
from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path

log = logging.getLogger(__name__)
KINDS = (("goes", "_goes_norm"), ("hrrr", "_hrrr_norm"))


def _resolve(ckpt_path) -> Path:
    """The checkpoint as given, or relative to the repo root when the evaluator runs from elsewhere."""
    p = Path(ckpt_path)
    if not p.exists() and not p.is_absolute():
        q = Path(__file__).resolve().parents[2] / p
        if q.exists():
            return q
    return p


def sidecar_path(ckpt_path) -> Path:
    p = _resolve(ckpt_path)
    return p.with_name(p.stem + ".input_scaling.json")


def file_md5(path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def read_sidecar(ckpt_path):
    sp = sidecar_path(ckpt_path)
    if not sp.exists():
        return {}, None
    meta = json.loads(sp.read_text())
    got = file_md5(_resolve(ckpt_path))
    if meta.get("checkpoint_md5") != got:
        raise RuntimeError(f"{sp} was written for a checkpoint with md5 {meta.get('checkpoint_md5')}, "
                           f"but {ckpt_path} has md5 {got}; refusing to apply it")
    return meta, sp


def freeze_from_checkpoint(ds, ck, ckpt_path) -> dict:
    """Apply the training-time input scaling to ds; return {kind: source} for what was applied."""
    applied = {}
    meta, sp = None, None
    for kind, attr in KINDS:
        if not hasattr(ds, attr):
            continue                                   # this arm does not read that cube
        if kind == "goes" and getattr(ds.cfg, "mask_goes", False):
            log.info("GOES input scaling: not used (this arm zeroes its GOES channels)")
            continue
        saved, src = ck.get(f"{kind}_norm"), "checkpoint"
        if saved is None:
            if meta is None:
                meta, sp = read_sidecar(ckpt_path)
            saved, src = meta.get(f"{kind}_norm"), (f"sidecar {sp.name}" if sp else None)
        now = getattr(ds, attr)
        if saved is None:
            if kind == "goes":
                log.warning("GOES input scaling: computed from the GOES cube as it is today; the checkpoint "
                            "carries no training-time values, so results depend on the cube's current contents")
            else:
                log.info("HRRR input scaling: computed from the HRRR cube as it is today "
                         "(the checkpoint carries no training-time values)")
            continue
        saved = {str(f): (float(v[0]), float(v[1])) for f, v in saved.items()}
        if set(saved) != set(now):
            raise RuntimeError(f"{kind} scaling fields differ: saved {sorted(saved)}, dataset {sorted(now)}")
        for f in sorted(now):
            log.info("%s input scaling fixed at training time (%s): %s mean %.6g sd %.6g "
                     "(today's cube would give mean %.6g sd %.6g)",
                     kind.upper(), src, f, saved[f][0], saved[f][1], now[f][0], now[f][1])
        setattr(ds, attr, saved)
        applied[kind] = src
    return applied
'''


def md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def state() -> dict:
    s = {}
    s["module"] = ("installed" if MODULE.exists() and MODULE.read_text() == MODULE_TEXT
                   else "differs" if MODULE.exists() else "absent")
    ev = EVAL.read_text() if EVAL.exists() else ""
    s["evaluator"] = "patched" if MARK in ev else ("original" if EVAL.exists() and md5(EVAL) == EVAL_MD5
                                                  else "unknown")
    tr = TRAIN.read_text() if TRAIN.exists() else ""
    s["train"] = "patched" if '"goes_norm": getattr(train_ds' in tr else (
        "original" if TRAIN.exists() and md5(TRAIN) == TRAIN_MD5 else "unknown")
    return s


def backup(p: Path):
    b = p.with_name(p.name + BAK)
    if not b.exists():
        shutil.copy2(p, b)
        print(f"  backup  {b}")


def sub_once(src: str, old: str, new: str, tag: str) -> str:
    n = src.count(old)
    if n != 1:
        sys.exit(f"FATAL [{tag}]: anchor found {n} times (expected 1); the file differs from the server "
                 f"copy this patch was written for. Nothing more was changed.")
    return src.replace(old, new)


def apply():
    s = state()
    print(f"before: {s}")
    if s["module"] == "differs":
        sys.exit(f"FATAL: {MODULE} exists with other content; move it aside and rerun")
    if s["evaluator"] == "unknown":
        sys.exit(f"FATAL: {EVAL} md5 {md5(EVAL)} is neither the expected original {EVAL_MD5} nor patched")
    if s["train"] == "unknown":
        sys.exit(f"FATAL: {TRAIN} md5 {md5(TRAIN)} is neither the expected original {TRAIN_MD5} nor patched")
    if s["evaluator"] == "original":
        src = EVAL.read_text()
        if "args.checkpoint" not in src:
            sys.exit(f"FATAL: {EVAL} has no 'args.checkpoint'; cannot pass the checkpoint path")
        new = sub_once(src, EVAL_ANCHOR, EVAL_ANCHOR + EVAL_ADD, "evaluator")
    if s["train"] == "original":
        tsrc = TRAIN.read_text()
        tnew = sub_once(tsrc, TRAIN_ANCHOR, TRAIN_NEW, "train")
    # all anchors found: now write
    if s["module"] == "absent":
        MODULE.write_text(MODULE_TEXT)
        print(f"  wrote   {MODULE}")
    if s["evaluator"] == "original":
        backup(EVAL)
        EVAL.write_text(new)
        print(f"  patched {EVAL}")
    if s["train"] == "original":
        backup(TRAIN)
        TRAIN.write_text(tnew)
        print(f"  patched {TRAIN}")
    for p in (MODULE, EVAL, TRAIN):
        py_compile.compile(str(p), doraise=True)
    s = state()
    print(f"after:  {s}")
    print("md5 after: " + "  ".join(f"{p.name} {md5(p)[:8]}" for p in (MODULE, EVAL, TRAIN)))
    if s != {"module": "installed", "evaluator": "patched", "train": "patched"}:
        sys.exit("FATAL: patch state is not complete")
    print("--- evaluator lines around the change:")
    lines = EVAL.read_text().splitlines()
    i = next(k for k, l in enumerate(lines) if MARK in l and "import" in l)
    for k in range(max(0, i - 5), min(len(lines), i + 3)):
        print(f"  {k + 1:5d}  {lines[k]}")


def revert():
    for p in (EVAL, TRAIN):
        b = p.with_name(p.name + BAK)
        if b.exists():
            shutil.copy2(b, p)
            print(f"  restored {p} from {b} (md5 {md5(p)[:8]})")
        else:
            print(f"  no backup for {p}; left as is")
    if MODULE.exists() and MODULE.read_text() == MODULE_TEXT:
        MODULE.unlink()
        print(f"  removed {MODULE}")
    print(f"state: {state()}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--check", action="store_true")
    g.add_argument("--revert", action="store_true")
    ap.add_argument("--expect", choices=["original", "patched"])
    a = ap.parse_args()
    if not Path("scripts").is_dir() or not Path("src/data").is_dir():
        sys.exit("FATAL: run from the repo root (scripts/ and src/data/ not found)")
    if a.check:
        s = state()
        print(f"state: {s}")
        want = {"original": {"module": "absent", "evaluator": "original", "train": "original"},
                "patched": {"module": "installed", "evaluator": "patched", "train": "patched"}}
        if a.expect and s != want[a.expect]:
            sys.exit(f"STOP: expected the {a.expect} state {want[a.expect]}")
    elif a.revert:
        revert()
    else:
        apply()


if __name__ == "__main__":
    main()
