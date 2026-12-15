"""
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
