#!/usr/bin/env python
"""
Top-level CLI for the Kentucky Mesonet interpolation pipeline.

Usage
-----
    # Build the unified observation cache (Polars -> Parquet).
    python scripts/run_pipeline.py build-cache --years 2021 2022 2023 2024 2025

    # Train each level-0 model in sequence.
    python scripts/run_pipeline.py train --model gbm
    python scripts/run_pipeline.py train --model unet
    python scripts/run_pipeline.py train --model diffusion

    # Fit the ridge stacker on validation-year residuals.
    python scripts/run_pipeline.py fit-stacker

    # Produce gridded analyses for a date range.
    python scripts/run_pipeline.py infer --start 2025-01-01 --end 2025-01-31

    # Evaluate gridded output against held-out stations + MRMS/HRRR.
    python scripts/run_pipeline.py evaluate --year 2024

All commands share ``--config`` (default ``config/config.yaml``). Use
``--override key=value`` to patch any leaf without editing the YAML.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import List, Optional

import typer
from omegaconf import OmegaConf

# Ensure ``src`` is importable when the script is run directly. We accept
# the script being located either at ``<repo>/scripts/run_pipeline.py`` or
# at ``<repo>/run_pipeline.py`` — walk up from this file looking for the
# directory that actually contains ``src/``.
_HERE = Path(__file__).resolve().parent
if (_HERE / "src").is_dir():
    REPO_ROOT = _HERE
elif (_HERE.parent / "src").is_dir():
    REPO_ROOT = _HERE.parent
else:
    raise RuntimeError(
        f"Cannot locate repository root starting from {_HERE}. "
        f"Expected to find a 'src/' directory at {_HERE} or {_HERE.parent}."
    )
sys.path.insert(0, str(REPO_ROOT))

from src.inference.interpolate import InferenceRunner  # noqa: E402
from src.utils.metal_utils import configure_metal_environment  # noqa: E402

app = typer.Typer(add_completion=False, no_args_is_help=True)
log = logging.getLogger("pipeline")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
)


# --------------------------------------------------------------------------- #
#  Config loading helper                                                      #
# --------------------------------------------------------------------------- #
def _load_config(path: Path, overrides: List[str]):
    """Load config.yaml, merge config/paths.yaml on top if present, apply overrides."""
    cfg = OmegaConf.load(path)
    # Auto-merge a sibling paths.yaml so per-machine path overrides take
    # effect without forcing users to pass --override for each one.
    paths_yaml = path.parent / "paths.yaml"
    if paths_yaml.exists() and paths_yaml != path:
        try:
            paths_cfg = OmegaConf.load(paths_yaml)
            cfg = OmegaConf.merge(cfg, paths_cfg)
            log.info("Merged path overrides from %s", paths_yaml)
        except Exception as e:
            log.warning("Could not merge %s: %s (continuing with config.yaml only)",
                        paths_yaml, e)
    if overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(overrides))
    OmegaConf.resolve(cfg)
    return cfg


def _parse_year_spec(spec: str) -> List[int]:
    """Accept '2021,2022,2023', '2021-2025', '2021 2022 2023', or '2021'.

    Returns a sorted list of unique integer years.
    """
    spec = spec.strip()
    if not spec:
        raise typer.BadParameter("Empty --years specification.")
    # Range form: "2021-2025"
    if "-" in spec and "," not in spec and " " not in spec:
        try:
            lo, hi = (int(x) for x in spec.split("-", 1))
        except ValueError:
            raise typer.BadParameter(
                f"Cannot parse year range '{spec}'. Expected e.g. '2021-2025'."
            )
        if lo > hi:
            raise typer.BadParameter(f"Empty range: {lo} > {hi}.")
        return list(range(lo, hi + 1))
    # Otherwise: split on any combination of commas and whitespace.
    tokens = [t for t in spec.replace(",", " ").split() if t]
    try:
        years = sorted({int(t) for t in tokens})
    except ValueError as e:
        raise typer.BadParameter(
            f"Cannot parse years from '{spec}': {e}. "
            f"Use a comma-separated list, a range, or repeated --years flags."
        )
    return years


# --------------------------------------------------------------------------- #
#  Commands                                                                   #
# --------------------------------------------------------------------------- #
@app.command("build-cache")
def build_cache(
    years: str = typer.Option(
        ...,
        "--years",
        help="Years to ingest. Comma-separated (e.g. '2021,2022,2023') or a "
             "range (e.g. '2021-2025'). May also be repeated: "
             "--years 2021 --years 2022.",
    ),
    config: Path = typer.Option(REPO_ROOT / "config" / "config.yaml"),
    override: Optional[List[str]] = typer.Option(None, "--override"),
):
    """Read raw Mesonet CSVs, apply QC, resample, write a Parquet cache."""
    from src.data.mesonet_loader import MesonetLoader

    year_list = _parse_year_spec(years)
    log.info("Ingesting years: %s", year_list)

    cfg = _load_config(config, override or [])
    loader = MesonetLoader(data_dir=Path(cfg.paths.mesonet_csv_dir), qc_cfg=cfg.qc,
                           metadata_csv=Path(cfg.paths.station_metadata_csv))
    out = loader.build_cache(
        years=year_list,
        out_path=Path(cfg.paths.station_cache),
        dt_minutes=cfg.grid.dt_minutes,
    )
    log.info("Wrote station cache to %s", out)


@app.command("train")
def train(
    model: str = typer.Option(..., "--model", help="gbm | unet | diffusion | csdi"),
    config: Path = typer.Option(REPO_ROOT / "config" / "config.yaml"),
    override: Optional[List[str]] = typer.Option(None, "--override"),
):
    """Train a single level-0 model."""
    cfg = _load_config(config, override or [])
    configure_metal_environment(
        high_watermark_ratio=cfg.hardware.mps_high_watermark,
        omp_threads=cfg.hardware.omp_threads,
    )

    if model == "gbm":
        from src.models.gradient_boosting import GradientBoostingModels
        m = GradientBoostingModels.from_config(cfg)
        m.fit_all_variables(cache_path=Path(cfg.paths.station_cache))
        m.save(Path(cfg.paths.checkpoints) / "gbm")
    elif model == "unet":
        from src.training.trainer import UNetTrainer
        trainer = UNetTrainer.from_config(cfg)
        trainer.fit()
    elif model == "diffusion":
        from src.training.trainer import DiffusionTrainer
        trainer = DiffusionTrainer.from_config(cfg)
        trainer.fit()
    elif model == "csdi":
        from src.imputation.training import CSDITrainer, CSDITrainerConfig
        from src.imputation.csdi import CSDIConfig
        # Loader setup intentionally elided here — handled inside the trainer
        # module's `from_config` once the cache schema is finalized.
        raise NotImplementedError(
            "Wire the CSDI dataset via CSDIWindowDataset before calling fit(); "
            "see src/imputation/training.py for the expected tensors."
        )
    else:
        raise typer.BadParameter(f"Unknown model '{model}'")


@app.command("fill-gaps")
def fill_gaps(
    config: Path = typer.Option(REPO_ROOT / "config" / "config.yaml"),
    override: Optional[List[str]] = typer.Option(None, "--override"),
):
    """Run the gap-filling pipeline on the QC'd station cache.

    Reads the Parquet cache from ``paths.station_cache``, classifies every
    missing record into Type A/B/C/D, applies the appropriate strategy,
    projects onto the physical feasible set, calibrates uncertainty via
    conformal adjustment, and writes a gap-filled cache that the rest of
    the pipeline consumes in place of the original.
    """
    from src.imputation.runner import ImputationRunner

    cfg = _load_config(config, override or [])
    runner = ImputationRunner.from_config(cfg)

    # Covariate and neighbour functors are constructed lazily from the
    # main config so the imputation runner stays decoupled from the
    # satellite stack at module import time.
    from src.data.satellite_loader import CovariateStack
    from src.features.feature_engineering import build_neighbor_index

    cov_stack = CovariateStack.from_config(cfg)
    neigh_idx = build_neighbor_index(cfg)

    out = runner.run(
        in_cache=Path(cfg.paths.station_cache),
        out_cache=Path(cfg.paths.station_cache).with_name("stations_filled.parquet"),
        covariate_lookup=cov_stack.colocate_to_stations,
        neighbor_index=neigh_idx,
    )
    log.info("Gap-filled cache written to %s", out)


@app.command("calibrate-imputer")
def calibrate_imputer(
    config: Path = typer.Option(REPO_ROOT / "config" / "config.yaml"),
    override: Optional[List[str]] = typer.Option(None, "--override"),
):
    """Fit the conformal calibrator on the validation year (2024).

    Run this *after* training CSDI and *before* using the imputer in
    production. Produces ``checkpoints/conformal.json``.
    """
    from src.imputation.training import calibrate
    from src.imputation.csdi import CSDIConfig, CSDINet

    cfg = _load_config(config, override or [])
    configure_metal_environment(
        high_watermark_ratio=cfg.hardware.mps_high_watermark,
        omp_threads=cfg.hardware.omp_threads,
    )

    import torch
    from src.utils.metal_utils import get_device

    dev = get_device(cfg.hardware.preferred_device).device
    csdi_cfg = CSDIConfig(**cfg.imputation.csdi)
    net = CSDINet(csdi_cfg).to(dev)
    net.load_state_dict(
        torch.load(Path(cfg.paths.checkpoints) / "csdi.pt", map_location=dev)
    )
    # The validation loader and empirical block-length distribution come
    # from the same builder used by CSDITrainer.from_config (see
    # src/imputation/training.py).
    raise NotImplementedError(
        "Wire the validation DataLoader and block-length distribution before "
        "calling `calibrate(net, val_loader, ...)`; this stub is the CLI "
        "entry point."
    )


@app.command("fit-stacker")
def fit_stacker(
    config: Path = typer.Option(REPO_ROOT / "config" / "config.yaml"),
    override: Optional[List[str]] = typer.Option(None, "--override"),
):
    """Fit the ridge meta-learner on level-0 predictions for the validation year."""
    from src.models.ensemble import RidgeStacker

    cfg = _load_config(config, override or [])
    stacker = RidgeStacker.from_config(cfg)
    stacker.fit_from_validation(cfg)
    stacker.save(Path(cfg.paths.checkpoints) / "stacker.joblib")
    log.info("Ridge stacker saved.")


@app.command("infer")
def infer(
    start: str = typer.Option(..., "--start", help="ISO-format start datetime"),
    end: str = typer.Option(..., "--end", help="ISO-format end datetime"),
    config: Path = typer.Option(REPO_ROOT / "config" / "config.yaml"),
    override: Optional[List[str]] = typer.Option(None, "--override"),
):
    """Produce gridded analyses for the given time window."""
    cfg = _load_config(config, override or [])
    runner = InferenceRunner.from_config(cfg)
    out = runner.run(start=start, end=end)
    log.info("Analyses written to %s", out)


@app.command("evaluate")
def evaluate(
    year: int = typer.Option(..., "--year"),
    config: Path = typer.Option(REPO_ROOT / "config" / "config.yaml"),
    override: Optional[List[str]] = typer.Option(None, "--override"),
):
    """Score gridded output against held-out stations, MRMS, and HRRR."""
    from src.evaluation.metrics import run_full_evaluation

    cfg = _load_config(config, override or [])
    report_path = run_full_evaluation(cfg, year=year)
    log.info("Evaluation report at %s", report_path)


if __name__ == "__main__":
    app()
