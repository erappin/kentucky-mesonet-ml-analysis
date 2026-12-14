# Kentucky Mesonet machine-learning analysis

This repository holds the code behind two companion manuscripts submitted to the *Journal of Applied Meteorology and Climatology*:

- **Part A.** Rappin, E., J. Brotzge, and N.-F. Tzeng: Near-real-time gridded Kentucky Mesonet analysis using a stacked machine-learning ensemble under drifting High-Resolution Rapid Refresh bias.
- **Part B.** Rappin, E.: Calibrated uncertainty and long-gap imputation for near-real-time gridded analysis of Kentucky Mesonet observations using diffusion and flow-matching models.

Part A grids nine surface variables hourly on a 500 m grid with a stacked ensemble of a gradient-boosted tree and a conditional attention U-Net, blended by a ridge meta-learner. Part B adds calibrated predictive distributions from diffusion and flow-matching models, fills station outages by their length, and tests a GOES ABI shortwave proxy as a predictor for solar radiation.

## What is not included

- **Kentucky Mesonet observations.** These are available from the Kentucky Mesonet (https://www.kymesonet.org) on request and with its permission, so they are not redistributed here.
- **HRRR and GOES data.** Both are public through the NOAA Open Data Dissemination Program on Amazon Web Services. `scripts/fetch_hrrr.py` and `scripts/fetch_goes_abi.py` download them.
- **Trained model weights and run outputs.** These are large and are kept out of the repository.

## Layout

| Folder | Contents |
|---|---|
| `src/` | The Python package: features, training, inference, evaluation metrics, and the gap-filling code in `src/imputation/` |
| `scripts/` | Data download, training, evaluation, and figure scripts, plus the shell launchers used on the server |
| `config/` | Configuration files and paths |
| `docs/` | Notes on storage and migration |

The versions in `src/` and `scripts/` are the ones used for the papers. Some scripts also have copies at the top level from earlier stages of the work.

Useful starting points:

- Data: `scripts/fetch_hrrr.py`, `scripts/fetch_goes_abi.py`, `scripts/build_station_cache.py`
- Part A stack: `scripts/lightgbm_interp.py`, `scripts/train_unet_ddp.py`, `scripts/ridge_stacker.py`, `scripts/evaluate_leave_station_out.py`
- Part B distributions: `scripts/train_diffusion_ddp.py`, `scripts/train_flow_matching_ddp.py`, `scripts/eval_distributions.py`
- Part B gap filling: `scripts/train_csdi.py`, `scripts/fill_gaps_csdi.py`, `scripts/run_fill_gaps.sh`
- Part B satellite proxy: `scripts/ingest_goes_v2.py`, `scripts/build_solar_proxy.py`, `scripts/goes_scaling.py`

## Environment

The work ran on Linux with two 48 GB NVIDIA GPUs. To recreate the conda environment:

```
conda env create -f environment_linux.yml
conda activate mesonet-interp
```

## Citation

If you use this code, please cite the papers above and this software release (see `CITATION.cff`, or the DOI on the Zenodo record).

## License

MIT. See `LICENSE`.





# Kentucky Mesonet Surface Interpolation

A spatial-interpolation pipeline that turns the 80+ Kentucky Mesonet station
records — combined with satellite, reanalysis, and static covariates — into
gridded 500 m / 1-hour analyses of nine surface variables across the state.
The framework is flexible: change two numbers in `config/config.yaml` and the
same code produces 100 m / 5-minute output.

## What it predicts

| Variable                 | Units    | Notes                                          |
| ------------------------ | -------- | ---------------------------------------------- |
| Air temperature (2 m)    | °C       | Gaussian-like, MSE loss                        |
| Dew-point temperature    | °C       | Clamped Tᵈ ≤ T                                 |
| Relative humidity        | %        | Sigmoid output head, MSE                       |
| Station pressure         | hPa      | MSE                                            |
| Precipitation (5-min)    | mm       | Zero-inflated, log1p-z, CRPS-quantile          |
| Solar radiation          | W m⁻²    | Predicted as clear-sky transmittance, MSE      |
| 10-m wind speed          | m s⁻¹    | Non-negative (softplus), MSE                   |
| 10-m wind direction      | °        | Predicted as (sinθ, cosθ), MSE                 |
| 5-min max wind gust      | m s⁻¹    | Heavy-tailed, CRPS-quantile                    |

## Approach in one paragraph

A **stacked ensemble** combines a tabular gradient-boosted-tree baseline
(LightGBM), a conditional **Attention U-Net** with cross-attention to the
station tokens, and a **score-based conditional diffusion model**
(EDM-parameterized, MLX runtime). Physics-informed regularizers (lapse rate,
divergence penalty, T-dew clamps, non-negativity) act during training. A ridge
regression at level-1 blends the three predictors, weighted by per-cell
context features (hour, season, elevation, NLCD class). See
**METHODOLOGY.md** for the full write-up.

## Gap filling

Before the spatial ensemble ever runs, every station-variable time series
is passed through a four-strategy gap filler:

| Gap length / kind                              | Strategy                                          |
| ---------------------------------------------- | ------------------------------------------------- |
| ≤ 1 hr                                         | Shape-preserving PCHIP interpolation              |
| 1–24 hr                                        | Kalman smoother conditioned on neighbour stations |
| > 24 hr                                        | **CSDI**: conditional score-based diffusion       |
| Any length, but sibling variables are present  | Cross-variable regression (Magnus–Tetens, ridge)  |

The diffusion imputer is a two-axis transformer (time × variable) with
cross-attention to (a) co-located covariates and (b) K nearest valid
neighbour stations, trained with EDM σ-schedule and **synthetic masks
drawn from the empirical outage distribution** so the model trains on
realistic missingness rather than uniform random dropouts. Outputs are
projected onto the physically feasible set (Tᵈ ≤ T, gust ≥ wind,
non-negativity, RH ∈ [0,100]) by Dykstra's algorithm, and uncertainty
is calibrated by **Conformalized Quantile Regression** to give
honest 90 % intervals. Every imputed value carries an `imp_flag` and
`imp_sigma` that the U-Net loss reads to downweight imputations relative
to real observations. Validation metrics are computed only on real
observations — the pipeline never grades itself on its own imputations.

See METHODOLOGY.md §5 for the full description.

## Hardware

Designed for an Apple Silicon **M4 Max with 128 GB unified memory**:

- LightGBM runs on 10 P-cores via OpenMP.
- The U-Net trains and infers on **PyTorch + MPS** in bf16.
- The diffusion model runs on **MLX** to avoid the per-step host/device
  synchronization that the EDM sampler incurs on PyTorch-MPS.
- Roughly **30 s per analysis hour** at 500 m for the full ensemble during
  inference; ~8 h for a full calendar year.

## Quickstart

```bash
# 1) Create the conda environment (and conda-lock the result).
bash scripts/setup_environment.sh
conda activate mesonet-interp

# 2) Edit config/paths.yaml so it points to your data locations.

# 3) Build the unified observation cache.
python scripts/run_pipeline.py build-cache --years 2021 2022 2023 2024 2025

# 4) Train the gap-filling diffusion model and calibrate it.
python scripts/run_pipeline.py train --model csdi
python scripts/run_pipeline.py calibrate-imputer

# 5) Run gap filling on the QC'd cache (produces stations_filled.parquet).
python scripts/run_pipeline.py fill-gaps

# 6) Train each level-0 model (run in this order).
python scripts/run_pipeline.py train --model gbm
python scripts/run_pipeline.py train --model unet
python scripts/run_pipeline.py train --model diffusion

# 7) Fit the ridge meta-learner on the 2024 validation year.
python scripts/run_pipeline.py fit-stacker

# 8) Produce analyses for the 2025 test year.
python scripts/run_pipeline.py infer --start 2025-01-01 --end 2025-12-31

# 9) Score against held-out stations + MRMS + HRRR.
python scripts/run_pipeline.py evaluate --year 2025
```

## Time partitioning

- **Train**: 2021-01-01 → 2023-12-31 (3 full years)
- **Validation**: 2024-01-01 → 2024-12-31 (used for early stopping, ridge fit)
- **Test**: 2025-01-01 → 2025-12-31 (held out for final reporting)

Within each training year, **one calendar month is rotated out** as a blocked
cross-validation fold, so the model never sees the immediate temporal
neighbourhood of any tile it predicts.

## Repository layout

```
mesonet_interpolation/
├── METHODOLOGY.md              ← read this first
├── README.md                   ← you are here
├── environment.yml             ← conda spec
├── config/
│   ├── config.yaml             ← grid, variables, models, hyperparams
│   └── paths.yaml              ← edit me when relocating the project
├── scripts/
│   ├── run_pipeline.py         ← Typer CLI: build-cache / train / infer / evaluate
│   └── setup_environment.sh    ← env create + MLX install + sanity check
├── src/
│   ├── data/                   ← Mesonet + satellite loaders, QC
│   ├── imputation/             ← Gap filling: detection, CSDI, projection, conformal
│   ├── features/               ← k-NN, IDW prior, solar geometry, time encodings
│   ├── models/                 ← LightGBM, Attention U-Net, EDM diffusion, ridge stacker
│   ├── training/               ← masked-observation training loop, physics losses
│   ├── inference/              ← end-to-end runner, Zarr writer
│   ├── evaluation/             ← RMSE/CRPS/CSI/FSS + stratified reports
│   └── utils/                  ← grid spec (LCC), Metal/MPS device helpers
├── notebooks/                  ← exploratory analysis (not part of the pipeline)
└── tests/
```

## Validation strategy

Three independent axes are reported:

1. **Leave-station-out** on 2024: hide each station in turn, score predictions
   against its observations. Captures pointwise accuracy.
2. **Gridded vs MRMS** for precipitation: CSI, POD, FAR, and Fractions Skill
   Score at thresholds {0.5, 2, 10} mm h⁻¹ and windows {1, 3, 5, 9} cells.
   When MRMS is used as the validation target it is **masked out of the
   covariate stack** to prevent leakage.
3. **Gridded vs HRRR analysis** for T, Tᵈ, wind, shortwave: bias/RMSE maps.
   Same masking rule as MRMS.

All metrics are stratified by season (DJF/MAM/JJA/SON), time-of-day quartile,
NLCD class, and elevation band.

## Baselines to beat

| Baseline                              | Purpose                                    |
| ------------------------------------- | ------------------------------------------ |
| Inverse-distance weighting (k=8)      | Naive interpolator                         |
| Ordinary kriging (exponential variog.) | Classical geostatistical baseline          |
| Raw HRRR regridded to 500 m            | "Just use the model" reference             |

The stacked ensemble is expected to reduce RMSE relative to each baseline by
~30–60 % for smooth variables (T, Tᵈ, RH, P) and ~15–30 % for the heavy-tailed
ones (precipitation, gust).

## License and citation

Internal research code. Cite the methodology document if reused.
