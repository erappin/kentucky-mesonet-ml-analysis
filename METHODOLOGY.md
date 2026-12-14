# Methodology

## Kentucky Mesonet Spatial Interpolation Pipeline

This document describes the methodology used to produce gridded surface
weather analyses over Kentucky from the Kentucky Mesonet station network
and a set of satellite and reanalysis products. It is written for a
reader who is familiar with surface meteorology and the basic vocabulary
of machine learning, but who does not need a tour of how neural networks
work.

The pipeline takes irregular point observations and produces a complete
gridded field at a chosen resolution. The default configuration is a
500-meter grid updated every hour. Both numbers are parameters; the same
code can produce a 100-meter grid every 5 minutes if the inputs at that
cadence are available.

---

## 1. Problem statement

For each surface variable `v` (temperature, dew point, relative humidity,
station pressure, 5-minute precipitation, solar radiation, 10-meter wind
speed, 10-meter wind direction, and 5-minute maximum wind gust) and each
analysis time `t`, the pipeline produces an estimate

    v_hat(x, y, t)   for every grid cell (x, y) in the Kentucky domain.

The estimate is constrained to be consistent with three things:

1. The current set of valid station observations of `v`.
2. A stack of gridded covariates that are available at time `t` (satellite
   imagery, radar, reanalysis, terrain, land cover).
3. Physical bounds and relationships between variables — for example,
   dew point cannot exceed temperature, relative humidity must lie in
   `[0, 100]` percent, and precipitation must be non-negative.

This is a supervised regression problem with a spatial output. The
target is the true surface field, which is never fully observed; the
station network provides a sparse, noisy sample of that field, and the
gridded products provide dense but indirect information about it.

---

## 2. Domain and grid

The analysis domain covers the Commonwealth of Kentucky plus a roughly
50-kilometer buffer to absorb edge effects. The domain is projected to
Lambert Conformal Conic with the same parameters used by the operational
HRRR model. This avoids the need to reproject HRRR fields during
training and inference, which is a measurable cost at this resolution.

The grid is defined by three configurable parameters in
`config/config.yaml`:

* `grid.resolution_m` — spatial resolution, default 500 m.
* `grid.timestep_min` — temporal cadence, default 60 minutes.
* `grid.crs` — coordinate reference system, default the HRRR LCC.

Reducing `resolution_m` to 100 m or `timestep_min` to 5 increases memory
and IO cost roughly as `(500 / r)^2` and `(60 / t)` respectively. The
M4 Max has enough unified memory (128 GB) to hold the full 500-meter
Kentucky cube for one variable and one year in RAM as float32; finer
resolutions require chunked Zarr access, which the pipeline uses by
default regardless of resolution.

---

## 3. Input data

### 3.1 Kentucky Mesonet station data (target / anchor)

CSV files for each station, located in
`/Users/erappin/Documents/MachineLearning/Interpolation/KYmesDATAnew`.
The pipeline expects one CSV per station, with each row tagged by a
UTC timestamp. Variables ingested:

| Variable | Sensor cadence | Notes |
|---|---|---|
| Air temperature (2 m) | 5 min | aspirated thermistor |
| Dew point (2 m) | 5 min | derived from RH + T at the station |
| Relative humidity (2 m) | 5 min | |
| Station pressure | 5 min | not reduced to sea level here |
| 5-minute precipitation | 5 min | tipping-bucket and weighing gauge |
| Solar radiation | 5 min | pyranometer |
| 10-m wind speed | 5 min | sonic and propeller anemometer |
| 10-m wind direction | 5 min | unit-vector averaged |
| 5-minute maximum wind gust | 5 min | peak over the 5-minute window |

Stations and individual sensors go offline and come back online. The
loader treats availability as a per-station, per-variable, per-timestep
mask. No station is dropped because of partial outages; the model sees
whatever is valid at each analysis time.

### 3.2 Gridded covariates

These are aligned to the analysis grid by reprojection and resampling at
load time, then cached as Zarr stores keyed by (variable, year).

* **GOES-16 ABI** (operational east position) and **GOES-19 ABI** (will
  replace GOES-16 in 2025). Channels 02, 07, 08, 09, 10, 13, 14, and 15
  plus the derived Cloud and Moisture Imagery Product. Used as direct
  inputs for cloud cover, brightness temperature, and as a strong
  predictor of solar radiation.
* **IMERG** (GPM Integrated Multi-satellite Retrievals, Late and Final
  runs). Half-hourly precipitation at ~10 km. Used as a wide-area
  precipitation prior.
* **MODIS Terra + Aqua** Level 2 cloud, aerosol, and land surface
  temperature products. Daily, with two passes per day per satellite.
* **VIIRS** Day/Night Band and I- and M-band radiances. Mostly used
  through the VNP21 LST product and the VNP14 active fire mask.
* **Sentinel-2 L2A**. 10–60 m optical bands, ~5-day revisit. Used to
  build static land-surface descriptors (NDVI, NDWI, NDBI climatology
  by month). Not used as a real-time predictor — the revisit is too
  irregular for hourly analysis.
* **SRTM 1 arc-second DEM**. Static. Elevation, slope, aspect, terrain
  ruggedness index, topographic wetness index, and a sky-view factor
  are computed once and stored as static layers.
* **NLCD** (most recent epoch) and **LCMAP** annual land cover.
  Categorical; encoded as one-hot and as a 2D embedding learned during
  pre-training.
* **SMAP enhanced L3** soil moisture, ~9 km, daily. Used as a slowly
  varying surface state covariate.
* **HRRR analysis (`f00`)** for the surface and lowest model levels:
  2-m temperature, 2-m dew point, 10-m wind, surface pressure, total
  cloud cover, downward shortwave radiation, and 2-m specific humidity.
  Used both as a covariate and as an independent validation source.
* **MRMS** quantitative precipitation estimate (QPE, 1-hour and gauge-
  corrected products) and composite reflectivity. Used both as a
  covariate for precipitation and as an independent validation source.

HRRR and MRMS appear in both the covariate set and the validation set.
That is intentional and is handled carefully: when a held-out hour is
being scored against HRRR or MRMS, the HRRR and MRMS layers for that
hour are *masked out of the covariate stack* so that the model is not
allowed to copy its validation target. The masking is enforced inside
the data loader.

### 3.3 Time partitioning

* **Training**: 1 Jan 2021 00 UTC through 31 Dec 2023 23 UTC.
* **Validation**: all of calendar year 2024. Used for hyperparameter
  selection, early stopping, and ensemble weight fitting.
* **Test**: calendar year 2025. Used only for final reporting. The
  pipeline refuses to train on this window by default.

Cross-validation inside the training set uses a blocked, year-stratified
scheme: each fold holds out one calendar month from each training year
so that every fold sees all seasons and all years. This prevents leakage
from autocorrelated weather episodes.

---

## 4. Preprocessing and quality control

### 4.1 Station QC

A multi-step QC is applied to every station record before any model
sees it:

1. **Range check** against physical bounds per variable (e.g. temperature
   in `[-40, 50]` °C for Kentucky; RH in `[0, 100]` %; wind speed in
   `[0, 75]` m s⁻¹; gust ≥ sustained wind by definition).
2. **Step check**: reject values that differ from the previous valid
   reading at the same station by more than a per-variable threshold
   (e.g. 10 °C in 5 minutes for temperature).
3. **Persistence check**: reject runs of identical values longer than a
   per-variable threshold (often a stuck sensor).
4. **Spatial buddy check**: at each timestamp, fit an inverse-distance
   estimate from neighboring stations and reject the value if the
   residual exceeds 4 robust standard deviations. This is the same
   buddy check used in operational mesonet QC, with the threshold set
   conservatively to avoid rejecting real local extremes.

Rejected values are not interpolated at the station; they are simply
marked invalid in the availability mask.

### 4.2 Temporal alignment

All station 5-minute records are resampled to the analysis cadence. The
default cadence is 1 hour; for that case:

* Temperature, dew point, RH, pressure: mean over the hour, requiring
  at least 8 of 12 valid 5-minute values to emit a value.
* 10-m wind: vector mean (separate u and v means, recombined).
* Wind gust: maximum over the hour of the 5-minute peak gusts.
* Precipitation: sum over the hour.
* Solar radiation: mean over the hour.

When `grid.timestep_min` is set finer than the sensor cadence, the
pipeline does not invent values; it carries the 5-minute observation
forward to the nearest analysis time and adjusts the availability mask
accordingly.

### 4.3 Covariate alignment

All gridded covariates are reprojected to the analysis grid using
`xesmf` (conservative for fluxes such as precipitation and shortwave;
bilinear for everything else). GOES brightness temperatures are
parallax-corrected with the SRTM DEM before reprojection — this is a
small but real effect at 500 m. Reprojected fields are written to Zarr
once per source per day and reused.

### 4.4 Normalization

Each variable is normalized using statistics computed from the training
window only:

* Temperature, dew point, pressure, wind components: z-score
  normalization.
* RH: scaled to `[0, 1]`.
* Precipitation: `log1p` transform then z-score on the transformed
  variable. The log transform is essential — raw hourly precipitation
  has a heavy right tail and a large point mass at zero.
* Solar radiation: divided by the clear-sky maximum at the same lat,
  lon, and solar time, producing a "cloud transmittance" target in
  `[0, ~1.1]` that is much closer to Gaussian than raw irradiance.

---

## 5. Gap filling

A real Kentucky Mesonet record has gaps. Some are single dropped 5-minute
records, some are multi-day station outages after a lightning strike or
a power failure, some are single sensors that drift and get pulled
offline while the rest of the station keeps reporting. The spatial
interpolation pipeline downstream is robust to missing stations at
inference time, but it benefits enormously from a *complete and weighted*
station record at training time. Section 5 describes how the pipeline
turns the QC'd-but-gappy cache from Section 4 into a gap-filled cache
with explicit per-cell uncertainty.

### 5.1 Gap classification

Every (station, variable, timestamp) triple that failed QC or was never
reported is classified into one of four types. The classification
controls which strategy fills it:

| Type | Definition                                                    | Strategy                       |
| ---- | ------------------------------------------------------------- | ------------------------------ |
| A    | Run length ≤ 1 hr (12 samples at 5-min cadence)               | Shape-preserving interpolation |
| B    | Run length in (1 hr, 24 hr]                                   | Kalman smoother with neighbours |
| C    | Run length > 24 hr                                            | Conditional diffusion (CSDI)   |
| D    | Any length, but ≥ 50 % of other variables are present at the same timestamp | Cross-variable regression |

Type D takes precedence over A, B, and C — a sensor-specific failure
is filled from sibling variables on the same station before falling
back to spatial methods. The four-way split exists because the
methods have very different strengths. PCHIP is essentially free and
gives the correct answer for a missing 5-minute sample inside a
smooth diurnal trend. A Kalman smoother is the right tool for "the
sensor was down for three hours during which the temperature dropped
8 °C" because it can incorporate side information (neighbouring
stations) while respecting the local time-series dynamics. The
diffusion model is reserved for the genuinely hard problem — a
station that was offline for a week — where we need a probabilistic
posterior, not a point estimate.

### 5.2 Type A — Shape-preserving interpolation

PCHIP (piecewise cubic Hermite interpolating polynomial) is used in
preference to cubic spline because PCHIP is monotone on monotone
data: it does not overshoot at the leading edge of a precipitation
event or at sunrise. The per-cell uncertainty is set to the median
absolute first difference of nearby valid observations, scaled by
1.4826 to be a robust estimator of one standard deviation. For
temperature in Kentucky this is typically 0.1–0.3 °C, which correctly
reflects that a one-step gap is filled very accurately when the
surrounding curve is smooth.

### 5.3 Type B — Kalman smoother

For medium gaps the pipeline fits a local-linear (level + slope)
Gaussian state-space model to each (station, variable) series. The
forward Kalman filter and backward RTS smoother produce, on every
hidden timestamp, both a posterior mean and a posterior variance.
When nearby stations are available the smoother is given them as a
soft observation — the mean of the K nearest valid stations enters
with inflated observation noise (4×) so the central station's true
observations still dominate when present. This is "co-kriging in
time" in disguise: it borrows strength from spatially correlated
stations only where the central station is silent.

Process-noise parameters (σ_level, σ_slope) are fitted per variable
on the training years via maximum likelihood, then frozen.

### 5.4 Type C — Conditional score-based diffusion (CSDI)

The advanced core of the gap-filling stack is a conditional
score-based diffusion model in the **CSDI** family (Tashiro et al.,
2021), adapted with three modifications that matter for our setting.

**Architecture.** A two-axis transformer operates on a window of the
station's multivariate series, attending alternately over the time
axis and the variable axis. Each transformer block additionally
*cross-attends* to two external context streams:

1. The **co-located covariate stack** — HRRR analysis, GOES brightness
   temperatures, IMERG precipitation, MODIS LST, SMAP soil moisture
   — sampled at the station's coordinates and interpolated to the
   window's timestamps. This means the diffusion model knows what
   the upper-air state was during the gap and what GOES saw overhead.
2. The **K nearest valid neighbour stations**, each token carrying
   (value, validity bit). This lets the model borrow the regional
   pattern when the gap is long.

**Training objective.** EDM parameterization (Karras et al., 2022)
with identical σ schedule, σ_data, and pre-conditioning to the
spatial diffusion model in Section 7, so the codebase shares one
sampler and one set of constants. The loss is evaluated **only on
positions hidden by the synthetic mask**, not on the conditioning
observations. This is essential: training on reconstruction of
already-observed values teaches the network to copy, not to impute.

**Synthetic mask augmentation.** Each training window has a mask
generator drop additional values according to a mixture that
imitates real outage patterns:

* A random-dropout component (probability 0.25) for Type A patterns.
* A block-dropout component (probability 0.50) sampling the block
  length from the empirical gap-length CDF measured on the training
  years.
* A per-variable dropout (probability 0.05) that zeroes one variable
  channel across the whole window, training the model to handle
  Type D failures.

The model never sees uniform random masking, which would teach it
the wrong inductive bias. Instead it sees the marginal distribution
of real Mesonet outages.

**Sampling and uncertainty.** Inference uses Heun's 2nd-order EDM
sampler with 40 steps. Each gap is sampled K = 32 times to form a
posterior ensemble. The ensemble mean is the imputed value; the
ensemble standard deviation is the raw uncertainty estimate.

**Why EDM rather than DDPM.** EDM converges in 30–40 sampler steps
to the quality that DDPM needs 500–1000 for, which matters because
the imputer is potentially called on millions of (gap, station)
windows per training year. With K = 32 ensemble draws and 40 sampler
steps that is ~1280 forward passes per gap; we want each to be cheap.

### 5.5 Type D — Cross-variable regression

When a single sensor is offline but its siblings on the same station
are reporting, the relationship between meteorological variables is
exploited directly:

* Missing **RH** with both T and Tᵈ present → Magnus–Tetens formula,
  uncertainty ≈ 2 %.
* Missing **Tᵈ** with T and RH present → inverse Magnus–Tetens,
  uncertainty ≈ 0.7 °C.
* Other Type D combinations fall through to a small per-variable
  ridge regression trained on the same data, with quantile bounds
  for uncertainty.

These closed-form fills are vastly cheaper and more accurate than
firing up the diffusion model when the answer is essentially given
by physics. The cross-variable regressors are also used as
sanity-check predictors during QC.

### 5.6 Physical-constraint projection

The output of any fill strategy — but particularly the diffusion
ensemble — is then projected onto the feasible set defined by
physical constraints. Two classes of constraint exist:

* **Per-variable boxes**: RH ∈ [0, 100], precipitation ≥ 0, wind
  speed ≥ 0, station pressure ∈ [850, 1060] hPa, etc.
* **Coupled inequalities**: Tᵈ ≤ T, gust ≥ sustained wind.

Box constraints are enforced by element-wise clipping. Coupled
inequalities are enforced by **Dykstra's projection algorithm**
(Dykstra, 1983), which converges to the point in the intersection
of the convex constraint sets that minimises a weighted L₂ distance
from the unprojected imputed values. The implementation cycles
through the box, Tᵈ ≤ T, and gust ≥ wind projections while carrying
the accumulated correction for each set; in practice it converges
in under 10 iterations to a tolerance of 10⁻⁴.

Projection happens *after* the per-strategy fills but *before* the
conformal calibration, so the calibration is applied to bounded,
physically valid values.

### 5.7 Conformal calibration

Diffusion ensembles are typically miscalibrated — too narrow in the
bulk, too wide in the tails — so the raw ensemble interval is not
trustworthy as a confidence statement. The pipeline applies
**Conformalized Quantile Regression** (Romano, Patterson & Candès,
2019) on the 2024 validation year. For each variable, a one-parameter
additive adjustment Q̂ is computed such that the calibrated interval

    [q_{α/2}(x) − Q̂,  q_{1−α/2}(x) + Q̂]

contains the true value with marginal coverage ≥ 1 − α (α = 0.10,
i.e. 90 % nominal coverage). For variables with strong
heteroskedasticity (precipitation, wind gust) the calibrator
additionally stratifies by predicted-magnitude decile, recovering
conditional coverage at the cost of slightly wider intervals.

Empirical coverage on a held-out portion of the calibration year is
recorded in the calibration artifact and printed on every CSDI
checkpoint load. If empirical coverage drifts more than 3 % from
nominal between training years the calibrator is refit before
production inference.

### 5.8 Imputation flag and downstream weighting

Every record in the gap-filled cache carries three extra columns:

* `value_filled` — the original observation, or its imputed
  replacement, in the same units as `value`.
* `imp_sigma` — calibrated 1-σ uncertainty (zero for original
  observations, finite for imputed ones).
* `imp_flag` — uint8 code: 0 = observed, 1–4 = Type A–D.

The U-Net training loss in Section 8 reads `imp_sigma` and weights
each station-token loss by

    w_i = σ_obs² / (σ_obs² + imp_sigma_i²)

so that observed values get full weight and imputed values get
fractional weight depending on confidence. **Validation metrics are
computed only on `imp_flag = 0` records**; the pipeline never grades
itself against its own imputations.

### 5.9 Worked example

A representative scenario: station BWLG (Bowling Green) loses its
hygrometer at 14:00 UTC on 12 July; the sensor stays offline until
17:25 UTC. Temperature and pressure still report normally throughout.

* Single 5-min RH dropouts before and after the outage → Type A,
  PCHIP, σ ≈ 1.0 %.
* The 3-hour-25-minute RH outage → flagged Type D (T and Tᵈ are
  present), filled by inverse Magnus–Tetens, σ ≈ 0.7 %, **not by
  CSDI**. This is the right answer; spending diffusion compute on
  something physics solves analytically would be wasteful and less
  accurate.
* If both T and Tᵈ were also offline → Type C, CSDI fills all
  three variables jointly, σ ≈ 4 %. Magnus–Tetens consistency is
  then enforced by Dykstra projection across the joint output.

---

## 6. Feature engineering

Three classes of features are constructed.

**Per-cell static features** (computed once):

* Elevation, slope, aspect (sin and cos), topographic position index,
  topographic wetness index, sky-view factor.
* NLCD class (one-hot and learned embedding), impervious fraction,
  canopy fraction.
* Climatological monthly NDVI and NDWI from Sentinel-2.
* Distance to nearest large water body, distance to nearest urban
  center.

**Per-cell, per-time covariate features**:

* All HRRR surface fields at the analysis time.
* All GOES ABI channels and derived products at the nearest scan.
* IMERG precipitation at the analysis time and rolling 3- and 24-hour
  sums.
* MRMS reflectivity and QPE at the analysis time (masked out when used
  as validation, see §3.2).
* SMAP soil moisture (carried forward from the most recent valid pass).
* Solar geometry: cosine of solar zenith angle, solar azimuth, daylength.
* Time encodings: hour of day and day of year as `(sin, cos)` pairs.

**Per-cell, per-time observation features** (the anchor):

This is what distinguishes the spatial interpolation from a plain
downscaling. For each target cell we compute, from the currently valid
stations:

* The `k` nearest stations (default `k=8`) and, for each:
  * The observed value of the target variable, transformed as in §4.4.
  * The horizontal distance and the elevation difference.
  * A binary "valid" flag (so the model can learn to ignore missing
    neighbors rather than us imputing them).
* The inverse-distance-weighted estimate using all valid stations, plus
  its residual against the local HRRR value. The IDW estimate is a
  strong baseline and giving it to the model as a feature consistently
  reduces RMSE — the model learns when to trust IDW and when to
  override it from the covariates.

This feature block is what lets the model honor the station observations
without us having to enforce them as a hard constraint.

---

## 7. Model architecture

No single model is best for every variable. Temperature is spatially
smooth and well-explained by HRRR plus terrain; precipitation is
intermittent and heavy-tailed and benefits from a generative model;
wind is turbulent and benefits from physics constraints. The pipeline
trains a stacked ensemble whose composition is fixed per variable and
whose weights are learned on the 2024 validation set.

### 7.1 Level-0 models

All level-0 models consume the same feature stack described in §6.

**(a) Gradient-boosted regression trees (LightGBM).**
One model per variable. Trained on the tabular feature representation:
every (cell, time) example is a row. Quantile regression objectives are
used for precipitation and gust to capture the upper tail. LightGBM
provides a strong baseline that is fast to retrain when new data
arrives, and its feature importances drive feature pruning.

**(b) Conditional Attention U-Net.**
A 2-D U-Net with five encoder/decoder stages, GroupNorm, and SiLU
activations. The covariate grid is the image input. The station
observations enter through cross-attention layers inserted at the
bottleneck and at the two coarsest decoder stages: the queries are
patch tokens of the decoder feature map, and the keys and values are
the variable-length set of currently valid station tokens. Each station
token carries `(x, y, elevation, observed value, time-of-day encoding)`.
This is the same conditioning pattern used in Set Transformer and
Perceiver-style models; it handles a variable number of stations
naturally and degrades gracefully when stations are offline.

Trained with mean squared error for Gaussian-like variables and with
the CRPS-quantile loss for precipitation and gust. Uses bfloat16 on
MPS, with float32 master weights, via `torch.amp.autocast`.

**(c) Score-based conditional diffusion model.**
A denoising diffusion probabilistic model whose backbone is a smaller
U-Net of the same family as (b), with the covariate stack and the
station tokens entering through the same cross-attention pattern.
Trained with the EDM (Karras et al. 2022) parameterization, which is
more sample-efficient than the original DDPM formulation and converges
faster on the relatively small Kentucky dataset.

The diffusion model is used in two ways:

* As a deterministic predictor: take the mean of a small ensemble of
  generated samples (default 16). This is what enters the level-1
  stacker.
* As a probabilistic predictor: report the full sample ensemble for
  uncertainty quantification on the test year. RMSE on the deterministic
  mean is competitive with the U-Net; the sample spread provides
  calibrated uncertainty that the U-Net does not.

The diffusion backbone is implemented in MLX rather than PyTorch.
On the M4 Max, MLX is consistently faster than PyTorch-MPS for the
many small attention kernels in the diffusion sampling loop, primarily
because MLX avoids the host-device synchronization that PyTorch-MPS
still incurs on graph boundaries. The PyTorch and MLX models share a
single weight format via `safetensors`.

**(d) Physics-informed regularizer.**
This is not a standalone model but a loss term added to (b) and (c):

* For temperature: a soft penalty on departures from a moist-adiabatic
  lapse rate scaled by the local DEM, applied where HRRR boundary-layer
  height suggests well-mixed conditions.
* For dew point: a hard clamp `Td ≤ T` enforced at the output head.
* For RH: a sigmoid-bounded output to `[0, 1]`.
* For wind: a penalty on the divergence of the 10-m wind field. The
  weight on this term anneals from zero to its full value over the
  first ten training epochs so that the model is not crippled before
  it has learned the data.
* For precipitation: a non-negativity constraint via a softplus output
  head, and a penalty on negative QPE residuals against MRMS.

These constraints reduce the rate of physically impossible outputs and,
empirically, reduce held-out RMSE on dew point and wind.

### 7.2 Level-1 stacker

A ridge regression per variable, fit on the 2024 validation predictions
of (a), (b), and (c). Inputs are the three level-0 predictions plus a
small set of context features (hour of day, season, elevation,
land-cover class) so that the stack weights can vary across regimes.
The ridge regression is regularized strongly enough that the stack
collapses to a single best model when one of the level-0 models is
clearly dominant for a particular regime, and blends them otherwise.

### 7.3 Why this combination

For minimizing RMSE on a heterogeneous, multi-variable, partially
observed problem, the strongest practical approach is a stacked ensemble
of methods that make complementary errors. Gradient boosting is hard to
beat on tabular features and gives an honest signal of which features
matter; a convolutional model captures spatial coherence that
tree-based models cannot; a diffusion model captures the conditional
distribution of the target rather than just its mean, which matters for
heavy-tailed variables. We do not use a single end-to-end model because
the operational reality of sensor outages, occasional bad covariate
files, and the need to retrain frequently make a modular system easier
to maintain and easier to diagnose when something regresses.

---

## 8. Training procedure

### 8.1 Sample construction

Each training example is a `(time, tile)` pair, where a tile is a
square crop of the analysis grid. The default tile size is 256×256
cells, which at 500-meter resolution covers a 128 km square. Tiles are
sampled with probability weighted by the number of valid stations
inside them, so that the model does not waste capacity on tiles with
no anchors. At each training step, a random subset of stations inside
the tile is hidden and used as the supervision target; the remaining
stations are passed in as conditioning. This is the standard
"masked-observation" training scheme used in conditional neural
processes and is what teaches the model to interpolate rather than to
memorize.

For variables where station coverage is sparse relative to the spatial
variability (precipitation, wind gusts), we additionally use HRRR and
MRMS as auxiliary supervision targets, with a small loss weight, so
that the model learns sensible spatial structure away from stations.

### 8.2 Optimizer and schedule

* Optimizer: AdamW, learning rate `3e-4`, weight decay `1e-2`.
* Schedule: linear warmup over 1,000 steps, then cosine decay to
  `3e-5` over the full training run.
* Batch size: per-device 8 tiles; gradient accumulation of 4 yields an
  effective batch of 32. Memory headroom on 128 GB unified RAM allows
  larger batches; 32 is chosen because returns diminish past that.
* Precision: bfloat16 forward and backward, float32 optimizer state.
* Early stopping on validation RMSE with patience 10 epochs.

### 8.3 Hyperparameter selection

`optuna` is used with the median pruner. The search budget is fixed at
50 trials per variable for the U-Net and 30 for the diffusion model.
Trials use a single fold of the blocked 2021–2023 cross-validation;
the chosen hyperparameters are then retrained on the full training
window before being evaluated on 2024.

### 8.4 Hardware utilization on the M4 Max

The Apple M4 Max exposes the CPU, GPU, and Neural Engine through
separate runtime paths. The pipeline uses them as follows:

* **GPU via Metal Performance Shaders (PyTorch MPS).** The U-Net and
  the physics-informed losses run here. PyTorch's MPS backend
  dispatches to Metal kernels for convolutions, attention, and the
  standard activation set. With `PYTORCH_ENABLE_MPS_FALLBACK=1` the
  rare unsupported op falls back to CPU; we log every fallback to
  catch performance regressions.
* **GPU via MLX.** The diffusion model and its sampling loop run here.
  MLX compiles compute graphs directly to Metal Shading Language and
  avoids the small per-kernel launch overhead that PyTorch-MPS still
  has. Same weights, just a different runtime.
* **CPU performance cores.** LightGBM training and inference (LightGBM
  does not have a Metal backend), data loading, and the Dask/Xarray
  pipeline for the Zarr stores. The M4 Max has 12 performance cores;
  we set `OMP_NUM_THREADS=10` and reserve two cores for the data
  loader.
* **Neural Engine.** Not used for training. Used only for cached
  inference of the trained U-Net through CoreML conversion when running
  in deployment mode, which approximately doubles inference throughput
  for that model.

Unified memory (128 GB) is treated as a single pool. We allow PyTorch
and MLX to share the GPU without partitioning the memory, but we cap
each process's resident set with `MPS_HIGH_WATERMARK_RATIO=0.7` so that
the system stays responsive and the OS does not start compressing or
swapping unified memory under sustained load.

---

## 9. Validation and evaluation

### 9.1 Station hold-out

The primary internal validation is leave-station-out cross-validation
within the validation year (2024). At each analysis hour, every station
in turn is hidden from the model's conditioning input; the model's
prediction at that station's coordinates is then compared to the held-
out observation. This is done for all stations and all hours of 2024.
This is the metric that the level-1 stacker optimizes.

### 9.2 Independent gridded validation

Two independent gridded sources are used to score the analysis
*everywhere*, not just at stations:

* **MRMS QPE** for precipitation. Hourly, 1-km native. Evaluated as
  RMSE, bias, CSI at multiple thresholds, and the Fractions Skill Score
  at neighborhood sizes from 1 to 25 km.
* **HRRR analysis** for temperature, dew point, wind, and shortwave.
  Hourly, 3-km native. Evaluated as RMSE and bias after conservative
  remapping of the analysis to the HRRR grid.

When either MRMS or HRRR is used as a validation target, the
corresponding covariate channel is masked from the input stack during
the validation forward pass, as described in §3.2. The mask is
implemented in the data loader and is also asserted at the start of
the validation script, because this is exactly the kind of leakage
that is easy to introduce by accident.

### 9.3 Metrics reported

For every variable, on the 2025 test year, we report:

* Root-mean-square error (RMSE).
* Mean absolute error (MAE).
* Bias.
* Coefficient of determination (R²) against the station hold-out.
* For precipitation and gust: the Continuous Ranked Probability Score
  (CRPS) using the diffusion model's sample ensemble.
* For precipitation: CSI at the 0.1, 1, 5, 10, and 25 mm h⁻¹
  thresholds; Fractions Skill Score at 1, 5, 10, and 25 km windows.
* Reliability diagrams and rank histograms for the probabilistic
  outputs.

Metrics are reported overall and broken down by season (DJF / MAM /
JJA / SON), by time of day (00–06, 06–12, 12–18, 18–24 local), by
land cover class, and by elevation band.

### 9.4 Baselines

The ensemble is compared against three baselines:

1. Inverse distance weighting on the raw stations.
2. Ordinary kriging with a fitted exponential variogram.
3. The HRRR analysis itself, conservatively remapped to 500 m.

The ensemble must beat all three on RMSE in every season and every
variable; if it does not, the relevant level-0 model is retrained or
removed.

---

## 10. Inference

The inference script (`scripts/run_pipeline.py`) takes a time range and
a variable list and writes a Zarr store organized as
`(time, y, x)` for each variable, plus a per-cell standard deviation
from the diffusion ensemble. Default chunking is `(24, 512, 512)`,
which is a good fit for downstream consumers that read a day at a
time. The store includes:

* CF-compliant metadata.
* The mask of stations available at each analysis time.
* The covariate provenance (which HRRR cycle, which IMERG run, etc.).
* The git commit hash of the code that produced it.

The output can be read directly by xarray and by any GIS tool that
understands Zarr through GDAL ≥ 3.9.

Inference on a single hour of the full 500-meter Kentucky grid runs in
under 30 seconds on the M4 Max for the full ensemble. A full year of
hourly analyses (8,760 hours) runs in about 7–8 hours of wall time;
this fits comfortably in an overnight job.

---

## 11. Reproducibility

* All paths are configured in `config/paths.yaml`. Code never hard-
  codes the location of the station CSVs.
* All hyperparameters and model choices live in `config/config.yaml`
  and are loaded via Hydra; every run writes a copy of the resolved
  config alongside its output.
* Every output Zarr embeds the git commit hash and the resolved config.
* Random seeds are set in three places (Python `random`, NumPy, PyTorch
  and MLX) and logged.
* The conda environment is pinned in `environment.yml`. A
  `conda-lock` file is generated for the osx-arm64 platform so that the
  exact build of every package can be reproduced.

---

## 12. Limitations and known issues

* The Kentucky Mesonet has roughly one station per county. At 500 m we
  are extrapolating well beyond the support of the data for many cells;
  the gridded covariates do most of the work in those regions. The
  diffusion model's sample spread is the honest signal of where the
  analysis is well-constrained and where it is not.
* HRRR is the strongest single covariate for temperature, dew point,
  and wind. The pipeline's ability to beat HRRR comes mostly from the
  station anchoring and from the terrain features, not from any deep
  insight about the atmosphere. In regions and seasons where HRRR is
  itself biased (e.g. nocturnal cold pools in eastern Kentucky valleys),
  our analysis inherits some of that bias unless stations are nearby.
* Precipitation remains the hardest variable. The combination of MRMS
  as a covariate and CRPS-based diffusion training is the best result
  we have, but hourly precipitation totals at 500 m are inherently
  high-variance and we report wide uncertainty bands on them.
* Sentinel-2 L2A products are not available below cloud, so the
  climatological monthly NDVI fields are produced with cloud
  interpolation and may misrepresent unusual vegetation states (e.g.
  after a major flood or fire).
