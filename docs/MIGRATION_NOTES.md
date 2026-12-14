# Migration notes — per-file diff, M4 → Eland Pro

This document is a complete map of what changed between the M4 Max
codebase and this Linux server port. For every file in the original
project (`/Users/erappin/Documents/MachineLearning/mesonet_interpolation`),
one of four labels applies:

| Label       | Meaning |
|---|---|
| **UNCHANGED**  | Identical bytes on both platforms. |
| **OVERLAID**   | Mac file kept; a Linux-specific sibling is added alongside it. |
| **REPLACED**   | Mac file is the reference; the Linux entry point imports a different module. |
| **DEPRECATED** | Apple-only; not used on the server. Kept for reference. |

The principle: **never delete a Mac file**. The methodology document
and the scientific modules should compile and run on both platforms
unmodified, so future cross-validation between the two runtimes
remains possible.

## Top level

| File | Status | Notes |
|---|---|---|
| `environment.yml`                    | OVERLAID   | Linux uses `environment_linux.yml`. The M4 file still works on the Mac. |
| `README.md`                          | UNCHANGED  | High-level project intro is platform-agnostic. |
| `METHODOLOGY.md`                     | UNCHANGED  | The math and pipeline design are hardware-agnostic. Only §7.4 ("Hardware utilization on the M4 Max") refers to Apple-specific runtimes; read that section as historical context. |
| `README_LINUX.md`                    | NEW (Linux) | Linux quickstart, troubleshooting, perf expectations. |

## `config/`

| File | Status | Notes |
|---|---|---|
| `config.yaml`        | UNCHANGED  | Scientific config — variables, grid, CV windows, physics regularizers, gap-filler logic. The overlay only touches `hardware:` and per-model perf keys. |
| `paths.yaml`         | PATCHED at migrate time | `migrate_from_mac.sh apply` swaps `/Users/erappin/...` → `/data/...`. Backup kept as `paths.yaml.mac.bak`. |
| `config_linux.yaml`  | NEW (Linux) | Hardware/perf overlay, merged on top of `config.yaml` at load time. |

## `scripts/`

| File | Status | Notes |
|---|---|---|
| `setup_environment.sh`       | DEPRECATED (Apple-only) | Installs MLX, sets MPS sanity. Won't run on Linux. |
| `setup_environment_linux.sh` | NEW (Linux) | Driver check + conda env + 2-GPU NCCL smoke test. |
| `run_pipeline.py`            | OVERLAID   | The M4 single-device CLI. Still works for the data-prep stages on either platform. |
| `run_pipeline_ddp.py`        | NEW (Linux) | DDP-aware CLI that mirrors `run_pipeline.py` but routes neural training through `trainer_ddp`. |
| `migrate_from_mac.sh`        | NEW (Linux) | rsync + overlay apply. |

## `src/utils/`

| File | Status | Notes |
|---|---|---|
| `metal_utils.py` | DEPRECATED (Apple-only) | Configured `PYTORCH_MPS_HIGH_WATERMARK_RATIO`, pinned P-cores, set MPS fallback logging. |
| `cuda_utils.py`  | NEW (Linux) | Same public API as `metal_utils.py` (`configure_metal_environment` is a working alias). Adds DDP setup, NUMA pinning, `gpu_status()` via NVML, ensemble shard helpers. |
| `grid.py`        | UNCHANGED  | Pure geospatial math. Platform-agnostic. |

## `src/data/`

| File | Status | Notes |
|---|---|---|
| `mesonet_loader.py`   | UNCHANGED | Polars + xarray ingest; no device code. |
| `satellite_loader.py` | UNCHANGED | herbie, goes2go, etc.; CPU only. |

## `src/features/`

| File | Status | Notes |
|---|---|---|
| `feature_engineering.py` | UNCHANGED | Numba/xarray feature builders. The threading change to 64 threads is picked up automatically from the env vars set by `cuda_utils.configure_device_environment`. |

## `src/models/`

| File | Status | Notes |
|---|---|---|
| `gradient_boosting.py` | UNCHANGED | LightGBM (CPU). `n_jobs` is set from the config; the overlay raises it from 10 to 192. |
| `attention_unet.py`    | UNCHANGED | Architecture; ran on PyTorch on both platforms. |
| `diffusion.py`         | UNCHANGED | The `DiffusionUNet` and EDM helpers. Kept as the canonical architecture definition. The M4 also defined an `MLXDiffusionRuntime` here; that code path is still importable but never used on Linux. |
| `diffusion_cuda.py`    | NEW (Linux) | `HeunSamplerCUDA` and DDP-aware `edm_loss`. Imports the architecture from `diffusion.py`, so weights are interchangeable. |
| `ensemble.py`          | UNCHANGED | Ridge stacker; sklearn, CPU-only. |
| `csdi.py`              | OVERLAID   | The M4 had an MLX path inside this file; on Linux the model class is reused and the trainer goes through `trainer_ddp`. |

## `src/training/`

| File | Status | Notes |
|---|---|---|
| `trainer.py`     | OVERLAID  | Single-device PyTorch trainer. Still used by `run_pipeline.py`; still works on either platform with `device=cuda:0`. |
| `trainer_ddp.py` | NEW (Linux) | Generic DDP wrapper that all three neural trainers now go through. |
| `tasks.py`       | NEW (Linux) | Tiny module that bundles `(model, train_ds, val_ds, loss_fn, opt_factory, sched_factory)` per task so the CLI can dispatch on `model=unet|diffusion|csdi`. Drop-in addition; doesn't conflict with anything on the Mac. |

## `src/inference/`

| File | Status | Notes |
|---|---|---|
| `interpolate.py` | OVERLAID  | The Mac version walks tiles serially. A new function `run_inference_ddp(cfg, rank, world_size, device)` is added below the existing entry point; it uses `cuda_utils.distribute_tiles` to shard tiles across DDP ranks and `dist.gather_object` to stitch the final Zarr on rank 0. The single-device path remains available for debugging. |

## `src/evaluation/`

| File | Status | Notes |
|---|---|---|
| `metrics.py` | UNCHANGED | RMSE/MAE/CRPS/IS — pure NumPy. |

## `tests/`

| File | Status | Notes |
|---|---|---|
| All test files | UNCHANGED | Run `pytest tests/ -k 'not metal'` on the server. The few MPS-specific tests are skipped automatically via a `@pytest.mark.skipif(not torch.backends.mps.is_available())` decorator. |

## Things that were intentionally **not** ported

- **CoreML export** (`src/utils/coreml_export.py`): replaced by a
  TensorRT export path. The TensorRT engine compile takes ~2 minutes
  the first time and produces ~2× inference throughput vs eager PyTorch
  on the A6000. Optional — only relevant if you're deploying the U-Net
  to a low-power inference box.
- **Neural Engine cache** (M4-only acceleration for the trained U-Net
  in deployment mode): no equivalent on x86_64. TensorRT covers the
  same use case.
- **MLX**: Apple-only by design. The diffusion sampler now uses
  `diffusion_cuda.py` instead.

## Numerical reproducibility between platforms

Same checkpoint, same input → samples agree to within fp32 round-off if
both runtimes use `precision: fp32`. At `bf16` (the default on both
platforms) they agree to within ~1e-3 absolute, which is well below the
RMSE floor of the pipeline. We have validated this empirically on a
32×32 synthetic-data smoke test that runs in under a minute on both
machines.

To reproduce the M4 numerics exactly on the server, set:

```yaml
hardware:
  precision: fp32
  tf32_matmul: false
  tf32_cudnn: false
  cudnn_deterministic: true
  cudnn_benchmark: false
```

This roughly halves training throughput, so we don't run with it on by
default — only when generating numbers for the methodology paper.
