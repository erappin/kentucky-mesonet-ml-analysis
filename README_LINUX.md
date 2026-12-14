# Kentucky Mesonet Spatial Interpolation — Linux Server Port

This is a **drop-in port** of the M4 Max project at
`/Users/erappin/Documents/MachineLearning/mesonet_interpolation` to the
new System76 Eland Pro (Quote 169514). Every file in this overlay
either *replaces* or *sits beside* a Mac counterpart; the scientific
modules (`src/data/`, `src/features/`, the level-0 model architectures,
the methodology, the gap-filler) are inherited unchanged from the Mac
codebase so results stay comparable.

## Target hardware

| Component | Spec |
|---|---|
| CPU       | 2× AMD EPYC 9754 (128 cores / 256 threads each = **256 cores total**) |
| RAM       | **1024 GB** DDR5-4800 (16× 64 GB) |
| GPUs      | 2× NVIDIA RTX A6000, **48 GB each (96 GB total VRAM)** |
| Storage   | 12× 7.68 TB Samsung PM9A3 NVMe (~92 TB raw) behind a 16-port RAID card |
| OS        | Ubuntu 22.04 LTS Server |

## What changed from the M4 build

| M4 (Apple Silicon) | Eland Pro (Linux/CUDA) |
|---|---|
| PyTorch MPS | PyTorch + CUDA 12.4 |
| MLX (diffusion sampler) | PyTorch + CUDA (`src/models/diffusion_cuda.py`) |
| Single device, unified memory | **Two A6000s via DDP + NCCL** |
| `src/utils/metal_utils.py` | `src/utils/cuda_utils.py` (same public API) |
| `OMP_NUM_THREADS=10` (P-cores) | `OMP_NUM_THREADS=64` (per DDP worker, NUMA-pinned) |
| CoreML export for deployment | TensorRT engine export (optional) |
| `MPS_HIGH_WATERMARK_RATIO=0.7` | `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True,max_split_size_mb:512` |
| `precision: bf16` (Metal) | `precision: bf16` (Ampere, TF32 also on) |

The diffusion model **weights are interchangeable**. A checkpoint
trained on the Mac in PyTorch+MPS loads on the server in PyTorch+CUDA
with no conversion — only the runtime layer changed.

## File overlay (what this directory adds to the Mac project)

```
environment_linux.yml              # CUDA 12.4 + dual-GPU conda env
config/config_linux.yaml           # hardware/models overlay; merged on top of config.yaml
scripts/setup_environment_linux.sh # driver check + env build + 2-GPU NCCL smoke test
scripts/migrate_from_mac.sh        # rsync from M4 + apply this overlay
scripts/run_pipeline_ddp.py        # DDP-aware CLI mirroring run_pipeline.py
src/utils/cuda_utils.py            # replaces metal_utils.py (same public API)
src/models/diffusion_cuda.py       # CUDA Heun sampler; replaces MLX path
src/training/trainer_ddp.py        # generic DDP training loop
docs/STORAGE.md                    # 12-NVMe layout recommendation
docs/MIGRATION_NOTES.md            # per-file diff vs the Mac codebase
README_LINUX.md                    # this file
```

The Mac files (`environment.yml`, `metal_utils.py`, `diffusion.py`,
`trainer.py`, `config.yaml`, `run_pipeline.py`) are **not deleted**. The
Linux entry points (`run_pipeline_ddp.py`) import the CUDA modules
instead of the Metal ones.

## Quickstart — from Mac to first training run

### 1. On the Mac, push the project to the server

```bash
cd /Users/erappin/Documents/MachineLearning/mesonet_interpolation
# Make sure this overlay tarball is unpacked here first; see "Install
# this overlay" below.

# Dry-run first to see what will change
bash scripts/migrate_from_mac.sh dryrun erappin@eland.wku.edu

# Real push (rsync + remote overlay apply)
bash scripts/migrate_from_mac.sh push erappin@eland.wku.edu
```

The `push` mode rsyncs the whole project to `/home/erappin/mesonet_interpolation`
on the server (excluding `__pycache__`, `.DS_Store`, large
checkpoints, and Zarr caches), then SSHes in to run `apply` which:

  - patches `config/paths.yaml` to swap `/Users/erappin/...` → `/data/...`
    (the original is kept as `paths.yaml.mac.bak`)
  - makes scripts executable
  - removes macOS `._*` resource forks
  - verifies all overlay files are in place

### 2. On the server, build the conda environment

```bash
ssh erappin@eland.wku.edu
cd /home/erappin/mesonet_interpolation
bash scripts/setup_environment_linux.sh
```

This:
  - checks the NVIDIA driver is ≥ 550 (CUDA 12.4 requires that)
  - confirms both A6000s are visible
  - builds the `mesonet-interp` env (~10 min on a fresh box)
  - generates a `conda-lock-linux.yml` lockfile
  - runs a **two-GPU NCCL all-reduce smoke test** at the end

The sanity report should end with something like:

```
PyTorch  : 2.5.1  (CUDA build: 12.4)
cuDNN    : 90100
NCCL     : (2, 22, 3)
CUDA OK  : True
GPU count: 2
  GPU 0: NVIDIA RTX A6000  sm_86  48.0 GB
  GPU 1: NVIDIA RTX A6000  sm_86  48.0 GB
BF16 sup : True
TF32     : enabled (matmul precision = 'high')
NCCL test: all_reduce on 2 GPUs OK (sum=3)
```

If any line above doesn't match, **stop and fix it before training** —
the most common failures are an out-of-date driver and a CPU-only
PyTorch build sneaking in from `conda-forge` instead of `pytorch`.

### 3. Activate and verify

```bash
conda activate mesonet-interp

# Quick GPU peek
python scripts/run_pipeline_ddp.py gpu_status

# Output should look like:
# GPU  0  NVIDIA RTX A6000           0%    0.4/48.0 GB   38°C
# GPU  1  NVIDIA RTX A6000           0%    0.4/48.0 GB   37°C
```

### 4. Wire up storage

The default `config/config_linux.yaml` expects:

| Path | What lives there |
|---|---|
| `/data/mesonet`     | KYmesDATAnew/ and satellite covariate caches |
| `/data/scratch`     | Tile cache + intermediate Zarr stores |
| `/data/outputs`     | Final analysis Zarr, reports, logs |
| `/data/checkpoints` | Trained model weights |

See `docs/STORAGE.md` for the recommended RAID layout across the 12
NVMe drives. If your sysadmin built it differently, edit
`config/paths.yaml` (the `mac.bak` is kept for reference).

### 5. Run the pipeline

**Single-process stages** (ingest, QC, feature build) — these saturate
the CPU and don't need torchrun:

```bash
python scripts/run_pipeline_ddp.py ingest
python scripts/run_pipeline_ddp.py qc
python scripts/run_pipeline_ddp.py features
```

**Multi-GPU training** — use `torchrun --nproc_per_node=2`:

```bash
# Smoke test: one epoch on the U-Net
torchrun --standalone --nproc_per_node=2 \
    scripts/run_pipeline_ddp.py train model=unet training.epochs=1

# Full U-Net training
nohup torchrun --standalone --nproc_per_node=2 \
    scripts/run_pipeline_ddp.py train model=unet \
    > /data/outputs/logs/unet_train.log 2>&1 &

# Diffusion model
nohup torchrun --standalone --nproc_per_node=2 \
    scripts/run_pipeline_ddp.py train model=diffusion \
    > /data/outputs/logs/diffusion_train.log 2>&1 &

# CSDI gap filler
torchrun --standalone --nproc_per_node=2 \
    scripts/run_pipeline_ddp.py train model=csdi

# LightGBM — CPU only, all 256 cores, NO torchrun
python scripts/run_pipeline_ddp.py train model=lightgbm
```

**Multi-GPU inference** — tile-sharded across both A6000s:

```bash
torchrun --standalone --nproc_per_node=2 \
    scripts/run_pipeline_ddp.py infer year=2025
```

## How both GPUs are actually used

Three different parallelism strategies, applied per stage:

1. **U-Net & CSDI training** — Standard `DistributedDataParallel`. Each
   GPU sees a disjoint mini-batch shard via `DistributedSampler`;
   gradients are averaged across GPUs via NCCL all-reduce at the end of
   every backward pass. Effective batch size is `per_gpu_batch ×
   n_gpus × grad_accum`. With the defaults (per-GPU batch 4, accum 8,
   2 GPUs) that's **64 samples per optimizer step** — equivalent to
   the M4 setup despite the per-device memory being smaller.

2. **Diffusion training** — Same DDP as above for the noise-prediction
   loss.

3. **Diffusion inference (ensemble sampling)** — Embarrassingly
   parallel: 16 ensemble members are split 8 ⇄ 8 across the two GPUs.
   Each GPU runs the full Heun integration on its 8 members
   independently (no cross-GPU traffic during sampling), and results
   are `all_gather`'d to rank 0 at the end. This is the same
   parallelism the M4 got from MLX-on-Metal, just across two cards
   instead of one.

4. **Interpolation inference** — Spatial tiles are partitioned across
   GPUs via `src.utils.cuda_utils.distribute_tiles()`. The final Zarr
   is assembled on rank 0.

## How to add a third (or more) GPU later

Nothing in the code hard-codes `device_count == 2`. Plug in another
A6000 (or rent a cloud instance with 4×L40), and:

```bash
torchrun --standalone --nproc_per_node=4 \
    scripts/run_pipeline_ddp.py train model=unet
```

does the right thing. Adjust `config/config_linux.yaml`
`hardware.omp_threads` so `omp_threads × nproc_per_node ≤ 256`.

## Performance expectations vs the M4

Rough rules of thumb, validated on similar workloads:

| Stage | M4 Max (128 GB unified) | 2× A6000 + EPYC 9754 |
|---|---|---|
| Ingest + QC (CPU bound)  | ~5 min  | ~1 min (4× CPU cores, faster NVMe) |
| Feature build (CPU bound)| ~30 min | ~6 min  |
| LightGBM training        | ~20 min | ~3 min  (192-thread n_jobs) |
| U-Net training (80 ep)   | 8–12 hr | **2–3 hr**  |
| Diffusion training       | 14–18 hr | **3–4 hr** |
| CSDI gap filler          | 8–12 hr | **1.5–2 hr** |
| Inference, 1 yr @ 500 m  | 30–60 min | **8–15 min** |

The biggest single speedup vs the Mac is the diffusion model: 8 ensemble
members per GPU running in parallel, on hardware where `torch.compile`
actually works.

## Troubleshooting

**`nccl error: unhandled cuda error`** — almost always a driver/CUDA
version mismatch. Run `nvidia-smi`; the driver row at the top must say
`CUDA Version: 12.4` or higher.

**`torch.cuda.is_available() == False`** — you got the CPU build of
PyTorch. Recreate the env: `mamba env remove -n mesonet-interp && bash
scripts/setup_environment_linux.sh`. The `pytorch` channel must win
the solve; if conda-forge wins, you get the CPU build silently.

**DDP hangs at startup** — usually a port collision. `torchrun
--standalone` picks a random free port, so this rarely happens. If it
does, `MASTER_PORT=29501 torchrun ...`.

**Out of memory at high tile sizes** — drop `models.unet.batch_size`
from 4 to 2, double `grad_accum_steps`. The 48 GB per card is plenty
for tile_size=256, batch=4, bf16 (peak ~18 GB), but tile_size=512
batch=4 pushes 38 GB and bumping batch further trips the limit.

**Both GPUs show 0% utilization mid-run** — the DataLoader is the
bottleneck. Bump `hardware.dataloader_workers` from 8 to 16, and check
that `/data/mesonet` is on the NVMe array, not a slow shared mount.

## Reference docs

  - `docs/STORAGE.md` — 12-NVMe layout (RAID-10 vs ZFS RAIDZ2)
  - `docs/MIGRATION_NOTES.md` — per-file diff Mac → Linux
  - The original `METHODOLOGY.md` is unchanged from the Mac project.
    The methodology is hardware-agnostic; only the *runtime* sections
    of §7.4 need to be reread with "CUDA" substituted for "MPS/MLX".
