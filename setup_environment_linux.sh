#!/usr/bin/env bash
# ---------------------------------------------------------------------------
#  setup_environment_linux.sh
#  ---------------------------------------------------------------------------
#  One-shot environment build for the LINUX SERVER port of the Kentucky
#  Mesonet Spatial Interpolation Pipeline.
#
#  Run from the repository root on the Eland Pro:
#      bash scripts/setup_environment_linux.sh
#
#  What this does:
#    1. Verifies the NVIDIA driver is present and >= 550 (CUDA 12.4 runtime).
#    2. Verifies BOTH RTX A6000 GPUs are visible to the OS.
#    3. Verifies miniforge / mamba is on PATH.
#    4. Creates (or updates) the `mesonet-interp` conda environment from
#       environment_linux.yml.
#    5. Generates a conda-lock lockfile (linux-64) for reproducibility.
#    6. Runs a sanity report that prints PyTorch CUDA availability, NCCL
#       version, per-GPU memory, and a quick two-GPU all-reduce smoke test.
#
#  Idempotent: rerunning updates the env in place rather than rebuilding.
# ---------------------------------------------------------------------------

set -euo pipefail

ENV_NAME="mesonet-interp"
ENV_FILE="environment_linux.yml"
LOCK_FILE="conda-lock-linux.yml"
MIN_DRIVER_MAJOR=550
EXPECTED_GPU_COUNT=2

# --------------------------------------------------------------------------- #
#  0. Helpers                                                                 #
# --------------------------------------------------------------------------- #
red()    { printf '\033[31m%s\033[0m\n' "$*"; }
green()  { printf '\033[32m%s\033[0m\n' "$*"; }
yellow() { printf '\033[33m%s\033[0m\n' "$*"; }
hr()     { printf -- '----------------------------------------------------------\n'; }

# --------------------------------------------------------------------------- #
#  1. NVIDIA driver check                                                     #
# --------------------------------------------------------------------------- #
hr; echo "Step 1: NVIDIA driver"
if ! command -v nvidia-smi >/dev/null 2>&1; then
    red "ERROR: nvidia-smi not found on PATH."
    cat <<'EOF'
You need to install the NVIDIA driver (>= 550) before this script can
continue. On Ubuntu 22.04 LTS:

    sudo apt update
    sudo apt install -y ubuntu-drivers-common
    sudo ubuntu-drivers install nvidia:550   # or `autoinstall`
    sudo reboot

After reboot, rerun this script.
EOF
    exit 1
fi

DRIVER_VERSION="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -n1)"
DRIVER_MAJOR="${DRIVER_VERSION%%.*}"
if (( DRIVER_MAJOR < MIN_DRIVER_MAJOR )); then
    red "ERROR: NVIDIA driver ${DRIVER_VERSION} is older than required ${MIN_DRIVER_MAJOR}.xx"
    echo "       CUDA 12.4 runtime needs driver >= ${MIN_DRIVER_MAJOR}."
    exit 1
fi
green "Driver: ${DRIVER_VERSION} (OK)"

# --------------------------------------------------------------------------- #
#  2. GPU count check                                                         #
# --------------------------------------------------------------------------- #
hr; echo "Step 2: GPU inventory"
GPU_COUNT="$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l)"
if (( GPU_COUNT != EXPECTED_GPU_COUNT )); then
    yellow "WARNING: expected ${EXPECTED_GPU_COUNT} GPUs, found ${GPU_COUNT}."
    yellow "         Pipeline will still run, but multi-GPU DDP needs both."
fi

nvidia-smi --query-gpu=index,name,memory.total,compute_cap --format=csv

# --------------------------------------------------------------------------- #
#  3. Conda / mamba                                                           #
# --------------------------------------------------------------------------- #
hr; echo "Step 3: conda / mamba"
if ! command -v mamba >/dev/null 2>&1 && ! command -v conda >/dev/null 2>&1; then
    red "ERROR: neither 'mamba' nor 'conda' is on PATH."
    echo  "Install miniforge:"
    echo  "    curl -L -o miniforge.sh https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh"
    echo  "    bash miniforge.sh -b -p \$HOME/miniforge3"
    echo  "    eval \"\$(\$HOME/miniforge3/bin/conda shell.bash hook)\""
    echo  "    conda init bash"
    exit 1
fi
if command -v mamba >/dev/null 2>&1; then
    SOLVER="mamba"
else
    SOLVER="conda"
fi
green "Using solver: ${SOLVER}"

# --------------------------------------------------------------------------- #
#  4. Environment create / update                                             #
# --------------------------------------------------------------------------- #
hr; echo "Step 4: environment build"
if ${SOLVER} env list | awk '{print $1}' | grep -qx "${ENV_NAME}"; then
    echo "Updating existing environment '${ENV_NAME}'..."
    ${SOLVER} env update -n "${ENV_NAME}" -f "${ENV_FILE}" --prune
else
    echo "Creating new environment '${ENV_NAME}'..."
    ${SOLVER} env create -n "${ENV_NAME}" -f "${ENV_FILE}"
fi

# Activate for the remainder of this script.
# shellcheck disable=SC1091
source "$(${SOLVER} info --base)/etc/profile.d/conda.sh"
conda activate "${ENV_NAME}"

# --------------------------------------------------------------------------- #
#  5. Lockfile                                                                #
# --------------------------------------------------------------------------- #
hr; echo "Step 5: lockfile"
if command -v conda-lock >/dev/null 2>&1; then
    conda-lock -f "${ENV_FILE}" -p linux-64 --lockfile "${LOCK_FILE}"
    green "Wrote ${LOCK_FILE}"
else
    yellow "conda-lock not on PATH; skipping lockfile generation."
fi

# --------------------------------------------------------------------------- #
#  6. Sanity report                                                           #
# --------------------------------------------------------------------------- #
hr; echo "Step 6: sanity report"
python - <<'PY'
import platform, sys, os
print(f"Python   : {sys.version.split()[0]} ({platform.machine()})")
print(f"Host     : {platform.node()}  ({platform.platform()})")

# ----- Core ML stack -----
try:
    import torch
    print(f"PyTorch  : {torch.__version__}  (CUDA build: {torch.version.cuda})")
    print(f"cuDNN    : {torch.backends.cudnn.version()}")
    print(f"NCCL     : {torch.cuda.nccl.version() if torch.cuda.is_available() else 'n/a'}")
    print(f"CUDA OK  : {torch.cuda.is_available()}")
    print(f"GPU count: {torch.cuda.device_count()}")
    for i in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(i)
        mem_gb = props.total_memory / (1024**3)
        print(f"  GPU {i}: {props.name}  sm_{props.major}{props.minor}  {mem_gb:.1f} GB")
    # BF16 capability (Ampere and newer = yes)
    print(f"BF16 sup : {torch.cuda.is_bf16_supported() if torch.cuda.is_available() else 'n/a'}")
    # TF32 — enable for FP32 matmul/conv (huge speedup on A6000)
    torch.set_float32_matmul_precision("high")
    print("TF32     : enabled (matmul precision = 'high')")
except Exception as e:
    print(f"PyTorch  : NOT WORKING ({e})")
    sys.exit(1)

# ----- Two-GPU smoke test: all-reduce -----
if torch.cuda.device_count() >= 2:
    import torch.multiprocessing as mp
    def _worker(rank, world):
        import torch.distributed as dist
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        os.environ.setdefault("MASTER_PORT", "29500")
        dist.init_process_group("nccl", rank=rank, world_size=world)
        t = torch.ones(1, device=f"cuda:{rank}") * (rank + 1)
        dist.all_reduce(t)
        if rank == 0:
            assert int(t.item()) == sum(range(1, world + 1)), "all_reduce result wrong"
            print(f"NCCL test: all_reduce on {world} GPUs OK (sum={int(t.item())})")
        dist.destroy_process_group()
    try:
        mp.spawn(_worker, args=(2,), nprocs=2, join=True)
    except Exception as e:
        print(f"NCCL test: FAILED ({e})")

# ----- Other key packages -----
for pkg in ["lightgbm", "xarray", "zarr", "rioxarray", "herbie", "goes2go",
            "polars", "numba", "lightning", "diffusers", "tensorrt"]:
    try:
        mod = __import__(pkg)
        print(f"{pkg:11s}: {getattr(mod, '__version__', '?')}")
    except ImportError:
        print(f"{pkg:11s}: NOT INSTALLED")

# ----- CPU / memory inventory -----
import multiprocessing
print(f"CPU cores: {multiprocessing.cpu_count()} (logical)")
try:
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemTotal:"):
                kb = int(line.split()[1])
                print(f"RAM      : {kb/1024/1024:.1f} GB")
                break
except Exception:
    pass
PY

hr
green "Environment '${ENV_NAME}' is ready."
echo  "Activate it with:    conda activate ${ENV_NAME}"
echo  ""
echo  "Next:  bash scripts/migrate_from_mac.sh   # pull project from M4"
echo  "       torchrun --standalone --nproc_per_node=2 scripts/run_pipeline_ddp.py train"
