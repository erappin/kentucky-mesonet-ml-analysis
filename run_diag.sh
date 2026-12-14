#!/usr/bin/env bash
source "/home/pythoneric/miniforge3/etc/profile.d/conda.sh"
conda activate mesonet-interp
cd ~/mesonet_interpolation
torchrun --standalone --nproc_per_node=2 \
    scripts/predict_diffusion_loo.py --variable air_temperature --use-hrrr \
    --year 2024 --n-ensemble 8 --n-steps 16 --stride 96
