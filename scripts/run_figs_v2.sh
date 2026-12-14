#!/usr/bin/env bash
# Redraw Paper B Figs. 2 to 6 at print size (CPU only, under a minute).
# Run from anywhere:  bash scripts/run_figs_v2.sh
# Writes figures/fig2_mean_spread_v3.{pdf,png} and figures/fig{3,4,5,6}_*_v2.{pdf,png};
# earlier figures are untouched. Log: figures/figs_v2.log
set -euo pipefail
cd ~/mesonet_interpolation
source ~/miniforge3/etc/profile.d/conda.sh
set +u; conda activate mesonet-interp; set -u
mkdir -p figures
exec > >(tee figures/figs_v2.log) 2>&1

echo "== script md5s (compare with the delivery note)"
md5sum scripts/make_fig2_v3.py scripts/make_figs_3to6_v2.py
python -c "import matplotlib; print('matplotlib', matplotlib.__version__)"

echo "== Fig. 2"
python scripts/make_fig2_v3.py \
    --npz outputs/reports/field_members_air_temperature_2025-02-07T00.npz \
    --out figures/fig2_mean_spread_v3.pdf

echo "== Figs. 3 to 6"
python scripts/make_figs_3to6_v2.py

echo "== outputs"
md5sum figures/fig2_mean_spread_v3.png figures/fig3_rank_histograms_v2.png \
       figures/fig4_spread_skill_v2.png figures/fig5_coverage_v2.png figures/fig6_frontier_v2.png
echo "done"
