#!/usr/bin/env bash
# ---------------------------------------------------------------------------
#  migrate_from_mac.sh
#  ---------------------------------------------------------------------------
#  Copy the working M4 Max project to the Eland Pro and overlay the
#  Linux-specific files from this port directory.
#
#  Two modes:
#
#    LOCAL  (run ON the Mac):
#      Pushes /Users/erappin/Documents/MachineLearning/mesonet_interpolation
#      to the server, then SSHes in to apply the overlay.
#          bash migrate_from_mac.sh push <user>@<server> [dest_path]
#
#    SERVER (run ON the Eland Pro):
#      Pulls the project from a previously-rsynced staging dir and
#      applies the overlay in place.
#          bash migrate_from_mac.sh apply [project_dir]
#
#  What gets overlaid (Linux-only files that replace or sit beside the
#  Mac originals):
#
#      environment_linux.yml         (alongside environment.yml)
#      scripts/setup_environment_linux.sh
#      scripts/run_pipeline_ddp.py
#      config/config_linux.yaml      (alongside config.yaml)
#      src/utils/cuda_utils.py       (alongside metal_utils.py)
#      src/models/diffusion_cuda.py  (alongside diffusion.py)
#      src/training/trainer_ddp.py   (alongside trainer.py)
#      docs/STORAGE.md
#      docs/MIGRATION_NOTES.md
#      README_LINUX.md
#
#  The original M4 files are NOT deleted — they remain as the reference
#  implementation. The Linux entry points import the CUDA modules
#  instead of the Metal ones.
# ---------------------------------------------------------------------------

set -euo pipefail

MAC_PROJECT_DEFAULT="/Users/erappin/Documents/MachineLearning/mesonet_interpolation"
SERVER_DEFAULT="/home/pythoneric/mesonet_interpolation"
OVERLAY_ROOT="$(cd "$(dirname "$0")/.." && pwd)"   # this port directory

red()   { printf '\033[31m%s\033[0m\n' "$*"; }
green() { printf '\033[32m%s\033[0m\n' "$*"; }
hr()    { printf -- '----------------------------------------------------------\n'; }

usage() {
    cat <<EOF
Usage:
  bash migrate_from_mac.sh push <user>@<server>[:port] [dest_path]
  bash migrate_from_mac.sh apply [project_dir]
  bash migrate_from_mac.sh dryrun <user>@<server> [dest_path]

Examples:
  # From the Mac, push to the server at the default location:
  bash migrate_from_mac.sh push erappin@eland.wku.edu

  # From the Mac, dry-run first to see what would change:
  bash migrate_from_mac.sh dryrun erappin@eland.wku.edu

  # On the server, after the rsync, apply the overlay in place:
  bash migrate_from_mac.sh apply /home/erappin/mesonet_interpolation
EOF
}

cmd="${1:-}"
case "${cmd}" in
    push|dryrun)
        target="${2:-}"
        dest="${3:-${SERVER_DEFAULT}}"
        if [[ -z "${target}" ]]; then usage; exit 1; fi
        if [[ ! -d "${MAC_PROJECT_DEFAULT}" ]]; then
            red "Mac project not found at ${MAC_PROJECT_DEFAULT}"
            exit 1
        fi

        RSYNC_FLAGS=(-azP --delete \
            --exclude '.git' --exclude '__pycache__' --exclude '.DS_Store' \
            --exclude 'checkpoints/*.pt' \
            --exclude 'data/cache' \
            --exclude '*.zarr' \
            --exclude '*.parquet')
        if [[ "${cmd}" == "dryrun" ]]; then
            RSYNC_FLAGS+=(--dry-run --itemize-changes)
        fi

        hr; green "rsync ${MAC_PROJECT_DEFAULT}/ -> ${target}:${dest}/"
        rsync "${RSYNC_FLAGS[@]}" \
              "${MAC_PROJECT_DEFAULT}/" "${target}:${dest}/"

        hr; green "rsync overlay ${OVERLAY_ROOT}/ -> ${target}:${dest}/"
        rsync "${RSYNC_FLAGS[@]}" \
              "${OVERLAY_ROOT}/" "${target}:${dest}/"

        if [[ "${cmd}" == "push" ]]; then
            hr; green "Applying overlay on server..."
            ssh "${target%%:*}" "bash ${dest}/scripts/migrate_from_mac.sh apply ${dest}"
        fi
        ;;

    apply)
        proj="${2:-${SERVER_DEFAULT}}"
        if [[ ! -d "${proj}" ]]; then
            red "Project dir ${proj} not found."
            exit 1
        fi
        cd "${proj}"

        hr; green "Verifying overlay files in ${proj}"
        REQUIRED=(
            "environment_linux.yml"
            "config/config_linux.yaml"
            "scripts/setup_environment_linux.sh"
            "scripts/run_pipeline_ddp.py"
            "src/utils/cuda_utils.py"
            "src/models/diffusion_cuda.py"
            "src/training/trainer_ddp.py"
            "README_LINUX.md"
        )
        missing=0
        for f in "${REQUIRED[@]}"; do
            if [[ ! -f "$f" ]]; then
                red "  MISSING: $f"
                missing=$((missing + 1))
            else
                green "  OK:      $f"
            fi
        done
        if (( missing > 0 )); then
            red "Overlay incomplete (${missing} missing). Aborting."
            exit 1
        fi

        hr; green "Making scripts executable"
        chmod +x scripts/*.sh scripts/*.py 2>/dev/null || true

        hr; green "Removing macOS resource forks (._* files)"
        find . -name "._*" -type f -delete 2>/dev/null || true

        hr; green "Patching paths.yaml for server filesystem"
        # Sed-replace the Mac-style /Users/erappin/... paths with /data/...
        # Only if paths.yaml exists and still contains the Mac path.
        if [[ -f config/paths.yaml ]] && grep -q "/Users/erappin" config/paths.yaml; then
            cp config/paths.yaml config/paths.yaml.mac.bak
            sed -i.tmp \
                -e 's|/Users/erappin/Documents/MachineLearning/Interpolation/KYmesDATAnew|/data/mesonet/KYmesDATAnew|g' \
                -e 's|/Users/erappin/Documents/MachineLearning/mesonet_interpolation/data|/data/mesonet|g' \
                -e 's|/Users/erappin/Documents/MachineLearning/mesonet_interpolation/outputs|/data/outputs|g' \
                -e 's|/Users/erappin/Documents/MachineLearning/mesonet_interpolation/checkpoints|/data/checkpoints|g' \
                config/paths.yaml
            rm -f config/paths.yaml.tmp
            green "  patched config/paths.yaml (backup at config/paths.yaml.mac.bak)"
        fi

        hr; green "Migration complete. Next steps:"
        cat <<'EOF'
  1. Build the conda environment:
        bash scripts/setup_environment_linux.sh

  2. Activate it:
        conda activate mesonet-interp

  3. Verify both GPUs are visible:
        python -c "import torch; print(torch.cuda.device_count(), [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])"

  4. Edit config/paths.yaml if your data lives somewhere other than /data/.

  5. Smoke test the dual-GPU training path:
        torchrun --standalone --nproc_per_node=2 scripts/run_pipeline_ddp.py train model=unet epochs=1

  6. Full training (background):
        nohup torchrun --standalone --nproc_per_node=2 \
            scripts/run_pipeline_ddp.py train model=unet \
            > /data/outputs/logs/unet_train.log 2>&1 &
EOF
        ;;

    *)
        usage; exit 1 ;;
esac
