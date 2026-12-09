#!/bin/bash
#SBATCH --account=odyssey
#SBATCH --partition=Odyssey_GPU
#SBATCH --qos=low
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=100G
#SBATCH --time=24:00:00
set -euo pipefail
run=$1
hours=$2
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 JAX_ENABLE_X64=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export VEROS_ASSET_DIR=/Odyssey/private/e25cheve/veros/veros_assets
export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_ALLOCATOR=platform
export PYTHONPATH="$run/source"
unset VEROS_CONTROL_DISKLESS_MODE VEROS_DISKLESS_MODE JAX_PLATFORMS
resume=()
if [[ -f "$run/teacher/checkpoint.json" ]]; then resume=(--resume); fi
printf 'TEACHER job=%s target_hours=%s resume=%s\n' "$SLURM_JOB_ID" "$hours" "${resume[*]}"
/Odyssey/private/e25cheve/miniconda3/envs/veros/bin/python "$run/source/veros_control/offline/teacher.py" \
 --assets /Odyssey/private/e25cheve/veros/veros_assets/global_1deg_realistic \
 --output "$run/teacher" --start-year 2000 --hours "$hours" "${resume[@]}"
