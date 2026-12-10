#!/bin/bash
#SBATCH --account=odyssey
#SBATCH -p Odyssey_GPU
#SBATCH --qos=low
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=100G
#SBATCH --time=24:00:00
#SBATCH --job-name=storto-online-2019-2020
set -euo pipefail
run=$1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 JAX_ENABLE_X64=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export VEROS_ASSET_DIR=/Odyssey/private/e25cheve/veros/veros_assets
export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_ALLOCATOR=platform
unset VEROS_CONTROL_DISKLESS_MODE VEROS_DISKLESS_MODE JAX_PLATFORMS
export PYTHONPATH="$run/source"
python_bin=/Odyssey/private/e25cheve/miniconda3/envs/veros/bin/python
teacher="$run/source/veros_control/offline/teacher.py"
mode=$2
case "$mode" in baseline|nudging|nn) ;; *) exit 2 ;; esac
args=()
if [[ "$mode" == nn ]]; then args+=(--nn-checkpoint "$run/best.npz"); fi
if [[ -f "$run/$mode/checkpoint.json" ]]; then args+=(--resume); fi
"$python_bin" "$teacher" --assets "$VEROS_ASSET_DIR/global_1deg_realistic" \
  --start-year 2019 --hours 17280 --output "$run/$mode" --heat-mode "$mode" "${args[@]}"
