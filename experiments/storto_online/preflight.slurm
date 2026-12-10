#!/bin/bash
#SBATCH --account=odyssey
#SBATCH -p Odyssey_GPU
#SBATCH --qos=low
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=100G
#SBATCH --time=02:00:00
#SBATCH --job-name=storto-online-check
set -euo pipefail
run=$1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 JAX_ENABLE_X64=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export VEROS_ASSET_DIR=/Odyssey/private/e25cheve/veros/veros_assets
export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_ALLOCATOR=platform
unset VEROS_CONTROL_DISKLESS_MODE VEROS_DISKLESS_MODE JAX_PLATFORMS
export PYTHONPATH="$run/source"
python_bin=/Odyssey/private/e25cheve/miniconda3/envs/veros/bin/python
teacher="$run/source/veros_control/offline/teacher.py"
assets="$VEROS_ASSET_DIR/global_1deg_realistic"
common=(--assets "$assets" --start-year 2019)
"$python_bin" "$teacher" "${common[@]}" --output "$run/nn_full" --hours 72 --heat-mode nn --nn-checkpoint "$run/best.npz"
"$python_bin" "$teacher" "${common[@]}" --output "$run/nn_resumed" --hours 17 --heat-mode nn --nn-checkpoint "$run/best.npz"
"$python_bin" "$teacher" "${common[@]}" --output "$run/nn_resumed" --hours 29 --resume --heat-mode nn --nn-checkpoint "$run/best.npz"
"$python_bin" "$teacher" "${common[@]}" --output "$run/nn_resumed" --hours 72 --resume --heat-mode nn --nn-checkpoint "$run/best.npz"
"$python_bin" "$teacher" "${common[@]}" --output "$run/baseline" --hours 72 --heat-mode baseline
"$python_bin" "$teacher" "${common[@]}" --output "$run/nudging" --hours 72
"$python_bin" "$run/verify.py" "$run"
