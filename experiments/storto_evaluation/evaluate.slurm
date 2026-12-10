#!/bin/bash
#SBATCH --account=odyssey
#SBATCH --partition=Odyssey_GPU
#SBATCH --qos=low
#SBATCH --job-name=storto-test-2019-2020
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --gres=gpu:a100:1
#SBATCH --time=01:00:00
set -euo pipefail
run=$1
export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export MPLCONFIGDIR="$run/matplotlib"
mkdir -p "$MPLCONFIGDIR"
repo=/Odyssey/private/e25cheve/control/veros_control/.storto-worktree
/Odyssey/private/e25cheve/miniconda3/envs/veros/bin/python "$run/source/evaluate.py" \
 "$repo/experiments/storto_dataset/run_20261207_170828/dataset" \
 "$run/best.npz" "$run/results"
