#!/bin/bash
#SBATCH --account=odyssey
#SBATCH --partition=Odyssey_GPU
#SBATCH --qos=low
#SBATCH --job-name=storto-full-fit
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --gres=gpu:a100:1
#SBATCH --time=24:00:00
set -euo pipefail
dataset=$(realpath "${1:?finalized dataset directory}")
run=$(realpath -m "${2:?new run directory}")
epochs=${3:-400}
mode=${4:-fresh}
[[ "$mode" == fresh || "$mode" == resume ]]
test -f "$dataset/normalization.json"
repo=/Odyssey/private/e25cheve/control/veros_control/.storto-worktree
args=()
if [[ "$mode" == fresh ]]; then
  mkdir "$run"
  cp -a "$repo/veros_control/offline" "$run/source"
  cp "$0" "$run/submitted_job.slurm"
else
  test -f "$run/fit/resume.pkl"
  args+=(--resume)
fi
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false
export XDG_CACHE_HOME="$run/cache"
mkdir -p "$XDG_CACHE_HOME"
/Odyssey/private/e25cheve/miniconda3/envs/veros/bin/python "$run/source/full_fit.py" \
  "$dataset" "$run/fit" --epochs "$epochs" --batch-size 1024 --lr 1e-4 "${args[@]}"
