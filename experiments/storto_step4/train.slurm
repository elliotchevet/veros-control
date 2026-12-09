#!/bin/bash
#SBATCH --account=mee
#SBATCH --partition=Mee_Commun_CPU
#SBATCH --qos=commun_short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=8G
#SBATCH --time=01:00:00
set -euo pipefail
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cpu PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
run=$1
/Odyssey/private/e25cheve/miniconda3/envs/veros/bin/python "$run/source/fit.py" "$run/subset.npz" "$run/fit" --epochs 20
