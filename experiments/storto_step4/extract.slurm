#!/bin/bash
#SBATCH --account=mee
#SBATCH --partition=Mee_Commun_CPU
#SBATCH --qos=commun_short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:15:00
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
run=$1
teacher=$2
/Odyssey/private/e25cheve/miniconda3/envs/veros/bin/python "$run/source/subset.py" "$teacher/daily.nc" "$run/subset.npz"
