#!/bin/bash
#SBATCH --account=mee
#SBATCH --partition=Mee_Commun_CPU
#SBATCH --qos=commun_long
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=12:00:00
set -euo pipefail
run=$1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
/Odyssey/private/e25cheve/miniconda3/envs/veros/bin/python "$run/source/veros_control/offline/dataset.py" "$run/teacher/daily.nc" "$run/dataset"
