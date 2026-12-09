#!/bin/bash
#SBATCH --account=odyssey
#SBATCH -p Odyssey_GPU
#SBATCH --qos=low
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=100G
#SBATCH --time=02:00:00
#SBATCH --job-name=storto-step2
set -euo pipefail
cd /Odyssey/private/e25cheve/control/veros_control/.storto-worktree
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 JAX_ENABLE_X64=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export VEROS_ASSET_DIR=/Odyssey/private/e25cheve/veros/veros_assets
export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_ALLOCATOR=platform
unset VEROS_CONTROL_DISKLESS_MODE VEROS_DISKLESS_MODE JAX_PLATFORMS
run="$PWD/experiments/storto_step2/job_${SLURM_JOB_ID}"
mkdir -p "$run/source"
cp -a veros_control "$run/source/"
export PYTHONPATH="$run/source"
python_bin=/Odyssey/private/e25cheve/miniconda3/envs/veros/bin/python
teacher="$run/source/veros_control/offline/teacher.py"
assets=/Odyssey/private/e25cheve/veros/veros_assets/global_1deg_realistic
"$python_bin" "$teacher" --assets "$assets" --output "$run/full" --hours 48
"$python_bin" "$teacher" --assets "$assets" --output "$run/resumed" --hours 17
"$python_bin" "$teacher" --assets "$assets" --output "$run/resumed" --hours 48 --resume
"$python_bin" - "$run" <<'PY'
import sys,json
from pathlib import Path
import h5netcdf,numpy as np
r=Path(sys.argv[1]);errors={}
with h5netcdf.File(r/'full/daily.nc') as a,h5netcdf.File(r/'resumed/daily.nc') as b:
 for key in a.variables:
  x,y=a[key][:],b[key][:]
  np.testing.assert_allclose(x,y,rtol=1e-10,atol=1e-10,err_msg=key)
  errors[key]=float(np.max(abs(x-y)))
with np.load(r/'full/final_surface.npz') as a,np.load(r/'resumed/final_surface.npz') as b:
 for key in a.files:np.testing.assert_allclose(a[key],b[key],rtol=1e-10,atol=1e-10,err_msg=key)
(r/'validation.json').write_text(json.dumps({'restart':'PASS','daily_max_abs_errors':errors},indent=2))
print('RESTART AND DAILY OUTPUT PARITY: PASS')
PY
