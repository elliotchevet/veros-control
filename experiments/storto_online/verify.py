import sys,json
from pathlib import Path
import h5netcdf,numpy as np
r=Path(sys.argv[1]);errors={}
with h5netcdf.File(r/'nn_full/daily.nc') as a,h5netcdf.File(r/'nn_resumed/daily.nc') as b:
 for key in a.variables:
  x,y=a[key][:],b[key][:]
  np.testing.assert_allclose(x,y,rtol=1e-10,atol=1e-10,err_msg=key)
  errors[key]=float(np.max(abs(x-y)))
 assert np.max(abs(a['qns_nn'][:][0]))==0
 assert np.max(abs(a['qns_nn'][:][1:]))>0
 assert np.max(abs(a['qns_restoring_applied'][:]))==0
for model in ('nn_full','nn_resumed','baseline','nudging'):
 with h5netcdf.File(r/model/'daily.nc') as f:
  assert len(f.dimensions['day'])==3
  for key in f.variables:assert np.isfinite(f[key][:]).all(),(model,key)
with np.load(r/'nn_full/final_surface.npz') as a,np.load(r/'nn_resumed/final_surface.npz') as b:
 for key in a.files:np.testing.assert_allclose(a[key],b[key],rtol=1e-10,atol=1e-10,err_msg=key)
with h5netcdf.File(r/'nn_full/daily.nc') as a,h5netcdf.File(r/'baseline/daily.nc') as b:
 for key in ('sst','sss','qns_applied','salt_flux_applied'):
  np.testing.assert_allclose(a[key][0],b[key][0],rtol=1e-10,atol=1e-10,err_msg='First day must be identical: '+key)
report={'restart':'PASS','baseline_first_24h':'PASS','nn_active_after_24h':'PASS','heat_restoring_off':'PASS','finite_72h_all_cases':'PASS','daily_max_abs_errors':errors}
(r/'validation.json').write_text(json.dumps(report,indent=2)+'\n')
print('ONLINE PREFLIGHT: PASS',flush=True)
