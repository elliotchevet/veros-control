import importlib.util
from pathlib import Path
import tempfile
import unittest
import numpy as np
import h5netcdf
spec=importlib.util.spec_from_file_location('daily',Path(__file__).with_name('daily.py'))
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)

class DailyTests(unittest.TestCase):
    def test_partial_day_restart_and_range(self):
        with tempfile.TemporaryDirectory() as td:
            paths=[Path(td)/x for x in ('full.nc','resume.nc')]
            for path in paths:
                rec=m.DailyRecorder(path,[0,1],[0,1],np.ones((2,2)),2000)
                for h in range(48):
                    if path==paths[1] and h==17:
                        rec.checkpoint();rec=m.DailyRecorder(path,[0,1],[0,1],np.ones((2,2)),2000,True)
                    rec.add(h,{'sst':np.full((2,2),h),'mld':np.full((2,2),100-h),
                        'qns_restoring_applied':np.full((2,2),-h)},
                        {'sst':'degC','mld':'m','qns_restoring_applied':'W m-2'})
                rec.checkpoint()
            with h5netcdf.File(paths[0]) as a,h5netcdf.File(paths[1]) as b:
                for key in a.variables:np.testing.assert_array_equal(a[key][:],b[key][:])
                np.testing.assert_array_equal(a['sst'][:,0,0],[11.5,35.5])
                np.testing.assert_array_equal(a['sst_range'][:,0,0],[23,23])
                np.testing.assert_array_equal(a['mld_range'][:,0,0],[23,23])

    def test_reject_invalid_sample_and_clock(self):
        with tempfile.TemporaryDirectory() as td:
            r=m.DailyRecorder(Path(td)/'a.nc',[0],[0],np.ones((1,1)),2000)
            with self.assertRaises(ValueError):r.add(1,{'sst':np.zeros((1,1))},{'sst':'degC'})
            with self.assertRaises(ValueError):r.add(0,{'sst':np.full((1,1),np.nan)},{'sst':'degC'})

if __name__=='__main__':unittest.main()
