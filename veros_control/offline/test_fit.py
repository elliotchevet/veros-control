import csv
import json
from pathlib import Path
import tempfile
import unittest
import h5netcdf
import numpy as np
from dataset import FIELDS, FEATURES, TARGETS, read_example
from fit import statistics, train
from subset import build

class FitTests(unittest.TestCase):
    def test_feature_label_alignment(self):
        with tempfile.TemporaryDirectory() as td:
            with h5netcdf.File(Path(td)/'daily.nc','w') as f:
                f.dimensions={'day':2,'lon':2,'lat':1}
                f.create_variable('wet_mask',('lon','lat'),data=[[1],[0]])
                f.create_variable('lon',('lon',),data=[90,0]);f.create_variable('lat',('lat',),data=[30])
                for name in FIELDS+TARGETS:f.create_variable(name,('day','lon','lat'),data=np.array([[[2],[999]],[[6],[999]]]))
                x,y=read_example(f,0)
                self.assertEqual(x.shape,(1,21));np.testing.assert_array_equal(y,[[4,4]])
                np.testing.assert_array_equal(x[0,:16],np.full(16,2));self.assertAlmostEqual(x[0,16],1)
                self.assertAlmostEqual(x[0,-2],np.sin(2*np.pi/360))

    def test_train_fit_and_checkpoint(self):
        rng=np.random.default_rng(4)
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);x=rng.normal(size=(256,len(FEATURES)));v=rng.normal(size=(64,len(FEATURES)))
            y=3*x[:,0]-2*x[:,1]+20;vy=3*v[:,0]-2*v[:,1]+20
            meta={'features':FEATURES,'target':'qns_restoring_applied','purpose':'pipeline_preflight_not_production'}
            np.savez(root/'data.npz',train_x=x,train_y=y,validation_x=v,validation_y=vy,
                     train_days=[1080],validation_days=[360],metadata=json.dumps(meta))
            report=train(root/'data.npz',root/'fit',epochs=15,batch_size=64,width=16)
            self.assertEqual(report['checkpoint_reload'],'PASS')
            with (root/'fit/history.csv').open() as f:rows=list(csv.DictReader(f))
            self.assertLess(float(rows[-1]['train_mse_normalized']),float(rows[0]['train_mse_normalized']))
            with np.load(root/'fit/best.npz') as z:
                np.testing.assert_allclose(z['x_mean'],x.mean(0))
                self.assertAlmostEqual(float(z['y_mean']),y.mean())
            with self.assertRaises(FileExistsError):train(root/'data.npz',root/'fit',epochs=1)

    def test_small_subset_respects_years(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);n=2160
            with h5netcdf.File(root/'daily.nc','w') as f:
                f.dimensions={'day':n,'lon':2,'lat':1}
                f.create_variable('time',('day',),data=np.arange(n)+.5).attrs['units']='days since 2000-01-01'
                for name,data in [('lon',[0,1]),('lat',[0])]:f.create_variable(name,(name,),data=data)
                f.create_variable('wet_mask',('lon','lat'),data=[[1],[1]])
                for name in FIELDS+TARGETS:f.create_variable(name,('day','lon','lat'),data=np.broadcast_to(np.arange(n)[:,None,None],(n,2,1)))
            build(root/'daily.nc',root/'subset.npz',days_per_split=2,cells=1)
            with np.load(root/'subset.npz') as z:
                self.assertEqual(z['train_x'].shape,(2,21))
                self.assertTrue(np.all(z['train_days']>=1080));self.assertTrue(np.all(z['validation_days']<1080))
                np.testing.assert_allclose(z['train_y'],z['train_days']+.5)

if __name__=='__main__':unittest.main()
