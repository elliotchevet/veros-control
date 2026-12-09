import importlib.util
from pathlib import Path
import tempfile
import unittest
import numpy as np
import h5netcdf

def load(name):
    spec=importlib.util.spec_from_file_location(name,Path(__file__).with_name(name+'.py'))
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod
m=load('dataset');d=load('daily');c=load('checkpoints')
class DatasetTests(unittest.TestCase):
    def test_splits(self):
        rows=m.example_days(7560)
        self.assertEqual({s:sum(f==s for _,f in rows) for s in ('train','validation','test')},
                         {'train':984,'validation':288,'test':132})
        for day,fold in rows:
            self.assertEqual(day%5,0);self.assertEqual(m.split(2000+(day+1)//360),fold)
            self.assertNotEqual(2000+day//360,2000)
            self.assertFalse(any(day < end and day+1 >= begin for begin,end in m.gap_intervals()))
    def test_moments(self):
        x=np.arange(35,dtype=float).reshape(7,5);a=m.Moments();a.add(x[:3]);a.add(x[3:])
        r=a.result(list('abcde'));np.testing.assert_allclose(r['mean'],x.mean(0));np.testing.assert_allclose(r['std'],x.std(0))
    def test_builder_never_fits_on_held_out_years(self):
        import json
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);path=root/'daily.nc';n=7560
            values=np.array([1. if m.split(2000+d//360)=='train' else 1e6 for d in range(n)])
            with h5netcdf.File(path,'w') as f:
                f.dimensions={'day':n,'lon':1,'lat':1}
                f.create_variable('time',('day',),data=np.arange(n)+.5).attrs['units']='days since 2000-01-01'
                for name in ('lon','lat'):f.create_variable(name,(name,),data=np.zeros(1))
                f.create_variable('wet_mask',('lon','lat'),data=np.ones((1,1)))
                for name in m.FIELDS+m.TARGETS:f.create_variable(name,('day','lon','lat'),data=values[:,None,None])
            m.build(path,root/'dataset')
            stats=json.loads((root/'dataset/normalization.json').read_text())
            self.assertEqual(stats['inputs']['count'],984)
            self.assertEqual(stats['inputs']['mean'][0],1.)
            self.assertEqual(stats['targets']['mean'],[1.,1.])

    def test_checkpoint_recovers_unpublished_output(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);rec=d.DailyRecorder(root/'daily.nc',[0],[0],np.ones((1,1)),2000)
            for hour in range(17):rec.add(hour,{'sst':np.array([[hour]])},{'sst':'degC'})
            c.save_checkpoint(root,{'time':np.array(17*3600)},rec)
            for hour in range(17,30):rec.add(hour,{'sst':np.array([[hour]])},{'sst':'degC'})
            checkpoint=c.resolve_checkpoint(root)
            rec=d.DailyRecorder(root/'daily.nc',[0],[0],np.ones((1,1)),2000,True,checkpoint/'accumulator.npz')
            self.assertEqual(rec.hour,17)
            for hour in range(17,48):rec.add(hour,{'sst':np.array([[hour]])},{'sst':'degC'})
            with h5netcdf.File(root/'daily.nc') as f:np.testing.assert_array_equal(f['sst'][:,0,0],[11.5,35.5])
if __name__=='__main__':unittest.main()
