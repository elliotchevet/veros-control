import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import h5netcdf
import jax
import numpy as np
import full_fit as full
from dataset import FEATURES, FIELDS, TARGETS, example_days
from fit import statistics, load_model, infer


class SmallDataset:
    def __init__(self, path):
        with np.load(path) as z:
            self.arrays = {k: z[k].copy() for k in ('train_x', 'train_y', 'validation_x', 'validation_y')}
        self.stats = statistics(self.arrays['train_x'], self.arrays['train_y'])
        self.signature = 'small-test-fixture'
        self.counts = {fold: len(self.arrays[fold + '_y']) for fold in ('train', 'validation')}

    def batches(self, fold, size, rng=None):
        x, y = self.arrays[fold+'_x'], self.arrays[fold+'_y']
        ids = np.arange(len(y)) if rng is None else rng.permutation(len(y))
        for start in range(0, len(y), size):
            yield x[ids[start:start+size]], y[ids[start:start+size]]


class FullFitTests(unittest.TestCase):
    def test_exact_resume_and_streaming_metrics(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td); rng = np.random.default_rng(42)
            x = rng.normal(size=(73, len(FEATURES))); v = rng.normal(size=(37, len(FEATURES)))
            path = root/'small.npz'
            np.savez(path, train_x=x, train_y=3*x[:,0]+10, validation_x=v, validation_y=3*v[:,0]+10)
            with patch.object(full, 'Dataset', SmallDataset):
                whole = full.train(path, root/'whole', epochs=3, batch_size=16, width=8)
                full.train(path, root/'resumed', epochs=1, batch_size=16, width=8)
                resumed = full.train(path, root/'resumed', epochs=3, batch_size=16, width=8, resume=True)
                self.assertEqual(whole['history'], resumed['history'])
                self.assertEqual(whole['rng'], resumed['rng'])
                self.assertEqual(whole['best_epoch'], resumed['best_epoch'])
                for a,b in zip(jax.tree_util.tree_leaves(whole['params']), jax.tree_util.tree_leaves(resumed['params'])):
                    np.testing.assert_array_equal(a,b)
                for a,b in zip(jax.tree_util.tree_leaves(whole['optimizer']), jax.tree_util.tree_leaves(resumed['optimizer'])):
                    np.testing.assert_array_equal(a,b)
                with self.assertRaises(ValueError):
                    full.train(path, root/'resumed', epochs=4, batch_size=16, width=8, lr=1e-3, resume=True)
            params, stats, metadata = load_model(root/'whole/last.npz')
            prediction = infer(params, stats, v)
            expected = np.sqrt(np.mean((prediction-(3*v[:,0]+10))**2))
            self.assertAlmostEqual(expected, whole['history'][-1]['validation_rmse_W_m2'], places=5)
            self.assertEqual(metadata['epoch'],3)

    def test_finalized_loader_and_exclusions(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td); path=root/'daily.nc'; n=21*360
            with h5netcdf.File(path,'w') as f:
                f.dimensions={'day':n,'lon':2,'lat':1}
                f.create_variable('time',('day',),data=np.arange(n)+.5).attrs['units']='days since 2000-01-01'
                f.create_variable('wet_mask',('lon','lat'),data=[[1],[0]])
                f.create_variable('lon',('lon',),data=[0,90]);f.create_variable('lat',('lat',),data=[30])
                for name in FIELDS+TARGETS:
                    f.create_variable(name,('day','lon','lat'),data=np.broadcast_to(np.arange(n)[:,None,None],(n,2,1)))
            days=example_days(n)
            with (root/'examples.csv').open('w',newline='') as stream:
                writer=csv.writer(stream);writer.writerow(['day_index','next_day_index','split','wet_examples'])
                writer.writerows((d,d+1,fold,1) for d,fold in days)
            metadata=dict(source=str(path),calendar='360_day',normalization_years=[2003,2016],
                inputs=dict(names=list(FEATURES),mean=[0.]*21,std=[1.]*21),
                targets=dict(names=list(TARGETS),mean=[0.,0.],std=[1.,1.]),
                split_examples={fold:sum(f==fold for _,f in days) for fold in ('train','validation','test')})
            (root/'normalization.json').write_text(json.dumps(metadata))
            data=full.Dataset(root)
            iterator=data.batches('train',16);x,y=next(iterator);iterator.close()
            self.assertEqual(x.shape,(1,21));self.assertEqual(y[0],1080.5)
            self.assertTrue(all(2003<=2000+d//360<=2016 for d in data.days['train']))
            with self.assertRaises(ValueError):next(data.batches('test',16))
            (root/'normalization.json').unlink()
            with patch.object(full.h5netcdf,'File',side_effect=AssertionError('Must not open active teacher')):
                with self.assertRaises(FileNotFoundError):full.Dataset(root)

    def test_padding_and_nonfinite(self):
        stats=(np.zeros(21),np.ones(21),0.,1.)
        x,y,m=full.normalized_batch(np.ones((3,21)),np.ones(3),stats,8)
        self.assertEqual(m.sum(),3);self.assertEqual(x[3:].sum(),0)
        with self.assertRaises(ValueError):full.normalized_batch(np.full((3,21),np.nan),np.ones(3),stats,8)

if __name__=='__main__':unittest.main()
