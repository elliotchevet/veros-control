"""Build a small, independent heat-flux preflight dataset from closed teacher output."""
import argparse
import json
from pathlib import Path
import h5netcdf
import numpy as np
from dataset import FEATURES, example_days, read_example


def build(daily, output, days_per_split=12, cells=1024, seed=7):
    output=Path(output)
    if output.exists():raise FileExistsError(output)
    if days_per_split<1 or cells<1:raise ValueError('Positive sample sizes required')
    rng=np.random.default_rng(seed);arrays={}
    with h5netcdf.File(daily,'r') as f:
        if str(f['time'].attrs['units'])!='days since 2000-01-01':raise ValueError('Expected teacher origin 2000')
        n=len(f.dimensions['day']);np.testing.assert_array_equal(f['time'][:],np.arange(n)+.5)
        candidates=example_days(n)
        wet=f['wet_mask'][:]>0
        chosen=np.sort(rng.choice(int(wet.sum()),min(cells,int(wet.sum())),replace=False))
        for fold in ('train','validation'):
            # Fixed early years: no later validation years or independent test data.
            eligible=[day for day,split in candidates if split==fold and
                      (2003<=2000+day//360<=2005 if fold=='train' else 2000+day//360 in (2001,2002))]
            if len(eligible)<days_per_split:raise ValueError(f'Not enough completed {fold} days')
            selected=np.asarray(eligible)[np.linspace(0,len(eligible)-1,days_per_split,dtype=int)]
            xs,ys=[],[]
            for day in selected:
                x,y=read_example(f,int(day));xs.append(x[chosen]);ys.append(y[chosen,0])
            arrays[fold+'_x']=np.concatenate(xs)
            arrays[fold+'_y']=np.concatenate(ys)
            arrays[fold+'_days']=selected
        arrays['wet_indices']=chosen
    metadata={'purpose':'pipeline_preflight_not_production','source':str(Path(daily).resolve()),
              'features':FEATURES,'target':'qns_restoring_applied','target_units':'W m-2',
              'target_alignment':'mean of day d and d+1','seed':seed,
              'normalization':'fitted by trainer on this small training subset only',
              'sampling':'same uniformly sampled wet cells at evenly spaced eligible days; no area weighting',
              'independent_test_used':False}
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open('xb') as stream:np.savez_compressed(stream,**arrays,metadata=json.dumps(metadata))
    print(json.dumps({'subset':str(output),'train_examples':len(arrays['train_y']),
                      'validation_examples':len(arrays['validation_y'])}),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('daily');p.add_argument('output')
    p.add_argument('--days-per-split',type=int,default=12);p.add_argument('--cells',type=int,default=1024)
    a=p.parse_args();build(a.daily,a.output,a.days_per_split,a.cells)
