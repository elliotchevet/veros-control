"""Index five-day column examples and fit normalization on training years only."""
import argparse
import csv
import json
from pathlib import Path
import h5netcdf
import numpy as np
if __package__:
    from .inputs import gap_intervals
else:
    from inputs import gap_intervals

FIELDS=('sst','sss','ssh','mld','heat_content','salt_content','sst_range','mld_range',
        'tau_x','tau_y','latent','sensible','longwave','qsw_era5','precipitation','evaporation')
FEATURES=FIELDS+('sin_lon','cos_lon','latitude','sin_season','cos_season')
TARGETS=('qns_restoring_applied','salt_flux_restoring_applied')

def split(year):
    if 2003<=year<=2016:return 'train'
    if year in (2001,2002,2017,2018):return 'validation'
    if year in (2019,2020):return 'test'
    return 'excluded'

def example_days(n_days,start_year=2000):
    return [(d,split(start_year+d//360)) for d in range(0,n_days-1,5)
            if split(start_year+d//360)!='excluded'
            and split(start_year+d//360)==split(start_year+(d+1)//360)
            and not any(d < end and d+1 >= begin for begin,end in gap_intervals(start_year))]

class Moments:
    def __init__(self):self.n=0;self.mean=None;self.m2=None
    def add(self,x):
        if not np.isfinite(x).all():raise ValueError('Nonfinite training examples')
        count=len(x);mean=x.mean(axis=0);m2=((x-mean)**2).sum(axis=0)
        if self.n==0:self.n=count;self.mean=mean;self.m2=m2;return
        delta=mean-self.mean; total=self.n+count
        self.m2+=m2+delta**2*self.n*count/total
        self.mean+=delta*count/total;self.n=total
    def result(self,names):
        sd=np.sqrt(self.m2/self.n)
        return {'count':self.n,'names':list(names),'mean':self.mean.tolist(),
                'std':np.where(sd>0,sd,1.).tolist(),'constant':[names[i] for i in np.flatnonzero(sd==0)]}

def read_example(f, day, wet=None, static=None):
    """One day's wet columns and its two-day applied-flux labels."""
    if wet is None:wet=f['wet_mask'][:]>0
    if static is None:
        lon,lat=np.meshgrid(f['lon'][:],f['lat'][:],indexing='ij')
        static=[np.sin(np.deg2rad(lon[wet])),np.cos(np.deg2rad(lon[wet])),lat[wet]]
    phase=2*np.pi*((day+1)%360)/360
    columns=[f[k][day][wet] for k in FIELDS]+static+[np.full(wet.sum(),np.sin(phase)),np.full(wet.sum(),np.cos(phase))]
    x=np.stack(columns,axis=-1)
    y=np.stack([.5*(f[k][day][wet]+f[k][day+1][wet]) for k in TARGETS],axis=-1)
    if not np.isfinite(x).all() or not np.isfinite(y).all():raise ValueError(f'Nonfinite example day {day}')
    return x,y

def build(daily,output):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    if (output/'normalization.json').exists():raise FileExistsError('Dataset already finalized')
    with h5netcdf.File(daily,'r') as f:
        if str(f['time'].attrs['units'])!='days since 2000-01-01':raise ValueError('Expected 2000 origin')
        n=len(f.dimensions['day'])
        if n!=21*360:raise ValueError(f'Incomplete teacher: {n} / 7560 days')
        np.testing.assert_array_equal(f['time'][:],np.arange(n)+.5)
        wet=f['wet_mask'][:]>0;npwet=int(wet.sum())
        lon,lat=np.meshgrid(f['lon'][:],f['lat'][:],indexing='ij')
        static=[np.sin(np.deg2rad(lon[wet])),np.cos(np.deg2rad(lon[wet])),lat[wet]]
        mx,my=Moments(),Moments();counts={key:0 for key in ('train','validation','test')}
        with (output/'examples.csv').open('w',newline='') as stream:
            writer=csv.writer(stream);writer.writerow(['day_index','next_day_index','year','model_month','model_day','split','wet_examples'])
            for day,fold in example_days(n):
                year=2000+day//360;month=day%360//30+1;dom=day%30+1
                writer.writerow([day,day+1,year,month,dom,fold,npwet]);counts[fold]+=npwet
                x,y=read_example(f,day,wet,static)
                if fold=='train':mx.add(x);my.add(y)
        result={'source':str(Path(daily).resolve()),'calendar':'360_day','sample_stride_days':5,
                'normalization_years':[2003,2016],'inputs':mx.result(FEATURES),'targets':my.result(TARGETS),
                'split_examples':counts,'target_alignment':'0.5 * (daily applied restoring[d] + daily applied restoring[d+1])',
                'excluded_years':[2000], 'excluded_day_intervals':gap_intervals(), 'wet_grid_order':'C-order of (lon,lat) wet_mask; one row per wet cell',
                'input_policy':'Raw ERA5 and simulated state only; no GLORYS targets, restoring, applied totals or ice gate'}
        tmp=output/'normalization.tmp.json';tmp.write_text(json.dumps(result,indent=2));tmp.replace(output/'normalization.json')
        print(json.dumps({'status':'DATASET_READY','examples':counts,'training_days':mx.n//npwet}),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('daily');p.add_argument('output');a=p.parse_args();build(a.daily,a.output)
