"""Hourly samples -> restartable daily statistics (no learned model)."""
from pathlib import Path
import json
import h5netcdf
import numpy as np

class DailyRecorder:
    def __init__(self, path, lon, lat, wet, start_year, resume=False, checkpoint_path=None):
        self.path=Path(path); self.wet=np.asarray(wet,dtype=bool)
        self.start_year=int(start_year); self.hour=0; self.count=0
        self.sums={}; self.minimum={}; self.maximum={}
        if resume:
            with np.load(checkpoint_path or self.path.with_suffix('.accumulator.npz'),allow_pickle=False) as z:
                self.hour=int(z['hour']); self.count=int(z['count'])
                if int(z['start_year'])!=start_year: raise ValueError('Restart year mismatch')
                for name in z.files:
                    if name.startswith('sum__'):self.sums[name[5:]]=z[name]
                    if name.startswith('min__'):self.minimum[name[5:]]=z[name]
                    if name.startswith('max__'):self.maximum[name[5:]]=z[name]
            with h5netcdf.File(self.path,'a') as f:
                days=len(f.dimensions['day'])
                if days<self.hour//24:raise ValueError('Output predates checkpoint')
                if days>self.hour//24:
                    if checkpoint_path is None:raise ValueError('Recorder and NetCDF restart disagree')
                    # Only discard uncheckpointed output; the same hours will be recomputed.
                    f.resize_dimension('day',self.hour//24)
        else:
            with h5netcdf.File(self.path,'x') as f:
                f.dimensions={'day':None,'lon':len(lon),'lat':len(lat)}
                for name,value,dim in [('lon',lon,('lon',)),('lat',lat,('lat',)),('wet_mask',wet,('lon','lat'))]:
                    f.create_variable(name,dim,data=np.asarray(value,dtype=float))
                f.create_variable('time',('day',),dtype='f8').attrs.update(units=f'days since {start_year}-01-01',calendar='360_day')
                f.attrs.update(sample_timing='Hourly left endpoints, before the tracer step',
                    daily_target='Daily mean of applied restoring flux; two-day centered labels are built later',
                    flux_sign='Heat positive warms; salt positive salinifies; freshwater positive freshens')

    def add(self, hour, fields, units):
        if hour!=self.hour: raise ValueError(f'Expected hour {self.hour}, got {hour}')
        if self.sums and self.sums.keys()!=fields.keys(): raise ValueError('Predictor list changed')
        for name,value in fields.items():
            value=np.asarray(value,dtype=float)
            if value.shape!=self.wet.shape or not np.isfinite(value[self.wet]).all():
                raise ValueError(f'Invalid wet-cell sample: {name}')
            value=np.where(self.wet,value,0.)
            self.sums[name]=self.sums.get(name,0.)+value
            if name in ('sst','mld'):
                self.minimum[name]=np.minimum(self.minimum.get(name,value),value)
                self.maximum[name]=np.maximum(self.maximum.get(name,value),value)
        self.hour+=1;self.count+=1
        if self.count==24:
            with h5netcdf.File(self.path,'a') as f:
                day=self.hour//24-1; f.resize_dimension('day',day+1);f['time'][day]=day+.5
                values={k:v/24 for k,v in self.sums.items()}
                values.update({k+'_range':self.maximum[k]-v for k,v in self.minimum.items()})
                for name,value in values.items():
                    if name not in f.variables:
                        v=f.create_variable(name,('day','lon','lat'),dtype='f8',compression='gzip',compression_opts=1)
                        v.attrs['units']=units[name.removesuffix('_range')]
                    f[name][day]=value
            self.count=0;self.sums={};self.minimum={};self.maximum={}

    def checkpoint(self, path=None):
        path=Path(path) if path is not None else self.path.with_suffix('.accumulator.npz'); tmp=path.with_suffix('.tmp.npz')
        np.savez(tmp,hour=self.hour,count=self.count,start_year=self.start_year,
                 **{'sum__'+k:v for k,v in self.sums.items()},
                 **{'min__'+k:v for k,v in self.minimum.items()},
                 **{'max__'+k:v for k,v in self.maximum.items()})
        tmp.replace(path)


def check_fluxes(fields, wet):
    """Independent physical-budget checks at the same pre-step sample time."""
    mask=fields['surface_flux_mask']
    for prefix in ('qns','salt_flux'):
        np.testing.assert_allclose(fields[prefix+'_applied'][wet],
            ((fields[prefix+'_era5']+fields[prefix+'_restoring'])*mask)[wet],rtol=1e-12,atol=1e-10)
        np.testing.assert_allclose(fields[prefix+'_restoring_applied'][wet],
            (fields[prefix+'_restoring']*mask)[wet],rtol=1e-12,atol=1e-10)
    np.testing.assert_allclose(fields['qns_restoring'][wet],40*(fields['target_sst']-fields['sst'])[wet],rtol=1e-12,atol=1e-10)
    np.testing.assert_allclose(fields['salt_flux_restoring'][wet],6.37e-6*(fields['target_sss']-fields['sss'])[wet],rtol=1e-12,atol=1e-12)
    np.testing.assert_allclose(fields['salt_flux_era5'][wet],(-fields['freshwater_era5']*fields['sss'])[wet],rtol=1e-12,atol=1e-12)
    np.testing.assert_allclose(fields['qns_era5'][wet],
        (fields['longwave']+fields['latent']+fields['sensible'])[wet],rtol=1e-12,atol=1e-10)
    np.testing.assert_allclose(fields['freshwater_era5'][wet],
        (fields['precipitation']+fields['evaporation'])[wet],rtol=1e-12,atol=1e-15)
