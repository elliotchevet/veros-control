"""Causal rolling predictors and pointwise heat-flux inference for Storto runs."""
import hashlib
from pathlib import Path
import numpy as np
from .dataset import FIELDS, FEATURES, TARGETS

HOURLY = tuple(k for k in FIELDS if not k.endswith('_range'))


def rolling_features(buffer, lon, lat, end_hour):
    if buffer.shape != (24, len(lon), len(HOURLY)):
        raise ValueError('Expected 24 hourly samples at every wet cell')
    mean = buffer.mean(axis=0)
    columns = []
    for key in FIELDS:
        if key.endswith('_range'):
            columns.append(np.ptp(buffer[:, :, HOURLY.index(key.removesuffix('_range'))], axis=0))
        else:
            columns.append(mean[:, HOURLY.index(key)])
    phase = 2*np.pi*((end_hour/24)%360)/360
    columns += [np.sin(np.deg2rad(lon)), np.cos(np.deg2rad(lon)), lat,
                np.full(len(lon),np.sin(phase)), np.full(len(lon),np.cos(phase))]
    result = np.stack(columns,axis=-1)
    if not np.isfinite(result).all():raise ValueError('Nonfinite rolling predictors')
    return result


def corrected_fluxes(fields, temperature, wet, nn_flux):
    """Replace heat restoring and rebuild the shared ice gate before applying fluxes."""
    q = fields['qns_era5'] + nn_flux
    gate = wet * ((temperature > -1.8) | (q > 0))
    result = dict(fields)
    result.update(qns_restoring=np.zeros_like(q), qns_restoring_applied=np.zeros_like(q),
                  qns_nn=nn_flux*wet, qns_nn_applied=nn_flux*gate,
                  qns_applied=q*gate, surface_flux_mask=gate.astype(float),
                  salt_flux_restoring_applied=fields['salt_flux_restoring']*gate,
                  salt_flux_applied=(fields['salt_flux_era5']+fields['salt_flux_restoring'])*gate,
                  qsw_applied=fields['qsw_era5']*gate)
    return result


class OnlineFlux:
    def __init__(self, checkpoint, wet, lon, lat, restart=None):
        from .fit import load_model
        self.params,self.stats,meta = load_model(checkpoint)
        if list(meta['features']) != list(FEATURES) or meta['target'] != TARGETS[0]:
            raise ValueError('Unexpected neural flux checkpoint schema')
        self.sha256 = hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest()
        self.wet = np.asarray(wet,dtype=bool)
        longitude,latitude=np.meshgrid(lon,lat,indexing='ij')
        self.lon,self.lat=longitude[self.wet],latitude[self.wet]
        self.buffer=np.zeros((24,int(self.wet.sum()),len(HOURLY)))
        self.hour=0;self.held=np.zeros(self.wet.shape);self.last_inference=-1
        if restart:
            with np.load(restart,allow_pickle=False) as z:
                if str(z['checkpoint_sha256']) != self.sha256:raise ValueError('NN checkpoint changed on resume')
                if z['buffer'].shape != self.buffer.shape or z['held'].shape != self.held.shape:
                    raise ValueError('Online restart grid changed')
                self.buffer=z['buffer'].copy();self.held=z['held'].copy()
                self.hour=int(z['hour']);self.last_inference=int(z['last_inference'])
                if not np.isfinite(self.buffer).all() or not np.isfinite(self.held).all():raise ValueError('Invalid online restart')

    def flux(self, hour):
        if hour != self.hour:raise ValueError('Predictor clock mismatch')
        if hour>=24 and hour%3==0:
            from .fit import infer
            x=rolling_features(self.buffer,self.lon,self.lat,hour)
            pred=[]
            for i in range(0,len(x),1024):
                batch=x[i:i+1024];padded=np.zeros((1024,len(FEATURES)))
                padded[:len(batch)]=batch
                pred.append(infer(self.params,self.stats,padded)[:len(batch)])
            values=np.concatenate(pred)
            if not np.isfinite(values).all():raise FloatingPointError('Nonfinite NN heat flux')
            self.held=np.zeros(self.wet.shape);self.held[self.wet]=values
            self.last_inference=hour
            print(f'NN_INFERENCE hour={hour} history=[{hour-24},{hour}) mean={values.mean():.6g} min={values.min():.6g} max={values.max():.6g} W/m2',flush=True)
        return self.held

    def observe(self, hour, fields):
        if hour != self.hour:raise ValueError('Predictor sample clock mismatch')
        values=np.stack([fields[k][self.wet] for k in HOURLY],axis=-1)
        if not np.isfinite(values).all():raise ValueError('Nonfinite hourly predictors')
        self.buffer[hour%24]=values;self.hour+=1

    def arrays(self):
        return dict(buffer=self.buffer,held=self.held,hour=self.hour,last_inference=self.last_inference,checkpoint_sha256=self.sha256)
