"""Continuous GLORYS-nudged teacher; run as a script before importing Veros."""
import argparse
from datetime import datetime, timedelta
import json
from pathlib import Path
import sys
import numpy as np
import h5netcdf


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--assets',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--start-year',type=int,default=2000)
    p.add_argument('--hours',type=int,default=48,help='Total elapsed model hours, also when resuming')
    p.add_argument('--resume',action='store_true')
    p.add_argument('--heat-mode',choices=['nudging','baseline','nn'],default='nudging')
    p.add_argument('--nn-checkpoint',type=Path)
    p.add_argument('--device',choices=['cpu','gpu'],default='gpu')
    a=p.parse_args()
    if a.hours<=0: p.error('hours must be positive')
    if (a.heat_mode=='nn') != (a.nn_checkpoint is not None):p.error('NN mode requires --nn-checkpoint only')
    # Ensure this worktree is imported, not the installed research checkout.
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
    from veros import runtime_settings
    runtime_settings.backend='jax';runtime_settings.device=a.device
    runtime_settings.linear_solver='scipy_jax';runtime_settings.diskless_mode=False
    runtime_settings.use_io_threads=False
    from veros import veros_routine, time, tools
    from veros.core.operators import numpy as npx, update, at
    from veros.core.utilities import enforce_boundaries
    from veros.core import density
    from veros_control.setup.global_1deg_control.global_1deg_control import GlobalOneDegreeSetup
    from veros_control.setup.global_1deg_control.era5_sequence import ERA5Sequence, sequence_context
    from veros_control.core.surface_fluxes import SURFACE_FLUX_DIAGNOSTICS
    from veros_control.offline.daily import DailyRecorder, check_fluxes
    from veros_control.offline.checkpoints import save_checkpoint, resolve_checkpoint
    from veros_control.offline.inputs import glorys_timestamp, gap_neighbors, MISSING_MONTHS

    out=a.output.resolve();out.mkdir(parents=True,exist_ok=True)
    if not a.resume and any(out.iterdir()):raise FileExistsError('Use an empty output directory')
    origin=a.start_year
    # Include following year only if it is actually needed at the terminal month boundary.
    last_year=origin+(a.hours//8640)
    seq=ERA5Sequence(a.assets,origin,last_year)
    def path(year,month):return a.assets/f'GLORYS12_1deg_{year}{month:02d}_processed.nc'
    def read(year,month,name,surface=False):
        if surface and not path(year,month).exists():
            before,after=gap_neighbors(year,month)
            print(f'INTERPOLATED_TARGET missing={year}-{month:02d} variable={name} neighbors={before},{after}',flush=True)
            return .5*(read(*before,name,True)+read(*after,name,True))
        with h5netcdf.File(path(year,month)) as f:
            stamp=glorys_timestamp(f['time'])
            if stamp!=datetime(year,month,1):raise ValueError(f'Unexpected GLORYS timestamp {stamp}')
            value=np.asarray(f[name][0],dtype=float)
            if surface:value=value[-1]
            return value.T.copy()

    class Teacher(GlobalOneDegreeSetup):
        def _read_init(self,var):
            return npx.asarray(np.nan_to_num(read(origin,1,var),nan=0.)[...,None])

        def _read_restoring(self,var):
            return npx.asarray(np.nan_to_num(np.repeat(read(origin,1,var,True)[...,None],12,axis=-1),nan=0.))

        @veros_routine
        def set_initial_conditions(self,state):
            for name, maskname in [('thetao','maskT'),('so','maskT'),('uo','maskU'),('vo','maskV')]:
                raw=read(origin,1,name)
                wet=np.asarray(getattr(state.variables,maskname)[2:-2,2:-2])>0
                if not np.isfinite(raw[wet]).all():raise ValueError(f'Invalid initialized GLORYS {name}')
            super().set_initial_conditions(state)
            vs=state.variables
            # Loading during setup lets Veros derive EOS fields from the actual GLORYS state.
            for name in ('temp','salt','u','v','psi'):
                value=getattr(vs,name)
                value=update(value,at[...,2],value[...,0])
                setattr(vs,name,enforce_boundaries(value,state.settings.enable_cyclic_x))
            vs.forcing_time_shift=npx.asarray(0.)
            vs.ssh=vs.psi[...,0]/state.settings.grav
            for name,mask in [('temp',vs.maskT),('salt',vs.maskT),('u',vs.maskU),('v',vs.maskV)]:
                values=np.asarray(getattr(vs,name))[...,0]
                if not np.isfinite(values[np.asarray(mask)>0]).all():raise ValueError(f'Nonfinite initialized {name}')

        @veros_routine
        def set_diagnostics(self,state):
            # This short teacher uses the dedicated recorder; no large snapshots.
            for diagnostic in state.diagnostics.values():
                diagnostic.output_frequency=0;diagnostic.sampling_frequency=0
            state.diagnostics['averages'].output_variables=[]

        @veros_routine
        def set_forcing(self,state):
            vs=state.variables
            hour=int(round(float(vs.time)/3600))
            year=origin+hour//8640;month=hour%8640//720+1
            key=(year,month)
            if getattr(self,'month_key',None)!=key:
                loaded,index=seq.load_month(year,month)
                self.buffers=tuple(npx.asarray(v) for v in loaded);self.index=index
                following=(year+(month==12),month%12+1)
                self.targets={name:(read(year,month,name,True),read(*following,name,True)) for name in ('thetao','so')}
                self.month_key=key
                print(f'DATE year={year} month={month:02d} forcing={seq.path(year)} targets={path(year,month)} -> {path(*following)}',flush=True)
            alpha=(hour%720)/720
            self.target_now={name:(1-alpha)*pair[0]+alpha*pair[1] for name,pair in self.targets.items()}
            for name,var in [('thetao','t_star'),('so','s_star')]:
                target=self.target_now[name]
                wet=np.asarray(vs.maskT[2:-2,2:-2,-1])>0
                if not np.isfinite(target[wet]).all():raise ValueError('Nonfinite GLORYS target')
                target=np.where(wet,target,0.)
                value=update(getattr(vs,var),at[2:-2,2:-2,:],npx.asarray(target)[...,None])
                setattr(vs,var,enforce_boundaries(value,True))
            with sequence_context(self,self.buffers,self.index):
                super().set_forcing(state)
            if not getattr(self,'recording',False):return
            tau=int(vs.tau)
            t=np.asarray(vs.temp[2:-2,2:-2,:,tau]);s=np.asarray(vs.salt[2:-2,2:-2,:,tau])
            wet3=np.asarray(vs.maskT[2:-2,2:-2])>0;wet=wet3[...,-1]
            dz=np.asarray(vs.dzt);z=-np.asarray(vs.zt)
            # Density-threshold MLD predictor: 0.01 kg/m3 relative to nearest 10 m level.
            rho=np.asarray(density.get_rho(state,npx.asarray(s),npx.asarray(t),0.))
            ref=int(np.argmin(abs(z-10)))
            crossing=(rho-rho[...,ref,None]>=.01)&wet3&(z[None,None,:]>=z[ref])
            bottom=np.max(np.where(wet3,z,0.),axis=-1)
            mld=np.min(np.where(crossing,z,np.inf),axis=-1)
            mld=np.where(np.isfinite(mld),mld,bottom)
            fields={name:np.asarray(getattr(vs,name)[2:-2,2:-2]) for name in SURFACE_FLUX_DIAGNOSTICS}
            fields.update(sst=t[...,-1],sss=s[...,-1],ssh=np.asarray(vs.psi[2:-2,2:-2,tau])/state.settings.grav,
                heat_content=state.settings.rho_0*3991.86795711963*np.sum(t*dz*wet3,axis=-1),
                salt_content=state.settings.rho_0*np.sum(s*dz*wet3,axis=-1),mld=mld,
                target_sst=self.target_now['thetao'],target_sss=self.target_now['so'],
                tau_x=np.asarray(vs.surface_taux[2:-2,2:-2]),tau_y=np.asarray(vs.surface_tauy[2:-2,2:-2]))
            # Same interpolation as the solver, using only uncorrected ERA5 fields.
            (i,w1),(j,w2)=tools.get_periodic_interval(float(vs.time),360*86400,10800,2880)
            i=(i-self.index)%2880;j=(j-self.index)%2880
            for raw,name in [('str','longwave'),('slhf','latent'),('sshf','sensible'),('e','evaporation'),('tp','precipitation')]:
                from veros_control.setup.global_1deg_control.era5_sequence import VARIABLES
                b=self.buffers[VARIABLES.index(raw)]
                fields[name]=np.asarray((w1*b[...,i]+w2*b[...,j])/3600)
            check_fluxes(fields,wet)
            if a.heat_mode != 'nudging':
                from veros_control.offline.online import corrected_fluxes
                flux=self.online.flux(hour) if a.heat_mode=='nn' else np.zeros(wet.shape)
                fields=corrected_fluxes(fields,t[...,-1],wet,flux)
                rho_cp=state.settings.rho_0*3991.86795711963
                for name,key,scale in [('forc_temp_surface','qns_applied',rho_cp),('forc_salt_surface','salt_flux_applied',1.)]:
                    value=update(npx.zeros_like(getattr(vs,name)),at[2:-2,2:-2],npx.asarray(fields[key]/scale))
                    setattr(vs,name,enforce_boundaries(value,True))
                if state.settings.enable_tempsalt_sources:
                    source=npx.asarray(fields['qsw_applied'])[...,None]*vs.divpen_shortwave[None,None,:]*vs.maskT[2:-2,2:-2,:]/rho_cp
                    vs.temp_source=enforce_boundaries(update(npx.zeros_like(vs.temp_source),at[2:-2,2:-2,:],source),True)
                else:
                    fields['qsw_applied']=np.zeros_like(fields['qsw_applied'])
                for name in SURFACE_FLUX_DIAGNOSTICS:
                    value=update(npx.zeros_like(getattr(vs,name)),at[2:-2,2:-2],npx.asarray(fields[name]))
                    setattr(vs,name,enforce_boundaries(value,True))
                np.testing.assert_allclose(fields['qns_applied'],fields['qns_era5']*fields['surface_flux_mask']+fields['qns_nn_applied'],rtol=1e-12,atol=1e-10)
                np.testing.assert_allclose(np.asarray(vs.forc_temp_surface[2:-2,2:-2])*rho_cp,fields['qns_applied'],rtol=1e-12,atol=1e-10)
                if a.heat_mode=='nn':self.online.observe(hour,fields)
            self.pending=(hour,fields)

        @veros_routine
        def after_timestep(self,state):
            if not getattr(self,'recording',False):return
            vs=state.variables
            for name in ('temp','salt','u','v'):
                value=np.asarray(getattr(vs,name)[...,int(vs.taup1)])
                if not np.isfinite(value).all():raise RuntimeError(f'Nonfinite {name} at hour {float(vs.time)/3600}')
            if np.min(np.asarray(vs.salt[...,int(vs.taup1)]))<0:raise RuntimeError('Negative salinity')
            hour,fields=self.pending
            self.recorder.add(hour,fields,units)
            if (hour+1)%24==0:print(f'DAY complete={int((hour+1)/24)} sample_count=24 flux_budgets=PASS',flush=True)

    units={k:v[0] for k,v in SURFACE_FLUX_DIAGNOSTICS.items()}
    units.update(sst='degC',sss='g kg-1',ssh='m',mld='m',heat_content='J m-2',salt_content='g m-2',
        target_sst='degC',target_sss='g kg-1',tau_x='N m-2',tau_y='N m-2',
        longwave='W m-2',latent='W m-2',sensible='W m-2',evaporation='m s-1',precipitation='m s-1')
    units.update(qns_nn='W m-2',qns_nn_applied='W m-2')
    checkpoint=resolve_checkpoint(out) if a.resume and (out/'checkpoint.json').exists() else None
    restart_path=checkpoint/'state.npz' if checkpoint else out/'teacher.state.npz'
    sim=Teacher(override=dict(start_date=f'{origin}-01-01',baseline_model=True,
        disable_surface_restoring=False,correct_evaporation_sign=True,
        restart_input_filename='',restart_output_filename='',restart_frequency=0))
    sim.setup()
    vs=sim.state.variables
    if a.resume:
        # Preserve every array and its halos: native restarts omit transient fields.
        with np.load(restart_path,allow_pickle=False) as saved, vs.unlock():
            if set(saved.files)!=set(dict(vs.items())):raise ValueError('Restart variable schema changed')
            for name in saved.files:
                current=getattr(vs,name)
                if current.shape!=saved[name].shape or current.dtype!=saved[name].dtype:
                    raise ValueError(f'Restart shape/dtype mismatch: {name}')
                setattr(vs,name,npx.asarray(saved[name]))
    lon=np.asarray(vs.xt[2:-2]);lat=np.asarray(vs.yt[2:-2]);wet=np.asarray(vs.maskT[2:-2,2:-2,-1])>0
    with h5netcdf.File(path(origin,1)) as f:
        np.testing.assert_allclose(f['lon'][:],lon);np.testing.assert_allclose(f['lat'][:],lat)
        np.testing.assert_allclose(f['zt'][:],np.asarray(vs.zt))
    np.testing.assert_allclose(seq.coordinates[0],lon);np.testing.assert_allclose(seq.coordinates[1],lat)
    import hashlib
    nn_sha=hashlib.sha256(a.nn_checkpoint.read_bytes()).hexdigest() if a.nn_checkpoint else None
    audit={'heat_mode':a.heat_mode,'nn_sha256':nn_sha,'nn_predictor_hours':24,'nn_frequency_hours':3,
        'origin_year':origin,'forcing_manifest':seq.manifest,'dt_seconds':float(sim.state.settings.dt_tracer),
        'baseline_model':True,'restoring':a.heat_mode=='nudging','salinity_restoring':True,'correct_evaporation_sign':True,
        'target_time':'monthly means timestamped first day; linear interpolation on 30-model-day months',
        'mld':'0.01 kg/m3 potential-density threshold, nearest 10m reference; layer-center approximation',
        'source':str(Path(__file__).resolve()),
        'interpolated_glorys_months':MISSING_MONTHS,
        'gap_policy':'linear between adjacent monthly anchors; exclude both affected model months from examples'}
    if not a.resume:
        fresh=density.get_rho(sim.state,vs.salt,vs.temp,npx.abs(vs.zt)[:,None])*vs.maskT[...,None]
        audit['rho_max_error']=float(np.max(abs(np.asarray(fresh-vs.rho))))
        assert audit['rho_max_error']<1e-10
        for name in ('temp','salt','u','v','psi'):
            x=np.asarray(getattr(vs,name));np.testing.assert_array_equal(x[:2],x[-4:-2]);np.testing.assert_array_equal(x[-2:],x[2:4])
        np.testing.assert_allclose(np.asarray(vs.psi[2:-2,2:-2,0])[wet]/sim.state.settings.grav,read(origin,1,'zos')[wet])
        audit['halos']='PASS';audit['ssh_initialization']='PASS'
        (out/'metadata.json').write_text(json.dumps(audit,indent=2))
    else:
        previous=json.loads((out/'metadata.json').read_text())
        if previous['origin_year']!=origin:raise ValueError('Restart origin changed')
        if previous.get('heat_mode','nudging')!=a.heat_mode or previous.get('nn_sha256')!=nn_sha:raise ValueError('Restart correction mode or NN checkpoint changed')
    sim.recorder=DailyRecorder(out/'daily.nc',lon,lat,wet,origin,a.resume,
        checkpoint/'accumulator.npz' if checkpoint else None)
    if sim.recorder.hour!=int(round(float(vs.time)/3600)):raise ValueError('Ocean state / recorder time mismatch')
    if not a.resume:
        with h5netcdf.File(out/'daily.nc','a') as f:
            f.create_variable('cell_area',('lon','lat'),data=np.asarray(vs.area_t[2:-2,2:-2]))
            f['cell_area'].attrs['units']='m2'
    if a.heat_mode=='nn':
        from veros_control.offline.online import OnlineFlux
        sim.online=OnlineFlux(a.nn_checkpoint,wet,lon,lat,checkpoint/'online.npz' if checkpoint else None)
        if sim.online.hour!=sim.recorder.hour:raise ValueError('Online/ocean clocks differ')
    sim.recording=True
    while float(sim.state.variables.time)<a.hours*3600:
        sim.step(sim.state)
        if sim.recorder.hour%720==0:
            save_checkpoint(out,{name:np.asarray(value) for name,value in vs.items()},sim.recorder,
                sim.online.arrays() if a.heat_mode=='nn' else None)
            print(f'CHECKPOINT hour={sim.recorder.hour}',flush=True)
    save_checkpoint(out,{name:np.asarray(value) for name,value in vs.items()},sim.recorder,
                sim.online.arrays() if a.heat_mode=='nn' else None)
    np.savez(out/'final_surface.npz',temp=np.asarray(vs.temp[2:-2,2:-2,-1,int(vs.tau)]),
             salt=np.asarray(vs.salt[2:-2,2:-2,-1,int(vs.tau)]),hour=float(vs.time)/3600)
    print(f'COMPLETE hours={sim.recorder.hour} daily_records={sim.recorder.hour//24} checkpoint={out/'checkpoint.json'}',flush=True)

if __name__=='__main__':main()
