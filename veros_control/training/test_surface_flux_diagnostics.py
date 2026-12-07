"""Step 1: actual forcing-kernel parity, budgets, masking and NetCDF output."""
import ast
import copy
import importlib.util
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
import h5netcdf
import numpy as np
from veros import KernelOutput, tools, time
from veros.core.operators import update, at
from veros.variables import Variable

ROOT = Path(__file__).resolve().parents[1]
SETUP = ROOT / 'setup/global_1deg_control/global_1deg_control.py'
def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod
flux = load('flux', ROOT/'core/surface_fluxes.py')
window = load('window', ROOT/'setup/global_1deg_control/forcing_window.py')

def kernels(source):
    # Run actual kernel bodies without downloading assets or allocating a global grid.
    nodes = [n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef)
             and n.name in ('set_forcing_kernel','set_zero_forcing_kernel')]
    for node in nodes:
        node.decorator_list = []
    ns = dict(npx=np, update=update, at=at, KernelOutput=KernelOutput, tools=tools,
              time=time, local_forcing_indices=window.local_forcing_indices,
              surface_tracer_fluxes=flux.surface_tracer_fluxes,
              surface_flux_diagnostics=flux.surface_flux_diagnostics,
              SURFACE_FLUX_DIAGNOSTICS=flux.SURFACE_FLUX_DIAGNOSTICS)
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(SETUP),'exec'),ns)
    return ns

def fixture(restoring=True, corrected=True, shortwave=True):
    shape=(8,8)
    mask=np.ones(shape+(3,)); mask[2,2]=0
    temp=np.full(shape+(3,3),5.); temp[3:5,:,-1,:]=-2.
    vs=SimpleNamespace(maskT=mask,temp=temp,salt=np.full_like(temp,35.),tau=1,
        time=1800.,forcing_time_shift=0.,t_star=np.full(shape+(12,),4.),
        s_star=np.full(shape+(12,),34.),divpen_shortwave=np.array([.02,.03,.05]))
    for name in ('taux','tauy','qnet','qsol','evap','tp'):
        setattr(vs,name,np.zeros(shape+(2,)))
    for name in ('surface_taux','surface_tauy','forc_tke_surface',
                 'forc_temp_surface','forc_salt_surface',*flux.SURFACE_FLUX_DIAGNOSTICS):
        setattr(vs,name,np.zeros(shape))
    vs.temp_source=np.zeros(shape+(3,))
    settings=SimpleNamespace(rho_0=1024.,enable_tke=True,enable_tempsalt_sources=shortwave,
        disable_surface_restoring=not restoring,correct_evaporation_sign=corrected)
    arrays=[np.full((4,4,12),v) for v in (.1,.2,-300.,100.,-2e-8,1e-8)]
    arrays[2][2,:,:]=300.
    return SimpleNamespace(variables=vs,settings=settings),arrays

class FluxTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.current=kernels(SETUP.read_text())
        original=subprocess.check_output(['git','show',
            'cb9cb1e:veros_control/setup/global_1deg_control/global_1deg_control.py'],cwd=ROOT,text=True)
        cls.original=kernels(original)

    def test_kernel_parity_and_budgets(self):
        for restoring in (False,True):
            for corrected in (False,True):
                for shortwave in (False,True):
                    state,arrays=fixture(restoring,corrected,shortwave)
                    before=self.original['set_forcing_kernel'](copy.deepcopy(state),*arrays,0,12)._asdict()
                    after=self.current['set_forcing_kernel'](copy.deepcopy(state),*arrays,0,12)._asdict()
                    for key,value in before.items():
                        np.testing.assert_array_equal(after[key],value,err_msg=key)
                    mask=after['surface_flux_mask']
                    for prefix in ('qns','salt_flux'):
                        np.testing.assert_allclose(after[prefix+'_applied'],
                            (after[prefix+'_era5']+after[prefix+'_restoring'])*mask,rtol=2e-15,atol=1e-20)
                        np.testing.assert_array_equal(after[prefix+'_restoring_applied'],
                            after[prefix+'_restoring']*mask)
                        if not restoring:
                            np.testing.assert_array_equal(after[prefix+'_restoring'],0.)
                    self.assertEqual(mask[2,2],0.)
                    self.assertEqual(mask[3,3],0.)
                    self.assertEqual(mask[4,3],1.)
                    if restoring:
                        self.assertLess(after['qns_restoring'][5,3],0.)
                        self.assertLess(after['salt_flux_restoring'][5,3],0.)
                    if corrected:
                        self.assertGreater(after['salt_flux_era5'][5,3],0.)
                    np.testing.assert_allclose(after['qsw_applied'],after['qsw_era5']*mask*shortwave)
                    self.assertEqual(after['qns_era5'][5,3],-300.)

    def test_zero_forcing_clears_diagnostics(self):
        state,_=fixture()
        for name in flux.SURFACE_FLUX_DIAGNOSTICS:
            setattr(state.variables,name,np.ones((8,8)))
        out=self.current['set_zero_forcing_kernel'](state)._asdict()
        for name in flux.SURFACE_FLUX_DIAGNOSTICS:
            np.testing.assert_array_equal(out[name],0.)

    def test_heat_flux_units(self):
        rho,cp,h,dt,q=1024.,3991.86795711963,10.88925015546,3600.,20.
        ft,fs=flux.surface_tracer_fluxes(q,5.,5.,35.,35.,0.,0.,-40.,-6.37e-6,rho,cp)
        self.assertAlmostEqual(ft*dt/h,q*dt/(rho*cp*h))
        self.assertGreater(ft,0.); self.assertEqual(fs,0.)

    def test_real_averages_netcdf(self):
        from veros.state import get_default_state
        from veros.diagnostics.averages import Averages
        state=get_default_state()
        with state.settings.unlock():
            state.settings.nx=4; state.settings.ny=4; state.settings.nz=3
            state.settings.enable_streamfunction=False
        tree=ast.parse(SETUP.read_text())
        registration=next(n for n in ast.walk(tree) if isinstance(n,ast.Expr)
            and isinstance(n.value,ast.Call) and 'SURFACE_FLUX_DIAGNOSTICS.items' in ast.unparse(n))
        exec(compile(ast.Module(body=[registration],type_ignores=[]),str(SETUP),'exec'),
             dict(state=state,Variable=Variable,SURFACE_FLUX_DIAGNOSTICS=flux.SURFACE_FLUX_DIAGNOSTICS))
        state.initialize_variables()
        fixture_state,arrays=fixture()
        out=self.current['set_forcing_kernel'](fixture_state,*arrays,0,12)._asdict()
        with state.variables.unlock():
            state.variables.maskT=np.ones((8,8,3))
            for name in flux.SURFACE_FLUX_DIAGNOSTICS:
                setattr(state.variables,name,out[name])
        with tempfile.TemporaryDirectory() as td:
            avg=Averages(state)
            avg.output_variables=list(flux.SURFACE_FLUX_DIAGNOSTICS)
            avg.sampling_frequency=3600.; avg.output_frequency=86400.
            avg.output_path=str(Path(td)/'fluxes.averages.nc')
            avg.initialize(state)
            avg.diagnose(state); avg.diagnose(state); avg.output(state)
            with h5netcdf.File(avg.output_path,'r') as nc:
                for name,(unit,_) in flux.SURFACE_FLUX_DIAGNOSTICS.items():
                    self.assertEqual(nc.variables[name].attrs['units'],unit)
                    np.testing.assert_allclose(nc.variables[name][0],out[name][2:-2,2:-2].T)

if __name__=='__main__':
    unittest.main()
