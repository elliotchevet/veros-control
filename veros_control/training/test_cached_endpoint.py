"""Exercise the submitted cached objective on an analytically solvable recurrence."""
from pathlib import Path
import runpy,ast,importlib.util,sys
from types import SimpleNamespace as NS
from contextlib import contextmanager
from unittest.mock import patch
root=Path(__file__).resolve().parent
test=runpy.run_path(str(root/'test_loss_balancing.py'),run_name='test_support')
ns=test['NS'];jax,jnp,np=test['jax'],test['jnp'],test['np'];State=test['State']
p=root/'ad_benchmark_root.py'
tree=ast.parse(p.read_text());node=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='NNParamsTrainChunkedVJP')
exec(compile(ast.Module(body=[node],type_ignores=[]),str(p),'exec'),ns)
cls=ns['NNParamsTrainChunkedVJP'];cls.step_function=lambda self,state,params,epsilon:State(state.x+params)
p=root/'cached_dated.py'
spec=importlib.util.spec_from_file_location('cached_test',p);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
@contextmanager
def sequence(*args):yield
m=NS(jax=jax,jnp=jnp,inject_dynamic_vars=ns['inject_dynamic_vars'],NNParamsTrainChunkedVJP=cls)
cfg=NS(surface_only=True,monthly_initial_states={'training_years':[1993,1993]},basin_levels=1,basin_pattern_lambda=1.,keys_loss=('temp','salt'),freeze_vars=True,loss_reduction='mean',temporal_loss_weighting='uniform',truncate_bptt_steps=3)
adapter=NS(m=m,simulation=NS(),cfg=cfg,base_state=State(jnp.zeros(1)),steps=6,single=NS(model_batched_unscaled=None,stats=None))
cache=mod.CachedDatedRollouts(adapter);cache.terms=lambda state,*args:jnp.repeat(jnp.sum(state.x**2),2)
opts=dict(prognostic_keys=['x'],chunk_sizes=(2,3),sample_steps=6,epsilon=1.,return_aux=True)
with patch.dict(sys.modules,{'veros_control.setup.global_1deg_control.era5_sequence':NS(sequence_context=sequence),'veros_control.training.stability':NS(make_rollout_validator=None)}):
 fn=cache.function('gradient',opts)
 args=(jnp.ones(1),{'x':jnp.zeros(1)},(),jnp.array(0),jnp.array(0.),jnp.array(0.),jnp.array(1.),jnp.ones(2))
 loss,grad,terms=fn(*args)
 np.testing.assert_allclose(loss,36.);np.testing.assert_allclose(grad,[36.]);np.testing.assert_allclose(terms,[36.,36.])
 assert cache.traces['gradient']==1
 fn(*args)[0].block_until_ready();assert cache.traces['gradient']==1
print('PASS: submitted cached gradient obeys endpoint truncation (gradient 36 versus full 72), correct loss, one reusable compilation.')

# Exercise the actual cross-month branch without ocean data or GPU setup.
from datetime import datetime
branch=next(n for n in ast.walk(ast.parse(p.read_text()))
            if isinstance(n,ast.If) and ast.unparse(n.test)=='duration > interval')
code=compile(ast.Module(body=[branch],type_ignores=[]),str(p),'exec')
def stamp(d):return ((d.year-1993)*360+(d.month-1)*30)*86400.
for month in range(1,13):
    end=datetime(1993+(month==12),month%12+1,1)
    for hours in (729,1440):
        env=dict(Path=Path,self=NS(cfg=NS(sample_steps=hours),a=NS(steps=hours)),
            duration=hours*3600.,interval=720*3600.,end=end,first=Path('/data/initial.nc'),sim=None,
            snapshot_date=lambda path:datetime.strptime(path.name,'GLORYS12_1deg_%Y%m_processed.nc'),
            model_timestamp=stamp,target={'temp':np.array([10.]),'salt':np.array([30.])},
            load_glorys_snapshot=lambda *a:{'temp':np.array([20.]),'salt':np.array([40.])})
        exec(code,env)
        alpha=(hours-720)/720
        np.testing.assert_allclose(env['target']['temp'],[10+10*alpha])
        np.testing.assert_allclose(env['target']['salt'],[30+10*alpha])
        assert env['interval']==hours*3600
for hours,sampling in ((729,27),(1441,1441)):
    env.update(duration=hours*3600.,interval=720*3600.,self=NS(cfg=NS(sample_steps=sampling),a=NS(steps=hours)))
    try:exec(code,env)
    except ValueError:pass
    else:raise AssertionError('Unsupported cross-month objective accepted')
print('PASS: cross-month endpoint targets, December year crossing, and unsupported-span guards.')

# Check the startup guard permits only the supported execution path beyond 720h.
ns['extract'] = test['extract']
test['extract']('ad_benchmark_root.py', {'_glorys_interpolation_alpha'})
from unittest.mock import patch
import os
cfg=NS(glorys_linear_interpolation=True,loss_mode='glorys_target',glorys_file='dummy',
    run_mode='train',train_n_steps=729,endpoint_loss=True,monthly_initial_states={'training_years':[1993,1993]},
    monthly_parallel_workers=3,glorys_sampled_interpolation=True,sample_steps=729)
with patch.dict(os.environ, {'MONTHLY_COMPILE_CACHE':'1'}):
    assert ns['_glorys_interpolation_alpha'](cfg,[])==729/720
    cfg.endpoint_loss=False
    try:ns['_glorys_interpolation_alpha'](cfg,[])
    except ValueError:pass
    else:raise AssertionError('Legacy path must reject cross-month extrapolation')
print('PASS: 729h startup permits the cached endpoint path only.')
