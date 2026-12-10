"""Offline heat-flux MLP preflight. No Veros integration or production training."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import jax
import jax.numpy as jnp
import optax
if __package__:
    from .dataset import FEATURES, split, gap_intervals
else:
    from dataset import FEATURES, split, gap_intervals


def initialize(seed, width=256):
    sizes=(len(FEATURES),width,width,width,1)
    keys=jax.random.split(jax.random.PRNGKey(seed),4)
    return [(jax.random.normal(k,(a,b))*np.sqrt(2/a),jnp.zeros(b))
            for k,a,b in zip(keys,sizes[:-1],sizes[1:])]

@jax.jit
def predict(params,x):
    for w,b in params[:-1]:x=jax.nn.relu(x@w+b)
    w,b=params[-1];return (x@w+b)[...,0]


def statistics(x,y):
    sd=x.std(0)
    return x.mean(0),np.where(sd>0,sd,1.),float(y.mean()),max(float(y.std()),1e-12)


def save_model(path,params,stats,metadata):
    arrays={f'w{i}':np.asarray(w) for i,(w,b) in enumerate(params)}
    arrays.update({f'b{i}':np.asarray(b) for i,(w,b) in enumerate(params)})
    arrays.update(zip(('x_mean','x_std','y_mean','y_std'),stats))
    tmp=Path(path).with_suffix('.tmp.npz')
    np.savez(tmp,**arrays,metadata=json.dumps(metadata));tmp.replace(path)


def load_model(path):
    with np.load(path,allow_pickle=False) as z:
        params=[(jnp.asarray(z[f'w{i}']),jnp.asarray(z[f'b{i}'])) for i in range(4)]
        stats=tuple(z[k].copy() for k in ('x_mean','x_std','y_mean','y_std'))
        metadata=json.loads(str(z['metadata']))
    return params,stats,metadata


def infer(params,stats,x):
    mean,sd,ym,ys=stats
    return np.asarray(predict(params,jnp.asarray((x-mean)/sd,dtype=jnp.float32)),dtype=np.float64)*float(ys)+float(ym)


def metrics(y,p):
    e=p-y
    return {'rmse_W_m2':float(np.sqrt(np.mean(e**2))), 'bias_W_m2':float(e.mean()),
            'mae_W_m2':float(abs(e).mean())}


def train(subset,output,epochs=20,batch_size=512,lr=1e-3,seed=7,width=256):
    if epochs<1 or batch_size<1 or lr<=0:raise ValueError('Invalid training settings')
    output=Path(output)
    if output.exists():raise FileExistsError(output)
    with np.load(subset,allow_pickle=False) as z:
        meta=json.loads(str(z['metadata']))
        if list(meta['features'])!=list(FEATURES) or meta['target']!='qns_restoring_applied':raise ValueError('Unexpected dataset schema')
        if meta['purpose']!='pipeline_preflight_not_production':raise ValueError('Preflight dataset required')
        tx,ty,vx,vy=(z[k].copy() for k in ('train_x','train_y','validation_x','validation_y'))
        for fold in ('train','validation'):
            for d in z[fold+'_days']:
                if d%5 or split(2000+int(d)//360)!=fold or split(2000+(int(d)+1)//360)!=fold:
                    raise ValueError('Invalid split or target boundary')
                if any(d<end and d+1>=begin for begin,end in gap_intervals()):raise ValueError('Example overlaps missing target')
    for x,y in ((tx,ty),(vx,vy)):
        if x.ndim!=2 or x.shape!=(len(y),len(FEATURES)) or y.ndim!=1 or not len(y):raise ValueError('Invalid example shape')
        if not np.isfinite(x).all() or not np.isfinite(y).all():raise ValueError('Nonfinite examples')
    stats=statistics(tx,ty);xm,xs,ym,ys=stats
    x=jnp.asarray((tx-xm)/xs,dtype=jnp.float32);y=jnp.asarray((ty-ym)/ys,dtype=jnp.float32)
    params=initialize(seed,width);optimizer=optax.adam(lr);state=optimizer.init(params)
    @jax.jit
    def update(params,state,xb,yb):
        loss,grad=jax.value_and_grad(lambda p:jnp.mean((predict(p,xb)-yb)**2))(params)
        updates,state=optimizer.update(grad,state,params)
        return optax.apply_updates(params,updates),state,loss
    output.mkdir(parents=True)
    metadata={**meta,'architecture':[len(FEATURES),width,width,width,1],'activation':'relu',
              'seed':seed,'optimizer':'Adam','lr':lr,'batch_size':batch_size,'epochs':epochs,
              'normalization_scope':'small training subset only','source_subset':str(Path(subset).resolve())}
    baseline={'zero_flux':metrics(vy,np.zeros_like(vy)), 'training_mean_flux':metrics(vy,np.full_like(vy,ym))}
    rng=np.random.default_rng(seed);best=np.inf;history=[]
    with (output/'history.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=['epoch','train_mse_normalized','validation_mse_normalized','validation_rmse_W_m2'])
        writer.writeheader()
        for epoch in range(epochs+1):
            if epoch:
                order=rng.permutation(len(ty))
                for start in range(0,len(order),batch_size):
                    ids=order[start:start+batch_size]
                    params,state,loss=update(params,state,x[ids],y[ids])
                    if not np.isfinite(float(loss)):raise FloatingPointError(f'Nonfinite loss epoch {epoch}')
            train_p=infer(params,stats,tx);val_p=infer(params,stats,vx)
            row={'epoch':epoch,'train_mse_normalized':float(np.mean(((train_p-ty)/ys)**2)),
                 'validation_mse_normalized':float(np.mean(((val_p-vy)/ys)**2)),
                 'validation_rmse_W_m2':metrics(vy,val_p)['rmse_W_m2']}
            if not all(np.isfinite(v) for v in row.values()):raise FloatingPointError('Nonfinite evaluation')
            history.append(row);writer.writerow(row);stream.flush();print(json.dumps(row),flush=True)
            if row['validation_mse_normalized']<best:
                best=row['validation_mse_normalized'];best_epoch=epoch
                save_model(output/'best.npz',params,stats,{**metadata,'epoch':epoch})
                best_predictions=val_p.copy()
    save_model(output/'last.npz',params,stats,{**metadata,'epoch':epochs})
    restored,restored_stats,_=load_model(output/'best.npz')
    predictions=infer(restored,restored_stats,vx)
    np.testing.assert_array_equal(predictions,best_predictions)
    report={'purpose':meta['purpose'],'best_epoch':best_epoch,'validation':metrics(vy,predictions),
            'baselines':baseline,'checkpoint_reload':'PASS','train_examples':len(ty),'validation_examples':len(vy),
            'independent_test_used':False,'online_stability_tested':False}
    (output/'report.json').write_text(json.dumps(report,indent=2))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots()
    for fold in ('train','validation'):ax.plot([r['epoch'] for r in history],[r[fold+'_mse_normalized'] for r in history],label=fold)
    ax.set(xlabel='Epoch',ylabel='Normalized heat-flux MSE',title='Small offline pipeline test');ax.legend();fig.tight_layout()
    fig.savefig(output/'loss.png',dpi=150);plt.close(fig)
    print(json.dumps(report),flush=True)
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('subset');p.add_argument('output')
    p.add_argument('--epochs',type=int,default=20);p.add_argument('--batch-size',type=int,default=512)
    p.add_argument('--lr',type=float,default=1e-3)
    a=p.parse_args();train(a.subset,a.output,a.epochs,a.batch_size,a.lr)
