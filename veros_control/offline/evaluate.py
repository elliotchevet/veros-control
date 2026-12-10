"""Held-out 2019–2020 heat-flux evaluation; no fitting or ocean rollout."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import h5netcdf
import numpy as np
from dataset import FEATURES, TARGETS, example_days, read_example
from fit import load_model, predict
from full_fit import Dataset, normalized_batch


def scores(error, target, prediction, training_mean):
    return dict(rmse=float(np.sqrt(np.mean(error**2))), bias=float(error.mean()),
                mae=float(np.mean(abs(error))), zero_rmse=float(np.sqrt(np.mean(target**2))),
                mean_rmse=float(np.sqrt(np.mean((target-training_mean)**2))),
                target_mean=float(target.mean()), prediction_mean=float(prediction.mean()))


def evaluate(dataset, checkpoint, output, batch_size=1024):
    data=Dataset(dataset)
    params,stats,meta=load_model(checkpoint)
    if meta['dataset_signature']!=data.signature or meta['features']!=list(FEATURES) or meta['target']!=TARGETS[0]:
        raise ValueError('Checkpoint and finalized dataset differ')
    for a,b in zip(stats,data.stats):np.testing.assert_array_equal(a,b)
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    days=[d for d,fold in example_days(7560) if fold=='test']
    fields={};counts={};daily=[]
    with h5netcdf.File(data.source,'r') as f:
        np.testing.assert_array_equal(f['time'][:],np.arange(7560)+.5)
        wet=f['wet_mask'][:]>0;lon=f['lon'][:];lat=f['lat'][:]
        if len(days)*int(wet.sum())!=data.counts['test']:raise ValueError('Test count differs')
        longitude,latitude=np.meshgrid(lon,lat,indexing='ij')
        static=[np.sin(np.deg2rad(longitude[wet])),np.cos(np.deg2rad(longitude[wet])),latitude[wet]]
        for day in days:
            x,targets=read_example(f,day,wet,static);y=targets[:,0];pred=[]
            for i in range(0,len(y),batch_size):
                xb,_,_=normalized_batch(x[i:i+batch_size],y[i:i+batch_size],stats,batch_size)
                pred.append(np.asarray(predict(params,xb),dtype=np.float64)[:len(y[i:i+batch_size])]*stats[3]+stats[2])
            p=np.concatenate(pred);e=p-y
            if not np.isfinite(e).all():raise FloatingPointError(f'Nonfinite prediction day {day}')
            year=2000+day//360;month=day%360//30+1
            season=('DJF' if month in (12,1,2) else 'MAM' if month in (3,4,5) else 'JJA' if month in (6,7,8) else 'SON')
            for group in ('all',str(year),season):
                if group not in fields:fields[group]=np.zeros((7,len(y)));counts[group]=0
                fields[group]+=np.stack((e**2,e,abs(e),y**2,(y-stats[2])**2,y,p));counts[group]+=1
            daily.append(dict(year=year,month=month,day_index=day,**scores(e,y,p,stats[2])))
            print(f'TEST year={year} month={month:02d} day={day%30+1:02d} rmse={daily[-1]["rmse"]:.4f} W/m2',flush=True)
    report=dict(checkpoint=str(Path(checkpoint).resolve()),checkpoint_sha256=hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest(),
                checkpoint_epoch=meta['epoch'],years=[2019,2020],sampled_days=len(days),examples=data.counts['test'],
                units='W m-2',weighting='equal weight per wet cell and eligible sampled date',
                excluded_day_intervals=data.meta['excluded_day_intervals'],normalization='unchanged training statistics',
                online_evaluation=False,groups={})
    maps={}
    for group,total in fields.items():
        avg=total/counts[group];v=avg.mean(axis=1)
        report['groups'][group]=dict(days=counts[group],rmse=float(np.sqrt(v[0])),bias=float(v[1]),mae=float(v[2]),zero_rmse=float(np.sqrt(v[3])),mean_rmse=float(np.sqrt(v[4])),target_mean=float(v[5]),prediction_mean=float(v[6]))
        for name,value in [('rmse',np.sqrt(avg[0])),('bias',avg[1]),('zero_rmse',np.sqrt(avg[3]))]:
            grid=np.full(wet.shape,np.nan);grid[wet]=value;maps[group+'_'+name]=grid
    (output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    with (output/'daily_metrics.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(daily[0]));writer.writeheader();writer.writerows(daily)
    np.savez_compressed(output/'maps.npz',lon=lon,lat=lat,**maps)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    order=np.argsort((lon+180)%360-180);xlon=((lon+180)%360-180)[order]
    with PdfPages(output/'evaluation.pdf') as pdf:
        for group in ('all','2019','2020','DJF','MAM','JJA','SON'):
            fig,axs=plt.subplots(3,1,figsize=(11,9),layout='constrained')
            vmax=max(np.nanpercentile(maps[group+'_rmse'],99),np.nanpercentile(maps[group+'_zero_rmse'],99))
            for ax,name,title in zip(axs,('rmse','zero_rmse','bias'),('NN flux RMSE','Zero-correction flux RMSE','NN flux bias')):
                a=maps[group+'_'+name][order].T
                limit=np.nanpercentile(abs(a),99) if name=='bias' else vmax
                im=ax.pcolormesh(xlon,lat,a,cmap='RdBu_r' if name=='bias' else 'viridis',vmin=-limit if name=='bias' else 0,vmax=limit,shading='auto',rasterized=True)
                ax.set(title=title,xlabel='Longitude',ylabel='Latitude');fig.colorbar(im,ax=ax,label='W m$^{-2}$',extend='both' if name=='bias' else 'max')
            fig.suptitle(f'Held-out flux reconstruction: {group} — epoch {meta["epoch"]} — 2019–2020')
            pdf.savefig(fig)
            if group=='all':fig.savefig(output/'evaluation.png',dpi=150)
            plt.close(fig)
    print(json.dumps(report['groups']['all']),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('dataset');p.add_argument('checkpoint');p.add_argument('output')
    a=p.parse_args();evaluate(a.dataset,a.checkpoint,a.output)
