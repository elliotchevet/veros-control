"""Matched daily-mean online errors against saved GLORYS targets."""
import argparse
import csv
import json
from contextlib import ExitStack
from pathlib import Path
import h5netcdf
import numpy as np
from inputs import gap_intervals


def evaluate(run):
    out=run/'evaluation';out.mkdir(exist_ok=True)
    modes=('baseline','nudging','nn'); rows=[]; maps={}; report={}
    valid=np.array([not any(a<=d<b for a,b in gap_intervals(2019)) for d in range(720)])
    with ExitStack() as stack:
        files={m:stack.enter_context(h5netcdf.File(run/m/'daily.nc','r')) for m in modes}
        f=files['baseline'];wet=f['wet_mask'][:]>0;lon=f['lon'][:];lat=f['lat'][:]
        area=f['cell_area'][:][wet];assert np.isfinite(area).all() and (area>0).all()
        w=area/area.sum();np.testing.assert_allclose(w.sum(),1.)
        for g in files.values():
            np.testing.assert_array_equal(g['wet_mask'][:],wet)
            np.testing.assert_allclose(g['time'][:],np.arange(720)+.5)
            np.testing.assert_allclose(g['lon'][:],lon);np.testing.assert_allclose(g['lat'][:],lat)
        sums={(m,v):np.zeros((2,wet.sum())) for m in modes for v in ('sst','sss')}
        flux={m:np.zeros(wet.sum()) for m in modes}
        for d in range(720):
            targets={v:f['target_'+v][d][wet] for v in ('sst','sss')}
            for m,g in files.items():
                row=dict(mode=m,day=d+.5,year=2019+d//360,month=d%360//30+1,eligible=bool(valid[d]))
                for v in ('sst','sss'):
                    y=g[v][d][wet];t=g['target_'+v][d][wet]
                    np.testing.assert_allclose(t,targets[v],rtol=0,atol=1e-12)
                    e=y-t;assert np.isfinite(e).all()
                    row.update({v+'_mse':float(w@e**2),v+'_rmse':float(np.sqrt(w@e**2)),v+'_bias':float(w@e),v+'_mae':float(w@abs(e)),v+'_mean':float(w@y),v+'_reference':float(w@t)})
                    if valid[d]:sums[m,v]+=np.stack((e,e**2))
                q=g['qns_nn_applied' if m=='nn' else 'qns_restoring_applied'][d][wet]
                assert np.isfinite(q).all();flux[m]+=q/720
                row['heat_correction_mean_W_m2']=float(w@q);rows.append(row)
            if d%90==89:print('evaluated days',d+1,flush=True)
        for m in modes:
            report[m]={}
            for group in ('all','2019','2020'):
                r=[x for x in rows if x['mode']==m and x['eligible'] and (group=='all' or x['year']==int(group))]
                report[m][group]={'days':len(r)}
                for v in ('sst','sss'):
                    report[m][group][v]={k:float(np.sqrt(np.mean([x[v+'_mse'] for x in r]))) if k=='rmse' else float(np.mean([x[v+'_'+k] for x in r])) for k in ('rmse','bias','mae')}
            for v in ('sst','sss'):
                for i,k in enumerate(('bias','rmse')):
                    a=np.full(wet.shape,np.nan);z=sums[m,v][i]/valid.sum();a[wet]=np.sqrt(z) if k=='rmse' else z;maps[m+'_'+v+'_'+k]=a
            a=np.full(wet.shape,np.nan);a[wet]=flux[m];maps[m+'_heat_correction']=a
    metadata=dict(reference='Daily mean of monthly-interpolated GLORYS targets saved during simulation',weighting='Cell area; equal eligible days; RMSE=sqrt(mean of area-weighted squared errors)',excluded='July–August 2020: missing August GLORYS anchor',calendar='360_day',salinity_restoring='enabled in all cases',scores=report)
    (out/'report.json').write_text(json.dumps(metadata,indent=2)+'\n')
    with (out/'daily_metrics.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    np.savez_compressed(out/'maps.npz',lon=lon,lat=lat,**maps)
    plot(out,rows,maps,lon,lat)
    print(json.dumps(report),flush=True)


def plot(out,rows,maps,lon,lat):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    modes=('baseline','nudging','nn');colors=('0.35','tab:blue','tab:red');labels=('Baseline','SST restoring','NN heat correction')
    with PdfPages(out/'evaluation.pdf') as pdf:
        fig,axs=plt.subplots(2,2,figsize=(12,7),layout='constrained')
        for i,v in enumerate(('sst','sss')):
            for j,k in enumerate(('rmse','bias')):
                ax=axs[i,j]
                for m,c,label in zip(modes,colors,labels):
                    r=[x for x in rows if x['mode']==m];ax.plot([x['day']/30 for x in r],[x[v+'_'+k] for x in r],color=c,label=label,lw=1)
                ax.axvspan(18,20,color='orange',alpha=.15,label='Interpolated reference gap' if i==j==0 else None)
                ax.set(title=v.upper()+' '+k.upper(),xlabel='Months since January 2019',ylabel='°C' if v=='sst' else 'g kg⁻¹');ax.grid(alpha=.2)
        axs[0,0].legend(fontsize=8);fig.suptitle('Online evaluation: daily-mean errors, area weighted\nSSS restoring enabled in all runs; shaded dates excluded from summary scores')
        pdf.savefig(fig);fig.savefig(out/'learning_comparison.png',dpi=150);plt.close(fig)
        order=np.argsort((lon+180)%360-180);x=((lon+180)%360-180)[order]
        for v in ('sst','sss'):
            fig,axs=plt.subplots(3,2,figsize=(12,10),layout='constrained')
            limits={k:max(np.nanpercentile(abs(maps[m+'_'+v+'_'+k]),99) for m in modes) for k in ('bias','rmse')}
            for i,(m,label) in enumerate(zip(modes,labels)):
                for j,k in enumerate(('bias','rmse')):
                    ax=axs[i,j];limit=limits[k];im=ax.pcolormesh(x,lat,maps[m+'_'+v+'_'+k][order].T,cmap='RdBu_r' if k=='bias' else 'viridis',vmin=-limit if k=='bias' else 0,vmax=limit,rasterized=True,shading='auto');ax.set(title=label+' '+k,xlabel='Longitude',ylabel='Latitude');fig.colorbar(im,ax=ax,label='°C' if v=='sst' else 'g kg⁻¹',extend='both')
            fig.suptitle(v.upper()+' daily errors, 2019–2020 (reference-gap days excluded)');pdf.savefig(fig);fig.savefig(out/(v+'_maps.png'),dpi=140);plt.close(fig)
        fig,axs=plt.subplots(2,1,figsize=(11,7),layout='constrained');limit=max(np.nanpercentile(abs(maps[m+'_heat_correction']),99) for m in ('nudging','nn'))
        for ax,m,title in zip(axs,('nudging','nn'),('SST restoring','NN correction')):
            im=ax.pcolormesh(x,lat,maps[m+'_heat_correction'][order].T,cmap='RdBu_r',vmin=-limit,vmax=limit,rasterized=True,shading='auto');ax.set(title=title,xlabel='Longitude',ylabel='Latitude');fig.colorbar(im,ax=ax,label='W m⁻²',extend='both')
        fig.suptitle('Mean applied heat correction, full 2019–2020; positive warms');pdf.savefig(fig);plt.close(fig)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path);evaluate(p.parse_args().run)
