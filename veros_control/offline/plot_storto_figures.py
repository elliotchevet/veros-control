"""Figures 5–7 adapted to the January-2019-initialized Veros runs."""
import argparse,json
from pathlib import Path
import h5netcdf
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap,BoundaryNorm
from matplotlib.backends.backend_pdf import PdfPages


def palette(colors,n):
    from matplotlib.colors import to_rgb
    anchors=np.array([to_rgb(c) for c in colors]);x=np.linspace(0,len(colors)-1,n)
    rgb=np.stack([np.interp(x,np.arange(len(colors)),anchors[:,k]) for k in range(3)],axis=1)
    rgb[n//2-1:n//2+1]=1
    return ListedColormap(rgb)


def main(run):
    out=run/'storto_figures';out.mkdir(exist_ok=True)
    saved=np.load(run/'evaluation/maps.npz');lon=saved['lon'];lat=saved['lat']
    fields={};months=np.arange(720)%360//30+1
    for mode in ('baseline','nudging','nn'):
        with h5netcdf.File(run/mode/'daily.nc','r') as f:
            wet=f['wet_mask'][:]>0
            np.testing.assert_allclose(f['time'][:],np.arange(720)+.5)
            np.testing.assert_allclose(f['lon'][:],lon);np.testing.assert_allclose(f['lat'][:],lat)
            for month in (3,9):
                start=360+(month-1)*30
                a=f['mld'][start:start+30];assert np.isfinite(a[:,wet]).all()
                fields[f'{mode}_mld_{month}']=np.where(wet,a.mean(axis=0),np.nan)
            if mode!='baseline':
                name='qns_nn_applied' if mode=='nn' else 'qns_restoring_applied'
                for season,mm in [('JFM',(1,2,3)),('JJA',(6,7,8))]:
                    total=np.zeros(wet.shape);count=0
                    for year in (0,1):
                        lo=year*360+(mm[0]-1)*30;hi=lo+90
                        a=f[name][lo:hi];assert np.isfinite(a[:,wet]).all();total+=a.sum(axis=0);count+=len(a)
                    assert count==180
                    fields[f'{mode}_{season}']=np.where(wet,total/count,np.nan)
        print(mode,'read',flush=True)
    order=np.argsort((lon+180)%360-180);x=((lon+180)%360-180)[order]
    def panel(ax,a,title,bounds,colors,units):
        cmap=palette(colors,len(bounds)-1);norm=BoundaryNorm(bounds,cmap.N)
        ax.set_facecolor('0.85')
        im=ax.pcolormesh(x,lat,np.ma.masked_invalid(a[order].T),cmap=cmap,norm=norm,shading='auto',rasterized=True)
        ax.contour(x,lat,wet[order].T.astype(float),levels=[.5],colors='black',linewidths=.35)
        ax.set(xlim=(-180,180),ylim=(-80,80),xticks=np.arange(-180,181,60),yticks=np.arange(-60,61,30),xlabel='Longitude (°)',ylabel='Latitude (°)',title=title)
        cb=plt.colorbar(im,ax=ax,extend='both',ticks=np.linspace(bounds[0],bounds[-1],9 if units!='°C' else 7),fraction=.035,pad=.02);cb.set_label(units)
    with PdfPages(out/'storto_figures_5_6_7.pdf') as pdf:
        fig,axs=plt.subplots(2,2,figsize=(14,7),layout='constrained')
        for i,(mode,label) in enumerate((('nudging','REF'),('nn','NNC'))):
            for j,season in enumerate(('JFM','JJA')):
                panel(axs[i,j],fields[f'{mode}_{season}'],f'({chr(97+2*i+j)}) {label} — {season}',np.linspace(-200,200,41),['blue','white','red'],'W m⁻²')
        fig.suptitle('Figure 5 analogue — mean applied heat correction, 2019–2020\nPositive warms; JJA 2020 includes restoring targets interpolated across missing August GLORYS',fontsize=12)
        pdf.savefig(fig);fig.savefig(out/'figure5.png',dpi=180);fig.savefig(out/'figure5.pdf');plt.close(fig)
        fig,axs=plt.subplots(3,1,figsize=(11,14),layout='constrained')
        for i,(mode,label) in enumerate((('baseline','CTRL'),('nudging','REF'),('nn','NNC'))):
            panel(axs[i],saved[mode+'_sst_bias'],f'({chr(97+i)}) {label} − GLORYS',np.linspace(-3,3,61),['blue','cyan','white','red','magenta'],'°C')
            axs[i].set_box_aspect(160/360)
        fig.suptitle('Figure 6 analogue — mean SST bias, 2019–2020\nGLORYS reference; July–August 2020 excluded (660 matched days)',fontsize=12)
        pdf.savefig(fig);fig.savefig(out/'figure6.png',dpi=180);fig.savefig(out/'figure6.pdf');plt.close(fig)
        fig,axs=plt.subplots(2,2,figsize=(14,7),layout='constrained')
        for i,(mode,label) in enumerate((('nudging','REF'),('nn','NNC'))):
            for j,(month,name) in enumerate(((3,'March'),(9,'September'))):
                a=fields[f'{mode}_mld_{month}']-fields[f'baseline_mld_{month}'];fields[f'{mode}_minus_baseline_mld_{month}']=a
                panel(axs[i,j],a,f'({chr(97+2*i+j)}) {label} − CTRL, {name} 2020',np.linspace(-100,100,41),['blue','cyan','white','red','magenta'],'m')
        fig.suptitle('Figure 7 analogue — monthly mean MLD differences; positive means deeper\nInitialized January 2019; density threshold 0.01 kg m⁻³ relative to nearest 10-m level',fontsize=12)
        pdf.savefig(fig);fig.savefig(out/'figure7.png',dpi=180);fig.savefig(out/'figure7.pdf');plt.close(fig)
    np.savez_compressed(out/'fields.npz',lon=lon,lat=lat,**fields)
    (out/'README.txt').write_text('Adapted from Storto et al. 2025 Figures 5–7. Palettes and limits from archived R scripts (Zenodo 13380698). Two central colour bins white. Values beyond limits saturate; colourbar arrows flag clipping. Model wet-mask boundaries supply coastlines. All runs start January 2019; all retain SSS restoring. Figure 5 includes all seasonal days, including the 2020 interpolated reference gap. Figure 6 doubles the original scale to ±3 °C and uses a 360:160 map aspect ratio. Figure 6 uses the previous matched 660-day GLORYS evaluation. Figure 7 uses daily-mean model MLD, layer-center approximation. These are not decades-long simulations or HadISST comparisons.\n')
    print(out,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path);main(p.parse_args().run)
