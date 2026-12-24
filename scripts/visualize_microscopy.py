"""QuantBioSR qualitative visualization. Run from project root."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import copy, json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import tifffile
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Patch
from skimage.morphology import skeletonize
from skimage.metrics import peak_signal_noise_ratio
from models.unet import ResidualUNet
from models.quantization import quantize_tensor
from metrics.structural import get_threshold, create_mask, structural_metrics
from metrics.fourier import fourier_transform, fourier_metrics

ROOT = Path('data/biosr/BioSR/Microtubules')
OUT = Path('results/microscopy_figures')
OUT.mkdir(parents=True, exist_ok=True)
DEVICE = 'cuda'
assert torch.cuda.is_available()
torch.manual_seed(42)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42})

base = ResidualUNet().to(DEVICE)
base.load_state_dict(torch.load('checkpoints/unet_fp32_best.pth', map_location=DEVICE, weights_only=True))
base.eval()
layers = {n:m.weight.numel() for n,m in base.named_modules() if isinstance(m,(nn.Conv2d,nn.ConvTranspose2d))}
assert sum(layers.values()) == 465216
configs = json.loads(Path('results/mpq_allocations.json').read_text())
models = {'FP32':base}
chosen = {}
for method in ['OSG-MPQ','PSNR-MPQ']:
    matches = [(k,v) for k,v in configs.items() if v['method']==method and np.isclose(v['target_budget'],5)]
    assert len(matches)==1, (method,len(matches))
    chosen[method] = matches[0]
assert chosen['OSG-MPQ'][1]['total_bits']==chosen['PSNR-MPQ'][1]['total_bits']
for name,allocation in [('INT4',{n:4 for n in layers}),('INT8',{n:8 for n in layers}),('PSNR-MPQ',chosen['PSNR-MPQ'][1]['allocation']),('OSG-MPQ',chosen['OSG-MPQ'][1]['allocation'])]:
    m=copy.deepcopy(base)
    modules=dict(m.named_modules())
    assert set(allocation)==set(layers)
    with torch.no_grad():
        for n,b in allocation.items():
            if b!=32: modules[n].weight.copy_(quantize_tensor(modules[n].weight,b))
    models[name]=m.eval()

bench=pd.read_csv('results/mpq_benchmark.csv', dtype={'image_id': str})
# Resolve IDs against actual TIFF filenames, preserving leading zeros.
import re
gt_paths = {p.stem: p for p in (ROOT/'test_gt').glob('*.tif')}
assert gt_paths, 'No reference TIFF files found'
def resolve_id(value):
    key = str(value).strip()
    if key in gt_paths:
        return key
    if re.fullmatch(r'\d+(?:\.0+)?', key):
        number = int(key.split('.')[0])
        matches = [k for k in gt_paths if k.isdigit() and int(k) == number]
        if len(matches) == 1:
            return matches[0]
    raise ValueError(f'Cannot uniquely resolve image ID {key!r} in {ROOT / "test_gt"}')
bench['image_id'] = bench['image_id'].map(resolve_id)
keys=['image_id','signal_level']
cols=keys+['fp32_high_spectral_error','gt_cldice']
a=bench.loc[bench.allocation_id==chosen['OSG-MPQ'][0],cols]
b=bench.loc[bench.allocation_id==chosen['PSNR-MPQ'][0],cols]
p=a.merge(b,on=keys,suffixes=('_osg','_psnr'),validate='one_to_one')
p=p[p.signal_level==5].copy()
p['frequency_gain']=p.fp32_high_spectral_error_psnr-p.fp32_high_spectral_error_osg
p['sim_cldice_gain']=p.gt_cldice_osg-p.gt_cldice_psnr
p=p.replace([np.inf,-np.inf],np.nan).dropna().sort_values('image_id')
assert len(p)>=5
selected=[]
for label,col,mode in [('representative','frequency_gain','median'),('favorable','frequency_gain','max'),('least_favorable','frequency_gain','min'),('sim_limitation','sim_cldice_gain','min'),('random','frequency_gain','random')]:
    remaining=p[~p.image_id.isin([r['image_id'] for r in selected])]
    if mode=='median': row=remaining.loc[(remaining[col]-p[col].median()).abs().idxmin()]
    elif mode=='max': row=remaining.loc[remaining[col].idxmax()]
    elif mode=='min': row=remaining.loc[remaining[col].idxmin()]
    else: row=remaining.sample(n=1,random_state=42).iloc[0]
    selected.append({'category':label,**row.to_dict()})
pd.DataFrame(selected).to_csv(OUT/'selected_images.csv',index=False)

def load(path):
    x=tifffile.imread(path).squeeze().astype(np.float32)
    assert x.shape==(128,128) and np.isfinite(x).all(),path
    return x

def predict(image_id,level):
    image_id=resolve_id(image_id)
    gt=gt_paths[image_id]
    wf=ROOT/'test_wf'/f'level_{level:02d}'/gt.name
    x=load(wf)
    images={'Widefield':x,'SIM':load(gt)}
    with torch.inference_mode():
        t=torch.from_numpy(x)[None,None].to(DEVICE)
        for name,m in models.items():
            images[name]=m(t).float().cpu().numpy().squeeze()
    assert all(v.shape==(128,128) and np.isfinite(v).all() for v in images.values())
    return images

def save(fig,folder,name):
    d=OUT/folder; d.mkdir(exist_ok=True)
    for ext in ['png','pdf']:
        fig.savefig(d/f'{name}.{ext}',dpi=300,bbox_inches='tight')
    plt.close(fig)

def panel(ax,img,title,**kwargs):
    im=ax.imshow(img,interpolation='nearest',**kwargs)
    ax.set_title(title); ax.set_axis_off(); return im

def montage(images,title,folder,name,limits,crop=None):
    fig,axes=plt.subplots(1,len(images),figsize=(16,3.2),layout='constrained')
    for ax,(n,img) in zip(axes,images.items()):
        if crop:
            y,x,s=crop; img=img[y:y+s,x:x+s]
        im=panel(ax,img,n,cmap='gray',vmin=limits[0],vmax=limits[1])
    fig.colorbar(im,ax=axes.tolist(),shrink=.65,label='Intensity')
    fig.suptitle(title); save(fig,folder,name)

records=[]
for row in selected:
    category=row['category']; image_id=row['image_id']; level=5
    name=f'{category}_{image_id}_L{level}'
    print('Rendering',name,flush=True)
    images=predict(image_id,level); ref=images['FP32']; gt=images['SIM']
    limits=(min(float(v.min()) for v in images.values()),max(float(v.max()) for v in images.values()))
    # Choose a 40px crop using SIM gradient energy only, not model differences.
    gy,gx=np.gradient(gt); energy=gx**2+gy**2; s=40
    y,x=max(((y,x) for y in range(0,89,8) for x in range(0,89,8)),key=lambda p:energy[p[0]:p[0]+s,p[1]:p[1]+s].sum())
    montage(images,f'{category} | {image_id} | signal level 5','reconstruction_comparison',name,limits)
    montage(images,f'{category} | crop x={x}, y={y}, size={s}px','filament_crops',name,limits,(y,x,s))
    fig,ax=plt.subplots(figsize=(4,4)); panel(ax,gt,'SIM crop location',cmap='gray',vmin=limits[0],vmax=limits[1]); ax.add_patch(Rectangle((x-.5,y-.5),s,s,fill=False,edgecolor='yellow',linewidth=1.5)); ax.axhline(y+s//2,color='cyan',linewidth=.8); save(fig,'filament_crops',name+'_location')
    spectra={n:np.abs(fourier_transform(v)) for n,v in images.items()}
    peak=max(float(v.max()) for v in spectra.values()) or 1
    db={n:20*np.log10(np.maximum(v/peak,1e-4)) for n,v in spectra.items()}
    fig,axes=plt.subplots(1,7,figsize=(16,3.2),layout='constrained')
    for ax,(n,v) in zip(axes,db.items()): im=panel(ax,v,n,cmap='magma',vmin=-80,vmax=0)
    fig.colorbar(im,ax=axes.tolist(),shrink=.65,label='Magnitude (dB, shared peak)'); fig.suptitle('Hann-windowed Fourier magnitude'); save(fig,'fourier_spectra',name)
    quant=['INT4','INT8','PSNR-MPQ','OSG-MPQ']
    for refname in ['FP32','SIM']:
        r=images[refname]; threshold=get_threshold(r); rs=skeletonize(create_mask(r,threshold))
        fig,axes=plt.subplots(1,4,figsize=(12,3.6),layout='constrained')
        for ax,n in zip(axes,quant):
            ps=skeletonize(create_mask(images[n],threshold)); rgb=np.zeros((*rs.shape,3),dtype=float)
            rgb[rs & ~ps]=[0,0.8,1]; rgb[ps & ~rs]=[1,.25,.25]; rgb[rs & ps]=[1,1,1]
            cl=structural_metrics(r,images[n])['cldice']; panel(ax,rgb,f'{n}\nclDice={cl:.4f}')
        fig.legend(handles=[Patch(color=(0,.8,1),label='Reference only'),Patch(color=(1,.25,.25),label='Prediction only'),Patch(facecolor='white',edgecolor='black',label='Exact overlap')],loc='outside lower center',ncol=3)
        fig.suptitle(f'Skeleton overlap vs {refname} | threshold={threshold:.4f}'); save(fig,'skeleton_overlays',name+'_'+refname)
        errors={n:np.abs(images[n]-r) for n in quant}; vmax=max(float(v.max()) for v in errors.values()) or 1e-12
        fig,axes=plt.subplots(1,4,figsize=(12,3.4),layout='constrained')
        for ax,(n,v) in zip(axes,errors.items()): im=panel(ax,v,n,cmap='inferno',vmin=0,vmax=vmax)
        fig.colorbar(im,ax=axes.tolist(),shrink=.65,label='Absolute intensity error'); fig.suptitle(f'Absolute error vs {refname}'); save(fig,'error_maps',name+'_'+refname)
    fig,ax=plt.subplots(figsize=(9,4.5),layout='constrained'); line=y+s//2
    for n,v in images.items(): ax.plot(np.arange(x,x+s),v[line,x:x+s],label=n,linewidth=1.5)
    ax.set(xlabel='Horizontal pixel coordinate',ylabel='Intensity',title=f'Horizontal intensity profile at y={line}'); ax.legend(ncol=3); ax.grid(alpha=.2); save(fig,'intensity_profiles',name)
    for n,v in images.items():
        records.append({'category':category,'image_id':image_id,'signal_level':level,'model':n,'crop_x':x,'crop_y':y,'crop_size':s,'profile_y':line,'psnr_vs_sim':peak_signal_noise_ratio(gt,v,data_range=1),'high_error_vs_fp32':fourier_metrics(ref,v)['high_spectral_error'],'cldice_vs_fp32':structural_metrics(ref,v)['cldice'],'cldice_vs_sim':structural_metrics(gt,v)['cldice']})
    np.savez_compressed(OUT/f'{name}_images.npz',**images)

image_id=selected[0]['image_id']; levels=[1,5,9]; all_images=[predict(image_id,l) for l in levels]
lo=min(float(v.min()) for d in all_images for v in d.values()); hi=max(float(v.max()) for d in all_images for v in d.values())
fig,axes=plt.subplots(3,7,figsize=(16,8),layout='constrained')
for i,(level,images) in enumerate(zip(levels,all_images)):
    for j,(n,v) in enumerate(images.items()): im=panel(axes[i,j],v,f'{n}\nLevel {level}',cmap='gray',vmin=lo,vmax=hi)
fig.colorbar(im,ax=axes.ravel().tolist(),shrink=.65,label='Intensity'); fig.suptitle(f'Signal-level comparison | {image_id}'); save(fig,'signal_comparison',str(image_id))
pd.DataFrame(records).to_csv(OUT/'figure_metrics.csv',index=False)
print(pd.DataFrame(selected)[['category','image_id','frequency_gain','sim_cldice_gain']].to_string(index=False))
print('MICROSCOPY VISUALIZATION COMPLETE')
print('Saved to',OUT)
