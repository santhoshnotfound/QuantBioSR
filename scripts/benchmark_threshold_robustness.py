"""QuantBioSR threshold robustness. Run from project root."""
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
OUT = Path('results/threshold_robustness')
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

from scipy.ndimage import distance_transform_edt
from metrics.structural import count_endpoints, count_components
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore', category=FutureWarning, module='metrics.structural')
THRESHOLDS = [.8,.9,1.,1.1,1.2]
TOLERANCES = [1,2,3]

def load(path):
    x=tifffile.imread(path).squeeze().astype(np.float32)
    assert x.shape==(128,128) and np.isfinite(x).all(), path
    return x

def features(image, threshold):
    mask=create_mask(image,threshold)
    sk=skeletonize(mask)
    n=int(sk.sum())
    return mask,sk,n,count_endpoints(sk),count_components(sk),distance_transform_edt(~sk) if n else None

def compare(r,p):
    rm,rs,rn,re,rc,rd=r
    pm,ps,pn,pe,pc,pd=p
    denom=int(rm.sum())+int(pm.sum())
    dice=2*np.logical_and(rm,pm).sum()/denom if denom else np.nan
    if rn and pn:
        a=(ps & rm).sum()/pn; b=(rs & pm).sum()/rn
        cl=2*a*b/(a+b+1e-12)
        f=[]
        for t in TOLERANCES:
            a=np.mean(rd[ps]<=t); b=np.mean(pd[rs]<=t)
            f.append(2*a*b/(a+b+1e-12))
    else:
        cl=0. if rn or pn else np.nan
        f=[cl]*3
    return dict(dice=dice,cldice=cl,length_ratio=pn/rn if rn else np.nan,endpoint_error=abs(pe-re),component_error=abs(pc-rc),**{f'skeleton_f1_t{t}':v for t,v in zip(TOLERANCES,f)})

gts=sorted((ROOT/'test_gt').glob('*.tif'))
assert len(gts)==150, len(gts)
rows=[]
checked=False
for level in range(1,10):
    for start in tqdm(range(0,len(gts),16),desc=f'Level {level}/9'):
        paths=gts[start:start+16]
        x=np.stack([load(ROOT/'test_wf'/f'level_{level:02d}'/p.name) for p in paths])
        gt=np.stack([load(p) for p in paths])
        with torch.inference_mode():
            t=torch.from_numpy(x[:,None]).to(DEVICE)
            preds={n:m(t).float().cpu().numpy()[:,0] for n,m in models.items()}
        assert all(v.shape==gt.shape and np.isfinite(v).all() for v in preds.values())
        for i,path in enumerate(paths):
            for refname,ref in [('FP32',preds['FP32'][i]),('SIM',gt[i])]:
                threshold=get_threshold(ref)
                for mult in THRESHOLDS:
                    cutoff=threshold*mult
                    r=features(ref,cutoff)
                    for name,arr in preds.items():
                        p=features(arr[i],cutoff)
                        metrics=compare(r,p)
                        if not checked and mult==1 and name=='INT4':
                            old=structural_metrics(ref,arr[i])
                            for k in ['dice','cldice','length_ratio','endpoint_error','component_error']:
                                np.testing.assert_allclose(metrics[k],old[k],equal_nan=True)
                            np.testing.assert_allclose(metrics['skeleton_f1_t2'],old['skeleton_f1'],equal_nan=True)
                            checked=True
                        rows.append(dict(image_id=path.stem,signal_level=level,reference=refname,method=name,threshold_multiplier=mult,threshold=cutoff,**metrics))
    pd.DataFrame(rows).to_csv(OUT/'partial.csv',index=False)
df=pd.DataFrame(rows)
assert len(df)==67500
assert checked
df.to_csv(OUT/'robustness_raw.csv',index=False)
metrics=['dice','cldice','length_ratio','endpoint_error','component_error']+[f'skeleton_f1_t{t}' for t in TOLERANCES]
keys=['reference','threshold_multiplier','method']
df.groupby(keys)[metrics].mean().reset_index().to_csv(OUT/'robustness_summary.csv',index=False)
df.groupby(keys)[metrics].count().reset_index().to_csv(OUT/'valid_counts.csv',index=False)
# Paired comparison: only finite pairs; require all nine levels per image.
rng=np.random.default_rng(42)
results=[]
for (ref,mult),g in df.groupby(['reference','threshold_multiplier']):
    a=g[g.method=='OSG-MPQ'].set_index(['image_id','signal_level'])
    b=g[g.method=='PSNR-MPQ'].set_index(['image_id','signal_level'])
    for metric in metrics:
        if metric=='length_ratio':
            delta=(b[metric]-1).abs()-(a[metric]-1).abs()
        else:
            delta=(a[metric]-b[metric])*(-1 if metric.endswith('_error') else 1)
        delta=delta.replace([np.inf,-np.inf],np.nan).dropna()
        groups=delta.groupby(level=0)
        values=groups.mean()[groups.size()==9].to_numpy()
        n=len(values)
        if not n: continue
        boot=values[rng.integers(0,n,size=(10000,n))].mean(axis=1)
        obs=values.mean()
        null=(values*rng.choice([-1,1],size=(10000,n))).mean(axis=1)
        p=(1+np.sum(np.abs(null)>=abs(obs)-1e-15))/10001
        results.append(dict(reference=ref,threshold_multiplier=mult,metric=metric,n_images=n,mean_improvement=obs,ci_low=np.quantile(boot,.025),ci_high=np.quantile(boot,.975),p_value=p))
res=pd.DataFrame(results)
order=np.argsort(res.p_value.to_numpy()); adjusted=np.empty(len(res)); adjusted[order]=np.minimum(1,np.maximum.accumulate(res.p_value.to_numpy()[order]*(len(res)-np.arange(len(res)))))
res['p_holm']=adjusted
res.to_csv(OUT/'robustness_paired.csv',index=False)
fig,axes=plt.subplots(2,2,figsize=(10,7),layout='constrained')
for i,ref in enumerate(['FP32','SIM']):
    for j,metric in enumerate(['cldice','skeleton_f1_t2']):
        ax=axes[i,j]
        for name,g in df[df.reference==ref].groupby('method'):
            s=g.groupby('threshold_multiplier')[metric].mean()
            ax.plot(s.index,s.values,marker='o',label=name)
        ax.set(title=f'{ref} reference: {metric}',xlabel='Otsu multiplier',ylabel=metric)
        ax.legend(fontsize=8)
fig.savefig(OUT/'threshold_robustness.png',dpi=300); plt.close(fig)
print('\nPAIRED ROBUSTNESS (positive favors OSG)')
print(res[res.metric.isin(['cldice','skeleton_f1_t2'])].to_string(index=False))
print(f'\nCOMPLETE: {len(df)} threshold comparisons, {len(df)*3} tolerance settings. Outputs: {OUT}')
(OUT/'partial.csv').unlink(missing_ok=True)
