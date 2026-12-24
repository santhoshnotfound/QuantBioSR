import numpy as np
import pandas as pd
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results'/'cross_architecture'; OUT.mkdir(parents=True,exist_ok=True)
METRICS={'psnr':1,'ssim':1,'fp32_high_spectral_error':-1,'fp32_cldice':1,'gt_cldice':1}
rng=np.random.default_rng(42)
rows=[]; skipped=[]
for arch,folder in [('UNet',ROOT/'results'),('DnCNN',ROOT/'results'/'dncnn')]:
    raw=pd.read_csv(folder/'mpq_unique_benchmark.csv',dtype={'image_id':str,'signature':str})
    mapping=pd.read_csv(folder/'mpq_allocation_mapping.csv',dtype={'signature':str})
    raw['image_id']=raw.image_id.str.replace(r'\.0$','',regex=True).str.zfill(3)
    assert not raw.duplicated(['signature','image_id','signal_level']).any()
    for budget in [4.01,4.10,4.25,4.50,5.00]:
        a=mapping[(mapping.method=='OSG-MPQ') & np.isclose(mapping.target_budget,budget)].iloc[0]
        for method in ['PSNR-MPQ','Frequency-MPQ','Topology-MPQ']:
            b=mapping[(mapping.method==method)&np.isclose(mapping.target_budget,budget)].iloc[0]
            if a.signature==b.signature:
                skipped.append(dict(architecture=arch,budget=budget,comparator=method,reason='identical allocation')); continue
            x=raw[raw.signature==a.signature].set_index(['image_id','signal_level'])
            y=raw[raw.signature==b.signature].set_index(['image_id','signal_level'])
            assert len(x)==len(y)==1350 and set(x.index)==set(y.index)
            for metric,direction in METRICS.items():
                d=(direction*(x[metric]-y[metric])).replace([np.inf,-np.inf],np.nan).unstack('signal_level').dropna()
                assert d.shape[1]==9
                v=d.mean(axis=1).to_numpy(); n=len(v)
                if n<2: continue
                mean=v.mean(); boot=v[rng.integers(0,n,size=(10000,n))].mean(axis=1)
                null=(rng.choice([-1,1],size=(10000,n))*v).mean(axis=1)
                p=(1+np.count_nonzero(np.abs(null)>=abs(mean)))/10001
                lo,hi=np.quantile(boot,[.025,.975])
                rows.append(dict(architecture=arch,budget=budget,comparator=method,metric=metric,n_images=n,osg_bits=a.average_bits,comparator_bits=b.average_bits,storage_matched=int(a.total_bits)==int(b.total_bits),mean_improvement=mean,ci_low=lo,ci_high=hi,p_value=p))
df=pd.DataFrame(rows)
p=df.p_value.to_numpy(); order=np.argsort(p); adj=np.empty(len(p)); adj[order]=np.minimum(1,np.maximum.accumulate(p[order]*(len(p)-np.arange(len(p)))))
df['p_holm']=adj
df.to_csv(OUT/'paired_statistics.csv',index=False); pd.DataFrame(skipped).to_csv(OUT/'skipped.csv',index=False)
print(df[(df.architecture=='DnCNN') & np.isclose(df.budget,5)].to_string(index=False)); print('Saved:',OUT)
