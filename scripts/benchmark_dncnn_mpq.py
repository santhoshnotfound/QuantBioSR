import sys, json, copy, hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from benchmark_dncnn import *

def main():
    torch.manual_seed(42); np.random.seed(42)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    fp=ResidualDnCNN().to(DEVICE)
    fp.load_state_dict(torch.load(CHECKPOINT,map_location=DEVICE,weights_only=True)); fp.eval()
    allocations=json.loads((OUT/'mpq_allocations.json').read_text())
    counts={n:m.weight.numel() for n,m in fp.named_modules() if isinstance(m,nn.Conv2d)}
    files=sorted((ROOT/'test_gt').glob('*.tif')); assert len(files)==150
    gt=np.stack([load(p) for p in files]); wf=np.stack([np.stack([load(ROOT/'test_wf'/f'level_{l:02d}'/p.name) for p in files]) for l in range(1,10)])
    def predict(model):
        with torch.inference_mode():
            result=np.concatenate([model(torch.from_numpy(x[:,None]).to(DEVICE)).float().cpu().numpy()[:,0] for x in np.array_split(wf.reshape(-1,128,128),85)])
        assert np.isfinite(result).all()
        return result.reshape(9,150,128,128)
    # Match uniform benchmark batching exactly.
    def predict(model):
        with torch.inference_mode():
            result=np.stack([np.concatenate([model(torch.from_numpy(level[i:i+BATCH,None]).to(DEVICE)).float().cpu().numpy()[:,0] for i in range(0,150,BATCH)]) for level in wf])
        assert np.isfinite(result).all()
        return result
    ref=predict(fp); mapping=[]; unique={}
    for key,a in allocations.items():
        alloc=a['allocation']; assert set(alloc)==set(counts)
        sig=hashlib.sha256(json.dumps(alloc,sort_keys=True).encode()).hexdigest()[:20]
        bits=sum(counts[n]*b for n,b in alloc.items()); assert bits==a['total_bits']
        unique[sig]=alloc
        mapping.append(dict(allocation_id=key,signature=sig,**{k:v for k,v in a.items() if k!='allocation'}))
    meta=pd.DataFrame(mapping); meta.to_csv(OUT/'mpq_allocation_mapping.csv',index=False)
    rows=[]
    for sig,alloc in tqdm(unique.items(),desc='Unique allocations'):
        model=copy.deepcopy(fp); modules=dict(model.named_modules())
        with torch.no_grad():
            for n,b in alloc.items():
                if b!=32: modules[n].weight.copy_(quantize_tensor(modules[n].weight,b))
        pred=predict(model); del model
        for l in range(9):
            for i,p in enumerate(files):
                y=pred[l,i]; r=ref[l,i]; g=gt[i]
                psnr=peak_signal_noise_ratio(g,y,data_range=1.0); ssim=structural_similarity(g,y,data_range=1.0)
                row=dict(signature=sig,image_id=p.stem,signal_level=l+1,psnr=psnr,ssim=ssim,psnr_drop=peak_signal_noise_ratio(g,r,data_range=1.0)-psnr,ssim_drop=structural_similarity(g,r,data_range=1.0)-ssim)
                for prefix,z in [('fp32',r),('gt',g)]:
                    row.update({prefix+'_'+k:v for k,v in fourier_metrics(z,y).items()}); row.update({prefix+'_'+k:v for k,v in structural_metrics(z,y).items()})
                rows.append(row)
        pd.DataFrame(rows).to_csv(OUT/'mpq_unique_benchmark.csv',index=False)
    raw=pd.DataFrame(rows).replace([np.inf,-np.inf],np.nan); assert len(raw)==1350*len(unique)
    metrics=[c for c in raw.select_dtypes('number').columns if c!='signal_level']
    summary=meta.merge(raw.groupby('signature')[metrics].mean().reset_index(),on='signature',validate='many_to_one')
    summary.to_csv(OUT/'mpq_summary.csv',index=False)
    raw.groupby('signature')[metrics].count().to_csv(OUT/'mpq_valid_counts.csv')
    cols=['method','target_budget','average_bits','psnr','fp32_high_spectral_error','fp32_cldice','gt_cldice']
    print(summary.groupby(['method','target_budget'])[cols[2:]].mean().round(6).to_string())
    print('COMPLETE:',len(raw),'unique evaluations')
if __name__=='__main__': main()
