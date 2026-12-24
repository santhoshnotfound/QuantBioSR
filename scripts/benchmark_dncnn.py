import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import copy
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import tifffile
from tqdm import tqdm
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from models.dncnn import ResidualDnCNN
from models.quantization import quantize_tensor
from metrics.fourier import fourier_metrics
from metrics.structural import structural_metrics

ROOT = Path('data/biosr/BioSR/Microtubules')
OUT = Path('results/dncnn')
CHECKPOINT = Path('checkpoints/dncnn_fp32_best.pth')
BATCH = 16
DEVICE = 'cuda'

def load(path):
    a = np.squeeze(tifffile.imread(path)).astype(np.float32)
    assert a.shape == (128,128) and np.isfinite(a).all(), path
    return a

def main():
    assert torch.cuda.is_available() and CHECKPOINT.exists()
    torch.manual_seed(42)
    np.random.seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    OUT.mkdir(parents=True, exist_ok=True)
    fp = ResidualDnCNN().to(DEVICE)
    fp.load_state_dict(torch.load(CHECKPOINT, map_location=DEVICE, weights_only=True))
    fp.eval()
    models = {32: fp}
    counts = {n:m.weight.numel() for n,m in fp.named_modules() if isinstance(m,nn.Conv2d)}
    assert len(counts)==14 and sum(counts.values())==443520
    for bits in (8,4):
        model = copy.deepcopy(fp)
        with torch.no_grad():
            for m in model.modules():
                if isinstance(m,nn.Conv2d):
                    m.weight.copy_(quantize_tensor(m.weight,bits))
        models[bits] = model.eval()
    files = sorted((ROOT/'test_gt').glob('*.tif'))
    assert len(files)==150
    gt = np.stack([load(p) for p in files])
    rows=[]
    for level in range(1,10):
        wf = np.stack([load(ROOT/'test_wf'/f'level_{level:02d}'/p.name) for p in files])
        for start in tqdm(range(0,len(files),BATCH),desc=f'Level {level}/9'):
            x = torch.from_numpy(wf[start:start+BATCH,None]).to(DEVICE)
            with torch.inference_mode():
                preds = {b:m(x).float().cpu().numpy()[:,0] for b,m in models.items()}
            assert all(np.isfinite(v).all() for v in preds.values())
            for j,ref in enumerate(preds[32]):
                i=start+j
                target=gt[i]
                base_psnr=peak_signal_noise_ratio(target,ref,data_range=1.0)
                base_ssim=structural_similarity(target,ref,data_range=1.0)
                for bits,images in preds.items():
                    pred=images[j]
                    psnr=peak_signal_noise_ratio(target,pred,data_range=1.0)
                    ssim=structural_similarity(target,pred,data_range=1.0)
                    row=dict(image_id=files[i].stem,signal_level=level,bits=bits,psnr=psnr,ssim=ssim,psnr_drop=base_psnr-psnr,ssim_drop=base_ssim-ssim,mae=float(np.abs(target-pred).mean()),rmse=float(np.sqrt(np.mean((target-pred)**2))),fp32_deviation_mae=float(np.abs(ref-pred).mean()),weight_kib=sum(counts.values())*bits/8192,compression_ratio=32/bits)
                    for prefix,reference in [('fp32',ref),('gt',target)]:
                        row.update({f'{prefix}_{k}':v for k,v in fourier_metrics(reference,pred).items()})
                        row.update({f'{prefix}_{k}':v for k,v in structural_metrics(reference,pred).items()})
                    rows.append(row)
        pd.DataFrame(rows).to_csv(OUT/'uniform_raw.csv',index=False)
    df=pd.DataFrame(rows)
    assert len(df)==4050 and not df.duplicated(['image_id','signal_level','bits']).any()
    metrics=[c for c in df.select_dtypes(include='number').columns if c not in ['signal_level','bits']]
    df[metrics]=df[metrics].replace([np.inf,-np.inf],np.nan)
    summary=df.groupby('bits')[metrics].mean()
    summary.to_csv(OUT/'uniform_summary.csv')
    df.groupby(['bits','signal_level'])[metrics].mean().to_csv(OUT/'uniform_by_signal.csv')
    df.groupby('bits')[metrics].count().to_csv(OUT/'uniform_valid_counts.csv')
    print('\nUNIFORM QUANTIZATION SUMMARY')
    print(summary[['psnr','ssim','psnr_drop','fp32_high_spectral_error','fp32_cldice','gt_cldice','weight_kib']].round(6).to_string())
    print(f'COMPLETE: {len(df)} evaluations. Outputs: {OUT}')

if __name__=='__main__':
    main()
