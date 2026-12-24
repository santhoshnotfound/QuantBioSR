"""Audit saved result data without a GPU or a TIFF download."""
from pathlib import Path
import hashlib
import itertools
import random
import zipfile
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data"
R = ROOT / "results"

def require(condition, message):
    if not condition:
        raise AssertionError(message)

def main():
    manifest=set((D/"dataset_manifest.txt").read_text().splitlines())
    def pairs(split):
        gt=f"BioSR/Microtubules/{split}_gt/"
        wf=f"BioSR/Microtubules/{split}_wf/"
        return [(wf + p[len(gt):],p) for p in sorted(manifest)
                if p.startswith(gt) and p.endswith(".tif") and wf+p[len(gt):] in manifest]
    rng=random.Random(42)
    t=rng.sample(pairs("training"),6256)
    v=rng.sample(pairs("validate"),500)
    expected={"train":t[:6000],"calibration":t[6000:],"validation":v}
    paths={}
    for n,e in expected.items():
        csv=pd.read_csv(D/f"{n}_pairs.csv")
        actual=list(csv[["wf","gt"]].itertuples(index=False,name=None))
        require(actual==e,f"{n} does not match original seed-42 selection")
        require(len(set(actual))==len(e),f"{n} duplicate pairs")
        paths[n]=set(csv.wf)|set(csv["gt"])
        require(paths[n]<=manifest,f"{n} path absent from manifest")
        print(f"{n}: {len(actual)} pairs; exact deterministic match")
    for a,b in itertools.combinations(paths,2):
        require(not (paths[a]&paths[b]),f"Path overlap: {a} and {b}")
    prefix="BioSR/Microtubules/"
    require(sum(x.startswith(prefix+"test_gt/") and x.endswith(".tif") for x in manifest)==150,"Reference count mismatch")
    for level in range(1,10):
        require(sum(x.startswith(prefix+f"test_wf/level_{level:02d}/") and x.endswith(".tif") for x in manifest)==150,f"Bad level {level}")
    checks={
        "unet_fp32_best.pth":"6b96b5b7c6bf7c10a6676c06d322503c34778ef6bee23acfabcd92f79babce3f",
        "dncnn_fp32_best.pth":"3c4839e3532866bd7761a0a7df2b6b23f977094c51653386f9a7b179dc622544"}
    for name,sha in checks.items():
        p=ROOT/"checkpoints"/name
        require(hashlib.sha256(p.read_bytes()).hexdigest()==sha,f"Checkpoint changed: {name}")
        with zipfile.ZipFile(p) as z:
            require(z.testzip() is None,f"Archive corrupt: {name}")
        print(f"{name}: SHA-256 and archive integrity OK")
    cols=["psnr","ssim","fp32_high_spectral_error","fp32_cldice","gt_cldice"]
    for model,folder,n in [("U-Net",R,46),("DnCNN-style",R/"dncnn",31)]:
        raw=pd.read_csv(folder/"mpq_unique_benchmark.csv",dtype={"image_id":str,"signature":str})
        summary=pd.read_csv(folder/"mpq_summary.csv",dtype={"signature":str})
        raw.image_id=raw.image_id.str.replace(r"\.0$","",regex=True).str.zfill(3)
        keys=["signature","image_id","signal_level"]
        require(not raw.duplicated(keys).any(),f"{model}: duplicate keys")
        require(raw.signature.nunique()==n,f"{model}: signature count")
        require(set(raw.signature)==set(summary.signature),f"{model}: signature mismatch")
        require(len(raw)==1350*n and raw.groupby("signature").size().eq(1350).all(),f"{model}: incomplete coverage")
        require(raw.groupby("signature").image_id.nunique().eq(150).all(),f"{model}: missing image ID")
        require(raw.groupby(["signature","image_id"]).signal_level.nunique().eq(9).all(),f"{model}: missing signal level")
        require(np.isfinite(raw[cols].to_numpy()).all(),f"{model}: non-finite primary metrics")
        merged=summary.merge(raw.groupby("signature")[cols].mean().reset_index(),on="signature",suffixes=("_summary","_raw"))
        for c in cols:
            require(np.allclose(merged[c+"_summary"],merged[c+"_raw"],rtol=1e-9,atol=1e-10),f"{model}: inconsistent {c}")
        print(f"{model}: {n} configurations, {len(raw):,} rows; primary means agree")
    print("PASS: file-level and result-table audit only; not specimen independence or inference replay.")

if __name__=="__main__":
    main()
