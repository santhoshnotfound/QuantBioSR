"""Generate manuscript figures from saved QuantBioSR results; no GPU needed."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
OUT = ROOT / "docs" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.labelsize": 9,
    "axes.titlesize": 10, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": .22, "grid.linestyle": "--",
    "pdf.fonttype": 42, "savefig.dpi": 350
})
blue, orange, green = "#176B87", "#AE5A24", "#38765F"
def save(fig, name):
    fig.savefig(OUT / (name + ".png"), bbox_inches="tight", facecolor="white")
    fig.savefig(OUT / (name + ".pdf"), bbox_inches="tight", facecolor="white")
    plt.close(fig)

# Figure 1: conventional quality versus high-frequency deviation.
u = pd.read_csv(R / "fourier_summary.csv").set_index("precision")
d = pd.read_csv(R / "dncnn" / "uniform_summary.csv").set_index("bits")
names = ["W8A32", "W4A32", "W8A8", "W4A8"]
fig, axes = plt.subplots(1,2,figsize=(7.0,2.9), constrained_layout=True)
for ax,metric,title,ylabel in zip(axes,["psnr_drop","fp32_high_spectral_error"],
    ["a  PSNR loss against SIM","b  High-frequency deviation from FP32"],
    ["PSNR loss (dB)","Relative complex spectral error"]):
    x=np.arange(4);ax.bar(x-.18,u.loc[names,metric],.36,color=blue,label="U-Net")
    ax.bar(x[:2]+.18,d.loc[[8,4],metric],.36,color=orange,label="DnCNN")
    ax.axhline(0,color=".4",lw=.7);ax.set_xticks(x,names,rotation=22,ha="right")
    ax.set_title(title,loc="left",weight="bold");ax.set_ylabel(ylabel)
    ax.set_axisbelow(True)
axes[1].legend(loc="upper left",frameon=False,fontsize=8)
save(fig,"figure_1_uniform")

# Figure 2: exact matched achieved U-Net cost; discrete allocations.
m = pd.read_csv(R / "mpq_summary.csv")
fig, axes = plt.subplots(1,3,figsize=(7.4,2.85),constrained_layout=True)
for ax,metric,title,label in zip(axes,["psnr","fp32_high_spectral_error","fp32_cldice"],
    ["a  SIM PSNR","b  FP32 spectral error","c  FP32 clDice"],
    ["PSNR (dB)","Relative error","clDice"]):
    for method,color,marker in [("PSNR-MPQ",orange,"s"),("OSG-MPQ",blue,"o")]:
        z=m[m.method==method].sort_values("average_bits");ax.plot(z.average_bits,z[metric],marker=marker,ms=4,color=color,lw=1.6,label=method)
    base=m[m.method=="Uniform-INT4"].iloc[0]
    ax.scatter(base.average_bits,base[metric],marker="x",color=".3",s=28,label="Uniform INT4",zorder=4)
    ax.set_xlabel("Actual bits / weight");ax.set_ylabel(label);ax.set_title(title,loc="left",weight="bold")
axes[0].legend(frameon=False,fontsize=7,loc="lower right")
save(fig,"figure_2_mpq")

# Figure 3: display stored arrays, with common intensities and common error scale.
a=np.load(R/"microscopy_figures"/"representative_061_L5_images.npz")
keys=["Widefield","SIM","FP32","INT4","PSNR-MPQ","OSG-MPQ"]
vmax=max(float(a[k].max()) for k in keys)
e=[np.abs(a[k]-a["FP32"]) for k in ["PSNR-MPQ","OSG-MPQ"]];emax=max(float(x.max()) for x in e)
fig,axes=plt.subplots(2,4,figsize=(7.5,4.15),gridspec_kw={"wspace":.08,"hspace":.27})
for i,(ax,k) in enumerate(zip(axes.ravel(),keys)):
    im=ax.imshow(a[k],cmap="gray",vmin=0,vmax=vmax,interpolation="nearest")
    ax.set_title(f"{chr(97+i)}  {k}",loc="left",fontsize=9,weight="bold");ax.axis("off")
for i,(ax,data,k) in enumerate(zip(axes.ravel()[6:],e,["PSNR","OSG"])):
    err=ax.imshow(data,cmap="magma",vmin=0,vmax=emax,interpolation="nearest")
    ax.set_title(f"{chr(103+i)}  |{k} − FP32|",loc="left",fontsize=8.6,weight="bold");ax.axis("off")
fig.subplots_adjust(left=.025,right=.94,bottom=.11,top=.92)
cb=fig.colorbar(im,cax=fig.add_axes([.06,.035,.40,.025]),orientation="horizontal")
cb.set_label("Intensity (input units)",fontsize=8);cb.ax.tick_params(labelsize=7)
cb=fig.colorbar(err,cax=fig.add_axes([.59,.035,.32,.025]),orientation="horizontal")
cb.set_label("Absolute error (input units)",fontsize=8);cb.ax.tick_params(labelsize=7)
save(fig,"figure_3_microscopy")

# Figure 4: robustness with paired image-cluster confidence intervals.
r=pd.read_csv(R/"threshold_robustness"/"robustness_paired.csv")
fig,axes=plt.subplots(1,2,figsize=(6.9,2.9),constrained_layout=True)
for ax,metric,title in zip(axes,["cldice","skeleton_f1_t2"],["a  clDice","b  Skeleton F1 (2 px tolerance)"]):
    for ref,c,marker in [("FP32",blue,"o"),("SIM",orange,"s")]:
        z=r[(r.reference==ref)&(r.metric==metric)].sort_values("threshold_multiplier")
        ax.errorbar(z.threshold_multiplier,z.mean_improvement,yerr=[z.mean_improvement-z.ci_low,z.ci_high-z.mean_improvement],color=c,marker=marker,lw=1.5,ms=4,capsize=2,label=ref)
    ax.axhline(0,color=".4",lw=.9);ax.set_xticks([.8,.9,1,1.1,1.2]);ax.set_xlabel("Reference Otsu threshold multiplier");ax.set_ylabel("OSG − PSNR-MPQ");ax.set_title(title,loc="left",weight="bold")
axes[0].legend(loc="center left",frameon=False,fontsize=8)
save(fig,"figure_4_threshold")
print("Saved figures to",OUT)
