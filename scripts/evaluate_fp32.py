import sys
from pathlib import Path

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1])
)

import numpy as np
import pandas as pd
import torch
import tifffile
import matplotlib.pyplot as plt

from tqdm import tqdm
from skimage.metrics import (
    peak_signal_noise_ratio,
    structural_similarity
)

from models.unet import ResidualUNet


ROOT = Path("data/biosr/BioSR/Microtubules")
RESULTS = Path("results")
DEVICE = "cuda"

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

model = ResidualUNet().to(DEVICE)

model.load_state_dict(
    torch.load(
        "checkpoints/unet_fp32_best.pth",
        map_location=DEVICE,
        weights_only=True
    )
)

model.eval()

print("FP32 model loaded successfully.")


def load_image(path):

    return np.squeeze(
        tifffile.imread(path)
    ).astype(np.float32)


def predict(image):

    x = torch.from_numpy(
        image.copy()
    )[None, None].to(DEVICE)

    with torch.inference_mode():

        prediction = model(x)

    return prediction.squeeze().cpu().numpy()


def metrics(gt, pred):

    error = gt - pred

    return {
        "psnr": peak_signal_noise_ratio(
            gt, pred, data_range=1.0
        ),
        "ssim": structural_similarity(
            gt, pred, data_range=1.0
        ),
        "mae": np.mean(np.abs(error)),
        "rmse": np.sqrt(np.mean(error ** 2))
    }


records = []

gt_files = sorted(
    (ROOT / "test_gt").glob("*.tif")
)

assert len(gt_files) == 150

for gt_path in tqdm(
    gt_files, desc="Evaluating FP32"
):

    gt = load_image(gt_path)

    for level in range(1, 10):

        wf = load_image(
            ROOT / "test_wf"
            / f"level_{level:02d}"
            / gt_path.name
        )

        assert wf.shape == gt.shape

        prediction = predict(wf)

        records.append({
            "image_id": gt_path.stem,
            "signal_level": level,
            "method": "UNet-FP32",
            **metrics(gt, prediction)
        })


df = pd.DataFrame(records)

df.to_csv(
    RESULTS / "fp32_benchmark.csv",
    index=False
)

classical = pd.read_csv(
    RESULTS / "classical_benchmark.csv"
)

combined = pd.concat(
    [classical, df],
    ignore_index=True
)

combined.to_csv(
    RESULTS / "combined_benchmark.csv",
    index=False
)

print("\nTotal neural evaluations:", len(df))

print("\nOverall performance:")

print(
    combined.groupby("method")[
        ["psnr", "ssim", "mae", "rmse"]
    ].mean().round(4)
)


fig, axes = plt.subplots(
    1, 2, figsize=(14, 5)
)

for method in combined["method"].unique():

    subset = combined[
        combined["method"] == method
    ]

    means = subset.groupby(
        "signal_level"
    )[["psnr", "ssim"]].mean()

    axes[0].plot(
        means.index,
        means["psnr"],
        marker="o",
        label=method
    )

    axes[1].plot(
        means.index,
        means["ssim"],
        marker="o",
        label=method
    )

for ax, metric in zip(
    axes, ["PSNR (dB)", "SSIM"]
):

    ax.set_xlabel("Signal level")
    ax.set_ylabel(metric)
    ax.set_xticks(range(1, 10))
    ax.grid(alpha=0.3)
    ax.legend()

fig.suptitle(
    "QuantBioSR: Neural vs Classical Restoration"
)

plt.tight_layout()

plt.savefig(
    RESULTS / "neural_vs_classical.png",
    dpi=250,
    bbox_inches="tight"
)

plt.show()