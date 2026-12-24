from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
import matplotlib.pyplot as plt

from tqdm import tqdm
from scipy.ndimage import gaussian_filter
from skimage.filters import unsharp_mask
from skimage.transform import resize
from skimage.metrics import (
    peak_signal_noise_ratio,
    structural_similarity
)

ROOT = Path("data/biosr/BioSR/Microtubules")
RESULTS = Path("results")

RESULTS.mkdir(exist_ok=True)


def load_image(path):
    image = tifffile.imread(path)
    return np.squeeze(image).astype(np.float32)


def calculate_metrics(gt, prediction):

    error = gt - prediction

    return {
        "psnr": peak_signal_noise_ratio(
            gt, prediction, data_range=1.0
        ),
        "ssim": structural_similarity(
            gt, prediction, data_range=1.0
        ),
        "mae": np.mean(np.abs(error)),
        "rmse": np.sqrt(np.mean(error ** 2))
    }


gt_files = sorted(
    (ROOT / "test_gt").glob("*.tif")
)

assert len(gt_files) == 150, "Missing reference images"

records = []
input_shapes = set()

for gt_path in tqdm(gt_files, desc="Benchmarking"):

    gt = load_image(gt_path)

    for level in range(1, 10):

        wf_path = (
            ROOT
            / "test_wf"
            / f"level_{level:02d}"
            / gt_path.name
        )

        wf = load_image(wf_path)

        input_shapes.add(wf.shape)

        if wf.shape != gt.shape:

            wf = resize(
                wf,
                gt.shape,
                order=3,
                preserve_range=True,
                anti_aliasing=True
            ).astype(np.float32)

        predictions = {
            "Widefield": wf,

            "Gaussian": gaussian_filter(
                wf, sigma=0.7
            ),

            "Unsharp": unsharp_mask(
                wf,
                radius=1.0,
                amount=1.0,
                preserve_range=True
            )
        }

        for method, prediction in predictions.items():

            metrics = calculate_metrics(
                gt, prediction
            )

            records.append({
                "image_id": gt_path.stem,
                "signal_level": level,
                "method": method,
                **metrics
            })


df = pd.DataFrame(records)

df.to_csv(
    RESULTS / "classical_benchmark.csv",
    index=False
)

summary = df.groupby(
    ["method", "signal_level"]
)[["psnr", "ssim", "mae", "rmse"]].mean()

summary.to_csv(
    RESULTS / "classical_summary.csv"
)

print("\nInput shapes:", input_shapes)
print("Total evaluations:", len(df))

print("\nOverall performance:")

print(
    df.groupby("method")[
        ["psnr", "ssim", "mae", "rmse"]
    ].mean().round(4)
)

fig, axes = plt.subplots(
    1, 2, figsize=(14, 5)
)

for method in df["method"].unique():

    subset = df[df["method"] == method]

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
    ax.set_title(f"{metric} across signal levels")
    ax.set_xticks(range(1, 10))
    ax.grid(alpha=0.3)
    ax.legend()

fig.suptitle(
    "QuantBioSR: Classical Restoration Benchmark"
)

plt.tight_layout()

plt.savefig(
    RESULTS / "classical_benchmark.png",
    dpi=250,
    bbox_inches="tight"
)

plt.show()