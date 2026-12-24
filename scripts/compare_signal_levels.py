from pathlib import Path

import numpy as np
import tifffile
import matplotlib.pyplot as plt
from skimage.transform import resize
from skimage.metrics import peak_signal_noise_ratio
from skimage.metrics import structural_similarity

ROOT = Path("data/biosr/BioSR/Microtubules")
IMAGE_ID = "001.tif"


def load_image(path):
    image = tifffile.imread(path)
    return np.squeeze(image).astype(np.float32)


gt = load_image(ROOT / "test_gt" / IMAGE_ID)

print("Ground truth shape:", gt.shape)

fig, axes = plt.subplots(2, 5, figsize=(18, 8))

vmin = 0
vmax = 1

for level in range(1, 10):

    path = (
        ROOT
        / "test_wf"
        / f"level_{level:02d}"
        / IMAGE_ID
    )

    wf = load_image(path)

    print(f"Level {level} shape: {wf.shape}")

    # Match reference dimensions if necessary
    if wf.shape != gt.shape:
        wf = resize(
            wf,
            gt.shape,
            order=3,
            preserve_range=True,
            anti_aliasing=True
        )

    psnr = peak_signal_noise_ratio(
        gt, wf, data_range=1.0
    )

    ssim = structural_similarity(
        gt, wf, data_range=1.0
    )

    ax = axes.flat[level - 1]

    ax.imshow(
        wf,
        cmap="gray",
        vmin=vmin,
        vmax=vmax
    )

    ax.set_title(
        f"Level {level}\n"
        f"PSNR: {psnr:.2f} dB\n"
        f"SSIM: {ssim:.4f}"
    )

    ax.axis("off")

    print(
        f"Level {level}: "
        f"PSNR={psnr:.2f}, SSIM={ssim:.4f}"
    )

axes.flat[9].imshow(
    gt,
    cmap="gray",
    vmin=vmin,
    vmax=vmax
)

axes.flat[9].set_title("SIM Ground Truth")
axes.flat[9].axis("off")

fig.suptitle(
    "QuantBioSR: Fluorescence Imaging Across Signal Levels",
    fontsize=16
)

plt.tight_layout()

plt.savefig(
    "results/signal_level_comparison.png",
    dpi=200,
    bbox_inches="tight"
)

plt.show()