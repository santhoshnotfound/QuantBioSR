import sys
from pathlib import Path

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1])
)

import numpy as np
import torch
import tifffile
import matplotlib.pyplot as plt

from skimage.metrics import (
    peak_signal_noise_ratio,
    structural_similarity
)

from models.unet import ResidualUNet


ROOT = Path("data/biosr/BioSR/Microtubules")

model = ResidualUNet().cuda()

model.load_state_dict(
    torch.load(
        "checkpoints/unet_fp32_best.pth",
        weights_only=True
    )
)

model.eval()

torch.backends.cudnn.allow_tf32 = False

IMAGE_ID = "001.tif"
LEVELS = [1, 5, 9]


def load(path):

    return np.squeeze(
        tifffile.imread(path)
    ).astype(np.float32)


gt = load(
    ROOT / "test_gt" / IMAGE_ID
)

fig, axes = plt.subplots(
    3, 4, figsize=(15, 11)
)

for row, level in enumerate(LEVELS):

    wf = load(
        ROOT / "test_wf"
        / f"level_{level:02d}"
        / IMAGE_ID
    )

    x = torch.from_numpy(
        wf.copy()
    )[None, None].cuda()

    with torch.inference_mode():

        pred = model(x).squeeze().cpu().numpy()

    error = np.abs(gt - pred)

    psnr = peak_signal_noise_ratio(
        gt, pred, data_range=1.0
    )

    ssim = structural_similarity(
        gt, pred, data_range=1.0
    )

    images = [wf, pred, gt, error]

    titles = [
        f"Widefield - Level {level}",
        f"U-Net FP32\n{psnr:.2f} dB | {ssim:.4f}",
        "SIM Reference",
        "Absolute Error"
    ]

    for col in range(4):

        axes[row, col].imshow(
            images[col],
            cmap="magma" if col == 3 else "gray",
            vmin=0,
            vmax=0.3 if col == 3 else 1
        )

        axes[row, col].set_title(
            titles[col]
        )

        axes[row, col].axis("off")

fig.suptitle(
    "QuantBioSR: Neural Microscopy Reconstruction",
    fontsize=16
)

plt.tight_layout()

plt.savefig(
    "results/neural_reconstruction.png",
    dpi=250,
    bbox_inches="tight"
)

plt.show()