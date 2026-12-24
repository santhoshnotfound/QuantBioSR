from pathlib import Path

import numpy as np
import tifffile
import matplotlib.pyplot as plt

path = Path(
    "data/biosr/BioSR/Microtubules/test_gt/001.tif"
)

image = tifffile.imread(path)

print("Image shape:", image.shape)
print("Data type:", image.dtype)
print("Minimum intensity:", image.min())
print("Maximum intensity:", image.max())
print("Mean intensity:", image.mean())
print("Standard deviation:", image.std())

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

axes[0].imshow(image, cmap="gray")
axes[0].set_title("BioSR - Ground Truth")
axes[0].axis("off")

axes[1].hist(image.ravel(), bins=100)
axes[1].set_title("Pixel Intensity Distribution")
axes[1].set_xlabel("Pixel intensity")
axes[1].set_ylabel("Frequency")
axes[1].set_yscale("log")

plt.tight_layout()
plt.savefig("results/first_microscopy_image.png", dpi=200)
plt.show()