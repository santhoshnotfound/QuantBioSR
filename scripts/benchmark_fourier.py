
import sys
from pathlib import Path

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1])
)

import copy
import json

import numpy as np
import pandas as pd
import torch
import tifffile
import matplotlib.pyplot as plt

from tqdm import tqdm
from torch.utils.data import DataLoader

from skimage.metrics import (
    peak_signal_noise_ratio,
    structural_similarity
)

from models.unet import ResidualUNet
from models.quantization import quantize_model
from scripts.dataset import BioSRDataset

from models.activation_quantization import (
    calibrate_activations,
    apply_activation_quantization
)

from metrics.fourier import fourier_metrics


# ==========================================
# 1. CONFIGURATION
# ==========================================

ROOT = Path("data/biosr/BioSR/Microtubules")
RESULTS = Path("results")
CHECKPOINT = Path("checkpoints/unet_fp32_best.pth")

DEVICE = "cuda"

RESULTS.mkdir(exist_ok=True)

assert torch.cuda.is_available(), "CUDA unavailable"
assert CHECKPOINT.exists(), "Checkpoint not found"
assert ROOT.exists(), "Dataset not found"

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

print("=" * 65)
print("QuantBioSR: Fourier-Domain Fidelity Benchmark")
print("=" * 65)

print("GPU:", torch.cuda.get_device_name(0))


# ==========================================
# 2. LOAD FP32 MODEL
# ==========================================

fp32 = ResidualUNet().to(DEVICE)

fp32.load_state_dict(
    torch.load(
        CHECKPOINT,
        map_location=DEVICE,
        weights_only=True
    )
)

fp32.eval()

params = sum(
    p.numel() for p in fp32.parameters()
)

print("\nFP32 model loaded successfully.")
print("Parameters:", f"{params:,}")


# ==========================================
# 3. CALIBRATION DATASET
# ==========================================

calibration_dataset = BioSRDataset("calibration")

calibration_loader = DataLoader(
    calibration_dataset,
    batch_size=8,
    shuffle=False,
    num_workers=0
)

print(
    "\nCalibration samples:",
    len(calibration_dataset)
)


# ==========================================
# 4. WEIGHT QUANTIZATION
# ==========================================

print("\nCreating INT8 weight model...")

w8_model = quantize_model(fp32, 8)
w8_model.eval()

print("Creating INT4 weight model...")

w4_model = quantize_model(fp32, 4)
w4_model.eval()


# ==========================================
# 5. ACTIVATION CALIBRATION
# ==========================================

print("\nCalibrating W8A8...")

w8_ranges = calibrate_activations(
    w8_model,
    calibration_loader,
    device=DEVICE
)

print("\nCalibrating W4A8...")

w4_ranges = calibrate_activations(
    w4_model,
    calibration_loader,
    device=DEVICE
)

print("Calibrated W8 layers:", len(w8_ranges))
print("Calibrated W4 layers:", len(w4_ranges))

with open(
    RESULTS / "fourier_activation_ranges.json",
    "w"
) as f:

    json.dump(
        {
            "W8A8": w8_ranges,
            "W4A8": w4_ranges
        },
        f,
        indent=4
    )


# ==========================================
# 6. PRECISION CONFIGURATIONS
# ==========================================

models = {

    "FP32": fp32,

    "FP16": copy.deepcopy(fp32).half(),

    "W8A32": w8_model,

    "W4A32": w4_model,

    "W8A8": apply_activation_quantization(
        w8_model,
        w8_ranges,
        bits=8
    ),

    "W4A8": apply_activation_quantization(
        w4_model,
        w4_ranges,
        bits=8
    )
}

for model in models.values():
    model.eval()

print("\nPrecision configurations:")

for precision in models:
    print(" -", precision)


# ==========================================
# 7. IMAGE LOADING
# ==========================================

def load_image(path):

    image = np.squeeze(
        tifffile.imread(path)
    ).astype(np.float32)

    assert image.shape == (128, 128), (
        f"Unexpected shape: {image.shape}"
    )

    assert np.isfinite(image).all(), (
        f"Invalid image: {path}"
    )

    return image


# ==========================================
# 8. MODEL INFERENCE
# ==========================================

def predict(model, image, precision):

    x = torch.from_numpy(
        image.copy()
    )[None, None].to(DEVICE)

    if precision == "FP16":
        x = x.half()

    with torch.inference_mode():

        prediction = model(x)

    prediction = (
        prediction.float()
        .squeeze()
        .cpu()
        .numpy()
    )

    assert prediction.shape == image.shape

    assert np.isfinite(prediction).all(), (
        f"Invalid prediction: {precision}"
    )

    return prediction


# ==========================================
# 9. CONVENTIONAL METRICS
# ==========================================

def calculate_metrics(gt, prediction):

    error = gt - prediction

    return {

        "psnr": peak_signal_noise_ratio(
            gt,
            prediction,
            data_range=1.0
        ),

        "ssim": structural_similarity(
            gt,
            prediction,
            data_range=1.0
        ),

        "mae": np.mean(
            np.abs(error)
        ),

        "rmse": np.sqrt(
            np.mean(error ** 2)
        )
    }


# ==========================================
# 10. FOURIER BENCHMARK
# ==========================================

records = []

gt_files = sorted(
    (ROOT / "test_gt").glob("*.tif")
)

assert len(gt_files) == 150, (
    f"Expected 150 test images, got {len(gt_files)}"
)

total_evaluations = (
    len(gt_files) * 9 * len(models)
)

print("\nTest reference images:", len(gt_files))
print("Signal levels: 9")
print("Precision configurations:", len(models))
print("Total evaluations:", total_evaluations)

print("\nStarting Fourier benchmark...\n")


for gt_path in tqdm(
    gt_files,
    desc="Fourier benchmark"
):

    gt = load_image(gt_path)

    for level in range(1, 10):

        wf_path = (
            ROOT
            / "test_wf"
            / f"level_{level:02d}"
            / gt_path.name
        )

        wf = load_image(wf_path)

        predictions = {}

        # Generate all precision predictions.

        for precision, model in models.items():

            predictions[precision] = predict(
                model,
                wf,
                precision
            )

        # Full-precision reference.

        reference = predictions["FP32"]

        reference_metrics = calculate_metrics(
            gt,
            reference
        )

        # Evaluate every precision configuration.

        for precision, pred in predictions.items():

            metrics = calculate_metrics(
                gt,
                pred
            )

            deviation = np.mean(
                np.abs(reference - pred)
            )

            deviation_rmse = np.sqrt(
                np.mean(
                    (reference - pred) ** 2
                )
            )

            # Fourier fidelity relative to SIM.
            # Measures overall reconstruction error.

            gt_fourier = fourier_metrics(
                gt,
                pred
            )

            # Fourier fidelity relative to FP32.
            # Isolates quantization-induced error.

            fp32_fourier = fourier_metrics(
                reference,
                pred
            )

            records.append({

                "image_id": gt_path.stem,

                "signal_level": level,

                "precision": precision,

                "fp32_deviation_mae": deviation,

                "fp32_deviation_rmse": deviation_rmse,

                "psnr_drop": (
                    reference_metrics["psnr"]
                    - metrics["psnr"]
                ),

                "ssim_drop": (
                    reference_metrics["ssim"]
                    - metrics["ssim"]
                ),

                **metrics,

                **{
                    f"gt_{k}": v
                    for k, v in gt_fourier.items()
                },

                **{
                    f"fp32_{k}": v
                    for k, v in fp32_fourier.items()
                }
            })


# ==========================================
# 11. SAVE RAW RESULTS
# ==========================================

df = pd.DataFrame(records)

assert len(df) == total_evaluations

df.to_csv(
    RESULTS / "fourier_benchmark.csv",
    index=False
)

print(
    "\nTotal evaluations completed:",
    len(df)
)


# ==========================================
# 12. GENERATE SUMMARY
# ==========================================

bands = ["low", "mid", "high"]

columns = [

    "psnr",
    "ssim",
    "mae",
    "rmse",

    "psnr_drop",
    "ssim_drop",

    "fp32_deviation_mae",
    "fp32_deviation_rmse",

    "fp32_low_spectral_error",
    "fp32_mid_spectral_error",
    "fp32_high_spectral_error",

    "fp32_low_energy_ratio",
    "fp32_mid_energy_ratio",
    "fp32_high_energy_ratio",

    "gt_low_spectral_error",
    "gt_mid_spectral_error",
    "gt_high_spectral_error",

    "gt_low_energy_ratio",
    "gt_mid_energy_ratio",
    "gt_high_energy_ratio"
]

summary = df.groupby(
    "precision"
)[columns].mean()

summary = summary.reindex(
    list(models.keys())
)

summary.to_csv(
    RESULTS / "fourier_summary.csv"
)


# ==========================================
# 13. PRINT RESULTS
# ==========================================

print("\n" + "=" * 65)
print("CONVENTIONAL RECONSTRUCTION METRICS")
print("=" * 65)

print(
    summary[
        [
            "psnr",
            "ssim",
            "mae",
            "rmse"
        ]
    ].round(6).to_string()
)

print("\n" + "=" * 65)
print("SPECTRAL ERROR RELATIVE TO FP32")
print("=" * 65)

print(
    summary[
        [
            "fp32_low_spectral_error",
            "fp32_mid_spectral_error",
            "fp32_high_spectral_error"
        ]
    ].round(6).to_string()
)

print("\n" + "=" * 65)
print("FREQUENCY ENERGY RATIOS RELATIVE TO FP32")
print("=" * 65)

print(
    summary[
        [
            "fp32_low_energy_ratio",
            "fp32_mid_energy_ratio",
            "fp32_high_energy_ratio"
        ]
    ].round(6).to_string()
)

print("\n" + "=" * 65)
print("HIGH-FREQUENCY FIDELITY RELATIVE TO SIM")
print("=" * 65)

print(
    summary[
        [
            "gt_high_spectral_error",
            "gt_high_energy_ratio"
        ]
    ].round(6).to_string()
)


# ==========================================
# 14. SIGNAL-LEVEL ANALYSIS
# ==========================================

signal_summary = df.groupby(
    ["precision", "signal_level"]
)[columns].mean().reset_index()

signal_summary.to_csv(
    RESULTS / "fourier_by_signal.csv",
    index=False
)


# ==========================================
# 15. VISUALIZATION
# ==========================================

fig, axes = plt.subplots(
    2, 3,
    figsize=(18, 10)
)

for precision in models:

    subset = signal_summary[
        signal_summary["precision"] == precision
    ].sort_values("signal_level")

    levels = subset["signal_level"]

    # Low, mid and high frequency errors.

    for col, band in enumerate(bands):

        axes[0, col].plot(
            levels,
            subset[
                f"fp32_{band}_spectral_error"
            ],
            marker="o",
            label=precision
        )

    # High-frequency energy relative to FP32.

    axes[1, 0].plot(
        levels,
        subset["fp32_high_energy_ratio"],
        marker="o",
        label=precision
    )

    # High-frequency error relative to SIM.

    axes[1, 1].plot(
        levels,
        subset["gt_high_spectral_error"],
        marker="o",
        label=precision
    )

    # High-frequency energy relative to SIM.

    axes[1, 2].plot(
        levels,
        subset["gt_high_energy_ratio"],
        marker="o",
        label=precision
    )


titles = [

    "Low-frequency error vs FP32",

    "Mid-frequency error vs FP32",

    "High-frequency error vs FP32",

    "High-frequency energy vs FP32",

    "High-frequency error vs SIM",

    "High-frequency energy vs SIM"
]

ylabels = [

    "Relative spectral error",

    "Relative spectral error",

    "Relative spectral error",

    "Energy ratio",

    "Relative spectral error",

    "Energy ratio"
]

for ax, title, ylabel in zip(
    axes.flat,
    titles,
    ylabels
):

    ax.set_title(title)

    ax.set_xlabel("Signal level")

    ax.set_ylabel(ylabel)

    ax.set_xticks(range(1, 10))

    ax.grid(alpha=0.3)

    ax.legend(fontsize=8)


# Ideal energy ratio reference lines.

axes[1, 0].axhline(
    1.0,
    linestyle="--",
    color="black",
    alpha=0.5
)

axes[1, 2].axhline(
    1.0,
    linestyle="--",
    color="black",
    alpha=0.5
)

fig.suptitle(
    "QuantBioSR: Spatial Frequency Fidelity",
    fontsize=17
)

plt.tight_layout()

plt.savefig(
    RESULTS / "fourier_benchmark.png",
    dpi=250,
    bbox_inches="tight"
)


# ==========================================
# 16. COMPLETION
# ==========================================

print("\n" + "=" * 65)
print("FOURIER BENCHMARK COMPLETE")
print("=" * 65)

print("\nSaved files:")

print("results/fourier_benchmark.csv")
print("results/fourier_summary.csv")
print("results/fourier_by_signal.csv")
print("results/fourier_activation_ranges.json")
print("results/fourier_benchmark.png")

plt.show()
