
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

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

print("=" * 60)
print("QuantBioSR: Precision Benchmark")
print("=" * 60)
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

print("\nFP32 model loaded successfully.")

params = sum(p.numel() for p in fp32.parameters())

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

print("\nCalibration samples:", len(calibration_dataset))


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

print("\nCalibrating W8A8 model...")

w8_ranges = calibrate_activations(
    w8_model,
    calibration_loader,
    device=DEVICE
)

print("\nCalibrating W4A8 model...")

w4_ranges = calibrate_activations(
    w4_model,
    calibration_loader,
    device=DEVICE
)

print("\nCalibrated W8 layers:", len(w8_ranges))
print("Calibrated W4 layers:", len(w4_ranges))

with open(
    RESULTS / "activation_ranges.json",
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
# 6. CREATE ALL PRECISION VARIANTS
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

    assert image.shape == (128, 128)
    assert np.isfinite(image).all()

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

    assert np.isfinite(prediction).all(), (
        f"Invalid prediction in {precision}"
    )

    return prediction


# ==========================================
# 9. IMAGE QUALITY METRICS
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
# 10. RUN BENCHMARK
# ==========================================

records = []

gt_files = sorted(
    (ROOT / "test_gt").glob("*.tif")
)

assert len(gt_files) == 150

total_evaluations = (
    len(gt_files) * 9 * len(models)
)

print("\nTest reference images:", len(gt_files))
print("Signal levels:", 9)
print("Precision configurations:", len(models))
print("Total evaluations:", total_evaluations)

print("\nStarting benchmark...\n")

for gt_path in tqdm(
    gt_files,
    desc="Precision benchmark"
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

        # Run all precision variants.

        for precision, model in models.items():

            predictions[precision] = predict(
                model,
                wf,
                precision
            )

        # Full-precision reconstruction reference.

        reference = predictions["FP32"]

        reference_metrics = calculate_metrics(
            gt,
            reference
        )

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

                **metrics
            })


# ==========================================
# 11. SAVE RAW RESULTS
# ==========================================

df = pd.DataFrame(records)

assert len(df) == total_evaluations

df.to_csv(
    RESULTS / "quantization_benchmark.csv",
    index=False
)

print("\nTotal evaluations completed:", len(df))


# ==========================================
# 12. GENERATE SUMMARY
# ==========================================

summary = df.groupby("precision")[
    [
        "psnr",
        "ssim",
        "mae",
        "rmse",
        "fp32_deviation_mae",
        "fp32_deviation_rmse",
        "psnr_drop",
        "ssim_drop"
    ]
].mean()

summary = summary.reindex(
    list(models.keys())
)

print("\n" + "=" * 60)
print("PRECISION COMPARISON")
print("=" * 60)

print(summary.round(6).to_string())

summary.to_csv(
    RESULTS / "quantization_summary.csv"
)


# ==========================================
# 13. SIGNAL-LEVEL SUMMARY
# ==========================================

signal_summary = df.groupby(
    ["precision", "signal_level"]
)[
    [
        "psnr",
        "ssim",
        "mae",
        "rmse",
        "fp32_deviation_mae",
        "fp32_deviation_rmse",
        "psnr_drop",
        "ssim_drop"
    ]
].mean().reset_index()

signal_summary.to_csv(
    RESULTS / "quantization_by_signal.csv",
    index=False
)


# ==========================================
# 14. VISUALIZATION
# ==========================================

fig, axes = plt.subplots(
    2, 2,
    figsize=(15, 10)
)

for precision in models:

    means = signal_summary[
        signal_summary["precision"] == precision
    ].sort_values("signal_level")

    levels = means["signal_level"]

    axes[0, 0].plot(
        levels,
        means["psnr"],
        marker="o",
        label=precision
    )

    axes[0, 1].plot(
        levels,
        means["ssim"],
        marker="o",
        label=precision
    )

    axes[1, 0].plot(
        levels,
        means["psnr_drop"],
        marker="o",
        label=precision
    )

    axes[1, 1].plot(
        levels,
        means["ssim_drop"],
        marker="o",
        label=precision
    )


titles = [
    "PSNR across signal levels",
    "SSIM across signal levels",
    "PSNR degradation relative to FP32",
    "SSIM degradation relative to FP32"
]

ylabels = [
    "PSNR (dB)",
    "SSIM",
    "PSNR drop (dB)",
    "SSIM drop"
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
    ax.legend()

fig.suptitle(
    "QuantBioSR: Weight and Activation Quantization",
    fontsize=16
)

plt.tight_layout()

plt.savefig(
    RESULTS / "quantization_benchmark.png",
    dpi=250,
    bbox_inches="tight"
)

print("\n" + "=" * 60)
print("BENCHMARK COMPLETE")
print("=" * 60)

print("\nSaved files:")

print("results/quantization_benchmark.csv")
print("results/quantization_summary.csv")
print("results/quantization_by_signal.csv")
print("results/activation_ranges.json")
print("results/quantization_benchmark.png")

plt.show()
