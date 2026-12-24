
import sys
from pathlib import Path

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1])
)

import copy

import numpy as np
import pandas as pd
import torch
import tifffile
import matplotlib.pyplot as plt

from tqdm import tqdm
from torch.utils.data import DataLoader

from models.unet import ResidualUNet
from models.quantization import quantize_model
from scripts.dataset import BioSRDataset

from models.activation_quantization import (
    calibrate_activations,
    apply_activation_quantization
)

from metrics.structural import structural_metrics


# ==========================================
# 1. CONFIGURATION
# ==========================================

ROOT = Path("data/biosr/BioSR/Microtubules")

RESULTS = Path("results")

CHECKPOINT = Path(
    "checkpoints/unet_fp32_best.pth"
)

DEVICE = "cuda"

RESULTS.mkdir(exist_ok=True)

assert torch.cuda.is_available()
assert CHECKPOINT.exists()
assert ROOT.exists()

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

print("=" * 65)
print("QuantBioSR: Structural Fidelity Benchmark")
print("=" * 65)

print("GPU:", torch.cuda.get_device_name(0))


# ==========================================
# 2. LOAD MODEL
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


# ==========================================
# 3. CALIBRATION
# ==========================================

calibration_loader = DataLoader(
    BioSRDataset("calibration"),
    batch_size=8,
    shuffle=False,
    num_workers=0
)

w8_model = quantize_model(fp32, 8)
w4_model = quantize_model(fp32, 4)

w8_ranges = calibrate_activations(
    w8_model,
    calibration_loader,
    device=DEVICE
)

w4_ranges = calibrate_activations(
    w4_model,
    calibration_loader,
    device=DEVICE
)


# ==========================================
# 4. PRECISION CONFIGURATIONS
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


# ==========================================
# 5. IMAGE LOADING
# ==========================================

def load_image(path):

    image = np.squeeze(
        tifffile.imread(path)
    ).astype(np.float32)

    assert image.shape == (128, 128)
    assert np.isfinite(image).all()

    return image


# ==========================================
# 6. INFERENCE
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

    assert np.isfinite(prediction).all()
    assert prediction.shape == image.shape

    return prediction


# ==========================================
# 7. STRUCTURAL BENCHMARK
# ==========================================

records = []

gt_files = sorted(
    (ROOT / "test_gt").glob("*.tif")
)

assert len(gt_files) == 150

total_evaluations = (
    len(gt_files) * 9 * len(models)
)

print("\nTotal evaluations:", total_evaluations)

for gt_path in tqdm(
    gt_files,
    desc="Structural benchmark"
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

        for precision, model in models.items():

            predictions[precision] = predict(
                model,
                wf,
                precision
            )

        reference = predictions["FP32"]

        for precision, pred in predictions.items():

            gt_metrics = structural_metrics(
                gt,
                pred
            )

            fp32_metrics = structural_metrics(
                reference,
                pred
            )

            records.append({

                "image_id": gt_path.stem,

                "signal_level": level,

                "precision": precision,

                **{
                    f"gt_{k}": v
                    for k, v in gt_metrics.items()
                },

                **{
                    f"fp32_{k}": v
                    for k, v in fp32_metrics.items()
                }
            })


# ==========================================
# 8. SAVE RESULTS
# ==========================================

df = pd.DataFrame(records)

assert len(df) == total_evaluations

df.to_csv(
    RESULTS / "structural_benchmark.csv",
    index=False
)

columns = [

    "fp32_dice",

    "fp32_skeleton_precision",

    "fp32_skeleton_recall",

    "fp32_skeleton_f1",

    "fp32_cldice",

    "fp32_length_ratio",

    "fp32_endpoint_error",

    "fp32_component_error",

    "gt_dice",

    "gt_skeleton_precision",

    "gt_skeleton_recall",

    "gt_skeleton_f1",

    "gt_cldice",

    "gt_length_ratio",

    "gt_endpoint_error",

    "gt_component_error"
]

summary = df.groupby(
    "precision"
)[columns].mean()

summary = summary.reindex(
    list(models.keys())
)

summary.to_csv(
    RESULTS / "structural_summary.csv"
)

# Report undefined measurements rather than
# silently hiding them.

df.groupby("precision")[columns].count().to_csv(
    RESULTS / "structural_valid_counts.csv"
)


# ==========================================
# 9. PRINT RESULTS
# ==========================================

print("\nSTRUCTURAL FIDELITY VS FP32\n")

print(
    summary[
        [
            "fp32_dice",
            "fp32_skeleton_f1",
            "fp32_cldice",
            "fp32_length_ratio"
        ]
    ].round(6).to_string()
)

print("\nCONNECTIVITY ERRORS VS FP32\n")

print(
    summary[
        [
            "fp32_endpoint_error",
            "fp32_component_error"
        ]
    ].round(6).to_string()
)

print("\nSTRUCTURAL FIDELITY VS SIM\n")

print(
    summary[
        [
            "gt_dice",
            "gt_skeleton_f1",
            "gt_cldice",
            "gt_length_ratio"
        ]
    ].round(6).to_string()
)


# ==========================================
# 10. SIGNAL-LEVEL SUMMARY
# ==========================================

signal_summary = df.groupby(
    ["precision", "signal_level"]
)[columns].mean().reset_index()

signal_summary.to_csv(
    RESULTS / "structural_by_signal.csv",
    index=False
)


# ==========================================
# 11. VISUALIZATION
# ==========================================

fig, axes = plt.subplots(
    2, 3,
    figsize=(18, 10)
)

plot_columns = [

    "fp32_skeleton_f1",

    "fp32_cldice",

    "fp32_length_ratio",

    "fp32_endpoint_error",

    "fp32_component_error",

    "gt_cldice"
]

titles = [

    "Skeleton F1 vs FP32",

    "clDice vs FP32",

    "Skeleton length ratio vs FP32",

    "Endpoint count error vs FP32",

    "Component count error vs FP32",

    "clDice vs SIM reference"
]

for precision in models:

    subset = signal_summary[
        signal_summary["precision"] == precision
    ].sort_values("signal_level")

    for ax, column in zip(
        axes.flat,
        plot_columns
    ):

        ax.plot(
            subset["signal_level"],
            subset[column],
            marker="o",
            label=precision
        )

for ax, title in zip(
    axes.flat,
    titles
):

    ax.set_title(title)

    ax.set_xlabel("Signal level")

    ax.set_xticks(range(1, 10))

    ax.grid(alpha=0.3)

    ax.legend(fontsize=8)

axes[0, 2].axhline(
    1.0,
    linestyle="--",
    color="black",
    alpha=0.5
)

fig.suptitle(
    "QuantBioSR: Filament Structural Fidelity",
    fontsize=17
)

plt.tight_layout()

plt.savefig(
    RESULTS / "structural_benchmark.png",
    dpi=250,
    bbox_inches="tight"
)

print("\nSTRUCTURAL BENCHMARK COMPLETE")

print("\nSaved files:")

print("results/structural_benchmark.csv")
print("results/structural_summary.csv")
print("results/structural_by_signal.csv")
print("results/structural_valid_counts.csv")
print("results/structural_benchmark.png")

plt.show()
