import sys
from pathlib import Path

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1])
)

import copy
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from tqdm import tqdm
from torch.utils.data import DataLoader, Subset

from skimage.metrics import (
    peak_signal_noise_ratio,
    structural_similarity
)

from models.dncnn import ResidualDnCNN
from models.quantization import quantize_tensor
from scripts.dataset import BioSRDataset

from metrics.fourier import fourier_metrics
from metrics.structural import structural_metrics


# ==========================================
# 1. CONFIGURATION
# ==========================================

DEVICE = "cuda"

CHECKPOINT = Path(
    "checkpoints/dncnn_fp32_best.pth"
)

RESULTS = Path("results/dncnn")

RESULTS.mkdir(parents=True, exist_ok=True)

MAX_SAMPLES = 256
BATCH_SIZE = 8
SEED = 42

BITS = [4, 8]

LAYER_TYPES = (
    nn.Conv2d,
    nn.ConvTranspose2d
)

assert torch.cuda.is_available()
assert CHECKPOINT.exists()

torch.manual_seed(SEED)
np.random.seed(SEED)

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

print("=" * 70)
print("QuantBioSR: Layer-wise Quantization Sensitivity")
print("=" * 70)

print("GPU:", torch.cuda.get_device_name(0))


# ==========================================
# 2. LOAD BASELINE MODEL
# ==========================================

fp32 = ResidualDnCNN().to(DEVICE)

fp32.load_state_dict(
    torch.load(
        CHECKPOINT,
        map_location=DEVICE,
        weights_only=True
    )
)

fp32.eval()

total_parameters = sum(
    p.numel()
    for p in fp32.parameters()
)

layers = {
    name: module.weight.numel()
    for name, module in fp32.named_modules()
    if isinstance(module, LAYER_TYPES)
}

total_weights = sum(layers.values())

print("\nTotal parameters:", total_parameters)
print("Quantizable weights:", total_weights)
print("Quantizable layers:", len(layers))

for name, count in layers.items():

    print(f"{name:25s} {count:8,d}")


# ==========================================
# 3. VALIDATION DATASET
# ==========================================

# Detect the existing validation CSV.
# Never fall back to the test dataset.

validation_split = None

for candidate in [
    "val",
    "validate",
    "validation"
]:

    if Path(
        f"data/{candidate}_pairs.csv"
    ).exists():

        validation_split = candidate
        break

if validation_split is None:

    raise FileNotFoundError(
        "Validation CSV not found. "
        "Expected val_pairs.csv, "
        "validate_pairs.csv or validation_pairs.csv."
    )

dataset = BioSRDataset(validation_split)

# Reject accidental use of test paths.

for column in ["wf", "gt"]:

    paths = (
        dataset.pairs[column]
        .astype(str)
        .str.lower()
        .str.replace("\\", "/", regex=False)
    )

    assert not paths.str.contains(
        r"(^|/)test(?:_|/|$)",
        regex=True
    ).any(), "Test data detected!"

rng = np.random.default_rng(SEED)

sample_count = min(
    MAX_SAMPLES,
    len(dataset)
)

assert sample_count > 0

indices = rng.choice(
    len(dataset),
    size=sample_count,
    replace=False
)

indices = sorted(indices.tolist())

subset = Subset(
    dataset,
    indices
)

loader = DataLoader(
    subset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

dataset.pairs.iloc[indices].to_csv(
    RESULTS / "sensitivity_validation_samples.csv",
    index=False
)

print("\nValidation split:", validation_split)
print("Available samples:", len(dataset))
print("Selected samples:", sample_count)


# ==========================================
# 4. CACHE VALIDATION IMAGES
# ==========================================

inputs = []
targets = []

print("\nCaching validation images...")

for wf, gt in tqdm(loader):

    inputs.append(wf)
    targets.append(gt)

inputs = torch.cat(inputs, dim=0)
targets = torch.cat(targets, dim=0)

targets = (
    targets.squeeze(1)
    .numpy()
    .astype(np.float32)
)

print("Input tensor:", inputs.shape)
print("Target array:", targets.shape)


# ==========================================
# 5. INFERENCE FUNCTION
# ==========================================

def predict_all(model):

    predictions = []

    model.eval()

    with torch.inference_mode():

        for start in range(
            0,
            len(inputs),
            BATCH_SIZE
        ):

            x = inputs[
                start:start + BATCH_SIZE
            ].to(DEVICE)

            pred = model(x)

            predictions.append(
                pred.float()
                .cpu()
                .numpy()
            )

    predictions = np.concatenate(
        predictions,
        axis=0
    ).squeeze(1)

    assert predictions.shape == targets.shape

    assert np.isfinite(
        predictions
    ).all()

    return predictions


# ==========================================
# 6. SINGLE-LAYER QUANTIZATION
# ==========================================

def quantize_single_layer(
    model,
    layer_name,
    bits
):

    quantized_model = copy.deepcopy(model)

    modules = dict(
        quantized_model.named_modules()
    )

    module = modules[layer_name]

    assert isinstance(
        module,
        LAYER_TYPES
    )

    with torch.no_grad():

        module.weight.copy_(
            quantize_tensor(
                module.weight,
                bits
            )
        )

    return quantized_model.eval()


# ==========================================
# 7. CONVENTIONAL METRICS
# ==========================================

def reconstruction_metrics(gt, pred):

    error = gt - pred

    return {

        "psnr": peak_signal_noise_ratio(
            gt,
            pred,
            data_range=1.0
        ),

        "ssim": structural_similarity(
            gt,
            pred,
            data_range=1.0
        ),

        "mae": float(
            np.abs(error).mean()
        ),

        "rmse": float(
            np.sqrt(
                (error ** 2).mean()
            )
        )
    }


# ==========================================
# 8. BASELINE PREDICTIONS
# ==========================================

print("\nGenerating FP32 predictions...")

reference_predictions = predict_all(fp32)

baseline_records = []

for i in tqdm(
    range(sample_count),
    desc="FP32 baseline metrics"
):

    gt = targets[i]
    pred = reference_predictions[i]

    conventional = reconstruction_metrics(
        gt,
        pred
    )

    frequency = fourier_metrics(
        gt,
        pred
    )

    structural = structural_metrics(
        gt,
        pred
    )

    baseline_records.append({

        **conventional,

        "gt_high_spectral_error":
            frequency["high_spectral_error"],

        "gt_cldice":
            structural["cldice"],

        "gt_skeleton_f1":
            structural["skeleton_f1"]
    })

baseline_df = pd.DataFrame(
    baseline_records
)

baseline_df["sample_index"] = indices

baseline_df.to_csv(
    RESULTS / "sensitivity_fp32_baseline.csv",
    index=False
)

print("\nFP32 validation baseline:")

print(
    baseline_df[
        [
            "psnr",
            "ssim",
            "gt_high_spectral_error",
            "gt_cldice"
        ]
    ].mean().round(6)
)


# ==========================================
# 9. LAYER SENSITIVITY EXPERIMENT
# ==========================================

records = []

configurations = [

    (layer_name, bits)

    for layer_name in layers

    for bits in BITS
]

total_evaluations = (
    len(configurations) * sample_count
)

print("\nQuantized configurations:",
      len(configurations))

print("Quantized evaluations:",
      total_evaluations)

print("Including FP32 baseline:",
      total_evaluations + sample_count)

start_time = time.time()

for layer_name, bits in tqdm(
    configurations,
    desc="Layer sensitivity"
):

    quantized_model = quantize_single_layer(
        fp32,
        layer_name,
        bits
    )

    predictions = predict_all(
        quantized_model
    )

    for i in range(sample_count):

        gt = targets[i]

        reference = reference_predictions[i]

        pred = predictions[i]

        baseline = baseline_records[i]

        conventional = reconstruction_metrics(
            gt,
            pred
        )

        fp32_fourier = fourier_metrics(
            reference,
            pred
        )

        gt_fourier = fourier_metrics(
            gt,
            pred
        )

        fp32_structural = structural_metrics(
            reference,
            pred
        )

        gt_structural = structural_metrics(
            gt,
            pred
        )

        records.append({

            "layer": layer_name,

            "bits": bits,

            "weight_count": layers[layer_name],

            "sample_index": indices[i],

            "psnr": conventional["psnr"],

            "ssim": conventional["ssim"],

            "mae": conventional["mae"],

            "psnr_drop": (
                baseline["psnr"]
                - conventional["psnr"]
            ),

            "ssim_drop": (
                baseline["ssim"]
                - conventional["ssim"]
            ),

            "fp32_deviation_mae": float(
                np.abs(reference - pred).mean()
            ),

            "low_spectral_error":
                fp32_fourier["low_spectral_error"],

            "mid_spectral_error":
                fp32_fourier["mid_spectral_error"],

            "high_spectral_error":
                fp32_fourier["high_spectral_error"],

            "high_energy_ratio":
                fp32_fourier["high_energy_ratio"],

            "gt_high_spectral_error":
                gt_fourier["high_spectral_error"],

            "gt_high_error_increase": (
                gt_fourier["high_spectral_error"]
                - baseline["gt_high_spectral_error"]
            ),

            "fp32_cldice":
                fp32_structural["cldice"],

            "topology_error": (
                1.0 - fp32_structural["cldice"]
            ),

            "skeleton_f1":
                fp32_structural["skeleton_f1"],

            "endpoint_error":
                fp32_structural["endpoint_error"],

            "component_error":
                fp32_structural["component_error"],

            "length_ratio":
                fp32_structural["length_ratio"],

            "gt_cldice":
                gt_structural["cldice"],

            "gt_cldice_drop": (
                baseline["gt_cldice"]
                - gt_structural["cldice"]
            )
        })

    del quantized_model

    torch.cuda.empty_cache()

    # Save progress after every configuration.

    pd.DataFrame(records).to_csv(
        RESULTS / "layer_sensitivity_raw.csv",
        index=False
    )

elapsed = time.time() - start_time

df = pd.DataFrame(records)

assert len(df) == total_evaluations

print("\nEvaluations completed:", len(df))
print(f"Elapsed time: {elapsed:.2f} seconds")


# ==========================================
# 10. AGGREGATE SENSITIVITY
# ==========================================

metric_columns = [

    "psnr",
    "ssim",
    "mae",

    "psnr_drop",
    "ssim_drop",

    "fp32_deviation_mae",

    "low_spectral_error",
    "mid_spectral_error",
    "high_spectral_error",

    "high_energy_ratio",

    "gt_high_spectral_error",
    "gt_high_error_increase",

    "fp32_cldice",
    "topology_error",

    "skeleton_f1",
    "endpoint_error",
    "component_error",
    "length_ratio",

    "gt_cldice",
    "gt_cldice_drop"
]

summary = df.groupby(
    ["layer", "bits", "weight_count"]
)[metric_columns].mean().reset_index()

df.groupby(
    ["layer", "bits"]
)[metric_columns].count().to_csv(
    RESULTS / "layer_sensitivity_valid_counts.csv"
)

summary.to_csv(
    RESULTS / "layer_sensitivity_summary.csv",
    index=False
)


# ==========================================
# 11. INT4 TO INT8 RECOVERY BENEFIT
# ==========================================

# Estimate the benefit of protecting a layer
# by upgrading its weights from 4 to 8 bits.

int4 = summary[
    summary["bits"] == 4
].set_index("layer")

int8 = summary[
    summary["bits"] == 8
].set_index("layer")

ranking = pd.DataFrame(
    index=list(layers.keys())
)

ranking.index.name = "layer"

ranking["weight_count"] = [
    layers[name]
    for name in ranking.index
]

ranking["frequency_recovery"] = (
    int4["high_spectral_error"]
    - int8["high_spectral_error"]
)

ranking["topology_recovery"] = (
    int4["topology_error"]
    - int8["topology_error"]
)

ranking["psnr_recovery"] = (
    int4["psnr_drop"]
    - int8["psnr_drop"]
)

ranking["gt_cldice_recovery"] = (
    int4["gt_cldice_drop"]
    - int8["gt_cldice_drop"]
)

ranking["gt_frequency_recovery"] = (
    int4["gt_high_error_increase"]
    - int8["gt_high_error_increase"]
)

ranking["additional_bits"] = (
    ranking["weight_count"] * 4
)

ranking["additional_kib"] = (
    ranking["additional_bits"]
    / 8
    / 1024
)


# ==========================================
# 12. NORMALIZE RECOVERY METRICS
# ==========================================

def normalize_positive(series):

    # Negative recovery means upgrading did
    # not improve the measured metric.

    values = series.clip(lower=0)

    maximum = values.max()

    if maximum <= 1e-12:

        return values * 0.0

    return values / maximum


ranking["frequency_score"] = (
    normalize_positive(
        ranking["frequency_recovery"]
    )
)

ranking["topology_score"] = (
    normalize_positive(
        ranking["topology_recovery"]
    )
)

ranking["reconstruction_score"] = (
    normalize_positive(
        ranking["psnr_recovery"]
    )
)

# Initial exploratory scoring weights.
# These are not final optimized coefficients.

ALPHA = 0.4
BETA = 0.4
GAMMA = 0.2

ranking["osg_score"] = (

    ALPHA * ranking["frequency_score"]

    + BETA * ranking["topology_score"]

    + GAMMA * ranking["reconstruction_score"]
)

ranking["benefit_per_kib"] = (

    ranking["osg_score"]

    / ranking["additional_kib"]
)

ranking = ranking.sort_values(
    "osg_score",
    ascending=False
)

ranking.to_csv(
    RESULTS / "layer_sensitivity_ranking.csv"
)


# ==========================================
# 13. PRINT RESULTS
# ==========================================

print("\n" + "=" * 70)
print("INT4 SINGLE-LAYER SENSITIVITY")
print("=" * 70)

print(
    int4[
        [
            "psnr_drop",
            "high_spectral_error",
            "topology_error",
            "endpoint_error"
        ]
    ].round(6).to_string()
)

print("\n" + "=" * 70)
print("OSG RECOVERY RANKING")
print("=" * 70)

print(
    ranking[
        [
            "frequency_recovery",
            "topology_recovery",
            "psnr_recovery",
            "osg_score"
        ]
    ].round(6).to_string()
)

print("\n" + "=" * 70)
print("COST-AWARE RECOVERY RANKING")
print("=" * 70)

print(
    ranking.sort_values(
        "benefit_per_kib",
        ascending=False
    )[
        [
            "weight_count",
            "additional_kib",
            "osg_score",
            "benefit_per_kib"
        ]
    ].round(6).to_string()
)

print("\n" + "=" * 70)
print("SIM-REFERENCE RECOVERY")
print("=" * 70)

print(
    ranking[
        [
            "gt_cldice_recovery",
            "gt_frequency_recovery"
        ]
    ].round(6).to_string()
)


# ==========================================
# 14. VISUALIZATION
# ==========================================

layer_names = list(layers.keys())

y = np.arange(len(layer_names))

fig, axes = plt.subplots(
    2, 3,
    figsize=(20, 12)
)

plot_settings = [

    (
        "psnr_drop",
        "PSNR degradation",
        "PSNR drop (dB)"
    ),

    (
        "high_spectral_error",
        "High-frequency sensitivity",
        "Relative spectral error"
    ),

    (
        "topology_error",
        "Structural topology sensitivity",
        "1 - clDice"
    ),

    (
        "endpoint_error",
        "Connectivity sensitivity",
        "Endpoint count error"
    )
]

for ax, settings in zip(
    axes.flat[:4],
    plot_settings
):

    column, title, xlabel = settings

    ax.barh(
        y - 0.18,
        int4.reindex(layer_names)[column],
        height=0.34,
        label="INT4"
    )

    ax.barh(
        y + 0.18,
        int8.reindex(layer_names)[column],
        height=0.34,
        label="INT8"
    )

    ax.set_yticks(y)
    ax.set_yticklabels(layer_names)
    ax.invert_yaxis()

    ax.set_title(title)
    ax.set_xlabel(xlabel)

    ax.grid(
        axis="x",
        alpha=0.25
    )

    ax.legend()


# Overall OSG recovery score.

ordered = ranking.sort_values(
    "osg_score",
    ascending=True
)

axes[1, 1].barh(
    ordered.index,
    ordered["osg_score"]
)

axes[1, 1].set_title(
    "Optical-structural recovery ranking"
)

axes[1, 1].set_xlabel(
    "OSG recovery score"
)

axes[1, 1].grid(
    axis="x",
    alpha=0.25
)


# Recovery benefit relative to storage cost.

ordered_cost = ranking.sort_values(
    "benefit_per_kib",
    ascending=True
)

axes[1, 2].barh(
    ordered_cost.index,
    ordered_cost["benefit_per_kib"]
)

axes[1, 2].set_title(
    "Cost-aware protection ranking"
)

axes[1, 2].set_xlabel(
    "Recovery score per additional KiB"
)

axes[1, 2].grid(
    axis="x",
    alpha=0.25
)

fig.suptitle(
    "QuantBioSR: Layer-wise Quantization Sensitivity",
    fontsize=18
)

plt.tight_layout()

plt.savefig(
    RESULTS / "layer_sensitivity.png",
    dpi=250,
    bbox_inches="tight"
)


# ==========================================
# 15. COMPLETION
# ==========================================

print("\n" + "=" * 70)
print("LAYER SENSITIVITY BENCHMARK COMPLETE")
print("=" * 70)

print("\nSaved files:")

for filename in [

    "sensitivity_validation_samples.csv",

    "sensitivity_fp32_baseline.csv",

    "layer_sensitivity_raw.csv",

    "layer_sensitivity_summary.csv",

    "layer_sensitivity_valid_counts.csv",

    "layer_sensitivity_ranking.csv",

    "layer_sensitivity.png"
]:

    print(f"results/{filename}")

plt.close(fig)
