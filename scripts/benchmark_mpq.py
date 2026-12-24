
import sys
from pathlib import Path

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1])
)

import copy
import json
import time
import hashlib

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import tifffile
import matplotlib.pyplot as plt

from tqdm import tqdm

from skimage.metrics import (
    peak_signal_noise_ratio,
    structural_similarity
)

from models.unet import ResidualUNet
from models.quantization import quantize_tensor

from metrics.fourier import fourier_metrics
from metrics.structural import structural_metrics


# ==========================================
# 1. CONFIGURATION
# ==========================================

DEVICE = "cuda"

ROOT = Path("data/biosr/BioSR/Microtubules")
RESULTS = Path("results")
CACHE = RESULTS / "mpq_cache"

CHECKPOINT = Path(
    "checkpoints/unet_fp32_best.pth"
)

ALLOCATIONS = RESULTS / "mpq_allocations.json"

BATCH_SIZE = 16
SEED = 42

LAYER_TYPES = (
    nn.Conv2d,
    nn.ConvTranspose2d
)

RESULTS.mkdir(exist_ok=True)
CACHE.mkdir(exist_ok=True)

assert torch.cuda.is_available()
assert CHECKPOINT.exists()
assert ALLOCATIONS.exists()
assert ROOT.exists()

torch.manual_seed(SEED)
np.random.seed(SEED)

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

START_TIME = time.time()

print("=" * 75)
print("QuantBioSR: Mixed-Precision Comparative Benchmark")
print("=" * 75)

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

layers = {
    name: module.weight.numel()
    for name, module in fp32.named_modules()
    if isinstance(module, LAYER_TYPES)
}

total_weights = sum(layers.values())

print("\nQuantizable layers:", len(layers))
print("Quantizable weights:", total_weights)


# ==========================================
# 3. LOAD AND VALIDATE ALLOCATIONS
# ==========================================

with open(ALLOCATIONS, "r") as f:
    allocations = json.load(f)

assert isinstance(allocations, dict)

unique_allocations = {}
allocation_metadata = []


def allocation_signature(allocation):

    payload = json.dumps(
        allocation,
        sort_keys=True
    )

    return hashlib.sha256(
        payload.encode()
    ).hexdigest()[:20]


for allocation_id, config in allocations.items():

    allocation = config["allocation"]

    assert set(allocation) == set(layers), (
        f"Layer mismatch: {allocation_id}"
    )

    assert all(
        bits in (4, 8, 32)
        for bits in allocation.values()
    )

    total_bits = sum(
        layers[name] * bits
        for name, bits in allocation.items()
    )

    average_bits = total_bits / total_weights

    weight_kib = total_bits / 8 / 1024

    compression_ratio = 32 / average_bits

    assert total_bits == config["total_bits"]

    assert average_bits <= (
        config["target_budget"] + 1e-8
    )

    signature = allocation_signature(allocation)

    unique_allocations[signature] = allocation

    allocation_metadata.append({

        "allocation_id": allocation_id,
        "signature": signature,

        "method": config["method"],
        "target_budget": config["target_budget"],
        "trial": config["trial"],

        "total_weights": total_weights,
        "total_bits": total_bits,
        "average_bits": average_bits,
        "weight_kib": weight_kib,

        "compression_ratio": compression_ratio,

        "protected_layers": sum(
            bits == 8
            for bits in allocation.values()
        ),

        "protected_layer_names": ";".join(
            name
            for name, bits in allocation.items()
            if bits == 8
        )
    })

metadata = pd.DataFrame(allocation_metadata)

metadata.to_csv(
    RESULTS / "mpq_allocation_mapping.csv",
    index=False
)

fp32_signature = allocation_signature({
    name: 32 for name in layers
})

assert fp32_signature in unique_allocations

print("\nOriginal configurations:", len(allocations))
print("Unique configurations:", len(unique_allocations))

print(
    "Duplicate configurations:",
    len(allocations) - len(unique_allocations)
)


# ==========================================
# 4. LOAD TEST DATASET
# ==========================================

def load_image(path):

    image = np.squeeze(
        tifffile.imread(path)
    ).astype(np.float32)

    assert image.shape == (128, 128)
    assert np.isfinite(image).all()

    return image


gt_files = sorted(
    (ROOT / "test_gt").glob("*.tif")
)

assert len(gt_files) == 150

inputs = []
targets = []
sample_metadata = []
source_paths = []

print("\nCaching test images...")

for gt_path in tqdm(gt_files):

    gt = load_image(gt_path)

    source_paths.append(gt_path)

    for level in range(1, 10):

        wf_path = (
            ROOT
            / "test_wf"
            / f"level_{level:02d}"
            / gt_path.name
        )

        wf = load_image(wf_path)

        source_paths.append(wf_path)

        inputs.append(wf)
        targets.append(gt)

        sample_metadata.append({

            "image_id": gt_path.stem,
            "signal_level": level
        })

inputs = torch.from_numpy(
    np.stack(inputs)
).unsqueeze(1)

targets = np.stack(targets)

sample_metadata = pd.DataFrame(sample_metadata)

sample_count = len(inputs)

assert sample_count == 1350

print("\nTest reference images:", len(gt_files))
print("Signal levels: 9")
print("Test inputs:", sample_count)

print(
    "Unique model evaluations:",
    sample_count * len(unique_allocations)
)

print(
    "Expanded evaluation records:",
    sample_count * len(allocations)
)


# ==========================================
# 5. CACHE VERSION
# ==========================================

# Invalidate cached results if the checkpoint,
# dataset, benchmark or metric code changes.

fingerprint = hashlib.sha256()

fingerprint.update(torch.__version__.encode())

fingerprint_paths = [

    CHECKPOINT,
    Path(__file__),

    Path("models/unet.py"),
    Path("models/quantization.py"),

    Path("metrics/fourier.py"),
    Path("metrics/structural.py")
]

for path in fingerprint_paths:

    fingerprint.update(path.read_bytes())

for path in source_paths:

    fingerprint.update(str(path).encode())
    fingerprint.update(path.read_bytes())

cache_version = fingerprint.hexdigest()[:20]

CACHE = CACHE / cache_version
CACHE.mkdir(exist_ok=True)

print("\nCache version:", cache_version)


# ==========================================
# 6. MIXED-PRECISION MODEL
# ==========================================

def build_mixed_model(allocation):

    model = copy.deepcopy(fp32)

    modules = dict(model.named_modules())

    with torch.no_grad():

        for name, bits in allocation.items():

            if bits == 32:
                continue

            module = modules[name]

            module.weight.copy_(
                quantize_tensor(
                    module.weight,
                    bits
                )
            )

    return model.eval()


# ==========================================
# 7. BATCHED INFERENCE
# ==========================================

def predict_all(model):

    predictions = []

    model.eval()

    with torch.inference_mode():

        for start in range(
            0,
            sample_count,
            BATCH_SIZE
        ):

            x = inputs[
                start:start + BATCH_SIZE
            ].to(DEVICE)

            pred = model(x)

            predictions.append(
                pred.float().cpu().numpy()
            )

    predictions = np.concatenate(
        predictions,
        axis=0
    ).squeeze(1)

    assert predictions.shape == targets.shape
    assert np.isfinite(predictions).all()

    return predictions


# ==========================================
# 8. CONVENTIONAL METRICS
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
            np.sqrt((error ** 2).mean())
        )
    }


# ==========================================
# 9. FP32 REFERENCE
# ==========================================

print("\nGenerating FP32 reference predictions...")

reference_predictions = predict_all(fp32)

baseline_records = []

for i in tqdm(
    range(sample_count),
    desc="FP32 reference metrics"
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

        **{
            f"gt_{k}": v
            for k, v in frequency.items()
        },

        **{
            f"gt_{k}": v
            for k, v in structural.items()
        }
    })

baseline_df = pd.DataFrame(baseline_records)

print("\nFP32 baseline:")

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
# 10. EVALUATE UNIQUE ALLOCATION
# ==========================================

def evaluate_allocation(signature, allocation):

    cache_path = CACHE / f"{signature}.csv"

    if cache_path.exists():

        cached = pd.read_csv(cache_path)

        expected = sample_metadata.reset_index(
            drop=True
        )

        actual = cached[
            ["image_id", "signal_level"]
        ].reset_index(drop=True)

        valid = (
            len(cached) == sample_count
            and actual.astype(str).equals(
                expected.astype(str)
            )
            and "fp32_cldice" in cached
            and "gt_high_spectral_error" in cached
        )

        if valid:

            print(
                f"Loaded cached allocation: {signature}"
            )

            return cached

    if signature == fp32_signature:

        predictions = reference_predictions

    else:

        model = build_mixed_model(allocation)

        predictions = predict_all(model)

        del model

        torch.cuda.empty_cache()

    records = []

    for i in tqdm(
        range(sample_count),
        desc=f"Metrics {signature[:8]}",
        leave=False
    ):

        gt = targets[i]
        pred = predictions[i]
        reference = reference_predictions[i]

        baseline = baseline_records[i]

        conventional = reconstruction_metrics(
            gt,
            pred
        )

        gt_fourier = fourier_metrics(
            gt,
            pred
        )

        fp32_fourier = fourier_metrics(
            reference,
            pred
        )

        gt_structural = structural_metrics(
            gt,
            pred
        )

        fp32_structural = structural_metrics(
            reference,
            pred
        )

        records.append({

            "image_id":
                sample_metadata.iloc[i]["image_id"],

            "signal_level":
                sample_metadata.iloc[i]["signal_level"],

            **conventional,

            "psnr_drop":
                baseline["psnr"]
                - conventional["psnr"],

            "ssim_drop":
                baseline["ssim"]
                - conventional["ssim"],

            "fp32_deviation_mae": float(
                np.abs(reference - pred).mean()
            ),

            **{
                f"gt_{k}": v
                for k, v in gt_fourier.items()
            },

            **{
                f"fp32_{k}": v
                for k, v in fp32_fourier.items()
            },

            **{
                f"gt_{k}": v
                for k, v in gt_structural.items()
            },

            **{
                f"fp32_{k}": v
                for k, v in fp32_structural.items()
            }
        })

    df = pd.DataFrame(records)

    assert len(df) == sample_count

    # Atomic write prevents incomplete cache files.

    temp_path = cache_path.with_suffix(".tmp")

    df.to_csv(temp_path, index=False)

    temp_path.replace(cache_path)

    return df


# ==========================================
# 11. RUN BENCHMARK
# ==========================================

unique_results = []

for index, (signature, allocation) in enumerate(
    unique_allocations.items(),
    start=1
):

    print("\n" + "-" * 75)

    print(
        f"Configuration {index}/"
        f"{len(unique_allocations)}"
    )

    matching = metadata[
        metadata["signature"] == signature
    ]

    print(
        "Allocation IDs:",
        ", ".join(matching["allocation_id"])
    )

    print(
        "Average bits:",
        round(matching.iloc[0]["average_bits"], 6)
    )

    df = evaluate_allocation(
        signature,
        allocation
    )

    df["signature"] = signature

    unique_results.append(df)

    print(
        df[
            [
                "psnr",
                "ssim",
                "fp32_high_spectral_error",
                "fp32_cldice",
                "gt_cldice"
            ]
        ].mean().round(6)
    )

unique_df = pd.concat(
    unique_results,
    ignore_index=True
)

unique_df.to_csv(
    RESULTS / "mpq_unique_benchmark.csv",
    index=False
)


# ==========================================
# 12. EXPAND DUPLICATE ALLOCATIONS
# ==========================================

# Preserve all original methods and trials,
# even when their allocations are identical.

df = metadata.merge(
    unique_df,
    on="signature",
    how="inner"
)

assert len(df) == (
    len(allocations) * sample_count
)

df.to_csv(
    RESULTS / "mpq_benchmark.csv",
    index=False
)

print("\nExpanded records:", len(df))


# ==========================================
# 13. AGGREGATE METRICS
# ==========================================

metric_columns = [

    "psnr",
    "ssim",
    "mae",
    "rmse",

    "psnr_drop",
    "ssim_drop",
    "fp32_deviation_mae",

    "fp32_low_spectral_error",
    "fp32_mid_spectral_error",
    "fp32_high_spectral_error",

    "fp32_high_energy_ratio",

    "gt_high_spectral_error",
    "gt_high_energy_ratio",

    "fp32_dice",
    "fp32_skeleton_f1",
    "fp32_cldice",
    "fp32_length_ratio",

    "fp32_endpoint_error",
    "fp32_component_error",

    "gt_dice",
    "gt_skeleton_f1",
    "gt_cldice",
    "gt_length_ratio",

    "gt_endpoint_error",
    "gt_component_error"
]

assert set(metric_columns).issubset(df.columns)

summary = df.groupby(
    "allocation_id"
)[metric_columns].mean().reset_index()

summary = metadata.merge(
    summary,
    on="allocation_id"
)

summary.to_csv(
    RESULTS / "mpq_summary.csv",
    index=False
)

df.groupby(
    "allocation_id"
)[metric_columns].count().to_csv(
    RESULTS / "mpq_valid_counts.csv"
)

signal_summary = df.groupby(
    ["allocation_id", "signal_level"]
)[metric_columns].mean().reset_index()

signal_summary = metadata.merge(
    signal_summary,
    on="allocation_id"
)

signal_summary.to_csv(
    RESULTS / "mpq_by_signal.csv",
    index=False
)


# ==========================================
# 14. RECOVERY RELATIVE TO UNIFORM INT4
# ==========================================

baseline_fp32 = summary[
    summary["method"] == "FP32"
].iloc[0]

baseline_int4 = summary[
    summary["method"] == "Uniform-INT4"
].iloc[0]


def recovery_percentage(values, low, high):

    denominator = high - low

    if abs(denominator) < 1e-12:

        return np.full(len(values), np.nan)

    return 100 * (
        values - low
    ) / denominator


summary["psnr_recovery_pct"] = recovery_percentage(

    summary["psnr"],

    baseline_int4["psnr"],
    baseline_fp32["psnr"]
)

summary["frequency_recovery_pct"] = recovery_percentage(

    summary["fp32_high_spectral_error"],

    baseline_int4["fp32_high_spectral_error"],
    baseline_fp32["fp32_high_spectral_error"]
)

summary["topology_recovery_pct"] = recovery_percentage(

    summary["fp32_cldice"],

    baseline_int4["fp32_cldice"],
    baseline_fp32["fp32_cldice"]
)

summary["gt_cldice_change_vs_int4"] = (

    summary["gt_cldice"]
    - baseline_int4["gt_cldice"]
)

summary["gt_frequency_improvement_vs_int4"] = (

    baseline_int4["gt_high_spectral_error"]
    - summary["gt_high_spectral_error"]
)

summary.to_csv(
    RESULTS / "mpq_summary.csv",
    index=False
)


# ==========================================
# 15. METHOD-LEVEL COMPARISON
# ==========================================

# Random trials are averaged rather than
# selecting the best test-set result.

comparison_columns = [

    "average_bits",
    "weight_kib",
    "compression_ratio",

    "psnr",
    "ssim",

    "fp32_high_spectral_error",
    "fp32_cldice",
    "fp32_endpoint_error",

    "gt_high_spectral_error",
    "gt_cldice",

    "psnr_recovery_pct",
    "frequency_recovery_pct",
    "topology_recovery_pct"
]

method_summary = summary.groupby(
    ["method", "target_budget"]
)[comparison_columns].mean().reset_index()

method_summary.to_csv(
    RESULTS / "mpq_method_summary.csv",
    index=False
)

random_results = summary[
    summary["method"] == "Random-MPQ"
]

random_summary = random_results.groupby(
    "target_budget"
)[comparison_columns].agg(
    ["mean", "std", "min", "max", "count"]
)

random_summary.to_csv(
    RESULTS / "mpq_random_summary.csv"
)


# ==========================================
# 16. PARETO FRONTIER
# ==========================================

# Minimize storage and spectral error.
# Maximize structural fidelity and PSNR.

def pareto_mask(values):

    efficient = np.ones(
        len(values),
        dtype=bool
    )

    for i in range(len(values)):

        dominated = np.any(

            np.all(
                values <= values[i],
                axis=1
            )

            & np.any(
                values < values[i],
                axis=1
            )
        )

        efficient[i] = not dominated

    return efficient


pareto_columns = [

    "weight_kib",
    "fp32_high_spectral_error",
    "fp32_cldice",
    "psnr"
]

pareto_candidates = summary.drop_duplicates(
    "signature"
).dropna(
    subset=pareto_columns
).copy()

objectives = np.column_stack([

    pareto_candidates["weight_kib"],

    pareto_candidates[
        "fp32_high_spectral_error"
    ],

    -pareto_candidates["fp32_cldice"],

    -pareto_candidates["psnr"]
])

pareto = pareto_candidates[
    pareto_mask(objectives)
].sort_values("weight_kib")

pareto.to_csv(
    RESULTS / "mpq_pareto.csv",
    index=False
)


# ==========================================
# 17. PRINT MAIN RESULTS
# ==========================================

print("\n" + "=" * 75)
print("UNIFORM PRECISION BASELINES")
print("=" * 75)

display_columns = [

    "method",
    "target_budget",
    "average_bits",
    "compression_ratio",

    "psnr",
    "ssim",

    "fp32_high_spectral_error",
    "fp32_cldice",

    "gt_high_spectral_error",
    "gt_cldice"
]

print(
    summary[
        summary["method"].isin([
            "FP32",
            "Uniform-INT8",
            "Uniform-INT4"
        ])
    ][display_columns].round(6).to_string(
        index=False
    )
)

print("\n" + "=" * 75)
print("OSG-MPQ RESULTS")
print("=" * 75)

osg = summary[
    summary["method"] == "OSG-MPQ"
].sort_values("target_budget")

print(
    osg[display_columns].round(6).to_string(
        index=False
    )
)

print("\n" + "=" * 75)
print("OSG-MPQ RECOVERY RELATIVE TO UNIFORM INT4")
print("=" * 75)

print(
    osg[
        [
            "target_budget",
            "average_bits",
            "compression_ratio",
            "psnr_recovery_pct",
            "frequency_recovery_pct",
            "topology_recovery_pct",
            "gt_cldice_change_vs_int4"
        ]
    ].round(6).to_string(index=False)
)

print("\n" + "=" * 75)
print("ALL ALLOCATION METHODS")
print("=" * 75)

print(
    method_summary[
        display_columns
    ].round(6).to_string(index=False)
)


# ==========================================
# 18. PLOT SETTINGS
# ==========================================

COLORS = {

    "FP32": "#222222",
    "Uniform-INT8": "#2ca02c",
    "Uniform-INT4": "#d62728",

    "OSG-MPQ": "#1f77b4",
    "PSNR-MPQ": "#ff7f0e",
    "Frequency-MPQ": "#9467bd",
    "Topology-MPQ": "#17becf",
    "Random-MPQ": "#8c564b"
}

METHODS = [

    "OSG-MPQ",
    "PSNR-MPQ",
    "Frequency-MPQ",
    "Topology-MPQ",
    "Random-MPQ"
]

BASELINES = [

    "FP32",
    "Uniform-INT8",
    "Uniform-INT4"
]


# ==========================================
# 19. COMPRESSION-FIDELITY TRADEOFF
# ==========================================

fig, axes = plt.subplots(
    2, 3,
    figsize=(19, 11),
    layout="constrained"
)

tradeoff_metrics = [

    ("psnr", "Reconstruction quality", "PSNR (dB)"),

    ("ssim", "Image similarity", "SSIM"),

    (
        "fp32_high_spectral_error",
        "High-frequency preservation",
        "Relative spectral error"
    ),

    (
        "fp32_cldice",
        "Topology preservation",
        "clDice vs FP32"
    ),

    (
        "gt_cldice",
        "SIM structural fidelity",
        "clDice vs SIM"
    ),

    (
        "gt_high_spectral_error",
        "SIM frequency fidelity",
        "Relative spectral error"
    )
]

for ax, (column, title, ylabel) in zip(
    axes.flat,
    tradeoff_metrics
):

    for method in METHODS:

        subset = method_summary[
            method_summary["method"] == method
        ].sort_values("average_bits")

        ax.plot(

            subset["average_bits"],
            subset[column],

            marker="o",

            linewidth=(
                2.8 if method == "OSG-MPQ"
                else 1.5
            ),

            color=COLORS[method],
            label=method
        )

        if method == "Random-MPQ":

            trials = random_results

            ax.scatter(

                trials["average_bits"],
                trials[column],

                color=COLORS[method],
                alpha=0.25,
                s=12
            )

    for method in BASELINES:

        row = summary[
            summary["method"] == method
        ].iloc[0]

        ax.axhline(

            row[column],

            linestyle="--",
            color=COLORS[method],
            alpha=0.7,

            label=method
        )

    ax.set_title(title)
    ax.set_xlabel("Actual average weight bits")
    ax.set_ylabel(ylabel)

    ax.grid(alpha=0.25)

handles, labels = axes[0, 0].get_legend_handles_labels()

fig.legend(

    handles,
    labels,

    loc="outside lower center",
    ncol=4,
    fontsize=9
)

fig.suptitle(

    "QuantBioSR: Mixed-Precision Compression–Fidelity Tradeoff",
    fontsize=18
)

fig.savefig(

    RESULTS / "mpq_tradeoff.png",

    dpi=250,
    bbox_inches="tight"
)


# ==========================================
# 20. SIGNAL-LEVEL COMPARISON
# ==========================================

# Use a fixed intermediate budget.
# Do not choose it based on test performance.

PLOT_BUDGET = 4.25

fig2, axes2 = plt.subplots(

    2, 3,
    figsize=(19, 11),
    layout="constrained"
)

signal_metrics = [

    ("psnr", "PSNR across signal levels"),

    ("ssim", "SSIM across signal levels"),

    (
        "fp32_high_spectral_error",
        "High-frequency error vs FP32"
    ),

    (
        "fp32_cldice",
        "Topology fidelity vs FP32"
    ),

    (
        "fp32_endpoint_error",
        "Connectivity error vs FP32"
    ),

    (
        "gt_cldice",
        "Structural fidelity vs SIM"
    )
]

for ax, (column, title) in zip(
    axes2.flat,
    signal_metrics
):

    for method in BASELINES + METHODS:

        subset = signal_summary[
            signal_summary["method"] == method
        ]

        if method in METHODS:

            subset = subset[
                np.isclose(
                    subset["target_budget"],
                    PLOT_BUDGET
                )
            ]

        if subset.empty:
            continue

        grouped = subset.groupby(
            "signal_level"
        )[column].mean()

        ax.plot(

            grouped.index,
            grouped.values,

            marker="o",
            color=COLORS[method],

            linewidth=(
                2.8 if method == "OSG-MPQ"
                else 1.4
            ),

            label=method
        )

    ax.set_title(title)
    ax.set_xlabel("Signal level")
    ax.set_xticks(range(1, 10))
    ax.grid(alpha=0.25)

handles, labels = axes2[0, 0].get_legend_handles_labels()

fig2.legend(

    handles,
    labels,

    loc="outside lower center",
    ncol=4,
    fontsize=9
)

fig2.suptitle(

    f"QuantBioSR: Signal-Level Robustness "
    f"at {PLOT_BUDGET}-Bit Target Budget",

    fontsize=18
)

fig2.savefig(

    RESULTS / "mpq_signal_comparison.png",

    dpi=250,
    bbox_inches="tight"
)


# ==========================================
# 21. ALLOCATION STRATEGY ABLATION
# ==========================================

fig3, axes3 = plt.subplots(

    1, 3,
    figsize=(19, 6),
    layout="constrained"
)

ablation_metrics = [

    (
        "psnr_recovery_pct",
        "Reconstruction recovery"
    ),

    (
        "frequency_recovery_pct",
        "High-frequency recovery"
    ),

    (
        "topology_recovery_pct",
        "Topology recovery"
    )
]

budgets = sorted(
    osg["target_budget"].unique()
)

x = np.arange(len(budgets))

width = 0.15

for ax, (column, title) in zip(
    axes3.flat,
    ablation_metrics
):

    for i, method in enumerate(METHODS):

        subset = method_summary[
            method_summary["method"] == method
        ].set_index("target_budget")

        values = subset.reindex(
            budgets
        )[column]

        errors = None

        if method == "Random-MPQ":

            errors = random_results.groupby(
                "target_budget"
            )[column].std().reindex(
                budgets
            ).fillna(0).values

        ax.bar(

            x + (i - 2) * width,

            values,

            width=width,

            color=COLORS[method],
            label=method,

            yerr=errors,
            capsize=2
        )

    ax.axhline(

        100,
        linestyle="--",
        color="black",
        alpha=0.5
    )

    ax.axhline(
        0,
        color="black",
        linewidth=0.7
    )

    ax.set_xticks(x)
    ax.set_xticklabels(budgets)

    ax.set_title(title)
    ax.set_xlabel("Target average weight bits")
    ax.set_ylabel("Recovery (%)")

    ax.grid(
        axis="y",
        alpha=0.25
    )

handles, labels = axes3[0].get_legend_handles_labels()

fig3.legend(

    handles,
    labels,

    loc="outside lower center",
    ncol=5
)

fig3.suptitle(

    "QuantBioSR: Allocation Strategy Ablation",

    fontsize=18
)

fig3.savefig(

    RESULTS / "mpq_ablation.png",

    dpi=250,
    bbox_inches="tight"
)


# ==========================================
# 22. COMPLETION
# ==========================================

elapsed = time.time() - START_TIME

print("\n" + "=" * 75)
print("MIXED-PRECISION BENCHMARK COMPLETE")
print("=" * 75)

print("Original configurations:", len(allocations))

print(
    "Unique configurations:",
    len(unique_allocations)
)

print("Unique evaluations:", len(unique_df))
print("Expanded evaluations:", len(df))

print(f"Elapsed time: {elapsed / 60:.2f} minutes")

print("\nSaved files:")

for filename in [

    "mpq_allocation_mapping.csv",
    "mpq_unique_benchmark.csv",
    "mpq_benchmark.csv",
    "mpq_summary.csv",
    "mpq_by_signal.csv",
    "mpq_valid_counts.csv",
    "mpq_method_summary.csv",
    "mpq_random_summary.csv",
    "mpq_pareto.csv",
    "mpq_tradeoff.png",
    "mpq_signal_comparison.png",
    "mpq_ablation.png"
]:

    print(f"results/{filename}")

print("\nIMPORTANT:")

print(
    "Compression ratios represent theoretical "
    "packed convolution-weight storage."
)

print(
    "Fake quantization does not demonstrate "
    "actual inference acceleration or GPU memory savings."
)

plt.show()
