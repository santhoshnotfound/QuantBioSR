
import sys
from pathlib import Path

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1])
)

import copy
import json
import hashlib
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from tqdm import tqdm
from scipy.stats import spearmanr, kendalltau

from skimage.metrics import (
    peak_signal_noise_ratio,
    structural_similarity,
)

from models.unet import ResidualUNet
from models.quantization import quantize_tensor
from metrics.fourier import fourier_metrics
from metrics.structural import structural_metrics
from scripts.dataset import BioSRDataset


# ============================================================
# 1. CONFIGURATION
# ============================================================

DEVICE = "cuda"
BATCH_SIZE = 16
SEED = 42

# Change this only if your validation CSV has a
# different split name, such as validation_pairs.csv.
SPLIT = "validation"

RESULTS = Path("results")
CHECKPOINT = Path("checkpoints/unet_fp32_best.pth")

ALLOCATIONS = RESULTS / "exhaustive_allocations.json"
SCORES = RESULTS / "exhaustive_all_allocations.csv"

CACHE = RESULTS / "exhaustive_validation_cache"

RESULTS.mkdir(exist_ok=True)
CACHE.mkdir(exist_ok=True)

assert torch.cuda.is_available()
assert CHECKPOINT.exists()
assert ALLOCATIONS.exists()
assert SCORES.exists()

assert Path(f"data/{SPLIT}_pairs.csv").exists(), (
    f"Missing data/{SPLIT}_pairs.csv"
)

torch.manual_seed(SEED)
np.random.seed(SEED)

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

START_TIME = time.time()

print("=" * 80)
print("QUANTBIOSR EMPIRICAL ALLOCATION VALIDATION")
print("=" * 80)

print("GPU:", torch.cuda.get_device_name(0))
print("Dataset split:", SPLIT)


# ============================================================
# 2. LOAD MODEL
# ============================================================

fp32 = ResidualUNet().to(DEVICE)

fp32.load_state_dict(
    torch.load(
        CHECKPOINT,
        map_location=DEVICE,
        weights_only=True,
    )
)

fp32.eval()

layers = {
    name: module.weight.numel()
    for name, module in fp32.named_modules()
    if isinstance(
        module,
        (nn.Conv2d, nn.ConvTranspose2d),
    )
}

total_weights = sum(layers.values())

assert len(layers) == 13
assert total_weights == 465216

print("Quantizable layers:", len(layers))
print("Quantizable weights:", total_weights)


# ============================================================
# 3. SIGNATURE FUNCTIONS
# ============================================================

def allocation_signature(allocation):

    payload = json.dumps(
        allocation,
        sort_keys=True,
    )

    return hashlib.sha256(
        payload.encode()
    ).hexdigest()[:20]


def exhaustive_signature(allocation):

    payload = json.dumps(
        allocation,
        sort_keys=True,
        separators=(",", ":"),
    )

    return hashlib.sha256(
        payload.encode()
    ).hexdigest()[:20]


# ============================================================
# 4. LOAD ALLOCATIONS
# ============================================================

with open(ALLOCATIONS, "r") as f:
    configs = json.load(f)

score_table = pd.read_csv(SCORES).set_index(
    "signature"
)

score_columns = [
    "predicted_frequency",
    "predicted_topology",
    "predicted_psnr",
    "predicted_osg",
]

baseline_methods = {
    "FP32": 32,
    "Uniform-INT8": 8,
    "Uniform-INT4": 4,
}

for method, bits in baseline_methods.items():

    configs[method] = {
        "method": method,
        "target_budget": float(bits),
        "trial": 0,
        "allocation": {
            name: bits for name in layers
        },
    }

unique_allocations = {}
metadata_records = []

for allocation_id, config in configs.items():

    allocation = config["allocation"]

    assert set(allocation) == set(layers)

    assert all(
        bits in (4, 8, 32)
        for bits in allocation.values()
    )

    signature = allocation_signature(allocation)

    search_signature = exhaustive_signature(
        allocation
    )

    total_bits = sum(
        layers[name] * bits
        for name, bits in allocation.items()
    )

    average_bits = total_bits / total_weights

    assert average_bits <= (
        config["target_budget"] + 1e-8
    )

    if "total_bits" in config:
        assert total_bits == config["total_bits"]

    unique_allocations[signature] = allocation

    predicted = {
        column: np.nan
        for column in score_columns
    }

    if search_signature in score_table.index:

        row = score_table.loc[search_signature]

        predicted = {
            column: float(row[column])
            for column in score_columns
        }

    metadata_records.append({
        "allocation_id": allocation_id,
        "signature": signature,
        "exhaustive_signature": search_signature,
        "method": config["method"],
        "target_budget": config["target_budget"],
        "trial": config.get("trial", 0),
        "total_bits": total_bits,
        "average_bits": average_bits,
        "weight_kib": total_bits / 8192,
        "compression_ratio": 32 / average_bits,
        "protected_layers": sum(
            bits == 8
            for bits in allocation.values()
        ),
        "protected_layer_names": ";".join(
            name
            for name, bits in allocation.items()
            if bits == 8
        ),
        **predicted,
    })

metadata = pd.DataFrame(metadata_records)

metadata.to_csv(
    RESULTS / "exhaustive_validation_mapping.csv",
    index=False,
)

baseline_signatures = {
    method: allocation_signature({
        name: bits for name in layers
    })
    for method, bits in baseline_methods.items()
}

fp32_signature = baseline_signatures["FP32"]

print("\nExpanded configurations:", len(metadata))
print("Unique configurations:", len(unique_allocations))


# ============================================================
# 5. LOAD VALIDATION DATASET
# ============================================================

dataset = BioSRDataset(SPLIT)

assert len(dataset) > 0

assert not dataset.pairs.duplicated(
    ["wf", "gt"]
).any(), "Duplicate validation pairs"

inputs = []
targets = []
sample_records = []

print("\nCaching validation images...")

for i in tqdm(range(len(dataset))):

    wf, gt = dataset[i]

    row = dataset.pairs.iloc[i]

    inputs.append(wf)
    targets.append(gt.squeeze(0).numpy())

    sample_records.append({
        "sample_id": i,
        "image_id": str(row["gt"]),
        "wf_path": str(row["wf"]),
        "gt_path": str(row["gt"]),
    })

inputs = torch.stack(inputs)
targets = np.stack(targets)

sample_metadata = pd.DataFrame(sample_records)

sample_count = len(inputs)

assert inputs.shape == (
    sample_count, 1, 128, 128
)

assert targets.shape == (
    sample_count, 128, 128
)

print("\nValidation samples:", sample_count)

print(
    "Unique reference paths:",
    sample_metadata["image_id"].nunique(),
)

print(
    "Total unique model evaluations:",
    sample_count * len(unique_allocations),
)


# ============================================================
# 6. CACHE FINGERPRINT
# ============================================================

fingerprint = hashlib.sha256()

fingerprint.update(
    torch.__version__.encode()
)

fingerprint.update(
    np.__version__.encode()
)

fingerprint.update(
    torch.cuda.get_device_name(0).encode()
)

fingerprint_paths = [
    CHECKPOINT,
    Path(__file__),
    Path("models/unet.py"),
    Path("models/quantization.py"),
    Path("metrics/fourier.py"),
    Path("metrics/structural.py"),
    Path("scripts/dataset.py"),
    Path(f"data/{SPLIT}_pairs.csv"),
]

for path in fingerprint_paths:

    fingerprint.update(
        path.read_bytes()
    )

# Hash the actual validation data.
fingerprint.update(
    inputs.numpy().tobytes()
)

fingerprint.update(
    targets.tobytes()
)

cache_version = fingerprint.hexdigest()[:20]

CACHE = CACHE / cache_version
CACHE.mkdir(exist_ok=True)

print("Cache version:", cache_version)


# ============================================================
# 7. MODEL CONSTRUCTION AND INFERENCE
# ============================================================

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
                    bits,
                )
            )

    return model.eval()


def predict_all(model):

    predictions = []

    model.eval()

    with torch.inference_mode():

        for start in range(
            0, sample_count, BATCH_SIZE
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
        axis=0,
    ).squeeze(1)

    assert predictions.shape == targets.shape
    assert np.isfinite(predictions).all()

    return predictions


# ============================================================
# 8. RECONSTRUCTION METRICS
# ============================================================

def reconstruction_metrics(gt, pred):

    error = gt - pred

    return {
        "psnr": peak_signal_noise_ratio(
            gt, pred, data_range=1.0
        ),

        "ssim": structural_similarity(
            gt, pred, data_range=1.0
        ),

        "mae": float(
            np.abs(error).mean()
        ),

        "rmse": float(
            np.sqrt((error ** 2).mean())
        ),
    }


# ============================================================
# 9. FP32 REFERENCE
# ============================================================

print("\nGenerating FP32 reference predictions...")

reference_predictions = predict_all(fp32)

baseline_records = [
    reconstruction_metrics(gt, pred)
    for gt, pred in zip(
        targets,
        reference_predictions,
    )
]


# ============================================================
# 10. EVALUATE ALLOCATION
# ============================================================

METRICS = [
    "psnr",
    "ssim",
    "mae",
    "rmse",
    "psnr_drop",
    "ssim_drop",
    "fp32_deviation_mae",
    "fp32_high_spectral_error",
    "fp32_cldice",
    "fp32_endpoint_error",
    "fp32_component_error",
    "gt_high_spectral_error",
    "gt_cldice",
    "gt_endpoint_error",
    "gt_component_error",
]


def evaluate_allocation(signature, allocation):

    cache_path = CACHE / f"{signature}.csv"

    if cache_path.exists():

        cached = pd.read_csv(cache_path)

        if (
            len(cached) == sample_count
            and set(METRICS).issubset(cached.columns)
            and np.array_equal(
                cached["sample_id"].to_numpy(),
                np.arange(sample_count),
            )
        ):

            print("Loaded cached allocation")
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
        leave=False,
    ):

        gt = targets[i]
        pred = predictions[i]
        ref = reference_predictions[i]

        conventional = reconstruction_metrics(
            gt, pred
        )

        gt_fourier = fourier_metrics(
            gt, pred
        )

        fp32_fourier = fourier_metrics(
            ref, pred
        )

        gt_structural = structural_metrics(
            gt, pred
        )

        fp32_structural = structural_metrics(
            ref, pred
        )

        records.append({
            **sample_records[i],
            **conventional,

            "psnr_drop": (
                baseline_records[i]["psnr"]
                - conventional["psnr"]
            ),

            "ssim_drop": (
                baseline_records[i]["ssim"]
                - conventional["ssim"]
            ),

            "fp32_deviation_mae": float(
                np.abs(ref - pred).mean()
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
            },
        })

    df = pd.DataFrame(records)

    assert len(df) == sample_count
    assert set(METRICS).issubset(df.columns)

    temp_path = cache_path.with_suffix(".tmp")

    df.to_csv(temp_path, index=False)

    temp_path.replace(cache_path)

    return df


# ============================================================
# 11. RUN ALL UNIQUE CONFIGURATIONS
# ============================================================

unique_results = []

for index, (signature, allocation) in enumerate(
    unique_allocations.items(),
    start=1,
):

    print("\n" + "-" * 80)

    print(
        f"Configuration {index}/"
        f"{len(unique_allocations)}"
    )

    matching = metadata[
        metadata["signature"] == signature
    ]

    print(
        "Methods:",
        ", ".join(
            matching["method"].unique()
        ),
    )

    print(
        "Average bits:",
        round(
            matching.iloc[0]["average_bits"],
            6,
        ),
    )

    df = evaluate_allocation(
        signature,
        allocation,
    )

    df["signature"] = signature

    unique_results.append(df)

    print(
        df[[
            "psnr",
            "ssim",
            "fp32_high_spectral_error",
            "fp32_cldice",
            "gt_cldice",
        ]].mean().round(6)
    )

unique_df = pd.concat(
    unique_results,
    ignore_index=True,
)

assert len(unique_df) == (
    sample_count * len(unique_allocations)
)

assert not unique_df.duplicated(
    ["signature", "sample_id"]
).any()

unique_df.to_csv(
    RESULTS / "exhaustive_validation_benchmark.csv",
    index=False,
)


# ============================================================
# 12. AGGREGATE RESULTS
# ============================================================

# Require a common finite sample set for each metric
# across all allocations.

clean = unique_df.copy()

clean[METRICS] = clean[METRICS].replace(
    [np.inf, -np.inf],
    np.nan,
)

valid_counts = []

for metric in METRICS:

    counts = clean.groupby(
        "sample_id"
    )[metric].count()

    valid_ids = counts[
        counts == len(unique_allocations)
    ].index

    clean.loc[
        ~clean["sample_id"].isin(valid_ids),
        metric,
    ] = np.nan

    valid_counts.append({
        "metric": metric,
        "valid_samples": len(valid_ids),
        "total_samples": sample_count,
    })

pd.DataFrame(valid_counts).to_csv(
    RESULTS / "exhaustive_validation_valid_counts.csv",
    index=False,
)

metric_summary = clean.groupby(
    "signature"
)[METRICS].mean().reset_index()

summary = metadata.merge(
    metric_summary,
    on="signature",
    validate="many_to_one",
)

unique_summary = summary.drop_duplicates(
    "signature"
).copy()


# ============================================================
# 13. RECOVERY RELATIVE TO INT4
# ============================================================

fp32_row = unique_summary[
    unique_summary["signature"]
    == baseline_signatures["FP32"]
].iloc[0]

int4_row = unique_summary[
    unique_summary["signature"]
    == baseline_signatures["Uniform-INT4"]
].iloc[0]


def recovery(values, low, high):

    denominator = high - low

    if (
        not np.isfinite(denominator)
        or abs(denominator) < 1e-12
    ):

        return np.full(len(values), np.nan)

    return (
        100 * (values - low) / denominator
    )


def add_recovery(frame):

    frame = frame.copy()

    recovery_metrics = {
        "psnr_recovery_pct": "psnr",

        "frequency_recovery_pct":
            "fp32_high_spectral_error",

        "topology_recovery_pct":
            "fp32_cldice",
    }

    for output, metric in recovery_metrics.items():

        frame[output] = recovery(
            frame[metric],
            int4_row[metric],
            fp32_row[metric],
        )

    # Match the original combined objective weights.
    # Recovery percentages are not clipped.

    frame["empirical_osg_recovery"] = (
        0.4 * frame["frequency_recovery_pct"]
        + 0.4 * frame["topology_recovery_pct"]
        + 0.2 * frame["psnr_recovery_pct"]
    )

    return frame


summary = add_recovery(summary)

unique_summary = summary.drop_duplicates(
    "signature"
).copy()

summary.to_csv(
    RESULTS / "exhaustive_validation_summary.csv",
    index=False,
)

unique_summary.to_csv(
    RESULTS / "exhaustive_validation_unique_summary.csv",
    index=False,
)


# ============================================================
# 14. PREDICTED VS EMPIRICAL CORRELATIONS
# ============================================================

CORRELATION_PAIRS = [
    (
        "predicted_frequency",
        "frequency_recovery_pct",
        "Frequency",
    ),
    (
        "predicted_topology",
        "topology_recovery_pct",
        "Topology",
    ),
    (
        "predicted_psnr",
        "psnr_recovery_pct",
        "Reconstruction",
    ),
    (
        "predicted_osg",
        "empirical_osg_recovery",
        "Combined OSG",
    ),
]

# Exclude uniform baselines from candidate correlations.
# Deduplicate by allocation, not method name.

candidate_signatures = set(
    metadata.loc[
        ~metadata["method"].isin(
            baseline_methods.keys()
        ),
        "signature",
    ]
)

candidate_summary = unique_summary[
    unique_summary["signature"].isin(
        candidate_signatures
    )
].copy()

correlation_records = []


def calculate_correlations(frame, scope):

    for predicted, empirical, label in (
        CORRELATION_PAIRS
    ):

        valid = frame[[
            predicted,
            empirical,
        ]].dropna()

        n = len(valid)

        if (
            n < 3
            or valid[predicted].nunique() < 2
            or valid[empirical].nunique() < 2
        ):

            rho = np.nan
            tau = np.nan

        else:

            rho = spearmanr(
                valid[predicted],
                valid[empirical],
            ).statistic

            tau = kendalltau(
                valid[predicted],
                valid[empirical],
            ).statistic

        correlation_records.append({
            "scope": scope,
            "objective": label,
            "n_allocations": n,
            "spearman_rho": rho,
            "kendall_tau": tau,
        })


calculate_correlations(
    candidate_summary,
    "All shortlisted candidates",
)

# Within-budget correlations help distinguish
# sensitivity prediction from the general benefit
# of allocating more INT8 weights.

for budget in sorted(
    metadata["target_budget"].unique()
):

    if budget > 5:
        continue

    budget_signatures = set(
        metadata.loc[
            np.isclose(
                metadata["target_budget"],
                budget,
            )
            & ~metadata["method"].isin(
                baseline_methods.keys()
            ),
            "signature",
        ]
    )

    subset = candidate_summary[
        candidate_summary["signature"].isin(
            budget_signatures
        )
    ]

    if not subset.empty:

        calculate_correlations(
            subset,
            f"Budget {budget:.2f}",
        )

correlations = pd.DataFrame(
    correlation_records
)

correlations.to_csv(
    RESULTS / "exhaustive_validation_correlations.csv",
    index=False,
)


# ============================================================
# 15. EMPIRICAL PARETO FRONTIER
# ============================================================

def pareto_mask(values):

    efficient = np.ones(
        len(values),
        dtype=bool,
    )

    for i in range(len(values)):

        dominated = np.any(
            np.all(
                values <= values[i],
                axis=1,
            )
            & np.any(
                values < values[i],
                axis=1,
            )
        )

        efficient[i] = not dominated

    return efficient


pareto_columns = [
    "weight_kib",
    "fp32_high_spectral_error",
    "fp32_cldice",
    "psnr",
]

pareto_candidates = unique_summary.dropna(
    subset=pareto_columns
).copy()

objectives = np.column_stack([
    pareto_candidates["weight_kib"],
    pareto_candidates["fp32_high_spectral_error"],
    -pareto_candidates["fp32_cldice"],
    -pareto_candidates["psnr"],
])

pareto = pareto_candidates[
    pareto_mask(objectives)
].sort_values("average_bits")

pareto.to_csv(
    RESULTS / "exhaustive_validation_pareto.csv",
    index=False,
)


# ============================================================
# 16. PREDICTED OPTIMUM VS EMPIRICAL BEST
# ============================================================

objective_definitions = {
    "OSG": (
        "predicted_osg",
        "empirical_osg_recovery",
    ),
    "PSNR": (
        "predicted_psnr",
        "psnr_recovery_pct",
    ),
    "Frequency": (
        "predicted_frequency",
        "frequency_recovery_pct",
    ),
    "Topology": (
        "predicted_topology",
        "topology_recovery_pct",
    ),
}

comparison_records = []

for budget in [
    4.01, 4.10, 4.25, 4.50, 5.00
]:

    feasible = candidate_summary[
        candidate_summary["average_bits"]
        <= budget + 1e-8
    ]

    for objective, (
        predicted_column,
        empirical_column,
    ) in objective_definitions.items():

        original = summary[
            (
                summary["method"]
                == f"Exact-{objective}"
            )
            & np.isclose(
                summary["target_budget"],
                budget,
            )
            & (summary["trial"] == 0)
        ]

        if original.empty:
            continue

        original = original.iloc[0]

        # Compare within the same achieved storage cap.
        # This prevents a higher-bit candidate from
        # automatically winning due to extra precision.

        matched = feasible[
            feasible["total_bits"]
            <= original["total_bits"]
        ].dropna(
            subset=[empirical_column]
        )

        if (
            matched.empty
            or not np.isfinite(
                original[empirical_column]
            )
        ):
            continue

        best = matched.sort_values(
            [
                empirical_column,
                "total_bits",
                "signature",
            ],
            ascending=[False, True, True],
        ).iloc[0]

        comparison_records.append({
            "target_budget": budget,
            "objective": objective,

            "predicted_optimum_signature":
                original["signature"],

            "empirical_best_signature":
                best["signature"],

            "predicted_optimum_bits":
                original["average_bits"],

            "empirical_best_bits":
                best["average_bits"],

            "predicted_optimum_recovery":
                original[empirical_column],

            "empirical_best_recovery":
                best[empirical_column],

            "empirical_gain_pp": (
                best[empirical_column]
                - original[empirical_column]
            ),

            "identical_allocation": (
                original["signature"]
                == best["signature"]
            ),

            "exact_storage_match": (
                original["total_bits"]
                == best["total_bits"]
            ),

            "n_evaluated_candidates":
                len(matched),

            "predicted_optimum_layers":
                original["protected_layer_names"],

            "empirical_best_layers":
                best["protected_layer_names"],
        })

comparison = pd.DataFrame(
    comparison_records
)

comparison.to_csv(
    RESULTS / "exhaustive_validation_comparison.csv",
    index=False,
)


# ============================================================
# 17. PREDICTED VS EMPIRICAL FIGURE
# ============================================================

fig, axes = plt.subplots(
    2, 2,
    figsize=(13, 10),
    layout="constrained",
)

for ax, (
    predicted,
    empirical,
    label,
) in zip(
    axes.flat,
    CORRELATION_PAIRS,
):

    valid = candidate_summary.dropna(
        subset=[predicted, empirical]
    )

    scatter = ax.scatter(
        valid[predicted],
        valid[empirical],
        c=valid["average_bits"],
        cmap="viridis",
        s=55,
        edgecolors="black",
        linewidths=0.3,
    )

    row = correlations[
        (
            correlations["scope"]
            == "All shortlisted candidates"
        )
        & (correlations["objective"] == label)
    ].iloc[0]

    rho = row["spearman_rho"]
    tau = row["kendall_tau"]

    ax.set_title(
        f"{label}\n"
        f"Spearman = {rho:.3f}, "
        f"Kendall = {tau:.3f}"
    )

    ax.set_xlabel("Predicted additive sensitivity")
    ax.set_ylabel("Empirical recovery (%)")
    ax.grid(alpha=0.2)

    fig.colorbar(
        scatter,
        ax=ax,
        label="Average weight bits",
    )

fig.suptitle(
    "QuantBioSR: Sensitivity Prediction Validation",
    fontsize=16,
)

fig.savefig(
    RESULTS / "exhaustive_prediction_correlation.png",
    dpi=300,
    bbox_inches="tight",
)

plt.close(fig)


# ============================================================
# 18. EMPIRICAL PARETO FIGURE
# ============================================================

fig, axes = plt.subplots(
    1, 3,
    figsize=(17, 5),
    layout="constrained",
)

plot_metrics = [
    (
        "psnr_recovery_pct",
        "Reconstruction recovery",
    ),
    (
        "frequency_recovery_pct",
        "High-frequency recovery",
    ),
    (
        "topology_recovery_pct",
        "Topology recovery",
    ),
]

osg = summary[
    (summary["method"] == "Exact-OSG")
    & (summary["trial"] == 0)
].sort_values("average_bits")

pareto_plot = pareto[
    pareto["average_bits"] <= 5
]

for ax, (metric, title) in zip(
    axes,
    plot_metrics,
):

    ax.scatter(
        candidate_summary["average_bits"],
        candidate_summary[metric],
        color="#999999",
        alpha=0.65,
        s=35,
        label="Shortlisted allocations",
    )

    ax.scatter(
        pareto_plot["average_bits"],
        pareto_plot[metric],
        color="#2ca02c",
        marker="D",
        s=40,
        label="Joint Pareto candidates",
    )

    ax.plot(
        osg["average_bits"],
        osg[metric],
        color="#1f77b4",
        marker="o",
        linewidth=2,
        label="Exact OSG",
    )

    ax.axhline(
        100,
        linestyle="--",
        color="black",
        alpha=0.4,
    )

    ax.set_title(title)
    ax.set_xlabel("Actual average weight bits")
    ax.set_ylabel("Recovery (%)")
    ax.grid(alpha=0.2)

handles, labels = axes[0].get_legend_handles_labels()

fig.legend(
    handles,
    labels,
    loc="outside lower center",
    ncol=3,
)

fig.suptitle(
    "QuantBioSR: Empirical Allocation Tradeoffs",
    fontsize=16,
)

fig.savefig(
    RESULTS / "exhaustive_empirical_pareto.png",
    dpi=300,
    bbox_inches="tight",
)

plt.close(fig)


# ============================================================
# 19. FINAL RESULTS
# ============================================================

print("\n" + "=" * 80)
print("PREDICTED VS EMPIRICAL CORRELATIONS")
print("=" * 80)

print(
    correlations.round(6).to_string(
        index=False
    )
)

print("\n" + "=" * 80)
print("PREDICTED OPTIMUM VS EMPIRICAL BEST")
print("=" * 80)

display_columns = [
    "target_budget",
    "objective",
    "predicted_optimum_bits",
    "empirical_best_bits",
    "predicted_optimum_recovery",
    "empirical_best_recovery",
    "empirical_gain_pp",
    "identical_allocation",
]

print(
    comparison[display_columns]
    .round(6)
    .to_string(index=False)
)

print("\n" + "=" * 80)
print("EMPIRICAL VALIDATION COMPLETE")
print("=" * 80)

print("Validation samples:", sample_count)

print(
    "Unique configurations:",
    len(unique_allocations),
)

print(
    "Unique evaluations:",
    len(unique_df),
)

print(
    "Empirical Pareto allocations:",
    len(pareto),
)

print(
    "Elapsed minutes:",
    round(
        (time.time() - START_TIME) / 60,
        2,
    ),
)

print("\nSaved files:")

for filename in [
    "exhaustive_validation_mapping.csv",
    "exhaustive_validation_benchmark.csv",
    "exhaustive_validation_valid_counts.csv",
    "exhaustive_validation_summary.csv",
    "exhaustive_validation_unique_summary.csv",
    "exhaustive_validation_correlations.csv",
    "exhaustive_validation_pareto.csv",
    "exhaustive_validation_comparison.csv",
    "exhaustive_prediction_correlation.png",
    "exhaustive_empirical_pareto.png",
]:

    print(f"results/{filename}")

print("\nIMPORTANT:")

print(
    "These are validation-set results, not independent "
    "test-set generalization estimates."
)

print(
    "Empirical optima are restricted to evaluated "
    "shortlisted allocations."
)

print(
    "Compression ratios describe theoretical packed "
    "convolution-weight storage."
)
